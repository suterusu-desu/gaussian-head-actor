# SPDX-License-Identifier: MIT
"""Transport optical quadrature from measured pigment to the wet boundary.

Each ray carries exactly one reflected plus transmitted radiance. The
exterior is transparent. It never gets a second opacity. Only the
integration domain of the existing pigment samples changes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..base_rig import quat_to_rotmat, rotmat_to_quat
from .ocular import Globe, dot, unit


def _radial_map(points, vertices, triangles):
    """Intersect directions from the globe center with a star-shaped shell.

    A point d lies in the positive cone of a triangle's vertex vectors iff
    d [a,b,c]^-1 has three nonnegative entries. Normalizing their sum
    gives the barycentric intersection on that triangle. Candidate lookup
    accelerates the search without falling back to nearest-face projection.
    """
    p = np.asarray(points, float)
    v = np.asarray(vertices, float)
    f = np.asarray(triangles)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or v.ndim != 2
        or v.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or not np.issubdtype(f.dtype, np.integer)
        or (f < 0).any()
        or (f >= len(v)).any()
        or not np.isfinite(v).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("need a complete ocular surface and 3-D pigment sites")
    norm = np.linalg.norm(p, axis=1)
    if (norm <= 0).any():
        raise ValueError("pigment site at globe center")
    d = p / norm[:, None]
    tri = v[f]
    good = np.abs(np.linalg.det(tri)) > 1.0e-10
    if not good.any():
        raise ValueError("no usable exterior triangles")
    tri = tri[good]
    inv = np.linalg.inv(tri)
    ctr = tri.mean(1)
    tree = cKDTree(ctr / np.linalg.norm(ctr, axis=1, keepdims=True))
    nn = tree.query(d, k=np.arange(1, min(len(tri), 16) + 1))[1]
    co = np.einsum("ij,ikjl->ikl", d, inv[nn])
    valid = co.min(2) >= -1.0e-8
    index = np.arange(len(p))
    j = nn[index, valid.argmax(1)]
    for i in index[~valid.any(1)]:
        ok = np.flatnonzero((d[i] @ inv).min(1) >= -1.0e-8)
        if not len(ok):
            raise ValueError("open ocular shell along a pigment ray")
        j[i] = ok[0]
    raw = np.einsum("ni,nij->nj", d, inv[j]).clip(min=0)
    dist = 1.0 / raw.sum(1)
    if (dist + 1.0e-4 < norm).any():
        raise ValueError("pigment lies outside its exterior shell")
    return f[good][j], raw * dist[:, None]


def push_covariance(q, s, source, destination, normal):
    """Differential of radial projection, exact in the tangent-plane limit.

    For plane N.y=h, f(x)=h*x/(N.x), so Df=t*(I-x*N'/(N.x)).
    The two transformed tangent principal vectors may shear. Diagonalize
    their 2x2 Gram matrix, retaining the original physical thickness.
    """
    direction = unit(source)
    n = torch.where(dot(normal, source) < 0, -normal, normal)
    n = unit(n)
    t = destination.norm(dim=-1, keepdim=True) / source.norm(
        dim=-1, keepdim=True
    ).clamp_min(1.0e-8)
    axes = quat_to_rotmat(q)[:, :, :2] * s[:, None, :2]
    src = direction / dot(direction, n).clamp_min(1.0e-6)
    pushed = t[:, :, None] * (
        axes - src[:, :, None] * (axes * n[:, :, None]).sum(1, keepdim=True)
    )
    a, b = pushed.unbind(2)
    angle = 0.5 * torch.atan2(2 * dot(a, b), dot(a, a) - dot(b, b))
    x = a * angle.cos() + b * angle.sin()
    y = b * angle.cos() - a * angle.sin()
    scale = torch.cat(
        [x.norm(dim=1, keepdim=True), y.norm(dim=1, keepdim=True), s[:, 2:]], 1
    )
    tangent = unit(x)
    matrix = torch.stack([tangent, torch.linalg.cross(n, tangent), n], 2)
    return rotmat_to_quat(matrix), scale


@dataclass(frozen=True)
class WetBoundary:
    """Reparameterize only the domain where a camera ray meets the eye.

    The bound centers, coating, capsule shadows and incident irradiance of
    the actor are unchanged. The returned pose is for optical integration
    only and must not replace the scene used for incident lighting.
    """

    inner: torch.Tensor
    side: torch.Tensor
    corners: torch.Tensor
    bary: torch.Tensor

    @classmethod
    @torch.no_grad()
    def bind(cls, surface):
        rig = surface.rig
        f = rig.F_np
        sides = surface.side.cpu().numpy()
        if set(np.unique(sides)) != {0, 1}:
            raise ValueError("expected two registered pigment layers")
        g = Globe.fit(surface.rest[surface.markers], surface.iris_depth)
        u = surface.iris_xy
        frame = g[surface.side]
        x = (
            (u[:, :1] * frame.right + u[:, 1:2] * frame.down + u[:, 2:] * frame.axis)
            .cpu()
            .numpy()
        )
        corners = np.empty((len(x), 3), np.int64)
        bary = np.empty_like(x)
        for j, name in enumerate(("left", "right")):
            mask = rig.G[name] & rig.G["eye_exteriors"]
            face = f[mask[f].all(1)]
            idx = sides == j
            vertices = (surface.rest - g.center[j]).cpu().numpy()
            corners[idx], bary[idx] = _radial_map(x[idx], vertices, face)
        return cls(
            surface.inner,
            surface.side,
            torch.as_tensor(corners, device=surface.rest.device),
            surface.rest.new_tensor(bary),
        )

    def pose(self, snapshot):
        p = snapshot.pose
        i = self.inner
        center = snapshot.globe.center[self.side]
        tri = snapshot.vertices[self.corners]
        a, b, c = tri.unbind(1)
        xyz = (tri * self.bary[:, :, None]).sum(1)
        normal = torch.linalg.cross(b - a, c - a)
        q, s = push_covariance(p.q[i], p.s[i], p.x[i] - center, xyz - center, normal)
        return replace(
            p,
            x=p.x.index_copy(0, i, xyz),
            q=p.q.index_copy(0, i, q),
            s=p.s.index_copy(0, i, s),
        )

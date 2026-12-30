"""Trainable triangle-bound Gaussian tissue, including exterior fibers."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from ..rig import (
    quat_to_rotmat,
    rodrigues,
    rotmat_to_quat,
    surface_polar_factors,
    triangle_frames,
)
from .harmonics import C0, Gaussians, color, rotate
from .independence import interpolate
from .wetting import smooth, unit


def _mv(r, x):
    return (r @ x.unsqueeze(-1)).squeeze(-1)


class Transport(NamedTuple):
    x: Tensor
    q: Tensor
    scale: Tensor
    opacity: Tensor
    sh: Tensor
    rotation: Tensor
    response: Tensor

    def materialize(self):
        return Gaussians(
            self.x, self.q, self.scale, self.opacity, rotate(self.sh, self.rotation)
        )

    def view(self, origin):
        local = _mv(self.rotation.transpose(1, 2), unit(self.x - origin))
        return (
            self.x,
            self.q,
            self.scale,
            self.opacity,
            color(self.sh, local).clamp_min(0.0),
        )


class Population(nn.Module):
    """One full Gaussian population, with no frozen exterior branch.

    Only canonical opacity and SH are stored. The expression response
    receives the relative differential of the host triangle, so an inactive
    face has exactly zero dynamic signal. No input channel can address a
    Gaussian by frame or camera. Units are capture millimetres.
    """

    fields = ("offset", "q_local", "log_scale", "logit", "dc", "response")
    site_buffers = (
        "face",
        "bary",
        "higher",
        "lash",
        "seam",
        "initial_offset",
        "shaft_origin",
        "segment",
        "amplitude",
    )

    def __init__(
        self,
        vertices: Tensor,
        faces: Tensor,
        face: Tensor,
        bary: Tensor,
        seed: Gaussians,
        *,
        lash: Tensor | None = None,
        seam: Tensor | None = None,
    ):
        super().__init__()
        n = len(face)
        if (
            not n
            or face.ndim != 1
            or face.dtype not in (torch.int32, torch.int64)
            or (face < 0).any()
            or face.max() >= len(faces)
        ):
            raise ValueError("invalid host triangles")
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or faces.min() < 0
            or faces.max() >= len(vertices)
            or faces.dtype not in (torch.int32, torch.int64)
            or vertices.shape != (len(vertices), 3)
        ):
            raise ValueError("invalid carrier topology")
        if (
            bary.shape != (n, 3)
            or (bary < 0).any()
            or not torch.isfinite(bary).all()
            or not torch.allclose(bary.sum(1), torch.ones_like(bary[:, 0]), atol=1.0e-5)
        ):
            raise ValueError("expected barycentric attachment")
        for value, shape in zip(seed, [(n, 3), (n, 4), (n, 3), (n,), (n, 16, 3)]):
            if (
                value.shape != shape
                or not torch.isfinite(value).all()
                or value.dtype != vertices.dtype
                or value.device != vertices.device
            ):
                raise ValueError(
                    f"expected finite Gaussian array {shape} on mesh dtype and device"
                )
        if (
            (seed.scale <= 0).any()
            or (seed.q.norm(dim=1) < 1.0e-6).any()
            or (seed.opacity < 0).any()
            or (seed.opacity > 1).any()
        ):
            raise ValueError("invalid Gaussian material")
        for name, mask in (("lash", lash), ("seam", seam)):
            if mask is None:
                mask = torch.zeros(n, dtype=torch.bool, device=vertices.device)
            if mask.shape != (n,) or mask.dtype != torch.bool:
                raise ValueError("invalid physical layer membership")
            self.register_buffer(name, mask)
        self.register_buffer("rest", vertices.detach().clone())
        self.register_buffer("faces", faces.long())
        self.register_buffer("face", face.long())
        self.register_buffer("bary", bary)
        self._bind()
        anchor = interpolate(self.rest, self.faces, self.face, bary)
        local = self.frame[self.host].transpose(1, 2)
        offset = _mv(local, seed.x - anchor)
        self.register_buffer("initial_offset", offset.detach().clone())
        self.register_buffer("shaft_origin", offset.detach().clone())
        self.register_buffer("segment", torch.full_like(self.face, -1))
        self.offset = nn.Parameter(offset.clone())
        self.q_local = nn.Parameter(rotmat_to_quat(local @ quat_to_rotmat(seed.q)))
        self.log_scale = nn.Parameter(seed.scale.log())
        self.logit = nn.Parameter(torch.logit(seed.opacity.clamp(1.0e-6, 1.0 - 1.0e-6)))
        self.dc = nn.Parameter(seed.sh[:, 0].clone())
        self.register_buffer("higher", seed.sh[:, 1:].clone())
        self.register_buffer(
            "amplitude", torch.where(self.lash[:, None], 0.0, 1.0).to(seed.x)
        )
        # Tangent strain, normal change, local translation and compression.
        self.response = nn.Parameter(vertices.new_zeros(n, 10, 8))

    def _bind(self):
        unique, host = torch.unique(self.face, return_inverse=True)
        tri = self.faces[unique]
        E, _, frame, _, normal = triangle_frames(self.rest, tri)
        if not torch.isfinite(E).all() or (normal.norm(dim=1) < 0.99).any():
            raise ValueError("degenerate host triangle")
        for name, data in (
            ("host", host),
            ("tri", tri),
            ("frame", frame),
            ("inv", torch.linalg.inv(E)),
        ):
            self.register_buffer(name, data, persistent=False)

    def __len__(self):
        return len(self.face)

    def canonical(self) -> Gaussians:
        r = self.frame[self.host]
        x = interpolate(self.rest, self.faces, self.face, self.bary) + _mv(
            r, self.offset
        )
        q = rotmat_to_quat(r @ quat_to_rotmat(self.q_local))
        sh = torch.cat((self.dc[:, None], self.higher), 1)
        return Gaussians(x, q, self.log_scale.exp(), self.logit.sigmoid(), sh)

    def deformation(self, vertices, *, local_expression=None):
        if vertices.shape != self.rest.shape:
            raise ValueError("posed mesh differs from bind")
        J, R, _, low, high = surface_polar_factors(
            vertices, self.tri, self.inv, self.frame
        )
        move = vertices[self.tri] - self.rest[self.tri]
        motion = move.norm(dim=-1).amax(1)
        # Preserve an exact identity differential when a pose leaves a
        # triangle at rest, without introducing a density residual.
        identity = torch.eye(3, device=J.device, dtype=J.dtype)
        active = (motion > 0)[:, None, None]
        J, R = (torch.where(active, x, identity) for x in (J, R))
        frame = self.frame.transpose(1, 2)
        strain = frame @ R.transpose(1, 2) @ J @ self.frame - identity
        # Only a caller with the intrinsic head-space expression may
        # supply angular and translational signals. Rigid world travel is
        # otherwise indistinguishable from expression in a single triangle.
        tilt = torch.zeros_like(move[:, 0])
        travel = torch.zeros_like(tilt)
        if local_expression is not None:
            if local_expression is not vertices:
                _, _, features = self.deformation(
                    local_expression, local_expression=local_expression
                )
                return J, R, features
            tilt = _mv(frame, (R @ self.frame - self.frame)[:, :, 2])
            travel = _mv(frame, move.mean(1))
        else:
            motion = 10.0 * strain.abs().amax((1, 2))
        features = torch.cat(
            (
                strain[:, :2, :2].flatten(1),
                tilt[:, :2],
                travel / 4.0,
                (high - low)[:, None],
            ),
            1,
        )
        return J, R, torch.tanh(features) * smooth(motion[:, None] / 0.72)

    def transport(
        self, vertices, *, log_gain=None, lash_pose=None, local_expression=None
    ) -> Transport:
        """Transport means, all ellipsoid axes, material frame and local tissue.

        An explicit lash pose supplies measured rotating centers and world
        rotations for lash sites only. Canonical pigment stays on the shafts.
        """
        J, R, features = self.deformation(vertices, local_expression=local_expression)
        h = self.host
        response = (features[h, None] @ self.response).squeeze(
            1
        ).tanh() * self.amplitude
        # A bounded normal wrinkle, independent tangent strain, two small
        # local rotation components, and a low-amplitude DC-only response.
        shift = pad(0.32 * response[:, 2:3], (2, 0))
        size = pad(0.24 * response[:, 3:5], (0, 1))
        twist = pad(0.18 * response[:, 5:7], (0, 1))
        change = 0.14 * response[:, :1] + 0.04 * response[:, 1:2] * response.new_tensor(
            [1.0, -0.23, -0.75]
        )
        change = change + 0.035 * response[:, 7:8] * response.new_tensor(
            [0.8, -0.88, 0.28]
        )
        if log_gain is not None:
            dc = (self.dc * C0 + 0.5).clamp(0.02, 0.91)
            gain = interpolate(log_gain, self.faces, self.face, self.bary)
            change = change + dc * torch.expm1(gain * dc.new_tensor([0.93, 1.0, 1.06]))
        sh = torch.cat(((self.dc + change / C0)[:, None], self.higher), 1)
        frame = self.frame[h]
        rotation = R[h]
        carrier = interpolate(vertices, self.faces, self.face, self.bary)
        x = carrier + _mv(rotation @ frame, self.offset + shift)
        if lash_pose is not None:
            centers, orient = lash_pose
            ids = torch.where(self.lash)[0]
            if centers.shape != (len(ids), 3) or orient.shape != (len(ids), 3, 3):
                raise ValueError("lash pose and Gaussian population disagree")
            # A measured shaft trajectory moves the bind, not the trained
            # displacement or the child separation after adaptive fission.
            delta = _mv(orient @ frame[ids], self.offset[ids] - self.shaft_origin[ids])
            x = x.index_copy(0, ids, centers + delta)
            rotation = rotation.index_copy(0, ids, orient)
        axes = frame @ quat_to_rotmat(self.q_local) @ rodrigues(twist)
        q = rotmat_to_quat(rotation @ axes)
        stretch = (J[h] @ axes).norm(dim=1).clamp(0.58, 1.90)
        scale = (self.log_scale + size).exp() * torch.where(
            self.lash[:, None], 1.0, stretch
        )
        return Transport(x, q, scale, self.logit.sigmoid(), sh, rotation, response)

    def forward(self, vertices, **kw) -> Gaussians:
        return self.transport(vertices, **kw).materialize()

    def regularize(self, edges: Tensor | None = None):
        """Penalize local response disagreement, not measured rest color."""
        norm = (self.offset - self.initial_offset).norm(dim=1)
        loss = (
            norm - 0.28
        ).relu().square().mean() + 0.015 * self.response.square().mean()
        if edges is not None and len(edges):
            a, b = edges.long().T
            if ((self.lash[a] != self.lash[b]) | (self.seam[a] != self.seam[b])).any():
                raise ValueError("regularization crosses a layer boundary")
            loss = loss + 0.22 * (self.response[a] - self.response[b]).square().mean()
        return loss

"""Area illumination through the actual moving lip aperture.

All shadow casters, including tongue and the two opposing arches, are posed
in head space. Directional quadrature stays fixed in this frame to avoid
Monte Carlo shimmer during reversals.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .manifold import _cpu_scan
from .wetting import unit


def hemisphere(front: Tensor, down: Tensor, count: int):
    """Projected-area quadrature, with an orthographic basis per sample."""
    if count < 1 or torch.linalg.cross(front, down).norm() < 1.0e-5:
        raise ValueError("need independent oral axes and a positive sample count")
    z = unit(front)
    x = unit(torch.linalg.cross(front, down))
    y = torch.linalg.cross(x, z)
    i = torch.arange(count, device=front.device, dtype=front.dtype) + 0.5
    r = (i * (0.98 / count)).sqrt()
    phi = i * 2.399963229728653
    source = (
        (r * phi.cos())[:, None] * x
        + (r * phi.sin())[:, None] * y
        + (1 - r.square()).sqrt()[:, None] * z
    )
    u = unit(torch.linalg.cross(y.expand_as(source), -source))
    return torch.stack((u, torch.linalg.cross(-source, u), -source), dim=1).contiguous()


@torch.no_grad()
def visibility(
    vertices: Tensor,
    tri: Tensor,
    sites: Tensor,
    normal: Tensor,
    basis: Tensor,
    side: int,
):
    """Shadow maps with slope-aware bias and 2x2 percentage-closer filtering."""
    if (
        not len(tri)
        or not len(sites)
        or side < 4
        or tri.ndim != 2
        or tri.shape[-1] != 3
        or normal.shape != sites.shape
        or sites.shape[-1] != 3
        or not len(basis)
        or basis.shape[1:] != (3, 3)
    ):
        raise ValueError("invalid occlusion geometry")
    if tri.min() < 0 or tri.max() >= len(vertices):
        raise ValueError("bad occluder index")
    center = (sites.amax(0) + sites.amin(0)) * 0.5
    span = math.ceil(float((sites - center).norm(dim=1).max())) + 3
    p = ((vertices - center) / span).contiguous()
    v = ((sites - center) / span).contiguous()
    # A lateral or distant blocker still needs positive depth for atomicMin.
    # Keep a conservative volume when using an uncropped skin mesh.
    reach = (p[tri.reshape(-1)]).norm(dim=1).amax()
    if reach > 1.99:
        span = max(span, math.ceil(float(reach) * span / 1.95))
        p = ((vertices - center) / span).contiguous()
        v = ((sites - center) / span).contiguous()
    n = len(basis)
    if v.is_cuda:
        from ._kernels import _kernels

        depth = v.new_full((n, side, side), torch.inf)
        out = v.new_empty((len(sites), n))
        with torch.cuda.device(v.device):
            shadow, pcf = _kernels(v.device)[4:6]
            shadow(
                ((len(tri) + 127) // 128, n),
                128,
                p,
                tri.int().contiguous(),
                basis,
                len(tri),
                side,
                span,
                depth,
            )
            pcf(
                ((len(sites) + 127) // 128, n),
                128,
                v,
                normal.contiguous(),
                basis,
                len(v),
                side,
                span,
                depth,
                out,
            )
        return out
    result = []
    for axes in basis:
        proj = p @ axes.T
        proj[:, :2] = (proj[:, :2] + 1) * (0.5 * side)
        proj[:, 2] += 2.0
        _, z = _cpu_scan(proj, tri, side, side, orthographic=True)
        q = v @ axes.T
        xy = (q[:, :2] + 1) * (0.5 * side) - 0.5
        ij = xy.floor().long()
        offset = 0.095 / span + (1.28 / side) * (1 - (normal @ axes[2]).abs())
        val = torch.zeros_like(offset)
        valid = ((ij >= 0) & (ij < side - 1)).all(1)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            tap = (ij + ij.new_tensor([dx, dy])).clamp(0, side - 1)
            w = (1 - (xy - tap).abs()).prod(1)
            sample = z[tap[:, 1], tap[:, 0]]
            val += w * ((sample - (q[:, 2] + 2) + offset) * (4 * span) + 0.5).clamp(
                0, 1
            )
        result.append(val * valid)
    return torch.stack(result, 1)


def scatter_matrix(vertices: Tensor, triangles: Tensor, region: Tensor):
    """Row stochastic diffusion. A tooth never borrows from its neighbor."""
    i = triangles.flatten()
    j = triangles.roll(1, 1).flatten()
    keep = region[i] == region[j]
    i, j = i[keep], j[keep]
    ids = torch.arange(len(vertices), device=i.device)
    a, b = torch.cat((i, j, ids)), torch.cat((j, i, ids))
    value = ((vertices[a] - vertices[b]).square().sum(1) + 0.055).reciprocal()
    total = value.new_zeros(len(vertices)).index_add_(0, a, value)
    return torch.sparse_coo_tensor(
        torch.stack((a, b)),
        value / total[a],
        (len(ids), len(ids)),
        check_invariants=True,
    ).coalesce()


def exposure(normal, vis, basis, directions, hardness, power, scatter):
    """Diffuse irradiance, shadowed window fractions and indirect access."""
    samples = -basis[:, 2]
    projection = samples @ directions.T
    window = ((projection - 1.0) * hardness[None]).softmax(0)
    power = power / power.sum().clamp_min(1.0e-6)
    flux = vis * (0.18 / len(samples) + 0.82 * (window @ power))
    direct = (flux * (normal @ samples.T).clamp(0.0, 1.0)).sum(1, keepdim=True)
    access = flux.sum(1, keepdim=True)
    incident = torch.cat((direct, access, vis.mean(1, keepdim=True), vis @ window), 1)
    soft = incident
    for _ in range(5):
        soft = scatter @ soft
    diffuse = torch.lerp(incident[:, :3], soft[:, :3], 0.72)
    sources = torch.lerp(incident[:, 3:], soft[:, 3:], 0.29)
    return diffuse, sources

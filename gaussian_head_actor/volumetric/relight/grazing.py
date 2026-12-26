# SPDX-License-Identifier: MIT
"""Finite-pixel quadrature of a smooth spherical interface at grazing angles."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .ocular import camera_samples, transport, unit


@lru_cache(maxsize=16)
def _legendre(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1.0) * 0.5, w * 0.5


def _inner(v, w):
    return (v * w).sum(-1)


def _bilinear(c, r2, a, b):
    """B(a,b)=R²(a·b)−(c×a)·(c×b). B(d,d)>0 inside projected globe."""
    return r2 * _inner(a, b) - _inner(
        torch.linalg.cross(c, a), torch.linalg.cross(c, b)
    )


def grazing_rays(globe, xy, w, k, *, rows=6, order=10):
    """Anisotropic quadrature just inside the visible silhouette.

    A lamp of angular width h produces a reflected ring only R*(1−cos(h/2))
    pixels thick when behind the globe. A fixed Cartesian pixel grid can miss
    it entirely. Solve the sphere's ray cone in each projected pixel strip,
    then integrate toward its tangent with a quadratic change of variables.
    The quadrature weights measure area in the original pixel. Uncovered
    portions carry no reflected light. The ordinary interior quadrature is
    smoothly restored away from the tangent.
    """
    if not all(isinstance(v, int) and v >= 1 for v in (rows, order)):
        raise ValueError("expected positive quadrature orders")
    if xy.ndim != 2 or xy.shape[1] != 2 or len(globe.center) != len(xy):
        raise ValueError("expected one optical geometry per pixel")
    origin, _ = camera_samples(xy, w, k)
    c = origin - globe.apex
    rr = globe.bulge[:, 0].square()
    matrix = torch.linalg.inv(k).T @ w[:3, :3]
    delta = F.pad(xy, (0, 1), value=1.0) @ matrix
    disc = _bilinear(c, rr, delta, delta)
    dx, dy = matrix[:2, None]
    ux = 2 * _bilinear(c, rr, delta, dx)
    uy = 2 * _bilinear(c, rr, delta, dy)
    length = (ux.square() + uy.square()).sqrt().clamp_min(1.0e-12)
    distance = disc / length
    signed = _inner(c, delta)
    # The corneal cap is a fraction of the whole sphere. Reject only pixels
    # whose entire ray interval lies behind its limbal transition.
    unit_d = unit(delta)
    perp = c - unit_d * _inner(c, unit_d)[:, None]
    height = _inner(globe.apex + perp - globe.center, globe.axis)
    pixel = c.norm(dim=-1) * (dx.norm() + dy.norm()) / delta.norm(dim=-1)
    bound = height + pixel + (disc + length).clamp_min(0).sqrt() / delta.norm(dim=-1)
    chosen = (
        (distance > -0.8)
        & (distance < 2.4)
        & (signed < 0)
        & (bound > globe.plane[:, 0] - 0.09 * globe.limbus[:, 0])
    )
    ids = torch.where(chosen)[0]
    blend = ((2.4 - distance[ids]) / 1.1).clamp(0.0, 1.0)
    blend = blend.square() * (3 - 2 * blend)
    radial_x = (ux[ids].abs() > uy[ids].abs())[:, None]
    radial = torch.where(radial_x, dx, dy)
    across = torch.where(radial_x, dy, dx)
    c = c[ids, None]
    r2 = rr[ids, None]
    strips = (torch.arange(rows, device=xy.device, dtype=xy.dtype) + 0.5) / rows - 0.5
    base = delta[ids, None] + strips[None, :, None] * across[:, None]
    rd = radial[:, None]
    a = _bilinear(c, r2, rd, rd)
    b = _bilinear(c, r2, base, rd)
    v = _bilinear(c, r2, base, base)
    root = b.square() - a * v
    mid = -b / a
    width = root.clamp_min(0.0).sqrt() / a.abs()
    lo = (mid - width).clamp(-0.5, 0.5)
    hi = (mid + width).clamp(-0.5, 0.5)
    r, weight = (xy.new_tensor(u) for u in _legendre(order))
    u = torch.where(b[..., None] >= 0, r.square(), 1.0 - r.square())
    t = lo[..., None] + (hi - lo)[..., None] * u
    quadrature = (hi - lo)[..., None] * (2 * r * weight / rows)
    view = -unit(base[:, :, None] + t[..., None] * rd[:, :, None])
    hit = transport(
        globe[ids.repeat_interleave(rows * order)], origin, view.reshape(-1, 3)
    )
    return ids, blend, hit, quadrature.reshape(len(ids), rows * order)

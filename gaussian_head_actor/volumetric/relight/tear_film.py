# SPDX-License-Identifier: MIT
"""Integrate a finite source over the visible slopes of a wet interface.

Specular power and lost transmitted flux use the same quadrature. The
distribution is isotropic in the frame of the attached cornea. Its RMS
slope is a material parameter shared by all lights and viewpoints.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from gaussian_capture.relight.shading import gather

from .ocular import dot, finite_disk, glint, unit

MAX_SLOPE = 0.044


def angular_filter(slope):
    """Reserve angular width for the physical slope without amplifying glints.

    With u = 1 - cos(theta), a normalized, zero-radius logistic source
    of width v has D(u)/D(0) = 1 - u/(2v) + O((u/v)^3) and D(0) ~ 1/v.
    The reflected direction of an isotropic slope of RMS m has mean u
    of m^2 * (1 + cos(incidence)^2) to second order before masking.
    Deduct the smaller, grazing-angle peak correction m^2 / 2 from v.
    Matching the entire angular second moment instead can create a
    higher point-source peak than a perfect mirror at oblique views.
    """
    if type(slope) not in (int, float) or not 0.0 <= slope <= MAX_SLOPE:
        raise ValueError("Unsupported RMS corneal slope")
    return 0.006 - 0.5 * slope * slope


@lru_cache(maxsize=8)
def _nodes(order):
    u, w = np.polynomial.legendre.leggauss(order)
    across, p = np.polynomial.hermite.hermgauss(order)
    return (u + 1.0) * 0.5, w * 0.25, across, p / math.sqrt(math.pi)


def _visible(c, slope, order):
    """Integrate the exact interval whose reflected ray faces outward.

    With V=c*N+t*T and a facet normal proportional to N+s*T+r*B,
    a reflected direction is visible iff c(1-s²-r²)+2ts > 0. Integrate
    across r by Gauss-Hermite, then in the normal CDF over the visible
    interval of s by Gauss-Legendre. In particular the narrow grazing
    interval is continuously sampled as the viewer moves.
    """
    u, w, across, p = (c.new_tensor(v) for v in _nodes(order))
    r = slope * across
    t = (1.0 - c.square()).clamp_min(0.0).sqrt()
    root = (1.0 - (c * r).square()).clamp_min(0.0).sqrt()
    lo = -c * (1.0 - r.square()) / (t + root).clamp_min(1.0e-12)
    hi = (t + root) / c.clamp_min(1.0e-12)
    base = (lo / slope).erf()
    span = ((hi / slope).erf() - base).clamp_min(0.0)
    z = base[..., None] + span[..., None] * u
    s = slope * z.clamp(-0.999999, 0.999999).erfinv()
    weight = span[..., None] * p[None, :, None] * w
    return s.flatten(1), r[None, :, None].expand_as(s).flatten(1), weight.flatten(1)


def _mask_over_cosine(c, slope):
    """Smith masking for Gaussian slopes, finite even as cosine tends to zero."""
    a = slope * (1.0 - c.square()).clamp_min(1.0e-9).sqrt()
    z = c / a
    return 2.0 / (c * (1.0 + z.erf()) + a * (-z.square()).exp() / math.sqrt(math.pi))


def _integrate(normal, view, coverage, rays, slope, variance, order, ior):
    c = dot(normal, view).clamp(0.0, 1.0)
    b = torch.linalg.cross(normal, view)
    axis = torch.eye(3, device=b.device, dtype=b.dtype)[normal.abs().argmin(1)]
    b = unit(torch.where(dot(b, b) > 1.0e-10, b, torch.linalg.cross(normal, axis)))
    t = torch.linalg.cross(b, normal)
    s, r, w = _visible(c, slope, order)
    micro = unit(
        normal[:, None] + s[..., None] * t[:, None] + r[..., None] * b[:, None]
    )
    outgoing = dot(micro, view[:, None]).clamp(0.0, 1.0)
    incoming = unit(2.0 * outgoing * micro - view[:, None])
    cosine = dot(normal[:, None], incoming).clamp(0.0, 1.0)
    # The mirror map contributes dOmega_i = 4(V.M)dOmega_M.
    # Substitution cancels the 4 and N.L in the specular BRDF.
    weight = w[..., None] * outgoing / dot(normal[:, None], micro)
    weight = (
        weight
        * _mask_over_cosine(c, slope)[:, None]
        * cosine
        * _mask_over_cosine(cosine, slope)
    )
    weight = weight / weight.sum(1, keepdim=True).clamp_min(1.0)
    transmitted = (1.0 - (1.0 - outgoing.square()) / ior**2).sqrt()
    rs = (outgoing - ior * transmitted) / (outgoing + ior * transmitted)
    rp = (transmitted - ior * outgoing) / (transmitted + ior * outgoing)
    gain = weight * 0.5 * (rs.square() + rp.square())
    mu = incoming @ rays.toward.transpose(1, 2)
    response = (gain * finite_disk(mu, rays.spread, variance)).sum(1)
    return gather(coverage * response * rays.shade, rays.power), gain.sum(1)


def reflect(sample, rays, *, slope=0.0, variance=0.006, order=7):
    """Return reflected radiance and hemispherical interface reflectance.

    The zero-slope case matches the analytic mirror. For nonzero slopes
    variance is an additional angular source filter. Use a finite width
    to resolve arbitrarily narrow sources with finite quadrature.
    """
    if (
        not isinstance(order, int)
        or order < 2
        or not math.isfinite(slope)
        or slope < 0.0
        or not math.isfinite(variance)
        or variance < 0.0
    ):
        raise ValueError("invalid tear-film quadrature")
    if slope == 0.0 or not len(sample.normal):
        return glint(sample, rays, variance=variance), sample.fresnel
    count = len(sample.normal)
    chunk = max(1, 8_000_000 // (order * order * max(1, len(rays.spread))))
    pieces = []
    for start in range(0, count, chunk):
        ix = slice(start, start + chunk)
        pieces.append(
            _integrate(
                sample.normal[ix],
                sample.outgoing[ix],
                sample.corneal_weight[ix],
                rays[ix],
                slope,
                variance,
                order,
                1.336,
            )
        )
    return tuple(torch.cat(q, 0) for q in zip(*pieces, strict=True))

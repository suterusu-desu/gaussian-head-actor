# SPDX-License-Identifier: MIT
"""Conservative transport in two overlapping regions of the ocular surface.

The partition is a property of the rest globe. It travels with the eye, not
with the head or camera. Each region has its own angular scattering mixture.
One receiver weight restores the common area measure after the exchange.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .ocular import camera_grid, dot, sphere_ray, unit


def meridian(globe):
    """Direction towards the other eye in the registered neutral chart."""
    local = globe.local(globe.center.flip(0))[..., :2]
    if (
        local.shape != (2, 2)
        or not torch.isfinite(local).all()
        or (local.norm(dim=1) < 1.0e-5).any()
    ):
        raise ValueError("need two distinct ocular charts")
    return F.normalize(local, dim=-1)


def hemisphere(xy, nasal):
    """Soft angular coordinate, with an isotropic limit at either pole.

    xy is a unit direction projected onto the globe's first two axes.
    A 0.05 chord radius keeps both partition measures positive and avoids
    the azimuthal singularity of either pole.
    """
    d = (xy * nasal).sum(-1)
    z = (xy.square().sum(-1) + 0.05**2).sqrt()
    return 0.5 + 0.5 * d / z


def _split(exchange, x, weights):
    """K_h(x)=h P (P' A (h x) / P' A h). P is a partition of unity.

    With the original area A, A K_h is a positive symmetric matrix.
    K_h(1)=h. For a partition sum h=1, DC and area are preserved even
    when separate regions select different diffusion scales.
    """
    y = x.new_empty(len(x), 2, x.shape[1])
    for block in exchange.regions:
        i = block.index
        h = weights[i]
        weighted = x[i, None] * h[:, :, None]
        inward = block.inward.T
        denominator = inward @ h
        numerator = (inward @ weighted.flatten(1)).reshape(len(inward), 2, -1)
        mean = numerator / denominator[:, :, None].clamp_min(torch.finfo(x.dtype).tiny)
        output = (block.outward @ mean.flatten(1)).reshape(len(i), 2, -1)
        y[i] = h[:, :, None] * output
    return y


@dataclass
class Meridian:
    """Immutable material coordinates for the two overlapping hemispheres."""

    nasal: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def from_rest(cls, globe, coordinates, side):
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 3
            or (side.shape != (len(coordinates),))
        ):
            raise ValueError("expected one 3-D globe coordinate per ocular site")
        if (
            not coordinates.is_floating_point()
            or side.dtype != torch.long
            or not torch.isfinite(coordinates).all()
            or (side < 0).any()
            or (side > 1).any()
            or (coordinates.norm(dim=1) < 1.0e-6).any()
        ):
            raise ValueError("invalid ocular coordinate or label")
        axis = meridian(globe)
        tangent = F.normalize(coordinates, dim=1)[:, :2]
        h = hemisphere(tangent, axis[side])
        return cls(axis, torch.stack((h, 1.0 - h), 1))

    def projected(self, globe, side, xy, w, k):
        """Locate the registered meridian at each pixel's central incident ray."""
        if not len(side):
            return xy.new_empty(0)
        origin, rays = camera_grid(xy, w, k)
        g = globe[side]
        outward = unit(sphere_ray(origin - g.center, rays[:, 0], g.radius)[0])
        local = torch.cat((dot(outward, g.right), dot(outward, g.down)), 1)
        return hemisphere(local, self.nasal[side])

    def basis(self, pigment, wet, exchanges):
        """Return N by 2 by 6 by RGB contributions on the common area measure.

        Each path starts from its own cosine and geometric visibility. Each
        shares one compartment partition and one positive diffusion basis.
        Summing over compartments with a convex mixture per compartment
        yields one linear, area-reciprocal response to irradiance.
        """
        if (
            len(exchanges) != 2
            or pigment.shape != (len(self.weight), 3)
            or wet.shape != pigment.shape
            or any(k.count != len(pigment) for k in exchanges)
        ):
            raise ValueError("inconsistent scleral transfer basis")
        x = torch.cat((pigment, wet), 1)
        direct = self.weight[:, :, None] * x[:, None]
        y = torch.stack([direct, *[_split(k, x, self.weight) for k in exchanges]], 2)
        # Stored order: three pigment scales, then three wet scales.
        return torch.cat(y.split(3, dim=3), 2)

    @staticmethod
    def mix(basis, coefficients):
        """One spectral irradiance per sample with no light-independent term."""
        if (
            basis.ndim != 4
            or basis.shape[1:] != (2, 6, 3)
            or coefficients.shape != (2, 6)
        ):
            raise ValueError("inconsistent compartment coefficients")
        return (basis * coefficients[None, :, :, None]).sum((1, 2))

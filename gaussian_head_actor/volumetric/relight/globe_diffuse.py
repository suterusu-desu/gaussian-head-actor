# SPDX-License-Identifier: MIT
"""Positive, power-conserving redistribution on one registered medium.

This is a sparse-domain transport approximation. It filters incoming energy
on a single anatomical surface before multiplying by its measured pigment.
It never filters camera images, visibility, fitted albedo or glint radiance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class Region:
    index: torch.Tensor
    outward: torch.Tensor
    inward: torch.Tensor
    area: torch.Tensor


@dataclass
class Exchange:
    count: int
    regions: tuple[Region, ...]

    @classmethod
    def bind(cls, coordinate, side, sigma, *, area=None, patches=384):
        """Partition the two eyes separately in their attached coordinate frames.

        sigma is a spread in unit sphere chord length. Two passes per region
        give a near Gaussian local kernel. If surface areas are unavailable
        estimate reciprocal sampling density once from the fixed partition.
        """
        if (
            not math.isfinite(sigma)
            or sigma <= 0
            or not isinstance(patches, int)
            or patches < 4
        ):
            raise ValueError("need positive transport scale and four or more cells")
        if (
            coordinate.ndim != 2
            or coordinate.shape[1] != 3
            or coordinate.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("expected floating N by 3 material directions")
        if (
            len(coordinate) == 0
            or side.shape != (len(coordinate),)
            or side.is_floating_point()
            or side.is_complex()
        ):
            raise ValueError("expected one integer tissue label per sample")
        if area is not None and (
            area.shape != (len(coordinate),)
            or not torch.isfinite(area).all()
            or (area <= 0).any()
        ):
            raise ValueError("invalid sample area")
        length = coordinate.norm(dim=1, keepdim=True)
        if not torch.isfinite(length).all() or (length < 1.0e-7).any():
            raise ValueError("invalid material directions")
        normal = coordinate / length
        # Equal-solid-angle quadrature. Cells with no observations carry no flux.
        t = torch.arange(patches, dtype=normal.dtype, device=normal.device) + 0.5
        angle = math.pi * (3.0 - math.sqrt(5.0)) * t
        z = 1.0 - 2.0 * t / patches
        radius = (1.0 - z.square()).clamp_min(0.0).sqrt()
        base = torch.stack([radius * angle.cos(), radius * angle.sin(), z], 1)
        tags = torch.unique(side)
        regions = []
        for tag in tags:
            ids = torch.where(side == tag)[0]
            cosine = normal[ids] @ base.T
            matrix = torch.softmax((2.0 / sigma**2) * (cosine - 1.0), 1)
            if area is None:
                density = (matrix @ matrix.sum(0)).clamp_min(
                    torch.finfo(normal.dtype).eps
                )
                measure = density.reciprocal()
            else:
                measure = area[ids].to(normal)
            weighted = matrix * measure[:, None]
            norm = weighted.sum(0)
            keep = norm > torch.finfo(normal.dtype).tiny
            inward = weighted[:, keep] / norm[keep]
            regions.append(Region(ids, matrix[:, keep], inward, measure))
        return cls(len(normal), tuple(regions))

    def areas(self):
        """Return the common positive measure in original receiver order."""
        values = self.regions[0].area.new_empty(self.count)
        for region in self.regions:
            values[region.index] = region.area
        return values

    def spread(self, energy):
        """Map N by C incident energy to the same samples, with exact DC gain."""
        if energy.ndim != 2 or len(energy) != self.count:
            raise ValueError("expected a spectral vector for each receiver")
        output = torch.empty_like(energy)
        for region in self.regions:
            aggregate = region.inward.T @ energy[region.index]
            output[region.index] = region.outward @ aggregate
        return output

# SPDX-License-Identifier: MIT
"""Project ordered opacity once. Correct texture phase only on supported sheets."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from gaussian_capture.aperture_sampling import Aperture
from gaussian_capture.surface_sampling import sample_surface

from .fit import visible
from .render import rasterize


@dataclass
class Integration:
    """A fixed-camera quadrature, valid only for the exact same footprint field."""

    plan: object
    w: torch.Tensor
    k: torch.Tensor
    size: int
    index: torch.Tensor
    camera_opacity: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def camera(
        cls, actor, p, w, k, size, charts=None, *, aperture=False, all_sites=False
    ):
        """Build a replay plan after the optional camera-only density change."""
        extinction = getattr(actor, "extinction", None)
        if extinction is not None:
            p = replace(p, o=extinction.sample(p, w, k))
        plan = cls.build(p, w, k, size, charts, aperture=aperture, all_sites=all_sites)
        if extinction is not None:
            # Reuse the exact peaks from the visibility and footprint plan
            # in every sorted draw, including subpixel aperture samples.
            plan.camera_opacity = p.o
        return plan

    @classmethod
    @torch.no_grad()
    def build(cls, p, w, k, size, charts=None, *, aperture=False, all_sites=False):
        plan = None
        if charts is not None:
            sample = sample_surface(
                p.x,
                p.q,
                p.s,
                p.o,
                p.frame[:, :, 2],
                charts,
                w,
                k,
                size,
                ratio=0.52,
                thickness=0.30,
            )
            plan = Aperture(sample, 1) if aperture else sample
        elif aperture:
            raise ValueError("The aperture needs surface charts")
        if all_sites:
            ids = torch.arange(len(p.x), device=p.x.device)
        else:
            ids = visible(p, w, k, size, rasterize)
            if plan is not None:
                ids = plan.required(ids)
        return cls(plan, w, k, size, ids)

    def draw(self, p, y, *, metadata=None):
        if self.camera_opacity is not None:
            p = replace(p, o=self.camera_opacity)

        def cast(z, k):
            # Only the center ray owns volume coverage and ordered intersections.
            if metadata is not None and k is self.k:
                return rasterize(
                    p.x, p.q, p.s, p.o, z, self.w, k, self.size, metadata=metadata
                )
            return rasterize(p.x, p.q, p.s, p.o, z, self.w, k, self.size)

        if self.plan is None:
            return cast(y, self.k)
        if isinstance(self.plan, Aperture):
            return self.plan.integrate(
                y, cast, p.x, p.frame[:, :, 2], p.s, self.w, self.k
            )
        return self.plan.integrate(y, lambda z: cast(z, self.k))

    def project(self, p, subset):
        y = subset.new_zeros(len(p.x), subset.shape[-1]).index_copy(
            0, self.index, subset
        )
        return self.draw(p, y)

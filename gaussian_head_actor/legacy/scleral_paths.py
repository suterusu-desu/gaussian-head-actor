# SPDX-License-Identifier: MIT
"""Two measured paths to the same scleral scattering volume.

The recessed pigment and the transparent exterior can have quite different
occlusion. Their incident powers are mixed conservatively at the original
sites. Neither path introduces additional opacity or a camera-space emitter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from gaussian_capture.relight.light import Rays, Visibility
from gaussian_capture.relight.shading import along, gather

from ..volumetric.relight.cap_visibility import _cast, _options
from ..volumetric.relight.ocular import unit
from ..volumetric.relight.render import rasterize
from .optical import OpticalLayer, _check_rays, incident

if TYPE_CHECKING:
    from ..volumetric.relight.surface import Snapshot


@dataclass
class ScleralPaths:
    """Linear transport for one pose, including the actual wet exterior."""

    snapshot: Snapshot
    layer: OpticalLayer
    point: torch.Tensor
    normal: torch.Tensor
    seen: Visibility | None = None

    @classmethod
    def bind(cls, snapshot, layer, camera):
        """Camera here is the posed WetBoundary, before camera projection."""
        if layer.meridian is None or len(camera.x) != layer.count:
            raise ValueError("inconsistent optical binding")
        point = camera.x[layer.inner]
        return cls(
            snapshot, layer, point, unit(point - snapshot.globe.center[layer.side])
        )

    @torch.no_grad()
    def prepare(self, directions, *, size, slices, draw=rasterize):
        """Shadow the entire exterior. The corneal chart ends at the limbus."""
        self.seen = _cast(
            self.snapshot,
            self.point,
            self.normal,
            directions,
            [0.035] * len(directions),
            _options(size, 3, draw, slices),
        )

    def basis(self, recessed: Rays, exterior: Rays):
        """Each bank can have shared or per-receiver directions and powers."""
        layer = self.layer
        _check_rays(recessed, len(self.point))
        _check_rays(exterior, len(self.point))
        pigment = incident(
            self.snapshot.pose.x[layer.inner], self.snapshot.globe[layer.side], recessed
        )
        cosine = along(exterior.toward, self.normal).clamp_min(0.0)
        wet = gather(cosine * exterior.shade, exterior.power) / math.pi
        return layer.meridian.basis(pigment, wet, layer.filters)

    def irradiance(self, recessed, exterior, mix):
        return self.layer.meridian.mix(self.basis(recessed, exterior), mix)

# SPDX-License-Identifier: MIT
"""View-dependent projected area of a fixed hair volume.

The camera rasterizer adds a pixel-sized kernel to each footprint. At grazing
angles that can turn thin sheets into opaque streaks. Calibrate their response
once with paired photographs, then recompute the area at every camera and pose.
This never changes the incident shadow volume or the articulated geometry.
"""

from __future__ import annotations

import math

import torch
from gaussian_capture.backing import local_plate
from gaussian_capture.sheet_density import (
    coverage_moments,
    fit_sheet_density,
    paired_observation,
    sample_sheet_density,
    sample_weights,
    sheet_ratio,
)

from ..base_rig import quat_to_rotmat
from .render import PIXEL_VARIANCE, decode, rasterize


def eligible(surface):
    """Leave mixed tissue, ears and unsupported legacy bindings untouched."""
    tissue = surface.tissue_confidence
    if (
        tissue is None
        or tissue.shape != surface.hair.shape
        or not torch.isfinite(tissue).all()
        or ((tissue < 0) | (tissue > 1)).any()
    ):
        raise ValueError("Expected per-site tissue confidence in [0,1]")
    return torch.where(surface.hair & (tissue < 0.2))[0]


class CameraExtinction:
    """Two bounded coefficients per eligible fiber, in binding order."""

    def __init__(self, surface, coefficients):
        index = eligible(surface)
        if (
            coefficients.shape != (len(index), 2)
            or coefficients.dtype != torch.float32
            or coefficients.device != index.device
            or not torch.isfinite(coefficients).all()
            or (coefficients[:, 0] < -1.22).any()
            or (coefficients[:, 0] > math.log(255)).any()
            or ((coefficients[:, 1] < 0) | (coefficients[:, 1] > 1)).any()
        ):
            raise ValueError("Invalid camera extinction coefficients")
        self.binding = surface.binding_id
        self.coefficients = coefficients.detach().clone()
        self.active = torch.where(self.coefficients.ne(0).any(-1))[0]
        self.index = index[self.active]

    def sample(self, p, w, k):
        """Return a fresh opacity vector in the current, deformed pose."""
        i = self.index
        ratio = sheet_ratio(
            p.x[i], quat_to_rotmat(p.q[i]), p.s[i], w, k, variance=PIXEL_VARIANCE
        )
        peak = sample_sheet_density(p.o[i], ratio, self.coefficients[self.active])
        return p.o.index_copy(0, i, peak)


@torch.no_grad()
def calibrate(actor, photos, *, draw=rasterize):
    """Estimate camera extinction from training views with density frozen."""
    # Use the same exterior as the final draw. Keep all foreground sites
    # in the ordered transmission derivative, including non-fiber sites.
    p = actor.boundary.pose(actor.pose().snapshot)
    allowed = eligible(actor.surface)
    idx = allowed[p.o[allowed] > 1.0 / 255.0]
    if not len(idx):
        raise ValueError("No eligible hair in the fitted binding")
    if not len(photos.ids) or len(set(photos.ids)) != len(photos.ids):
        raise ValueError("Need one observation per training camera")
    rot = quat_to_rotmat(p.q[idx])
    moments = p.o.new_zeros(len(idx), 2, 3)
    backing = photos.backing
    for j in photos.ids:
        w, k, _, dark = photos[j]
        row = backing.indices[j]
        photo = backing.frames[row].float() / 255.0
        plate = local_plate(dark, photo, backing.colors[row], photos.background)
        obs = paired_observation(
            decode(dark), decode(photo), decode(plate), decode(photos.background)
        )

        def render(peak, feature, w=w, k=k):
            return draw(p.x, p.q, p.s, peak, feature, w, k, photos.size)

        exterior, interior = sample_weights(p.o, render, obs)
        r = sheet_ratio(p.x[idx], rot, p.s[idx], w, k, variance=PIXEL_VARIANCE)
        moments += coverage_moments(r, exterior[idx], interior[idx])
    full = p.o.new_zeros(len(p.o), 2)
    full[idx] = fit_sheet_density(p.o[idx], moments)
    return CameraExtinction(actor.surface, full[allowed])

# SPDX-License-Identifier: MIT
"""Reproduce fixed-radius surface/1 samples for historical comparison."""

from __future__ import annotations

import numpy as np

from ..raw.field_eyes import _sample
from ..raw.surface_field import coverage_area, project, recessed_skin, regions
from ..volumetric.base_rig import (
    PART_CORNEA,
    PART_EAR,
    PART_EYE_INNER,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_LIP_LOWER,
    PART_LIP_UPPER,
    PART_MOUTH_SOCK,
    PART_NECK,
    PART_SKIN,
    PART_TEETH_LOWER,
    PART_TEETH_UPPER,
    PART_TONGUE,
)


def _sample_regions(
    rig, part, mobile, density, rng, envelope=False, *, ear_density=None
):
    if ear_density is not None:
        if not envelope:
            raise ValueError("Ear sampling needs a registered envelope")
        if not np.isfinite(ear_density) or ear_density <= 0:
            raise ValueError("Expected positive finite ear density")
    f = rig.F_np
    poses = []
    if getattr(rig, "native", False) or rig.closure is not None:
        from ..volumetric.native import blink_sample

        for phase in (0.5, 1.0):
            posed = blink_sample(rig, phase)
            poses.append(posed.detach().cpu().numpy())
    area, scale = coverage_area(
        rig.V_rest_np, f, np.isin(part, (PART_LID_UPPER, PART_LID_LOWER)), poses
    )
    crown = rig.G["teeth"][f].sum(1) >= 2

    def equal(*ids):
        return mobile & np.isin(part, ids)

    # Density in samples/mm², minimum per triangle, kind, radius and alpha.
    # Keep the two sides of the lip and the thickness behind each lid on
    # their original triangles. No sample crosses a semantic boundary.
    arch = equal(PART_TEETH_UPPER, PART_TEETH_LOWER)
    layers = [
        (equal(PART_SKIN), density, 1, 0, 1.14 / np.sqrt(density), 0.88),
        (equal(PART_LID_UPPER, PART_LID_LOWER), max(21.0, density), 3, 1, 0.278, 0.94),
        (equal(PART_LIP_UPPER, PART_LIP_LOWER), max(14.0, density), 2, 2, 0.26, 0.87),
        (equal(PART_EYE_INNER), 8.0, 2, 3, 0.31, 0.92),
        (equal(PART_MOUTH_SOCK), 1.6, 1, 5, 0.69, 0.88),
        (arch & crown, 4.0, 2, 6, 0.41, 0.89),
        (arch & ~crown, 1.5, 1, 7, 0.63, 0.82),
        (equal(PART_TONGUE), 1.5, 1, 8, 0.61, 0.86),
        (equal(PART_CORNEA), 3.0, 1, 9, 0.39, 0.015),
    ]
    if envelope:
        # The back of the head receives a coarser support layer. Build ear
        # and cervical tissue directly on the corresponding rig surfaces.
        extra = rig.G["skin_exterior"][f].all(1) & ~mobile
        neck = extra & (rig.W_lbs_np[0][f].mean(axis=1) > 0.015)
        ear = extra & rig.G["ears"][f].any(1)
        part[extra] = PART_SKIN
        part[neck] = PART_NECK
        part[ear] = PART_EAR
        for region, den in (
            # A separate area budget resolves the two sides of a tight fold
            # without making the whole scalp or the neck more expensive.
            (ear, 4.8 if ear_density is None else ear_density),
            (neck & ~ear, 2.5),
            (extra & ~ear & ~neck, 1.4),
        ):
            if region.any():
                layers.append((region, den, 1, 0, 1.11 / np.sqrt(den), 0.9))
    # A narrow inward-facing fold needs the same coverage as lip tissue.
    # Draw last, preserving the original sampling sequence on the rest.
    lining = recessed_skin(f, rig.G) & ~mobile
    if lining.any():
        part[lining] = PART_SKIN
        den = max(18.0, density)
        layers.append((lining, den, 2, 0, 1.16 / np.sqrt(den), 0.91))
    draws = [
        _sample(area, select, den, floor, rng, kind, radius, op)
        for select, den, floor, kind, radius, op in layers
    ]
    face, bary, kind, radius, alpha = [
        np.concatenate(items) for items in zip(*draws, strict=True)
    ]
    radius *= scale[face]
    return face, bary, kind, radius, alpha


def sample(rig, head, atlas, density, seed, *, envelope=False, ear_density=None):
    """Sample the registered limit surface without doing a second rest fit."""
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Density must be positive")
    parts, mobile = regions(rig)
    face, bary, kind, radius, opacity = _sample_regions(
        rig, parts, mobile, density, np.random.default_rng(seed), envelope,
        ear_density=ear_density,
    )
    size = np.stack((radius, radius, 0.36 * radius), axis=1)
    return project(rig, head, atlas, face, bary, kind, size, opacity, parts[face])

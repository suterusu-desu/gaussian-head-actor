# SPDX-License-Identifier: MIT
"""Optional fixed-geometry correction after the neutral optical calibration."""

from __future__ import annotations

from dataclasses import replace

from .film_fit import measure_film
from .lid_refit import refit_upper_lids
from .matched_optics import ApertureFit


def refine_optics(
    actor,
    photos,
    *,
    lid_views=104,
    lid_epochs=4,
    film_views=66,
    sclera_views=0,
    shadow_size=1280,
    slices=64,
):
    """Run one measured pass, shared by a fresh fit and a loaded archive.

    A zero view count disables that part of the pass. Photographs owns
    the training split. No dynamic expression images or held-out views
    enter any objective.
    """
    if (
        any(type(v) is not int or v < 0 for v in (lid_views, film_views, sclera_views))
        or not lid_views + film_views + sclera_views
        or (lid_views and (type(lid_epochs) is not int or lid_epochs < 2))
    ):
        raise ValueError("Invalid optical refinement schedule")
    if actor.studio.takes != len(photos.names):
        raise ValueError("Capture and studio take counts differ")
    frame = actor.pose()
    frame.prepare_studio(size=shadow_size, slices=slices)
    fit = ApertureFit.bind(frame)
    report = {}
    if lid_views:
        report["lids"] = refit_upper_lids(
            fit, photos, views=lid_views, epochs=lid_epochs
        )
    if film_views:
        result = measure_film(fit, photos, views=film_views)
        report["film"] = result
        slope = actor.eyes.iris.new_tensor([result["slope"]])
        actor.eyes = replace(actor.eyes, slope=slope).validate()
    if sclera_views:
        from .scleral_fit import refit_sclera

        report["sclera"] = refit_sclera(
            fit, photos, views=sclera_views, size=shadow_size, slices=slices
        )
    return report

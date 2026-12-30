# SPDX-License-Identifier: MIT
"""Use the replay aperture and optics in a neutral inverse-rendering step.

A photograph can contain both cornea and moving lid within one pixel. Keep
the interleaved volume integral. Detach only the lighting and material
estimate of the inner eye. A trainable foreground still attenuates the eye
and receives the correct derivative of that occlusion.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import torch

from ..volumetric.relight.integration import Integration
from ..volumetric.relight.render import Pose
from ..volumetric.relight.tear_film import angular_filter

if TYPE_CHECKING:
    from .physical import LitFrame


@dataclass
class ApertureFit:
    """A posed snapshot with the same exposure and optical chart as replay."""

    frame: LitFrame
    camera: Pose

    @classmethod
    def bind(cls, frame):
        if frame.cap is None or frame.seen is None:
            raise ValueError("prepare studio visibility before fitting")
        if frame.cap.snapshot is not frame.snapshot:
            raise ValueError("stale aperture visibility")
        return cls(frame, frame.actor.boundary.pose(frame.snapshot))

    def integration(self, w, k, size, *, aperture=True, all_sites=True):
        """Build both visibility and depth sampling at the wet exterior."""
        return Integration.camera(
            self.frame.actor,
            self.camera,
            w,
            k,
            size,
            self.frame.actor.charts,
            aperture=aperture,
            all_sites=all_sites,
        )

    def light(self, plan, take):
        f = self.frame
        return lambda i: f.actor.studio.rays(f.seen[i], take, plan.w)

    def _passes(self, plan, take, features, slopes, samples):
        if features.shape != (len(plan.index), 3):
            raise ValueError("inconsistent integration subset")
        frame = self.frame
        actor = frame.actor
        studio = actor.studio
        if frame.cap.snapshot is not frame.snapshot:
            raise ValueError("stale aperture visibility")
        with torch.no_grad():
            source = self.light(plan, take)(actor.layer.inner)
            shell = None
            if getattr(actor.eyes, "shell", None) is not None:
                paths = frame.scleral_paths(studio=True)
                wet = studio.rays(paths.seen, take, plan.w)
                shell = paths.irradiance(source, wet, actor.eyes.diffusion)
            key = studio.key_index
            casts = frame.cap.lights(
                lambda v: studio.rays(v, take, plan.w),
                exact=(key,) if key is not None else (),
                samples=16,
            )

        # Only the interface integral varies across slopes. The same hit
        # positions and blocked rays serve every hypothesis.
        cache = {}

        @torch.no_grad()
        def cap(x, n):
            if "rays" not in cache:
                cache["rays"] = casts(x, n)
            return cache["rays"]

        def draw(x, q, s, o, payload, w, k, size):
            # camera is the exterior pose. The unmodified snapshot remains
            # the source of incident irradiance at the recessed pigment.
            if "volume" not in cache:
                cache["volume"] = plan.draw(self.camera, payload)
            return cache["volume"]

        colors = features.new_zeros(self.camera.x.shape).index_copy(
            0, plan.index, features
        )
        return tuple(
            actor.layer.project(
                frame.snapshot,
                plan.w,
                plan.k,
                plan.size,
                source,
                features=colors,
                shell_energy=shell,
                cap=cap,
                draw=draw,
                samples=samples,
                boundary=actor.boundary,
                grazing=True,
                slope=slope,
                variance=angular_filter(slope),
            )
            for slope in slopes
        )

    def project(self, plan, take, features, *, samples=3):
        """Return a differentiable pass from the features of plan.index."""
        slope = self.frame.actor.eyes.film_slope
        return self._passes(plan, take, features, (slope,), samples)[0]

    @torch.no_grad()
    def trials(self, plan, take, slopes, *, samples=3):
        """Evaluate several candidate interfaces with one shared scene."""
        f = self.frame
        terms, _ = f.actor.material.shade(
            f.snapshot.pose, plan.w, plan.index, self.light(plan, take)
        )
        return self._passes(plan, take, sum(terms.values()), slopes, samples)

    def image(self, plan, take, *, samples=3):
        """RGB and alpha for inverse rendering, plus the material channels."""
        frame = self.frame
        terms, ch = frame.actor.material.shade(
            frame.snapshot.pose, plan.w, plan.index, self.light(plan, take)
        )
        shot = self.project(plan, take, sum(terms.values()), samples=samples)
        eyes = frame.actor.eyes
        pigment = replace(
            eyes,
            **{
                f.name: x.detach()
                for f in fields(eyes)
                if (x := getattr(eyes, f.name)) is not None
            },
        )
        return shot.compose(pigment), shot.alpha, ch

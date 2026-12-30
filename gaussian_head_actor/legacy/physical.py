# SPDX-License-Identifier: MIT
"""Retired surface/1 prototype.

An articulated relightable actor. A new pose means new light-space queries."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from gaussian_capture.surface_sampling import Charts

from ..volumetric.relight.cap_visibility import CapGrid, cap_lamp
from ..volumetric.relight.coating import Coating
from ..volumetric.relight.integration import Integration
from ..volumetric.relight.optical_boundary import WetBoundary
from ..volumetric.relight.radiometry import SoftboxStudio, combine
from ..volumetric.relight.render import encode, rasterize
from ..volumetric.relight.surface import BoundSurface
from ..volumetric.relight.tear_film import angular_filter
from .optical import OpticalLayer, OpticalMaterial
from .optical_fit import fit_optics
from .scleral_paths import ScleralPaths


@dataclass
class Photograph:
    """Linear premultiplied foreground and coverage at a single instant."""

    color: torch.Tensor
    alpha: torch.Tensor

    def over(self, linear_rgb):
        background = self.color.new_tensor(linear_rgb)
        return self.color + (1.0 - self.alpha[..., None]) * background

    def bytes(self, linear_rgb=(0.0, 0.0, 0.0)):
        rgb = encode(self.over(linear_rgb))
        return (rgb.clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()


class LitActor:
    def __init__(
        self,
        surface: BoundSurface,
        material: Coating,
        studio: SoftboxStudio,
        eyes: OpticalMaterial | None = None,
    ):
        self.surface = surface
        self.material = material
        self.studio = studio
        self.charts = Charts.from_labels(material.charts)
        self.layer = OpticalLayer.bind(surface)
        self.extinction = None
        self.lid_fold = None
        self.boundary = WetBoundary.bind(surface)
        self.eyes = eyes if eyes is not None else self.layer.seed

    def enable_lid_fold(self, *, strip=None):
        """Bind the measured dry-fold prior after all neutral material edits."""
        from .lid_fold import LidFold

        self.lid_fold = LidFold(self.surface, self.material, strip=strip)

    def pose(self, **kwargs):
        return LitFrame(self, self.material.finish(self.surface.pose(**kwargs)))

    @torch.no_grad()
    def calibrate_eyes(
        self, photos, *, views=156, profile_steps=180, size=1280, slices=64
    ):
        """Estimate a measured iris map and a broad scleral pigment profile."""
        if views < 1:
            raise ValueError("Expected positive view count")
        frame = self.pose()
        frame.prepare_studio(size=size, slices=slices)
        # A small set of well-observed camera directions is preferable to
        # thousands of oblique rays with an uncertain foreground fraction.
        front = frame.snapshot.globe.axis.mean(0)
        eligible = torch.where(photos.w[:, 2, :3] @ front < -0.30)[0].cpu().numpy()
        if not len(eligible):
            raise ValueError("No frontal training view for optical calibration")
        rows = eligible[
            np.linspace(0, len(eligible) - 1, min(len(eligible), views))
            .round()
            .astype(int)
        ]
        obs = []
        for i in rows:
            j = photos.ids[i]
            w, k, clip, _ = photos[j]
            shot = frame.studio_pass(w, k, photos.size, take=clip, calibrating=True)
            source = photos.backing.frames[photos.backing.indices[j]]
            obs.append(shot.observe(source, minimum=0.90))
        count = sum(len(o.target) for o in obs)
        if not count:
            raise ValueError("No reliable measured eye rays")
        self.eyes = fit_optics(self.layer.seed, obs, profile_steps=profile_steps)
        return {"frames": len(obs), "samples": count}


class LitFrame:
    """Camera-independent pose, with lights evaluated against its actual geometry."""

    def __init__(self, actor, snapshot):
        self.actor = actor
        self.snapshot = snapshot
        lid_fold = getattr(actor, "lid_fold", None)
        self.fold = None if lid_fold is None else lid_fold.pose(snapshot.vertices)
        self.seen = None
        self.cap = None
        self.paths = None

    @torch.no_grad()
    def prepare_studio(self, *, size=1280, slices=64):
        a = self.actor
        self.seen = a.material.receivers.grid(
            self.snapshot, a.studio.grid, size=size, slices=slices
        )
        self.cap = CapGrid.build(self.snapshot, a.studio.grid, size=size, slices=slices)
        self.paths = None

    def scleral_paths(self, *, studio=False):
        """Cache one posed exterior. Novel lamps cast directly at each site."""
        a = self.actor
        if self.paths is None:
            self.paths = ScleralPaths.bind(
                self.snapshot, a.layer, a.boundary.pose(self.snapshot)
            )
        if self.paths.snapshot is not self.snapshot:
            raise ValueError("stale scleral visibility")
        if studio and self.paths.seen is None:
            if self.cap is None or self.cap.snapshot is not self.snapshot:
                raise ValueError("prepare studio visibility before fitting")
            options = self.cap.options
            self.paths.prepare(
                a.studio.grid, size=options["size"], slices=options["slices"]
            )
        return self.paths

    def _pass(
        self,
        w,
        k,
        size,
        light,
        cap,
        *,
        samples,
        aperture,
        calibrating=False,
        illuminate=None,
    ):
        f = self.actor
        p = self.snapshot.pose
        extinction = getattr(f, "extinction", None)
        # During optical fitting retain the non-eye contributions to
        # mixed rays but skip work on occluded torso and hair samples.
        if calibrating:
            ids = Integration.camera(f, p, w, k, size).index
        else:
            ids = torch.arange(len(p.x), device=p.x.device)
        # Optical calibration uses a neutral sparse pass. Only full renders
        # have complete support for conservative surface quadrature.
        extra = {} if calibrating or self.fold is None else {"fold": self.fold}
        parts, _ = f.material.shade(p, w, ids, light, **extra)
        features = sum(parts.values())
        if calibrating:
            features = p.x.new_zeros(p.x.shape).index_copy(0, ids, features)

        def draw(x, q, s, o, payload, w, k, n):
            if calibrating:
                if extinction is not None:
                    camera = replace(p, x=x, q=q, s=s, o=o)
                    o = extinction.sample(camera, w, k)
                return rasterize(x, q, s, o, payload, w, k, n)
            # Include the shift from pigment to wet exterior in BOTH
            # the visibility witness and the actual splat projection.
            camera = replace(p, x=x, q=q, s=s, o=o)
            quadrature = Integration.camera(
                f,
                camera,
                w,
                k,
                n,
                f.charts,
                aperture=aperture,
                all_sites=True,
            )
            fibers = getattr(f, "fiber_profiles", None)
            if fibers is not None:
                return fibers.draw(f, quadrature, camera, payload, light)
            return quadrature.draw(camera, payload)

        core = light(f.layer.inner)
        shell = None
        if getattr(f.eyes, "shell", None) is not None:
            paths = self.scleral_paths(studio=illuminate is not None)
            wet = (
                cap(paths.point, paths.normal)
                if illuminate is None
                else illuminate(paths.seen)
            )
            shell = paths.irradiance(core, wet, f.eyes.diffusion)
        return f.layer.project(
            self.snapshot,
            w,
            k,
            size,
            core,
            shell_energy=shell,
            features=features,
            cap=cap,
            draw=draw,
            samples=samples,
            boundary=f.boundary,
            grazing=True,
            slope=f.eyes.film_slope,
            variance=angular_filter(f.eyes.film_slope),
        )

    @torch.no_grad()
    def studio_pass(
        self, w, k, size, *, take=0, samples=3, aperture=True, calibrating=False
    ):
        if self.cap is None:
            self.prepare_studio()
        studio = self.actor.studio

        def illuminate(v):
            return studio.rays(v, take, w)

        key = studio.key_index
        cap = self.cap.lights(
            illuminate, exact=(key,) if key is not None else (), samples=16
        )
        return self._pass(
            w,
            k,
            size,
            lambda i: illuminate(self.seen[i]),
            cap,
            samples=samples,
            aperture=aperture,
            calibrating=calibrating,
            illuminate=illuminate,
        )

    def studio(self, w, k, size, **options):
        shot = self.studio_pass(w, k, size, **options)
        return Photograph(shot.compose(self.actor.eyes), shot.alpha)

    @torch.no_grad()
    def light(self, lamps, *, shadow_size=1280, shadow_samples=5, slices=64, shadow_rays=0):
        """Cast independent lamps for this pose.

        With shadow_rays > 0 integrate solid visibility over the emitter
        and the bound skin footprint. Use one ray for a central test, or
        an even count up to 512. The medium always uses ordered slices.
        """
        source = list(lamps)
        table = self.actor.material.receivers
        options = {"size": shadow_size, "samples": shadow_samples, "slices": slices}
        contact = {}
        if shadow_rays != 0:
            from gaussian_capture.relight.emitter import DiskVisibility

            from ..volumetric.relight.area_visibility import finite_receivers

            scene = self.snapshot.shadows()
            query = finite_receivers(
                self.snapshot, self.actor.surface, table, shadow_rays, **options
            )
            powers = [scene.rays(lamp, **query) for lamp in source]
            contact["solid"] = DiskVisibility(shadow_rays)
        else:
            powers = [table.lamp(self.snapshot, lamp, **options) for lamp in source]
        rays = combine(powers, len(self.snapshot.pose.x) + len(table.back))
        contacts = [
            cap_lamp(
                self.snapshot,
                lamp,
                size=shadow_size,
                samples=max(12, shadow_samples),
                slices=slices,
                **contact,
            )
            for lamp in source
        ]

        def cap(point, normal):
            return combine((fn(point, normal) for fn in contacts), len(point))

        return LampView(self, rays, cap)


@dataclass
class LampView:
    picture: LitFrame
    rays: object
    contact: object

    @torch.no_grad()
    def render(self, w, k, size, *, samples=3, aperture=True):
        shot = self.picture._pass(
            w,
            k,
            size,
            self.rays.__getitem__,
            self.contact,
            samples=samples,
            aperture=aperture,
        )
        return Photograph(shot.compose(self.picture.actor.eyes), shot.alpha)

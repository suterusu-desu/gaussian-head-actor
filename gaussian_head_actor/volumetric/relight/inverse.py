# SPDX-License-Identifier: MIT
"""Neutral inverse rendering from native measurements.

All parameter changes are view-independent except for the studio calibration.
The capture field supplies positions and the v4 bind. Neither is optimized.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from gaussian_capture.backing import local_plate
from gaussian_capture.losses import at_rate, make_optimizer, sobel_edge_loss, ssim_map
from gaussian_capture.surface_sampling import Charts

from ..base_rig import PART_NECK, PART_SKIN
from .coating import Coating
from .integration import Integration
from .radiometry import SoftboxStudio
from .relief import Stencil
from .render import decode, encode


@dataclass(frozen=True)
class Schedule:
    calibration: int = 1
    coverage: int = 8
    polish: int = 5
    seed: int = 0
    shadow_size: int = 1280
    directions: int = 148
    slices: int = 64
    conserve: bool = True
    cache_views: int = 0
    measure_key: bool = True

    def __post_init__(self):
        if (
            self.calibration < 0
            or self.coverage < 1
            or self.polish < 1
            or self.cache_views < 0
        ):
            raise ValueError("Invalid inversion schedule")
        if self.shadow_size < 64 or self.directions < 16 or self.slices < 2:
            raise ValueError("Invalid visibility grid")


def texture(image, target):
    """Compare signed native band-pass measurements at their measured phase."""

    def high(x):
        y = x.permute(2, 0, 1)
        return y - F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)

    a, b = high(image), high(target)
    energy = (a - b).square()
    focus = b.abs().mean(0)
    weight = (focus / (focus + 0.006)).clamp_min(0.03)
    return (energy + 0.000016).sqrt().mean() + 0.08 * (
        energy.mean(0) / (focus + 0.016) * weight
    ).mean()


def errors(image, target):
    diff = (image - target).square()
    return (
        0.8 * (diff + 0.00004).sqrt().mean()
        + 2.5 * diff.mean()
        + 0.22 * (1 - ssim_map(image, target).mean())
        + 0.20 * sobel_edge_loss(image, target)
    )


def paired(rgb, alpha, views, j, target):
    """Compose the same linear response on both backings, in native pixels.

    Use unmodified originals on dark interior regions where an unstable
    matte may have taken out a brow, eyelash or highlight. Keep the
    opaque-content constraint during training, even on high-key plates.
    """
    bg = views.background
    k = views.backing.indices[j]
    source = views.backing.frames[k].float() / 255.0
    plate = local_plate(target, source, views.backing.colors[k], bg)
    delta = decode(plate) - decode(bg)
    observed = decode(source) - decode(target)
    trans = ((observed * delta).sum(-1) / delta.square().sum(-1).clamp_min(0.05)).clamp(
        0, 1
    )
    clear = 1 - alpha[..., None]
    light = encode(rgb + clear * decode(plate))
    dark = encode(rgb + clear * decode(bg))
    # False holes have full simulated coverage and remain dark on the
    # original. Never substitute opaque targets along the silhouette.
    inside = (alpha.detach() > 0.999) & (
        source.amax(-1) < views.backing.colors[k].amin() * 0.82
    )
    evidence = torch.where(inside[..., None], source, target)
    diff = (light - source).square()
    edge = ((trans * 22.0).clamp(0, 1) + 0.15).clamp_max(1.0)
    energy = (
        2.6 * diff.mean()
        + 0.90 * ((diff + 0.00005).sqrt() * edge[..., None]).mean()
        + 0.105 * sobel_edge_loss(light, source)
    )
    coverage = torch.where(inside, torch.ones_like(trans), 1.0 - trans)
    energy = energy + 0.34 * ((alpha - coverage).square() + 0.0002).sqrt().mean()
    return errors(dark, evidence) + 0.8 * texture(dark, evidence) + 0.61 * energy


class Projection:
    """Limit coherent low-frequency pigment drift in the rest surface chart."""

    def __init__(self, material):
        use = material.tissue | ((material.charts == 6) & (material.wet > 1.0))
        self.ids = torch.where(use)[0]
        self.bary = material.bary[use]
        self.tri = material.corners[use].long()
        self.vertices = len(material.gloss)
        self.weight = 1.0 - 0.975 * material.brow[use, None]
        self.mass = self.scatter(self.weight)

    def scatter(self, x):
        sites = self.tri.flatten()
        val = (x[:, None] * self.bary[..., None]).flatten(0, 1)
        return x.new_zeros(self.vertices, x.shape[-1]).index_add_(0, sites, val)

    def low(self, x):
        integral = self.scatter(x * self.weight) / self.mass.clamp_min(0.001)
        return (integral[self.tri] * self.bary[..., None]).sum(1)

    @torch.no_grad()
    def project(self, material, locked, strength):
        delta = material.color[self.ids] - locked[self.ids]
        drift = self.low(delta)
        level = drift.mean(-1, True)
        clipped = 0.20 * torch.tanh((drift - level) / 0.20) + 0.38 * torch.tanh(
            level / 0.38
        )
        material.color[self.ids] += (clipped - drift) * self.weight * strength


class SmoothNormals:
    """Filter physical tangent slopes, independent of arbitrary triangle axes."""

    def __init__(self, p, material):
        k = material.tissue
        self.index = torch.where(k)[0]
        self.frame = p.frame[k, :, :2]
        self.stencil = Stencil.build(
            torch.cat([p.x[k], 3.6 * p.frame[k, :, 2]], 1),
            material.charts[k],
            width=0.53,
            neighbors=22,
        )

    def smooth(self, x):
        slope = (self.frame @ x[..., None]).squeeze(2)
        z = (slope[self.stencil.neighbors] * self.stencil.weight[..., None]).sum(1)
        return (self.frame.transpose(1, 2) @ z[..., None]).squeeze(-1)

    @torch.no_grad()
    def project(self, material, mix=0.23):
        x = material.normal[self.index]
        material.normal[self.index] = torch.lerp(x, self.smooth(x), mix)


def color_prior(index, channels, material, light):
    """The unlit atlas sets the radiometric scale, keeping chroma local."""
    albedo = channels.albedo
    seed = material.pigment[index]
    diffuse = material.tissue[index]
    luminance = albedo.new_tensor([0.3, 0.6, 0.1])
    difference = albedo - seed
    value = (difference.abs().mean(-1) * diffuse).mean()
    delta = (albedo + 0.015).log() - (seed + 0.015).log()
    tint = delta - (delta @ luminance)[:, None]
    hue = (tint.square().sum(-1) * ~channels.hair).mean()
    weight = (seed @ luminance).clamp_max(0.15) * diffuse * (1.0 - material.brow[index])
    drift = (difference * weight[:, None]).sum(0) / weight.sum().clamp_min(1.0)
    return (
        0.014 * value
        + 0.0021 * hue
        + 0.53 * drift.square().mean()
        + 0.009 * light.energy.var(-1).mean()
    )


class Inversion:
    """A single fit and its bounded cache of geometry-only angular projections."""

    def __init__(self, surface, photos, options, *, olat=None):
        self.surface = surface
        self.rest = surface.pose()
        self.photos = photos
        self.options = options
        self.rng = np.random.default_rng(options.seed)
        self.material = m = Coating(surface, self.rest, conserve=options.conserve)
        self.studio = SoftboxStudio(
            len(photos.names), cells=options.directions, device=surface.device
        )
        self.key = None
        if options.measure_key:
            from .corneal_source import estimate_key

            self.key = estimate_key(
                self.rest.globe,
                zip(photos.backing.frames, photos.w, photos.k, strict=True),
            )
            self.studio.meter(self.key)
        self.meter = None
        if olat is not None:
            from .measurements import Meter

            self.meter = Meter.read(olat, surface, m)
            self.meter.initialize(m)
        self.guide = m.color.detach().clone()
        self.projector = Projection(m)
        self.smoother = SmoothNormals(self.rest.pose, m)
        self.charts = Charts.from_labels(m.charts)
        self.projections = {}
        pt = surface.part
        span = (surface.rig.J_rest[2] - surface.rig.J_rest[3]).norm()
        x = self.rest.pose.x
        near = (x[:, None] - surface.rig.J_rest[None, 2:4]).norm(dim=2).amin(1)
        self.size_mask = (
            surface.thin
            & (pt != PART_NECK)
            & (near > 0.52 * span)
            & (m.wet > 0.39 * span)
        )
        self.active = (m.charts > 0) | surface.hair
        self.normal_mask = m.charts > 0
        self.limit = x.new_full((len(x),), 1.5)
        self.limit[m.tissue] = 2.85
        self.limit[pt == PART_SKIN] = 3.1
        self.limit += m.brow * 0.95
        self.limit[surface.hair] = 3.9
        self.links = surface.rig.F[:, [0, 1]]
        self.stats = []
        self.prepare()

    @torch.no_grad()
    def prepare(self):
        m = self.material
        o = self.rest.pose.o[m.filaments].clamp(0.0001, 0.9999)
        # Transmission in the input field was estimated in encoded RGB.
        m.opacity.copy_(
            torch.logit((1 - (1 - o) ** 1.8).clamp(0.0001, 0.9999)) - torch.logit(o)
        )
        m.log_scale[self.size_mask] = -0.14
        self.recast()

    @torch.no_grad()
    def recast(self):
        cfg = self.options
        self.projections.clear()
        self.scene = self.material.finish(self.rest)
        self.seen = self.material.receivers.grid(
            self.scene, self.studio.grid, size=cfg.shadow_size, slices=cfg.slices
        )
        m = self.material
        # Density-normalised escape, measured without power, from all
        # lighting directions. Pigment is weakly identified in deep shadow.
        pick = self.projector.ids
        out = []
        for i in pick.split(32768):
            weight = (self.scene.pose.normal[i] @ self.studio.grid.T).clamp_min(0.0)
            out.append(
                (self.seen.shade[i] * weight).sum(1) / weight.sum(1).clamp_min(1.0e-6)
            )
        self.escape = torch.cat(out)
        self.unknown = torch.zeros_like(m.tissue)
        self.unknown[pick] = self.escape < 0.06

    def camera(self, p, j, w, k, polish):
        if j in self.projections:
            return self.projections[j]
        plan = Integration.build(
            p, w, k, self.photos.size, self.charts if polish else None
        )
        if polish and len(self.projections) < self.options.cache_views:
            self.projections[j] = plan
        return plan

    def image(self, w, k, clip, p, plan):
        def light(ids):
            return self.studio.rays(self.seen[ids], clip, w)

        terms, ch = self.material.shade(p, w, plan.index, light)
        rgb, alpha = plan.project(p, sum(terms.values()))
        return rgb, alpha, ch

    def loss(self, j, phase):
        w, k, clip, target = self.photos[j]
        m = self.material
        p = m.finish(self.rest).pose if phase == "coverage" else self.scene.pose
        plan = self.camera(p, j, w, k, phase == "polish")
        rgb, alpha, ch = self.image(w, k, clip, p, plan)
        value = paired(rgb, alpha, self.photos, j, target)
        value = value + color_prior(plan.index, ch, m, self.studio)
        if self.studio.dimmer.numel():
            value = value + 0.0011 * self.studio.dimmer.square().mean()
        if phase == "calibration":
            return value
        if self.meter is not None:
            value = value + self.meter.error(plan.index, ch)
        slope = m.moment
        i, j = self.links.T
        smooth = (
            0.0006 * slope.square().mean()
            + 0.0012 * (slope[i] - slope[j]).square().mean()
        )
        norm = 0.045 * ch.normal.square().mean() + 0.0015 * m.gloss.square().mean()
        if len(m.turn):
            norm = norm + 0.003 * m.turn.tanh().square().mean()
        return value + norm + smooth

    def optimizer(self, phase):
        m, l = self.material, self.studio
        m.requires_grad_(False)
        l.requires_grad_(False)
        if phase == "calibration":
            seq = [
                (l.energy, 0.034),
                (l.direction, 0.013),
                (l.width, 0.019),
                (l.exposure, 0.008),
            ]
        else:
            seq = [
                (m.color, 0.054),
                (m.gloss, 0.022),
                (m.normal, 0.009),
                (m.fiber_f0, 0.079),
                (m.moment, 0.045),
                (l.energy, 0.022),
                (l.exposure, 0.006),
            ]
            if phase == "coverage":
                seq += [
                    # Once the pose (including tangents) is cached, moving
                    # axes would update the checkpoint but not the image.
                    (m.turn, 0.012),
                    (m.opacity, 0.061),
                    (m.log_scale, 0.008),
                    (l.direction, 0.005),
                    (l.width, 0.014),
                ]
        seq.append((l.dimmer, 0.019))
        return make_optimizer([(x, rate) for x, rate in seq if x.numel()])

    @torch.no_grad()
    def project(self, step, phase):
        m = self.material
        self.studio.project()
        if phase == "calibration":
            return
        m.color.copy_(
            self.guide
            + (m.color - self.guide).clamp(-self.limit[:, None], self.limit[:, None])
        )
        m.color[m.filaments] = m.color[m.filaments].clamp_max(-2.15)
        u = self.unknown
        m.color[u] = self.guide[u] + (m.color[u] - self.guide[u]).clamp(-0.46, 0.46)
        m.moment.clamp_(-3.0, 3.0)
        m.opacity.clamp_(-2.0, 2.38)
        m.log_scale.clamp_(-0.218, 0.095)
        m.normal.clamp_(-0.16, 0.16)
        if step % 12 == 11:
            self.projector.project(m, self.guide, 0.16)
            self.smoother.project(m, 0.36 if phase == "coverage" else 0.24)

    def solve(self, report=None):
        schedule = self.options
        m = self.material
        for phase in ("calibration", "coverage", "polish"):
            epochs = getattr(schedule, phase)
            if epochs == 0:
                continue
            total = len(self.photos.ids) * epochs
            step = 0
            opt = self.optimizer(phase)
            if phase == "polish":
                for _ in range(3):
                    self.smoother.project(m, 0.67)
            for epoch in range(epochs):
                values = []
                for j in self.photos.epoch(self.rng, balance=0.70 if epoch else 0.0):
                    at_rate(
                        opt, 0.08 + 0.92 * min(1.0, 1.45 * (1.0 - step / total)) ** 1.1
                    )
                    opt.zero_grad(set_to_none=True)
                    loss = self.loss(j, phase)
                    loss.backward()
                    if phase != "calibration":
                        m.color.grad[~self.active] = 0.0
                        m.normal.grad[~self.normal_mask] = 0.0
                        if phase == "coverage":
                            m.log_scale.grad[~self.size_mask] = 0.0
                    self.studio.protect()
                    opt.step()
                    self.project(step, phase)
                    values.append(loss.detach())
                    step += 1
                value = float(torch.stack(values).mean())
                if not np.isfinite(value):
                    raise ValueError("Non-finite neutral loss")
                self.stats.append(
                    {"stage": phase, "epoch": epoch + 1, "objective": value}
                )
                if phase == "coverage" and epoch in {epochs // 2, epochs - 1}:
                    self.recast()
                if report is not None:
                    report(self, self.stats[-1])
        m.requires_grad_(False)
        self.studio.requires_grad_(False)
        self.projections.clear()
        self.scene = m.finish(self.rest)
        return m, self.studio

# SPDX-License-Identifier: MIT
"""Recover native image bands using a fixed, articulated material basis."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from gaussian_capture.losses import at_rate, make_optimizer

from .integration import Integration
from .inverse import Projection, SmoothNormals, color_prior, paired
from .render import decode, encode


def contrast_error(image, target, support):
    """Penalize missing, spurious and out-of-phase detail.

    Normalize by the energy in both patches. Dividing by target energy alone
    would give smooth, poorly exposed regions the largest influence.
    """

    def box(x, n):
        return F.avg_pool2d(x, n, 1, n // 2, count_include_pad=False)

    y = torch.stack([image, target]) @ image.new_tensor([0.26, 0.61, 0.13])
    a, b, c = box(y, 3), box(y, 7), box(y, 15)
    pred, measured = torch.stack([y - a, a - b, b - c]).unbind(1)
    mismatch = box((pred - measured).square(), 11)
    energy = box(pred.square() + measured.square(), 11)
    return ((mismatch / (energy + 0.01**2)).mean(0) * support).mean()


@torch.no_grad()
def project_detail(material):
    """The correction cannot enter hair, teeth, lips or either eye surface."""
    p = material.site_moment
    p[~material.tissue] = 0.0
    p.div_((p.norm(dim=-1, keepdim=True) / 1.5).clamp_min(1.0))


class Detail:
    """One restart with a fixed visibility field. No centers or axes are fitted."""

    def __init__(self, actor, photos, *, cache_views=0, site_moment=False, olat=None):
        if cache_views < 0:
            raise ValueError("Expected a non-negative cache size")
        self.actor, self.photos = actor, photos
        self.cache = {}
        self.limit = cache_views
        m = actor.material.requires_grad_(False)
        actor.studio.requires_grad_(False)
        self.meter = None
        if olat is not None:
            from .measurements import Meter

            self.meter = Meter.read(olat, actor.surface, m)
        self.frame = actor.pose()
        self.frame.prepare_studio()
        self.pose = self.frame.snapshot.pose
        self.guide = m.color.detach().clone()
        self.moment = m.moment.detach().clone()
        self.normal = m.normal.detach().clone()
        self.site = m.enable_detail() if site_moment else None
        self.projector = Projection(m)
        self.smooth = SmoothNormals(self.pose, m)
        self.locked = (m.charts == 0) & ~actor.surface.hair

    def optimizer(self):
        m, l = self.actor.material, self.actor.studio
        groups = [
            (m.color, 0.034),
            (m.normal, 0.0025),
            (m.moment, 0.035),
            (m.gloss, 0.012),
            (m.fiber_f0, 0.02),
            (l.energy, 0.006),
            (l.exposure, 0.002),
            (l.dimmer, 0.003),
        ]
        if self.site is not None:
            groups.append((self.site, 0.10))
        return make_optimizer([(x, rate) for x, rate in groups if x.numel()])

    def loss(self, j):
        m = self.actor.material
        studio = self.actor.studio
        w, k, clip, target = self.photos[j]
        plan = self.cache.get(j)
        if plan is None:
            plan = Integration.camera(
                self.actor, self.pose, w, k, self.photos.size, self.actor.charts
            )
            if len(self.cache) < self.limit:
                self.cache[j] = plan

        def light(i):
            return studio.rays(self.frame.seen[i], clip, w)

        parts, channels = m.shade(self.pose, w, plan.index, light)
        rgb, alpha = plan.project(self.pose, sum(parts.values()))
        # Use native observations, independent of matting, for the surface bands.
        original = (
            self.photos.backing.frames[self.photos.backing.indices[j]].float() / 255
        )
        display = encode(rgb + (1 - alpha[..., None]) * decode(self.photos.background))
        inside = alpha.detach() > 0.999
        support = plan.plan.blend * inside
        # Keep the rest of an edge-straddling window on its actual backing.
        evidence = torch.where(inside[..., None], original, target)
        penalty = (
            0.0009 * (m.color - self.guide).square().mean()
            + 0.0004 * (m.moment - self.moment).square().mean()
            + 0.038 * (m.normal - self.normal).square().mean()
        )
        if self.meter is not None:
            penalty = penalty + self.meter.error(plan.index, channels)
        if self.site is not None:
            penalty = penalty + 0.00023 * self.site.square().mean()
        return (
            paired(rgb, alpha, self.photos, j, target)
            + 0.14 * contrast_error(display, evidence, support)
            + penalty
            + 0.44 * color_prior(plan.index, channels, m, studio)
        )

    @torch.no_grad()
    def project(self, step):
        m = self.actor.material
        self.actor.studio.project()
        m.moment.clamp_(-3, 3)
        m.normal.clamp_(-0.155, 0.155)
        m.color.copy_(self.guide + (m.color - self.guide).clamp(-1.32, 1.32))
        m.color[m.filaments] = m.color[m.filaments].clamp_max(-2.17)
        if step % 12 == 0:
            self.projector.project(m, self.guide, 0.27)
            self.smooth.project(m, 0.16)
        if self.site is not None:
            project_detail(m)

    def solve(self, epochs, seed, report=None):
        if epochs < 1 or seed < 0:
            raise ValueError("Expected positive epochs and non-negative seed")
        rng = np.random.default_rng(seed)
        optimizer = self.optimizer()
        m, l = self.actor.material, self.actor.studio
        history = []
        step = 0
        try:
            for epoch in range(epochs):
                values = []
                for j in self.photos.epoch(rng, balance=0.68 if epoch else 0.0):
                    step += 1
                    t = step / (epochs * len(self.photos.ids))
                    at_rate(optimizer, 0.13 + 0.87 * min(1.0, 1.38 * (1.0 - t)) ** 1.1)
                    optimizer.zero_grad(set_to_none=True)
                    value = self.loss(j)
                    value.backward()
                    m.color.grad[self.locked] = 0
                    m.normal.grad[~m.tissue] = 0
                    l.protect()
                    optimizer.step()
                    self.project(step)
                    values.append(value.detach())
                loss = float(torch.stack(values).mean())
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite texture fit")
                history.append(loss)
                if report is not None:
                    report(epoch + 1, loss)
        finally:
            self.cache.clear()
            m.requires_grad_(False)
            l.requires_grad_(False)
        return history

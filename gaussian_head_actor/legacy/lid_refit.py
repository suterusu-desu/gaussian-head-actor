# SPDX-License-Identifier: MIT
"""Constrain the material on the folded upper lid, at fixed coverage.

Adjacent sites can trade dark and bright pigment in overlapping neutral
footprints. Their contributions separate when the tissue unrolls. Estimate
that expansion in the actual training cameras, with the full volume present.
Preserve measured local flux, then fit a bounded correction through the
calibrated optical interface. The closure probe has no color target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from gaussian_capture.aperture_sampling import Aperture

from ..volumetric.base_rig import PART_LID_UPPER
from ..volumetric.relight.integration import Integration
from ..volumetric.relight.lid_pigment import LidPigment
from ..volumetric.relight.render import Pose, decode, encode, rasterize
from .matched_optics import ApertureFit


@dataclass(frozen=True)
class _Footprints:
    """Exact fixed-camera change in radiance from one non-aperture chart.

    Every splat remains in the transmittance integral. Only the change in
    radiance is sparse. The single active chart factors its correction out
    of the packed multi-chart draw. No color can leak between charts.
    """

    camera: Pose
    site: torch.Tensor
    gain: torch.Tensor
    row: torch.Tensor
    pixel: torch.Tensor
    weight: torch.Tensor
    w: torch.Tensor
    k: torch.Tensor
    size: int

    @classmethod
    @torch.no_grad()
    def bind(cls, camera, plan, site):
        phase = plan.plan
        if isinstance(phase, Aperture):
            if torch.any(phase.plan.charts.index[site] == phase.chart):
                raise ValueError("An aperture chart needs its offset rays")
            phase = phase.plan
        if not len(site) or phase is None or site.unique().numel() != len(site):
            raise ValueError("Expected one sampled surface with distinct sites")
        label = phase.charts.index[site]
        if torch.any(label != label[0]) or label[0] == 0:
            raise ValueError("Sites must belong to one non-volume chart")
        gain = 1.0 - phase.blend * (phase.dominant == label[0])
        slots = phase.charts.index.new_full((len(camera.x),), -1)
        slots[site] = torch.arange(len(site), device=site.device)
        src = slots[phase.site.long()]
        on = src >= 0
        return cls(
            camera,
            site,
            gain,
            src[on],
            phase.pixel[on].long(),
            phase.weight[on],
            plan.w,
            plan.k,
            plan.size,
        )

    def __call__(self, color):
        p = self.camera
        full = color.new_zeros(len(p.x), color.shape[1]).index_copy(0, self.site, color)
        value, _ = rasterize(p.x, p.q, p.s, p.o, full, self.w, self.k, self.size)
        actual = (value * self.gain[..., None]).flatten(0, 1)
        extra = color[self.row] * self.weight[:, None].to(color)
        return actual.index_add(0, self.pixel, extra).view(self.size, self.size, -1)

    @torch.enable_grad()
    def area(self):
        """Derivative of total received light with respect to constant unit dye."""
        x = self.camera.x.new_ones((len(self.site), 1), requires_grad=True)
        return torch.autograd.grad(self(x).sum(), x)[0].detach().flatten()


def _confidence(rest, closed):
    # Softly trust measured closure area. Both floors are fractions of a
    # sensor pixel, preventing amplification of essentially invisible sites.
    fraction = closed / (closed + rest + 0.001)
    t = ((fraction - 0.31) / 0.39).clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t) * closed / (closed + 0.004)


def _views(photos, front, limit, count):
    index = torch.where(photos.w[:, 2, :3] @ front < limit)[0]
    if not len(index):
        return []
    rows = np.linspace(0, len(index) - 1, min(len(index), count)).round().astype(int)
    return [int(photos.ids[i]) for i in index.cpu().numpy()[rows]]


@torch.no_grad()
def _unroll(fit, photos, site):
    f = fit.frame
    a = f.actor
    names = list(a.surface.rig.openxr_names)
    controls = fit.camera.x.new_zeros(len(names))
    for side in ("l", "r"):
        controls[names.index("eyes_closed_" + side)] = 1.0
    shut = a.pose(controls=controls)
    exterior = a.boundary.pose(shut.snapshot)
    cameras = _views(photos, f.snapshot.globe.axis.mean(0), -0.36, 21)
    if not cameras:
        raise ValueError("No frontal training camera for the lid probe")

    def area(p, w, k):
        plan = Integration.build(p, w, k, photos.size, a.charts, all_sites=True)
        return _Footprints.bind(p, plan, site).area()

    pairs = []
    for j in cameras:
        w, k, _, _ = photos[j]
        pairs.append(torch.stack((area(fit.camera, w, k), area(exterior, w, k))))
    return _confidence(*torch.stack(pairs).mean(0))


@dataclass(frozen=True)
class _Fold:
    site: torch.Tensor
    base: torch.Tensor
    prior: torch.Tensor
    support: torch.Tensor
    active: torch.Tensor
    neighbors: torch.Tensor
    weight: torch.Tensor

    @classmethod
    @torch.no_grad()
    def bind(cls, fit, photos):
        actor = fit.frame.actor
        s = actor.surface
        m = actor.material
        margin = LidPigment.bind(s)
        i = margin.index
        upper = (s.part[i] == PART_LID_UPPER) & (m.charts[i] > 0)
        site = i[upper]
        if not len(site):
            raise ValueError("No registered upper lid")
        active = _unroll(fit, photos, site)
        clean, stable = margin.estimate(0.95 * m.color[i].sigmoid())
        prior = torch.logit((clean[upper] / 0.95).clamp(1.0e-6, 1.0 - 1.0e-6))
        rank = i.new_full((len(s.part),), -1)
        rank[site] = torch.arange(len(site), device=site.device)
        links = rank[i[margin.graph.neighbors[upper]]]
        weight = margin.graph.weight[upper] * (links >= 0)
        total = weight.sum(1, True)
        if torch.any(total <= 0):
            raise ValueError("Missing upper-lid neighborhoods")
        return cls(
            site,
            m.color[site],
            prior,
            stable[upper],
            active[:, None],
            links.clamp_min(0),
            weight / total,
        )

    def smooth(self, values):
        return (values[self.neighbors] * self.weight[..., None]).sum(1)

    def seed(self):
        # Keep the local diffuse power of the current material. The robust
        # correction preserves high frequency only where it has support.
        p = 0.95 * self.prior.sigmoid()
        o = 0.95 * self.base.sigmoid()
        mean = self.smooth(p)
        d = (self.smooth(o) - mean) / (mean + 0.04)
        target = (p + 0.70 * torch.tanh(d / 0.70) * (p + 0.04)).clamp(0.0001, 0.94999)
        paint = torch.logit(torch.lerp(o, target, self.active) / 0.95)
        return torch.where(self.active > 0.0, paint, self.base)

    def constrain(self, seed, field, local=None):
        offset = self.smooth(field)
        gray = offset.mean(1, True)
        offset = 0.78 * torch.tanh(gray) + 0.23 * torch.tanh(offset - gray)
        if local is not None:
            offset = offset + (0.07 + 0.19 * self.support) * torch.tanh(local)
        return seed + self.active * offset

    @torch.no_grad()
    def commit(self, material, paint):
        if paint.shape != self.base.shape or not torch.isfinite(paint).all():
            raise ValueError("Invalid lid correction")
        if not torch.equal(material.color[self.site], self.base):
            raise ValueError("Material changed during fitting")
        observed = self.active[:, 0] > 0.0
        material.color[self.site[observed]] = paint[observed]


class _Response(torch.nn.Module):
    def __init__(self, coat):
        super().__init__()
        self.coat = coat

    def forward(self, pose, w, site, light):
        return sum(self.coat.shade(pose, w, site, light)[0].values())


@dataclass
class _View:
    op: _Footprints
    take: int
    current: torch.Tensor
    pixel: torch.Tensor
    base: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor

    @classmethod
    @torch.no_grad()
    def observe(cls, fit, photos, j, field):
        w, k, take, _ = photos[j]
        plan = fit.integration(w, k, photos.size)
        op = _Footprints.bind(fit.camera, plan, field.site)
        area = op(w.new_ones((len(field.site), 1))).flatten()
        if area.sum() < 32.0:
            return None
        index = torch.where(area > 0.00001)[0]
        rgb, alpha, _ = fit.image(plan, take)
        origin = fit.frame.snapshot.pose
        m = fit.frame.actor.material
        current = sum(m.shade(origin, w, field.site, fit.light(plan, take))[0].values())
        row = photos.backing.indices[j]
        target = photos.backing.frames[row].reshape(-1, 3)[index].float() / 255.0
        plate = photos.backing.colors[row]
        base = rgb.reshape(-1, 3)[index] + (
            1.0 - alpha.flatten()[index, None]
        ) * decode(plate)
        return cls(op, take, current, index, base, target, area[index])

    def loss(self, fit, response, paint, *, native):
        site = self.op.site
        # The frozen optical response is part of base. The actual chart
        # integral gives a differentiable correction with identical alpha.
        color = response.coat.color.index_copy(0, site, paint)
        source = fit.light(self.op, self.take)
        args = (fit.frame.snapshot.pose, self.op.w, site, source)
        value = torch.func.functional_call(response, {"coat.color": color}, args)
        delta = self.op(value - self.current).reshape(-1, 3)[self.pixel]
        pred = encode((self.base + delta).clamp_min(1.0e-6))
        keep = (pred - encode(self.base.clamp_min(1.0e-6))).square()
        cost = 0.80 * keep + 0.20 * (pred - self.target).square() if native else keep
        return (cost.mean(-1) * self.weight).sum() / self.weight.sum().clamp_min(240.0)


@torch.enable_grad()
def refit_upper_lids(fit: ApertureFit, photos, *, views=104, epochs=4, seed=32):
    """Update only registered upper-lid albedo in an already calibrated actor.

    All cameras, alpha, lights, normals, pupil geometry and the rest of the
    material are fixed. Uses training rows from Photographs only. Commit once
    after all finite checks. The result needs no additional runtime logic.
    """
    if type(views) is not int or views < 1 or type(epochs) is not int or epochs < 2:
        raise ValueError("Use positive training views and at least two epochs")
    f = fit.frame
    m = f.actor.material
    if any(
        p.requires_grad for module in (m, f.actor.studio) for p in module.parameters()
    ):
        raise ValueError("Finish the material and illumination fit first")
    rng = np.random.default_rng(seed)
    coat = _Response(m)
    field = _Fold.bind(fit, photos)
    pivot = field.seed()
    ids = _views(photos, f.snapshot.globe.axis.mean(0), 0.17, views)
    cache = []
    for j in ids:
        shot = _View.observe(fit, photos, j, field)
        if shot is not None:
            cache.append(shot)
    if not cache:
        raise ValueError("No measured upper-lid support")
    param = torch.nn.Parameter(torch.zeros_like(pivot))
    local = torch.nn.Parameter(torch.zeros_like(pivot))
    opt = torch.optim.Adam(
        [{"params": [param], "lr": 0.035}, {"params": [local], "lr": 0.038}]
    )
    stats = []
    for epoch in range(epochs):
        fine = epoch >= epochs // 2
        losses = []
        for j in rng.permutation(len(cache)):
            paint = field.constrain(pivot, param, local if fine else None)
            cost = cache[j].loss(fit, coat, paint, native=fine)
            loss = (
                cost
                + 0.00005 * param.square().mean()
                + 0.000027 * local.square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        value = float(torch.stack(losses).mean())
        if not np.isfinite(value):
            raise ValueError("Non-finite upper-lid fit")
        stats.append(value)
    field.commit(m, field.constrain(pivot, param, local))
    return {
        "views": len(cache),
        "epochs": epochs,
        "objectives": stats,
        "sites": int((field.active > 0).sum()),
        "seed": int(seed),
    }

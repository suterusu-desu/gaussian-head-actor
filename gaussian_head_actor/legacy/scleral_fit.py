# SPDX-License-Identifier: MIT
"""Calibrate a posed ocular volume with native observations of a neutral head.

Re-use the complete aperture integral. The measured RGB and occlusion of a
lid, the optical reflection and the sites' mass remain fixed. Optimize one
small pigment field in each iris chart and shared scleral transport. Rotated
globe trials regularize the change in interocular exposure, never the target
brightness or color. No corrective signal is added at replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from ..volumetric.relight.ocular import unit
from ..volumetric.relight.render import decode, encode
from ..volumetric.relight.scleral_exchange import Meridian
from .matched_optics import ApertureFit
from .optical import OpticalSamples, scleral_knots


def _display(linear):
    return encode(linear.clamp_min(1.0e-7)).clamp(0.0, 1.0)


@dataclass
class _Exposure:
    """Each row is one visible (pixel, eye), including the mixed-pixel base."""

    samples: OpticalSamples
    base: torch.Tensor
    basis: torch.Tensor
    group: torch.Tensor
    target: torch.Tensor | None

    @classmethod
    def combine(cls, rows):
        def cat(values):
            return None if values[0] is None else torch.cat(values)

        samples = OpticalSamples(
            *(
                cat([getattr(row.samples, f.name) for row in rows])
                for f in fields(OpticalSamples)
            )
        )
        return cls(
            samples,
            *(
                cat([getattr(row, f.name) for row in rows])
                for f in fields(cls)
                if f.name != "samples"
            ),
        )

    def coefficients(self, material):
        """Separate the original scleral radiance from the fixed aperture."""
        q = self.samples
        _, iris = q.iris_support(material)
        white = (1.0 - iris) * (1.0 - q.limit * q.fresnel)
        knots = (scleral_knots(q.distance) * white[..., None]).mean(1)
        h = q.medial[:, None]
        region = torch.stack([knots * h, knots * (1.0 - h)], 1)
        pigment = (q.scleral_pigment(material) * white[..., None]).mean(1)
        old = pigment * (q.energy * material.mix).sum(1)
        current = self.base + q.radiance(material)
        return region, current - old, _display(current)


def _observe(fit, photos, j, ordinal, *, measured):
    frame = fit.frame
    actor = frame.actor
    layer = actor.layer
    w, k, take, _ = photos[j]
    plan = fit.integration(w, k, photos.size)
    (shot,) = fit.trials(plan, take, (actor.eyes.film_slope,))
    q = shot.samples
    mass = q.coverage[:, 0]
    total = mass.new_zeros(shot.alpha.numel()).index_add_(0, shot.pixel, mass)
    valid = (mass > (0.45 if measured else 0.0)) & (total[shot.pixel] - mass < 1.0e-5)
    if not valid.any():
        return None

    ids = shot.pixel[valid]
    q = q[valid]
    xy = torch.stack([ids % plan.size, ids // plan.size], 1).to(w) + 0.5
    medial = layer.meridian.projected(frame.snapshot.globe, q.side, xy, w, k)
    q = replace(q, medial=medial, shell_energy=None)
    paths = frame.scleral_paths(studio=True)
    core = fit.light(plan, take)(layer.inner)
    wet = actor.studio.rays(paths.seen, take, w)
    columns = paths.basis(core, wet).flatten(1)
    packed = columns.new_zeros(layer.count, 2, columns.shape[1])
    packed[layer.inner, layer.side] = columns
    # The irradiance basis is premultiplied by the very same aperture. No
    # per-pixel division by the uncertain mass at an occluding edge.
    image, _ = plan.draw(fit.camera, packed.flatten(1))
    basis = image.reshape(-1, 2, 2, 6, 3)[ids, q.side]
    base = shot.base.reshape(-1, 3)[ids]
    target = None
    if measured:
        backing = photos.backing
        i = backing.indices[j]
        base = base + (1.0 - shot.alpha.flatten()[ids, None]) * decode(
            backing.colors[i]
        )
        target = backing.frames[i].reshape(-1, 3)[ids].to(base) / 255.0
    return _Exposure(q, base, basis, 2 * ordinal + q.side, target)


@torch.enable_grad()
def _fit_iris(material, data, *, steps=140, batch=1200):
    """All admitted views train the same registered low-frequency correction."""
    q = data.samples
    amplitude = (
        q.coverage[:, 0].pow(3) * q.limit.mean(1) / (1.0 + 18.0 * q.reflection[:, 1])
    )
    if (amplitude.new_zeros(2).index_add_(0, q.side, amplitude) < 8.0).any():
        return material
    seed = material.iris
    level = seed.clamp(1.0e-6, 1.0 - 1.0e-6).logit()
    h, w = seed.shape[-2:]
    chart = seed.new_zeros(2, 3, min(h, 20), min(w, 20), requires_grad=True)
    bias = torch.zeros_like(material.offset, requires_grad=True)
    scale = torch.zeros_like(material.log_scale, requires_grad=True)
    generator = torch.Generator(device=seed.device).manual_seed(303)
    index = torch.multinomial(
        amplitude, steps * batch, replacement=True, generator=generator
    )
    optimizer = torch.optim.Adam(
        [
            {"params": [chart], "lr": 0.046, "rate": 0.046},
            {"params": [bias, scale], "lr": 0.003, "rate": 0.003},
        ]
    )

    def field():
        gain = F.interpolate(chart, (h, w), mode="bicubic", align_corners=False)
        return replace(
            material,
            iris=(level + gain).sigmoid(),
            offset=material.offset + bias,
            log_scale=material.log_scale + scale,
        )

    for i, ids in enumerate(index.reshape(steps, batch)):
        optimizer.zero_grad(set_to_none=True)
        prediction = _display(data.base[ids] + q[ids].radiance(field()))
        e = (prediction - data.target[ids]).square().mean(1)
        loss = (0.67 * (e + 0.0005).sqrt() + 0.86 * e).mean()
        tv = sum(chart.diff(dim=d).square().mean() for d in (2, 3))
        chroma = (chart - chart.mean(1, True)).square().mean()
        prior = 0.0008 * chart.square().mean() + 0.002 * tv + 0.0016 * chroma
        prior = prior + 0.135 * bias.square().sum() + 0.18 * scale.square().sum()
        (loss + prior).backward()
        for group in optimizer.param_groups:
            group["lr"] = group["rate"] * max(0.1, min(1.0, 1.7 * (1.0 - i / steps)))
        optimizer.step()
        with torch.no_grad():
            chart.clamp_(-1.25, 1.0)
            bias.clamp_(-0.08, 0.08)
            scale.clamp_(-0.08, 0.08)
    with torch.no_grad():
        return field()


def _paired_cameras(globe, photos):
    """Use actual training intrinsics and world origins, including the off-axis views."""
    axis = unit(globe.axis.mean(0))
    delta = globe.center[1] - globe.center[0]
    lateral = unit(delta - axis * (axis @ delta))
    origin = -(photos.w[:, :3, 3:4] * photos.w[:, :3, :3]).sum(1)
    view = unit(origin - globe.center.mean(0))
    selected = []
    for degrees in (0.0, -28.0, 28.0):
        phi = math.radians(degrees)
        direction = math.cos(phi) * axis + math.sin(phi) * lateral
        score = view @ direction
        peak = int(score.argmax())
        if score[peak] > 0.8:
            selected.append(int(photos.ids[peak]))
    return list(dict.fromkeys(selected))


def _guard(fit, photos, material, *, size, slices):
    """Measure paired response to gaze in a frozen studio without image targets."""
    actor = fit.frame.actor
    chosen = _paired_cameras(fit.frame.snapshot.globe, photos)
    columns = []
    for yaw in (-20.0, 20.0):
        frame = actor.pose(gaze=material.iris.new_tensor([yaw, 0.0]))
        frame.prepare_studio(size=size, slices=slices)
        rotated = ApertureFit.bind(frame)
        count = len(columns)
        for j in chosen:
            view = _observe(rotated, photos, j, 0, measured=False)
            if view is None:
                continue
            d, base, reference = view.coefficients(material)
            q = view.samples
            weight = (
                q.coverage[:, 0].pow(4)
                * d.sum((1, 2)).pow(3)
                / (1.0 + 17 * q.reflection[:, 1])
            )
            support = weight[:, None] * F.one_hot(q.side, num_classes=2)
            if support.sum(0).min() < 20.0:
                continue
            support = support / support.sum(0, True)
            keep = weight > 1.0e-6
            columns.append(
                tuple(v[keep] for v in (d, view.basis, base, reference, support))
            )
        if len(columns) == count:
            return None
        del rotated, frame
    *features, weights = zip(*columns, strict=True)
    pooling = torch.block_diag(*(x.T.contiguous() for x in weights))
    return (*(torch.cat(v) for v in features), pooling)


def _shell(seed, x):
    """A common radial pigment plus a bounded, achromatic regional contrast."""
    limbus = seed.sclera.mean(0, True)
    profile = seed.profile if seed.profile is not None else limbus.expand(2, 3)
    origin = torch.cat([limbus, profile]).clamp(1.0e-5, 1.0 - 1.0e-5).logit()
    anchor = origin + x[:9].reshape(3, 3)
    shell = torch.stack([(anchor + x[9]).sigmoid(), (anchor - x[9]).sigmoid()])
    diffusion = x[10:].reshape(2, 6).softmax(1)
    return replace(seed, shell=shell, diffusion=diffusion)


def _evaluate(model, d, basis, base):
    rgb = torch.einsum("nsi,sic->nc", d, model.shell)
    return _display(base + rgb * Meridian.mix(basis, model.diffusion))


@torch.enable_grad()
def _solve(seed, data, guard):
    """Fit 22 scalars. Penalize sacrificing either eye or individual camera groups."""
    q = data.samples
    weights = (q.coverage[:, 0].pow(3) / (1.0 + 17.0 * q.reflection[:, 1])).pow(0.8)
    d, base, current = data.coefficients(seed)
    weights = weights * (d.sum((1, 2)) > 1.0e-4)
    selector = weights[:, None] * F.one_hot(q.side, num_classes=2)
    if selector.sum(0).min() < 8.0:
        return None
    selector = selector / selector.sum(0, True)
    weights = weights / weights.sum()
    count = 1 + int(data.group.max())
    gd, gbasis, gbase, gref, pool = guard
    reference = (current - data.target).square().mean(1)

    def objective(z):
        x = d.new_tensor(z, requires_grad=True)
        model = _shell(seed, x)
        prediction = _evaluate(model, d, data.basis, base)
        e = (prediction - data.target).square().mean(1)
        loss = (weights * (0.48 * (e + 0.001).sqrt() + 1.75 * e)).sum()
        change = e - reference
        sides = (selector * change[:, None]).sum(0)
        cameras = weights.new_zeros(count).index_add_(0, data.group, weights * change)
        loss = loss + 6.0 * sides.relu().sum() + cameras.relu().sum()
        offset = x[:9].view(3, 3)
        chroma = offset - offset.mean(1, True)
        reg = 0.0006 * offset.square().mean() + 0.0014 * chroma.square().mean()
        reg = (
            reg
            + 0.0019 * x[9].square()
            + 0.0017 * model.diffusion.diff(dim=0).square().mean()
        )
        # Only a *change* in disparity is penalized. Real lighting asymmetry
        # remains possible and no target exposure is specified.
        adjusted = _evaluate(model, gd, gbasis, gbase)
        pair = (pool @ (adjusted - gref)).reshape(-1, 2, 3)
        gap = (pair[:, 0] - pair[:, 1]).square().mean(1)
        value = loss + reg + 0.9 * (0.68 * gap.mean() + 0.32 * gap.max())
        value.backward()
        return value.item(), x.grad.detach().cpu().numpy().astype(float)

    start = np.r_[np.zeros(10), np.tile([-0.4, -2.0, -0.85], 4)]
    bounds = [(-1.3, 1.5)] * 9 + [(-0.5, 0.5)] + [(-5.0, 5.0)] * 12
    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 68, "ftol": 5.0e-8},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("nonfinite scleral calibration")
    model = _shell(seed, d.new_tensor(result.x)).validate()
    error = (_evaluate(model, d, data.basis, base) - data.target).square().mean(1)
    if (weights * (error - reference)).sum() >= 0:
        return None
    return model


@torch.no_grad()
def refit_sclera(fit: ApertureFit, photos, *, views=88, size=1280, slices=64):
    """Update only the optical material and return a JSON-safe training record.

    A missing eye, unlit capture or insufficient paired visibility leaves the
    original model unchanged. The transfer and pigment are fitted together.
    All dimensions and sidedness come from the actor's registered globes.
    """
    if type(views) is not int or views < 1:
        raise ValueError("expected positive count of training views")
    frame = fit.frame
    actor = frame.actor
    front = frame.snapshot.globe.axis.mean(0)
    eligible = torch.where(photos.w[:, 2, :3] @ front < -0.2)[0].cpu().numpy()
    chosen = (
        np.linspace(0, len(eligible) - 1, min(views, len(eligible))).round().astype(int)
    )
    observations = []
    for i, row in enumerate(eligible[chosen]):
        view = _observe(fit, photos, int(photos.ids[row]), i, measured=True)
        if view is not None:
            observations.append(view)
    report = {"applied": False, "frames": len(observations)}
    if len(observations) < 2:
        return {**report, "reason": "insufficient observed views"}
    data = _Exposure.combine(observations)
    q = data.samples
    exposure = q.energy.amax((1, 2)) > 1.0e-9
    report["samples"] = int(exposure.sum())
    if (torch.bincount(q.side[exposure], minlength=2) < 16).any():
        return {**report, "reason": "insufficient lit observations of both eyes"}
    detached = {
        f.name: x.detach()
        for f in fields(actor.eyes)
        if (x := getattr(actor.eyes, f.name)) is not None
    }
    material = replace(actor.eyes, **detached)
    seed = replace(material, shell=None, diffusion=None)
    seed = _fit_iris(seed, data).validate()
    guard = _guard(fit, photos, seed, size=size, slices=slices)
    if guard is None:
        return {**report, "reason": "insufficient paired gaze support"}
    report["pairs"] = len(guard[-1]) // 2
    result = _solve(seed, data, guard)
    if result is None:
        return {**report, "reason": "inconclusive scleral evidence"}
    actor.eyes = result
    return {**report, "applied": True}

# SPDX-License-Identifier: MIT
"""Calibrate common pigments and conservative ocular transport from native pixels.

Only the training cameras supplied by the caller participate. No expression,
camera index, or animation parameter is stored with the resulting material.
"""

from __future__ import annotations

import math
from dataclasses import fields

import torch
import torch.nn.functional as F

from ..volumetric.relight.render import encode
from .optical import OpticalMaterial, OpticalObservation, OpticalSamples


def _combine(observations):
    rows = [o for o in observations if len(o.samples.side)]
    if not rows:
        return None
    if len({u.samples.limit.shape[1] for u in rows}) != 1:
        raise ValueError("all observations need the same subpixel quadrature")

    def concatenate(field):
        values = [getattr(u.samples, field.name) for u in rows]
        if field.name in ("distance", "shell_energy", "medial") and any(
            v is None for v in values
        ):
            return None
        return torch.cat([v.detach() for v in values])

    samples = OpticalSamples(*(concatenate(f) for f in fields(OpticalSamples)))
    target = torch.cat([u.target.detach() for u in rows])
    base = torch.cat([u.base.detach() for u in rows])
    if target.shape != (len(samples.side), 3) or base.shape != target.shape:
        raise ValueError("invalid optical target or additional light")
    # All columns are nonnegative, so a black source supplies no pigment evidence.
    eligible = (samples.coverage[:, 0] > 0) & (samples.energy.amax((1, 2)) > 1.0e-9)
    if not eligible.any():
        return None
    return OpticalObservation(samples[eligible], base[eligible], target[eligible])


def _logit(value):
    return value.clamp(1.0e-5, 1.0 - 1.0e-5).logit()


def _stage(seed, rows, generator, steps, batch_size, *, chart, radial=False):
    if not steps:
        return seed
    base = _logit(seed.iris)
    white = _logit(seed.sclera)
    if chart:
        shape = (2, 3, min(24, base.shape[2]), min(24, base.shape[3]))
    else:
        # After estimating a low-frequency correction to the measured field,
        # both eyes share a single spectral gain and a single scleral pigment.
        shape = (1, 3, 1, 1)
        white = white.mean(0, True)
        if radial:
            knots = (
                white.expand(2, -1) if seed.profile is None else _logit(seed.profile)
            )
            white = torch.cat([white, knots])
    density = base.new_zeros(shape, requires_grad=True)
    tint = torch.zeros_like(white, requires_grad=True)
    offset = seed.offset.clone().requires_grad_()
    scale = seed.log_scale.clone().requires_grad_()
    edge = seed.transition.log().requires_grad_(not chart)
    initial = base.new_tensor([0.56, 0.23, 0.21])[:, None].expand(3, 3)
    if radial:
        initial = seed.mix.clamp_min(1.0e-5)
    blend = initial.log().requires_grad_(not chart)
    variables = [(density, 0.035), (tint, 0.015), (offset, 0.004), (scale, 0.004)]
    if not chart:
        variables.extend([(blend, 0.033), (edge, 0.017)])
    if radial:
        variables = [
            (density, 0.017),
            (tint, 0.038),
            (offset, 0.0025),
            (scale, 0.0025),
            (blend, 0.031),
            (edge, 0.007),
        ]
    optimizer = torch.optim.Adam(
        [{"params": [v], "lr": r, "rate": r} for v, r in variables]
    )

    def material():
        gain = (
            F.interpolate(density, base.shape[2:], mode="bicubic", align_corners=False)
            if chart
            else density
        )
        tint_rgb = (white + tint).sigmoid()
        return OpticalMaterial(
            (base + gain).sigmoid(),
            (tint_rgb[:1] if radial else tint_rgb).expand(2, 3),
            offset,
            scale,
            edge.exp(),
            seed.mix if chart else blend.softmax(0),
            tint_rgb[1:] if radial else seed.profile,
            seed.slope,
            seed.shell,
            seed.diffusion,
        )

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        ids = torch.randint(
            len(rows.target),
            (min(batch_size, len(rows.target)),),
            device=base.device,
            generator=generator,
        )
        sample = rows.samples[ids]
        observed = rows.target[ids]
        proposed = material()
        linear = rows.base[ids] + sample.radiance(proposed)
        error = (encode(linear) - observed).square().mean(1)
        # Specular energy may be displaced by the exposure or tracking.
        # A bright neutral peak must not become a fixed pigment highlight.
        floor = observed.amin(1)
        peak = (floor > 0.47) & ((observed.amax(1) - floor) < 0.11)
        weight = sample.coverage[:, 0].pow(3) * (1.0 - 0.81 * peak.to(base))
        weight = weight / (1.0 + 17.0 * sample.reflection[:, 1])
        robust = (error + 0.0009).sqrt() + 0.65 * error
        photo = (weight * robust).sum() / weight.sum().clamp_min(1.0e-9)
        prior = (
            0.001 if radial else 0.003
        ) * tint.square().mean() + 0.001 * density.square().mean()
        if radial:
            prior = prior + 0.002 * (tint - tint.mean(1, True)).square().mean()
        prior = (
            prior
            + 0.072 * (offset - seed.offset).square().sum()
            + 0.131 * scale.square().sum()
        )
        if chart:
            smooth = (density[:, :, 1:] - density[:, :, :-1]).square().mean()
            smooth = (
                smooth + (density[:, :, :, 1:] - density[:, :, :, :-1]).square().mean()
            )
            prior = prior + 0.006 * smooth
        else:
            prior = prior + 0.002 * (density - density.mean(1, True)).square().mean()
            prior = prior + 0.002 * (blend - blend.mean(1, True)).square().mean()
            prior = prior + 0.00019 * (edge - math.log(0.15)).square().sum()
        (photo + prior).backward()
        factor = 0.12 + 0.88 * min(1.0, 1.7 * (1.0 - step / steps))
        for group in optimizer.param_groups:
            group["lr"] = group["rate"] * factor
        optimizer.step()
        with torch.no_grad():
            density.clamp_(-1.15, 1.0)
            if radial:
                tint.clamp_(-1.15, 1.15)
            else:
                tint.clamp_(-0.90, 0.83)
            offset.clamp_(-0.15, 0.15)
            scale.clamp_(-0.145, 0.075)
            edge.clamp_(math.log(0.047), math.log(0.245))
            blend.clamp_(-5.0, 4.0)
    with torch.no_grad():
        final = material()
        return OpticalMaterial(
            *(
                None if x is None else x.detach().contiguous()
                for x in (getattr(final, f.name) for f in fields(final))
            )
        ).validate()


@torch.enable_grad()
def fit_optics(
    seed: OpticalMaterial,
    observations,
    *,
    warmup=320,
    steps=255,
    batch_size=4096,
    profile_steps=0,
    random_seed=4,
):
    """Fit native observations made by OpticalPass.observe().

    Use warmup=0 on an already calibrated registered iris chart. An entirely
    closed aperture, unlit head, or empty sequence leaves the seed untouched.
    Optional profile_steps fits two additional shared RGB pigment knots on
    the measured scleral surface. Requires registered distances from an
    OpticalPass. No angular or camera residuals are learned.
    Neither the source material nor the scene receives gradients or edits.
    """
    seed.validate()
    if (
        not all(isinstance(i, int) and i >= 0 for i in (warmup, steps, profile_steps))
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("invalid calibration schedule")
    rows = _combine(observations)
    if rows is None or warmup + steps + profile_steps == 0:
        return seed
    starting = OpticalMaterial(
        *(
            None if x is None else x.detach()
            for x in (getattr(seed, f.name) for f in fields(seed))
        )
    )
    generator = torch.Generator(device=seed.iris.device).manual_seed(random_seed)
    first = _stage(starting, rows, generator, warmup, batch_size, chart=True)
    color = _stage(first, rows, generator, steps, batch_size, chart=False)
    if not profile_steps:
        return color
    distance = rows.samples.distance
    if (
        distance is None
        or distance.shape != rows.samples.limit.shape
        or not torch.isfinite(distance).all()
        or (distance < 0.0).any()
        or (distance > 1.0).any()
    ):
        raise ValueError("expected normalized scleral distances")
    if not (distance > 0.0).any():
        return color
    return _stage(
        color, rows, generator, profile_steps, batch_size, chart=False, radial=True
    )

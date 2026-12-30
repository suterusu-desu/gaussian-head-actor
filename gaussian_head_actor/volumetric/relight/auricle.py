# SPDX-License-Identifier: MIT
"""Calibrate intrinsic ear brightness from the registered training cameras.

An occluded ear can receive incompatible doses of hair shadow in two
orbits. Work on the attached sheet, without collecting observations from
the back layer, opposite ear, hair, sideburns or pale backdrop. The camera
residual is discarded after fitting. No view-specific term is exported.
"""

from __future__ import annotations

import torch

from .quadrature import Quadrature, _area, _ramp
from .render import encode, rasterize


def sheet(surface, charts):
    """Same-face density must not bias an average on irregular samples."""
    ids = torch.where(charts == 4)[0]
    if not len(ids) or surface.hair[ids].any():
        raise ValueError("Need a separate ear chart")
    tri = surface.tri[ids].long()
    b = surface.bary[ids].clamp_min(0)
    if (b.sum(1) < 1e-6).any() or not b.isfinite().all():
        raise ValueError("Missing ear support")
    faces, index, counts = torch.unique(
        tri, dim=0, return_counts=True, return_inverse=True
    )
    area = (_area(surface.rest, faces) / counts)[index]
    v, nodes = torch.unique(tri.flatten(), return_inverse=True)
    return ids, Quadrature(nodes.view_as(tri), b / b.sum(1, True), area, len(v))


@torch.no_grad()
def votes(actor, photos, ids, *, draw=rasterize):
    """Integrate moments of the display deficit through ordered visibility.

    Compare the full studio image to the original sensor. Use the central
    ray for attribution. Nearly opaque, ear-dominated rays alone provide
    colour evidence. Include the other occluders when computing each
    transmittance derivative. Never use a held-out frame.
    """
    if len(photos.ids) < 3:
        raise ValueError("Need several ear views")
    frame = actor.pose()
    snap = frame.snapshot
    pose = snap.pose if actor.boundary is None else actor.boundary.pose(snap)
    x, q, s, o = (v.detach() for v in (pose.x, pose.q, pose.s, pose.o))
    indicator = x.new_zeros((len(x), 1))
    indicator[ids] = 1
    moments = x.new_zeros(len(ids), 5)
    extinction = getattr(actor, "extinction", None)
    frame.prepare_studio()
    usable = 0
    for j, view in enumerate(photos.ids):
        w, k, clip, _ = photos[view]
        peak = o if extinction is None else extinction.sample(pose, w, k)
        field, alpha = draw(x, q, s, peak, indicator, w, k, photos.size)
        clear = _ramp(field[..., 0], 0.27, 0.97) * _ramp(alpha, 0.99, 1.0)
        source = photos.backing
        goal = source.frames[source.indices[view]].to(x) / 255.0
        image = frame.studio(w, k, photos.size, take=clip)
        delta = (goal - encode(image.color).clamp(0, 1)).mean(-1)
        measures = torch.stack(
            (
                torch.ones_like(clear),
                clear,
                clear * delta,
                clear * delta.square(),
                clear * goal.mean(-1),
            ),
            -1,
        )
        with torch.enable_grad():
            probe = x.new_zeros(len(x), 5, requires_grad=True)
            pixels = draw(x, q, s, peak, probe, w, k, photos.size)[0]
            grad = torch.autograd.grad((pixels * measures).sum(), probe)[0][ids]
        # A unit of evidence is optical support covering one native
        # pixel on a 720-wide sensor. Keep relative angular weights.
        weight = float(photos.weights[j]) * len(photos.ids)
        if weight > 0 and float(grad[:, 1].sum()) > 1e-3:
            usable += 1
        moments.add_(grad, alpha=weight * (720.0 / photos.size) ** 2)
    if usable < 3:
        raise ValueError("Too few visible ear views")
    return moments, usable


def calibrate(current, seed, q, moments):
    if (
        moments.shape != (len(current), 5)
        or seed.shape != current.shape
        or not (
            moments.isfinite().all()
            and current.isfinite().all()
            and seed.isfinite().all()
        )
        or (moments[:, :2] < 0).any()
    ):
        raise ValueError("Invalid ear measurements")
    visible, support, total, squared, signal = moments.T
    count = support.clamp_min(0.001)
    error = total / count
    sigma = (squared / count - error.square()).clamp_min(0).sqrt()
    level = signal / count - error
    density = support / (support + 0.8)
    purity = support / visible.clamp_min(0.01)

    # Linearize the sensor transfer for a common RGB multiplier. Bound
    # the step in dark regions and downweight inconsistent cameras.
    relative = 2.25 * error / level.clamp_min(0.12)
    trust = density * _ramp(purity, 0.2, 0.8) / (1 + (sigma / 0.15).square())
    correction = 0.26 * (relative / 0.26).tanh() * trust

    # Local agreement estimates the spatial bias with respect to the
    # original diffuse seed. Darkening alone is insufficient evidence.
    # Require local evidence of camera disagreement as well.
    weight = density * _ramp(purity, 0.55, 0.88)
    log_ratio = (current.clamp_min(0.002).log() - seed.clamp_min(0.002).log()).mean(1)
    local = q.project(log_ratio[:, None], weight)[:, 0]
    noise = sigma / (level.clamp_min(0.06) + 0.04)
    uncertain = _ramp(noise, 0.17, 0.42) * weight
    conflict = q.project(uncertain[:, None], weight)[:, 0]
    mix = weight * _ramp(conflict, 0.13, 0.55) * _ramp(-local, 0.095, 0.45)
    suspect = _ramp(conflict, 0.16, 0.70) * _ramp(-local, 0.04, 0.42)
    adjusted = current * correction.exp()[:, None]
    # Screened diffusion restricted to this side of the cartilage.
    # Anchor the surrounding observations throughout the solve.
    brightness = adjusted
    influence = 0.34 + 0.66 * weight
    for _ in range(7):
        nearby = q.project(brightness, influence)
        brightness = torch.lerp(adjusted, nearby, suspect[:, None])
    value = torch.lerp(adjusted, brightness, mix[:, None])
    return torch.where((trust > 0)[:, None], value.clamp(0.00011, 0.94), current)


@torch.no_grad()
def measure(actor, photos):
    """Update only attached auricular pigment and return a fit receipt."""
    if getattr(actor, "fiber_profiles", None) is not None:
        raise ValueError("Measure the ears before fitting directional profiles")
    coat = actor.material
    ids, q = sheet(actor.surface, coat.charts)
    evidence, views = votes(actor, photos, ids)
    current = coat.channels(ids).albedo
    value = calibrate(current, coat.pigment[ids], q, evidence)
    active = (value != current).any(1)
    if not torch.isfinite(value).all() or not active.any():
        raise ValueError("No supported ear pigment update")
    coat.color[ids[active]] = torch.logit(value[active] / 0.95)
    return {
        "views": views,
        "samples": len(ids),
        "changed": int(active.sum()),
        "mean_absolute_change": float((value - current).abs().mean()),
    }

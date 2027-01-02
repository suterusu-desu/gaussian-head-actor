# SPDX-License-Identifier: MIT
"""Retired surface/1 prototype.

Estimate the exposed upper-lid material from calibrated neutral views.

A compressed fold can contain a mixture of lash shadow and unstable
per-sample albedo. Use strongly supported rays on the dry, unfolded part
of the same upper lid. Combine the measurements along each lid, never
across the two eyes. Only intrinsic colour is measured here. Light,
opacity, geometry and lobe direction are not trained by this step.
"""

from __future__ import annotations

import torch

from ..volumetric.relight.integration import Integration

SHAPE = (2, 65, 3)
EXTENT = 0.32


def checked(strip):
    if (
        strip.shape != SHAPE
        or strip.dtype != torch.float32
        or not torch.isfinite(strip).all()
        or (strip < 0).any()
        or (strip > 1).any()
    ):
        raise ValueError("Invalid dry lid reflectance")
    return strip


def coordinates(surface, fold):
    """Interocular units keep the measurement stable under similarity."""
    centers = surface.rig.J_rest[2:4]
    vector = centers[1] - centers[0]
    span = vector.norm()
    if not torch.isfinite(span) or span < 1e-6:
        raise ValueError("Invalid separation of eye pivots")
    u = fold.upper
    pos = (surface.rest[fold.tri[u]] * fold.bc[u, :, None]).sum(1)
    side = fold.side[u]
    x = ((pos - centers[side]) @ (vector / span)) / span
    return side, x, span


class Opening:
    """Bound release by the observed narrowing of each aperture.

    Area alone can approach full exposure on a nearly degenerate triangle
    during brow motion. Average the upper and lower chords separately.
    The rims follow the carrier in 3D, independent of camera, controls and
    gaze. Their order in a rig need not match that of the eye joints.
    """

    def __init__(self, surface, span):
        rest = surface.rest
        centers = surface.rig.J_rest[2:4]
        pairs = {}
        for upper, lower in surface.rig.eye_rims:
            pair = []
            sides = []
            for points in (upper, lower):
                indices = torch.as_tensor(points, device=rest.device)
                if (
                    indices.ndim != 1
                    or not len(indices)
                    or indices.dtype not in (torch.int32, torch.int64)
                    or (indices < 0).any()
                    or (indices >= len(rest)).any()
                ):
                    raise ValueError("Invalid eye rim indices")
                ids = indices.long().clone()
                center = rest[ids].mean(0)
                sides.append(int((centers - center).norm(dim=1).argmin()))
                pair.append(ids)
            if sides[0] != sides[1] or sides[0] in pairs:
                raise ValueError("Expected separate eye rims on each side")
            pairs[sides[0]] = tuple(pair)
        if len(pairs) != 2:
            raise ValueError("Need two eye rim pairs")
        self.rims = (pairs[0], pairs[1])
        self.reference = self.distance(rest)
        if not self.reference.isfinite().all() or (self.reference < 0.003 * span).any():
            raise ValueError("Need open reference eye rims")

    def distance(self, vertices):
        return torch.stack(
            [torch.dist(vertices[u].mean(0), vertices[v].mean(0)) for u, v in self.rims]
        )

    def release(self, vertices):
        # Even at full contact the centres of the two curved rims can
        # remain separated in depth. Saturate after two thirds of travel.
        change = 1.0 - self.distance(vertices) / self.reference
        x = ((change - 0.003) / 0.67).clamp(0, 1)
        return 1.0 - (1.0 - x).square()


def interpolate(strip, side, x):
    t = ((x + EXTENT) * ((SHAPE[1] - 1) / (2 * EXTENT))).clamp(0, SHAPE[1] - 1)
    lower = t.floor().long()
    upper = (lower + 1).clamp_max(SHAPE[1] - 1)
    return torch.lerp(strip[side, lower], strip[side, upper], (t - lower)[:, None])


def estimate(observations):
    """Local Cauchy fit. Each distinct view has the same total vote."""
    if len(observations) < 3:
        raise ValueError("Insufficient dry lid views")
    data = torch.cat(observations)
    if (
        data.ndim != 2
        or data.dtype != torch.float32
        or data.shape[1] != 5
        or not torch.isfinite(data).all()
        or not ((data[:, 0] == 0) | (data[:, 0] == 1)).all()
        or (data[:, 2:] < -1e-5).any()
        or (data[:, 2:] > 1.00001).any()
    ):
        raise ValueError("Invalid dry lid observation")
    # Uniformly duplicating a view's samples must preserve its vote. Accumulate
    # the normalized weights and all four robust updates before rounding once.
    data = data.double()
    x, group = data[:, 1], data[:, 0].long()
    t = torch.linspace(-EXTENT, EXTENT, SHAPE[1], device=x.device, dtype=x.dtype)
    # A camera that sees just one eye cannot vote for the other.
    counts = torch.stack(
        [(obs[:, 0, None] == obs.new_tensor([0, 1])).sum(0) for obs in observations]
    )
    per_view = counts.sum(1).clamp_min(1).double().reciprocal()
    log_weight = per_view.log().repeat_interleave(counts.sum(1))
    curves = []
    for eye in (0, 1):
        keep = group == eye
        if (counts[:, eye] >= 8).sum() < 3 or keep.sum() < 64:
            raise ValueError("Insufficient dry lid support for each eye")
        xx = x[keep]
        if xx.max() - xx.min() < 0.12:
            raise ValueError("Insufficient horizontal extent of dry tissue")
        rgb = data[keep, 2:].clamp(0, 1)
        weight = torch.softmax(
            log_weight[keep][None] - 0.5 * ((t[:, None] - xx) / 0.074).square(), 1
        )
        mu = weight @ rgb
        for _ in range(4):
            dist = (mu[:, None] - rgb[None]).square().sum(2)
            c = weight / (1 + dist / 0.010)
            mu = (c / c.sum(1, keepdim=True)) @ rgb
        curves.append(mu)
    return checked(torch.stack(curves).clamp(0, 1).float())


def cameras(rotations, forward, count):
    """Farthest-point angular selection within the visible hemisphere."""
    if type(count) is not int or count < 3:
        raise ValueError("Need at least three dry lid views")
    candidates = torch.where((rotations @ forward) < -0.58)[0]
    if not len(candidates):
        raise ValueError("Missing frontal training cameras")
    axes = rotations[candidates]
    i = (-axes @ forward).argmax()
    closest = axes.new_full((len(axes),), -1)
    for _ in range(min(count, len(candidates))):
        yield int(candidates[i])
        closest = torch.maximum(closest, axes @ axes[i])
        i = closest.argmin()
        if closest[i] > 0.99995:
            break


def _screen(actor, pose, features, w, k, size):
    # Integration reconstructs the first three channels as radiance.
    # Putting albedo in auxiliary channels would mix two different filters.
    plan = Integration.camera(
        actor, pose, w, k, size, actor.charts, aperture=True, all_sites=True
    )
    support, albedo = [plan.draw(pose, f)[0] for f in features]
    mass, side = support[..., :2].max(-1)
    keep = mass > 0.76
    stats = torch.cat([support[..., 2:], albedo], dim=2)[keep] / mass[keep][:, None]
    return torch.cat([side[keep].to(albedo)[:, None], stats], 1)


@torch.no_grad()
def calibrate(actor, photos, *, views=23):
    """Return a small immutable fit and counts. Inputs are training rows only."""
    if getattr(actor, "fiber_profiles", None) is not None:
        raise ValueError("Measure the fold before fitting directional profiles")
    from .lid_fold import LidFold

    fold = actor.lid_fold or LidFold(actor.surface, actor.material)
    frame = actor.pose()
    snap = frame.snapshot
    p = snap.pose if actor.boundary is None else actor.boundary.pose(snap)
    side, x, span = coordinates(actor.surface, fold)
    i = fold.sites[fold.upper]
    known = (
        (fold.wet - fold.crest > 0.013 * span)
        & (fold.crest >= 0.080 * span)
        & (fold.crest < 0.14 * span)
    )
    support = torch.stack((1 - side, side, x), 1)
    features = []
    for values in (support, actor.material.channels(i).albedo):
        table = p.x.new_zeros(p.x.shape)
        table[i] = values * known[:, None]
        features.append(table)
    direction = snap.globe.axis.mean(0)
    bank = []
    for row in cameras(photos.w[:, 2, :3], direction, views):
        sample = _screen(actor, p, features, photos.w[row], photos.k[row], photos.size)
        if len(sample) > 20:
            bank.append(sample)
    strip = estimate(bank)
    return strip, {"views": len(bank), "rays": sum(map(len, bank))}

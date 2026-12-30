# SPDX-License-Identifier: MIT
"""Measure a single RMS corneal slope from native training photographs."""

from __future__ import annotations

import math

import numpy as np
import torch

from ..volumetric.relight.render import decode, encode
from ..volumetric.relight.tear_film import MAX_SLOPE
from .matched_optics import ApertureFit

_SLOPES = (0.0, 0.018, 0.026, 0.032, 0.038, MAX_SLOPE)


def _select(errors, highlights):
    """Require a repeatable improvement without sacrificing glints.

    Equal weight per camera avoids a handful of frontal observations
    swamping the glancing-angle data. The peak comparison is independent
    of exact pixel alignment. It guards against merely blurring away a
    misplaced highlight. Use the mirror if observations are insufficient.
    """
    if len(errors) < 8 or len(highlights) < 4:
        return 0.0
    loss = np.asarray(errors, dtype=np.float64)
    profile = np.asarray(highlights, dtype=np.float64)
    if (
        loss.shape != (len(errors), len(_SLOPES))
        or profile.shape != (len(highlights), len(_SLOPES))
        or not np.isfinite(loss).all()
        or not np.isfinite(profile).all()
    ):
        raise ValueError("Invalid interface observations")
    gain = loss[:, :1] - loss
    better = gain.mean(0) > 2.0 * gain.std(0, ddof=1) / math.sqrt(len(gain))
    better &= (gain > 0).sum(0) > len(gain) / 2
    for k in range(4):
        better &= gain[k::4].mean(0) > 0.0
    # A difference smaller than one source code level is unresolved.
    peaks = profile.mean(0)
    better &= peaks <= peaks[0] + 1.0 / 255.0
    better[0] = True
    return _SLOPES[np.argmax(np.where(better, gain.mean(0), -np.inf))]


def _evidence(trials, eyes, target, plate):
    base = trials[0]
    pix = base.pixel
    sample = base.samples
    mass = sample.coverage[:, 0]
    summed = mass.new_zeros(base.alpha.numel()).index_add_(0, pix, mass)
    good = (summed[pix] - mass < 1.0e-5) & (mass > 0.0)
    weight = mass[good]
    if weight.sum() < 8.0:
        return None
    index = pix[good]
    backing = (1.0 - base.alpha.flatten()[index, None]) * decode(plate)
    tissue = base.base.reshape(-1, 3)[index] + backing
    eye = torch.stack([s.samples.radiance(eyes)[good] for s in trials], 1)
    rgb = encode(tissue[:, None] + eye).clamp(0.0, 1.0)
    reference = target.reshape(-1, 3)[index].to(rgb) / 255.0
    error = (rgb - reference[:, None]).square().mean(2)
    loss = (error * weight[:, None]).sum(0) / weight.sum()

    measured = torch.cat([reference[:, None], rgb], 1)
    luma = measured @ rgb.new_tensor([0.24, 0.64, 0.12])
    in_front = (weight > 0.82) & (sample.coordinate[good].mean(1).norm(dim=1) < 1.1)
    profile = []
    for side in range(2):
        rows = luma[in_front & (sample.side[good] == side)]
        if len(rows) >= 75:
            rank = rows.topk(16, dim=0).values
            profile.append((rank[:, 1:] - rank[:, :1]).abs().mean(0))
    return loss, torch.stack(profile).mean(0) if profile else None, len(index)


@torch.no_grad()
def measure_film(fit: ApertureFit, photos, *, views=66):
    """Test physical interfaces at one exposure, without changing the field."""
    if type(views) is not int or views < 1:
        raise ValueError("Use a positive count of training views")
    frame = fit.frame
    front = frame.snapshot.globe.axis.mean(0)
    eligible = torch.where(photos.w[:, 2, :3] @ front < -0.18)[0].cpu().numpy()
    rows = (
        np.linspace(0, len(eligible) - 1, min(len(eligible), views)).round().astype(int)
    )
    losses = []
    peaks = []
    samples = 0
    for i in eligible[rows]:
        j = photos.ids[i]
        w, k, take, _ = photos[j]
        plan = fit.integration(w, k, photos.size)
        trials = fit.trials(plan, take, _SLOPES)
        index = photos.backing.indices[j]
        score = _evidence(
            trials,
            frame.actor.eyes,
            photos.backing.frames[index],
            photos.backing.colors[index],
        )
        if score is None:
            continue
        err, rank, n = score
        losses.append(err)
        if rank is not None:
            peaks.append(rank)
        samples += n
    costs = torch.stack(losses).cpu().numpy() if losses else []
    bright = torch.stack(peaks).cpu().numpy() if peaks else []
    slope = _select(costs, bright)
    return {
        "slope": slope,
        "views": len(losses),
        "glint_views": len(peaks),
        "samples": samples,
        "trials": list(_SLOPES),
        "errors": np.mean(costs, axis=0).tolist() if losses else [],
        "peak_errors": np.mean(bright, axis=0).tolist() if peaks else [],
    }

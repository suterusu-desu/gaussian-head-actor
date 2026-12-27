# SPDX-License-Identifier: MIT
"""Reject ghost tissue responses on captured filaments by ray attribution.

A tiny displacement of the ear in a turntable can make the optical layer
behind it learn a bright second pinna. On the calibrated training views,
differentiate tissue support through the *entire* compositing chain, so
hidden fibres get zero votes. Shrink suspect intrinsic returns to the local
range observed on unambiguous strands. Never alter opacity, attachment or
positions. This optional test needs visibly separable hair and tissue.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from ..base_rig import PART_EAR, PART_NECK
from .render import encode, rasterize


def _chroma(rgb, pair):
    x, y = rgb[..., pair[0]], rgb[..., pair[1]]
    return (x - y) / (0.06 + x + y)


@dataclass(frozen=True)
class Separation:
    pair: tuple[int, int]
    start: float
    stop: float
    dark: float
    lit: float

    @classmethod
    def measure(cls, tissue, fibers):
        if min(len(tissue), len(fibers)) < 64:
            raise ValueError("Insufficient high-confidence material anchors")
        # Choose the channel pair from the photographed subject. Reject a
        # neutral background and sheets with the same hue as the fibres.
        contrasts = []
        for pair in ((0, 1), (1, 2), (0, 2)):
            a, b = _chroma(tissue, pair), _chroma(fibers, pair)
            sign = 1 if a.median() >= b.median() else -1
            a, b = sign * a, sign * b
            gap = a.median() - b.median().clamp_min(0.0)
            spread = (a - a.median()).abs().median() + (b - b.median()).abs().median()
            if gap >= 0.08 and gap >= 2 * spread:
                contrasts.append(
                    (float(gap), pair[::sign], float(b.median().clamp_min(0)))
                )
        if not contrasts:
            raise ValueError("No reliable chromatic separation between skin and fibres")
        span, pair, lo = max(contrasts)
        lit = float(tissue[:, pair[0]].median())
        dark = float(fibers[:, pair[0]].median())
        if lit < 0.10 or dark > 0.70 * lit:
            raise ValueError("This prior requires dark hair against brighter tissue")
        return cls(
            pair, lo + span * 0.3, lo + span * 0.9, dark, dark + (lit - dark) * 0.3
        )

    def evidence(self, rgb):
        tint = (_chroma(rgb, self.pair) - self.start) / (self.stop - self.start)
        reliable = (rgb[..., self.pair[0]] - self.dark) / (self.lit - self.dark)
        return tint.clamp(0, 1) * reliable.clamp(0, 1)


def smooth(x):
    x = x.clamp(0, 1)
    return x.square() * (3 - 2 * x)


def band(image, coverage, radius):
    """Probability that a warm ray has missed the solid surface nearby."""
    h = radius
    size = 2 * h + 1
    horizontal = F.max_pool2d(image[None], (1, size), 1, (0, h))
    shell = F.max_pool2d(horizontal, (size, 1), 1, (h, 0))[0]
    return shell.clamp(0, 1) * (1 - coverage).clamp(0, 1)


@torch.no_grad()
def votes(
    scene, indices, tissue, span, origin, photos, gate, draw=rasterize, *, extinction=None
):
    """Adjoint compositing attributes a pixel to each fibre by T * alpha."""
    x, q, s, o = (v.detach() for v in (scene.x, scene.q, scene.s, scene.o))
    sample = x.new_zeros(len(indices), 3)
    hits, peaks = (x.new_zeros(len(indices)) for _ in range(2))
    if len(photos.ids) < 3:
        raise ValueError("Expected several registered training views")
    if gate.evidence(photos.backing.colors).max() > 0.04:
        raise ValueError("Backdrop colour is ambiguous with tissue")
    for j in photos.ids:
        row = photos.rows[j]
        w, k = photos.w[row], photos.k[row]
        src = photos.backing.frames[photos.backing.indices[j]].to(x) / 255.0
        tint = gate.evidence(src)
        shift = w[2, :3].dot(origin) + w[2, 3]
        reach = k[0, 0] * span / shift
        if not 1 < reach <= 2 * photos.size:
            raise ValueError("Invalid projected pivot spacing")
        diameter = max(1, round(float(reach) * 0.25))
        peak = o if extinction is None else extinction.sample(scene, w, k)
        bare = peak.masked_fill(scene.hair, 0)
        occ, mask = draw(x, q, s, bare, tissue[:, None].to(x), w, k, photos.size)
        edge = band(occ[..., 0], mask, diameter)
        loss = torch.stack((edge * tint, tint, torch.ones_like(tint)), 2)
        with torch.enable_grad():
            probe = torch.zeros_like(x, requires_grad=True)
            image = draw(x, q, s, peak, probe, w, k, photos.size)[0]
            gradient = torch.autograd.grad((image * loss).sum(), probe)[0][indices]
        # Express pixel areas in a 720-wide sensor. A few tangential rays
        # with vanishing optical support must not erase a bright glint.
        response = gradient * (720.0 / photos.size) ** 2
        sample += response
        pressure = response[:, 0] / (response[:, 2] + 0.14)
        peaks = torch.maximum(peaks, pressure)
        hits += pressure > 0.14
    if not torch.isfinite(sample).all() or (sample < 0).any():
        raise ValueError("Invalid optical response")
    return sample, peaks, hits


def choice(vote, conf):
    """Keep low-frequency but unambiguous tangential evidence."""
    total, peak, count = vote
    exterior, skin, visible = total.T
    freq = smooth((exterior / (visible + 0.7) - 0.003) / 0.08)
    confidence = (
        smooth((peak - 0.015) / 0.28)
        * smooth((count + 0.4) / 2.8)
        * smooth((exterior - 0.006) / 0.24)
    )
    strength = torch.maximum(freq, confidence)
    clean = (
        (visible > 3.0) & (skin < 0.005 * visible) & (conf < 0.005) & (strength == 0)
    )
    if clean.sum() < 64:
        raise ValueError("Insufficient high-confidence hair coverage")
    return strength, clean


def _range(c, f, neighbors, gloss):
    """Joint diffuse bound. Independent RGB caps can leave a coloured fringe."""
    ref = neighbors.sigmoid()
    x = c.sigmoid()
    y = x.mean(1, keepdim=True)
    intensity = ref.mean(-1)
    # Normalize tint by intensity and suppress colour noise in deep shadows.
    tint = (ref - intensity[..., None]) / (intensity[..., None] + 0.005)
    median = tint.median(1).values
    deviation = (tint - median[:, None, :]).abs().median(1).values
    chromatic = (x - y) / (y + 0.005)
    radius = (1.5 * deviation).clamp(0.07, 0.24)
    chroma = torch.maximum(torch.minimum(chromatic, median + radius), median - radius)
    chroma = chroma - chroma.mean(1, keepdim=True)
    coherent = chroma / (chroma.abs().amax(1, keepdim=True) / 0.33).clamp_min(1)
    tone = torch.minimum(y, torch.quantile(intensity, 0.55, dim=1)[:, None])
    target = tone + coherent * torch.minimum(tone * 1.6, tone + 0.005)
    rgb = torch.logit(target.clamp(1e-6, 1.0 - 1e-6))
    # Keep all observations already below the local specular limit.
    return rgb, torch.minimum(f, torch.quantile(gloss, 0.58, dim=1))


@torch.no_grad()
def repair(points, pigment, fresnel, weight, clean, span):
    """Query in 3D once. No per-frame edits or angular appearance terms."""
    donors = torch.where(clean)[0]
    if len(donors) < 64:
        raise ValueError("Insufficient independent strand donors")
    if not all(torch.isfinite(v).all() for v in (points, pigment, fresnel, weight)):
        raise ValueError("Expected finite fibre properties")
    if (weight[donors] != 0).any() or (weight < 0).any() or (weight > 1).any():
        raise ValueError("Invalid or overlapping fibre weights")
    tree = cKDTree(points[donors].cpu().numpy())
    rgb = pigment.clone()
    glint = fresnel.clone()
    for rows in torch.where(weight > 0)[0].split(16384):
        if not len(rows):
            continue
        distance, index = tree.query(points[rows].cpu().numpy(), k=48)
        # Do not use the other side of the head to fill missing support.
        ok = torch.as_tensor(distance[:, -1] <= 0.6 * float(span), device=rows.device)
        if not ok.any():
            continue
        rows = rows[ok]
        near = donors[torch.as_tensor(index, device=rows.device)[ok]]
        c = pigment[rows]
        f = fresnel[rows]
        target, limit = _range(c, f, pigment[near], fresnel[near])
        a = weight[rows].sqrt()
        rgb[rows] = torch.lerp(c, target, a[:, None])
        glint[rows] = torch.lerp(f, limit, a)
    return rgb, glint


@torch.no_grad()
def isolate(actor, photos):
    """Apply once after material fitting. Return a serializable training record."""
    if getattr(actor, "fiber_profiles", None) is not None:
        raise ValueError("Isolate fibres before fitting directional profiles")
    s = actor.surface
    extinction = getattr(actor, "extinction", None)
    if extinction is not None and extinction.binding != s.binding_id:
        raise ValueError("Stale camera extinction binding")
    m = actor.material
    ids = m.filaments
    if s.tissue_confidence is None or not len(ids):
        raise ValueError("Expected an optical fibre layer with tissue confidence")
    conf = s.tissue_confidence[ids]
    region = (s.part == PART_EAR) | (s.part == PART_NECK)
    if not region.any():
        raise ValueError("No ear or neck envelope")
    chroma = Separation.measure(
        encode(s.seed[(m.charts == 1) & s.thin]), encode(s.seed[ids[conf < 0.002]])
    )
    span = (s.rig.J_rest[2] - s.rig.J_rest[3]).norm()
    pose = actor.pose().snapshot.pose
    evidence = votes(
        pose, ids, region, span, s.rig.J_rest[0], photos, chroma, extinction=extinction
    )
    weight, clean = choice(evidence, conf)
    rgb, glint = repair(pose.x[ids], m.color[ids], m.fiber_f0, weight, clean, span)
    affected = (rgb != m.color[ids]).any(dim=1) | (glint != m.fiber_f0)
    m.color[ids] = rgb
    m.fiber_f0.copy_(glint)
    return {
        "method": "exterior-optical-support/1",
        "views": len(photos.ids),
        "filaments": len(ids),
        "donors": int(clean.sum()),
        "changed": int(affected.sum()),
        "channels": list(chroma.pair),
        "contrast": [chroma.start, chroma.stop],
    }

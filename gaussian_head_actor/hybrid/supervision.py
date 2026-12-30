"""Joint multiview training from native pixels and absolutely tracked poses.

A patch changes the principal point, never the subject or lens. Unqualified
rays are removed before computing any local statistics. Dense video has
no veto over pores that are resolved only by the larger sensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import avg_pool2d, interpolate

from .actor import HybridActor
from .density import Density
from .manifold import Camera
from .rig import Pose


@dataclass(frozen=True)
class Photograph:
    camera: Camera
    rgb: Tensor
    confidence: Tensor
    sharp: bool

    def __post_init__(self):
        h, w = self.camera.height, self.camera.width
        if self.rgb.shape != (h, w, 3) or self.confidence.shape != (h, w):
            raise ValueError("image and support must match native sensor dimensions")
        for v in (self.rgb, self.confidence):
            if (
                v.dtype != self.camera.K.dtype
                or v.device != self.camera.K.device
                or not torch.isfinite(v).all()
                or v.min() < 0
                or v.max() > 1
            ):
                raise ValueError(
                    "expected finite RGB and confidence in [0,1] on sensor device"
                )
        if not self.confidence.any():
            raise ValueError("no qualified rays")

    def patch(self, side: int, rng, center=None):
        """Draw a native pixel patch near a projected surface feature.

        With no requested feature, use measured confidence for importance
        sampling. The caller can mix calibrated landmarks with this route.
        """
        h, w = self.confidence.shape
        if side <= 0:
            raise ValueError("positive patch side required")
        if max(h, w) <= side:
            return self
        if center is None:
            # Pool a coarse table first. A full 4K sensor can exceed the
            # categorical limit and needlessly transfer millions of values.
            tile = max(1, min(32, side // 2))
            b = avg_pool2d(self.confidence[None, None], tile, tile, ceil_mode=True)[
                0, 0
            ]
            i = int(torch.multinomial(b.flatten().cpu(), 1, generator=rng))
            y, x = divmod(i, b.shape[1])
            block = self.confidence[
                y * tile : (y + 1) * tile, x * tile : (x + 1) * tile
            ]
            j = int(torch.multinomial(block.flatten().cpu(), 1, generator=rng))
            row, col = divmod(j, block.shape[1])
            center = (x * tile + col, y * tile + row)
        dx, dy = (torch.rand(2, generator=rng) * 0.5 - 0.25).tolist()
        a, b = min(side, w), min(side, h)
        x = max(0, min(w - a, round(float(center[0]) - (0.5 + dx) * a)))
        y = max(0, min(h - b, round(float(center[1]) - (0.5 + dy) * b)))
        return Photograph(
            self.camera.window(x, y, a, b),
            self.rgb[y : y + b, x : x + a],
            self.confidence[y : y + b, x : x + a],
            self.sharp,
        )


def objective(pred: Tensor, photo: Photograph, *, relative=False):
    """Masked pigment, fold contrast and sharp-only phase supervision."""
    if pred.shape != photo.rgb.shape or pred.device != photo.rgb.device:
        raise ValueError("prediction must match native sensor")
    w = photo.confidence[None, None]
    mass = w.sum()

    def rgb(t):
        return t.permute(2, 0, 1)[None]

    def robust(t):
        return torch.sqrt(t.square() + 0.0015**2) - 0.0015

    def mean(x):
        return (robust(x) * w).sum() / (mass * x.shape[1])

    def local(x, n):
        def pool(v):
            return avg_pool2d(v, n, stride=1, padding=n // 2, count_include_pad=False)

        return pool(x * w) / pool(w).clamp_min(1.0e-7)

    a, b = rgb(pred), rgb(photo.rgb)
    if relative:
        # Remove only broad exposure differences. The anchor is the
        # current material and no correction enters inference or export.
        shift = local((a - b).detach(), 31).clamp(-0.11, 0.11)
        b = b + shift
    coarse = mean(local(a - b, 3))
    chroma = local(a - b, 5)
    ya, yb = a.mean(1, True), b.mean(1, True)
    p, q = ya - local(ya, 5), yb - local(yb, 5)
    # Asymmetric local contrast floor prevents a soft motion frame
    # rewarding destruction of material detail seen by a sharper sensor.
    floor = (local(robust(q), 13) - local(robust(p), 13)).relu()
    crease = local((ya - yb) - local(ya - yb, 13), 3)
    detail = 0.22 * mean(p - q) if photo.sharp else 0.0
    return (
        0.86 * coarse
        + 0.23 * mean(a - b)
        + 0.48 * mean(chroma - chroma.mean(1, True))
        + 0.49 * mean(crease)
        + 0.54 * mean(floor)
        + detail
    )


def cycle(lengths, weights, generator):
    """Interleave every training capture once before repeating any source.

    Individual supplements can be oversampled, e.g. sparse blink stills.
    There is no holdout inference or frame replacement.
    """
    if (
        not len(lengths)
        or len(lengths) != len(weights)
        or min(lengths) < 1
        or min(weights) < 1
    ):
        raise ValueError("expected non-empty sources with positive repetition counts")
    rows = [
        (j, i)
        for j, (count, repeats) in enumerate(zip(lengths, weights))
        for _ in range(repeats)
        for i in range(count)
    ]
    return [rows[i] for i in torch.randperm(len(rows), generator=generator).tolist()]


@torch.no_grad()
def adjacent(volume, radius=1.25):
    """Connect real neighbors sharing a vertex of their host triangle.

    Paired lids and lips may approach arbitrarily in 3D, so Euclidean
    distance alone is insufficient. Exclude fibers, far stand-off samples
    and contacts across layers. The canonical pigment is never averaged.
    """
    face = volume.faces[volume.face]
    good = (~volume.lash) & (volume.initial_offset[:, 2].abs() < 1.8)
    x = volume.canonical().x
    i = torch.where(good)[0]
    sites = i.repeat_interleave(3)
    order = torch.argsort(face[i].flatten(), stable=True)
    vertices = face[i].flatten()[order]
    ids = sites[order]
    links = []
    for step in (1, 2, 4):
        a, b = ids[:-step], ids[step:]
        ok = (vertices[:-step] == vertices[step:]) & (volume.seam[a] == volume.seam[b])
        ok &= (x[a] - x[b]).square().sum(1) < radius**2
        links.append(torch.stack((a[ok], b[ok]), 1))
    return torch.cat(links)


class Trainer:
    """Jointly fit a single volumetric actor. Pose labels stay fixed."""

    def __init__(
        self, actor: HybridActor, *, rate=1.0, supersample=2, fit_solids=False
    ):
        if supersample not in (1, 2, 3) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("invalid sampling or rate")
        self.actor = actor
        self.supersample = supersample
        self.density = Density(actor.volume)
        self.links = adjacent(actor.volume)
        actor.requires_grad_(False)
        groups = []

        def add(p, lr):
            p.requires_grad_(True)
            groups.append(dict(params=[p], lr=rate * lr))

        for name, lr in dict(
            offset=0.009,
            q_local=0.003,
            log_scale=0.008,
            logit=0.019,
            dc=0.006,
            response=0.013,
        ).items():
            add(getattr(actor.volume, name), lr)
        if actor.throat is not None:
            add(actor.throat.field, 0.012)
        if actor.lips is not None:
            add(actor.lips.coefficients, 0.008)
        if fit_solids:
            for p in actor.mouth.parameters():
                add(p, 0.003)
            for eye in actor.eyes:
                for p in eye.parameters():
                    add(p, 0.002)
        self.optimizer = torch.optim.Adam(groups, eps=1.0e-12)

    def step(self, pose: Pose, photo: Photograph, *, background=0.0, relative=False):
        self.optimizer.zero_grad(set_to_none=True)
        sensor = photo.camera
        scale = 1 if photo.sharp else self.supersample
        camera = (
            sensor
            if scale == 1
            else sensor.window(0, 0, sensor.width, sensor.height, scale)
        )
        frame = self.actor.render(pose, camera, background=background)
        pred = frame.rgb
        if scale > 1:
            pred = interpolate(
                pred.permute(2, 0, 1)[None], (sensor.height, sensor.width), mode="area"
            )[0].permute(1, 2, 0)
        photo_loss = objective(pred, photo, relative=relative)
        links = self.links
        if len(links) > 8192:
            links = links[torch.randint(len(links), (8192,), device=links.device)]
        volume = self.actor.volume
        loss = photo_loss + 0.12 * volume.regularize(links)
        if self.actor.lips is not None:
            loss = loss + 0.0004 * self.actor.lips.coefficients.square().mean()
        if self.actor.throat is not None:
            loss = loss + 0.001 * self.actor.throat.field.square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite photometry")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), 0.5, error_if_nonfinite=True
        )
        self.density.collect(frame)
        self.optimizer.step()
        with torch.no_grad():
            # Global canonical changes stay anchored to measured geometry.
            delta = volume.offset - volume.initial_offset
            limit = torch.where(volume.lash[:, None], 0.095, 0.44)
            volume.offset.copy_(
                volume.initial_offset
                + delta
                * (limit / delta.norm(dim=1, keepdim=True).clamp_min(1.0e-8)).clamp_max(
                    1.0
                )
            )
            volume.q_local.copy_(torch.nn.functional.normalize(volume.q_local))
        return photo_loss.detach()

    def allocate(self, budget):
        allocation = self.density.update(self.optimizer, budget, lips=self.actor.lips)
        self.links = adjacent(self.actor.volume)
        return allocation

# SPDX-License-Identifier: MIT
"""Positive light sources, direct visibility and a two-sided open boundary.

During calibration a source may travel with the capture rig or be fixed
in subject space. Those two frames are a property of the studio only.
A novel lamp specifies its own directions and powers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from gaussian_capture.relight.light import Rays, Visibility, equal_directions


@dataclass
class Receivers:
    """Observe the outward surface and, for open sheets, its reverse."""

    back: torch.Tensor
    rows: torch.Tensor

    @classmethod
    def build(cls, sheet):
        if sheet.ndim != 1 or sheet.dtype != torch.bool:
            raise ValueError("Expected one open-sheet flag per site")
        back = torch.where(sheet)[0]
        rows = torch.arange(len(sheet), device=sheet.device)
        rows[back] = torch.arange(len(back), device=sheet.device) + len(sheet)
        return cls(back, rows)

    def queries(self, snapshot, **options):
        q = snapshot.visibility(**options)
        for k in ("xyz", "normals", "lift", "bias"):
            x = q[k]
            reverse = x[self.back]
            q[k] = torch.cat([x, -reverse if k == "normals" else reverse])
        return q

    @torch.no_grad()
    def grid(self, snapshot, directions, *, spread=0.035, **options):
        caster = snapshot.shadows()
        queries = self.queries(snapshot, **options)
        cells = [
            tuple(v.half() for v in caster.cast(d, spread=spread, **queries))
            for d in directions
        ]
        return Visibility(*(torch.stack(col, 1) for col in zip(*cells, strict=True)))

    def lamp(self, snapshot, lamp, **options):
        return snapshot.shadows().rays(lamp, **self.queries(snapshot, **options))

    def select(self, index, normal, view):
        reverse = self.rows[index]
        inner = (index != reverse) & ((normal * view).sum(-1) < 0)
        return torch.where(inner, reverse, index), inner


def combine(sources, count):
    """Concatenate independently cast emitters, including mixed near and far lights."""
    values = list(sources)
    if not values or count < 1:
        raise ValueError("One or more emitters and receivers required")
    if len(values) == 1:
        return values[0]

    def join(k):
        x = [getattr(s, k) for s in values]
        if k == "spread":
            return torch.cat(x)
        if any(len(q) != 1 for q in x):
            x = [q.expand(count, *q.shape[1:]) for q in x]
        return torch.cat(x, 1)

    return Rays(
        *(join(k) for k in ("toward", "power", "spread", "shade", "veil", "depth"))
    )


class SoftboxStudio(torch.nn.Module):
    """Factor a capture into a small set of finite, colored studio emitters.

    A map of directional visibility samples is integrated separately
    from the unknown power. Width controls both angular reflection and
    the penumbra. The first take defines the exposure reference.
    """

    def __init__(self, takes, *, cells=148, fixed=6, camera=6, device="cpu"):
        super().__init__()
        if min(takes, fixed, camera) < 1 or cells < 16:
            raise ValueError("Need at least one take, two source families and 16 cells")
        self.key_index = None
        self.fixed = fixed
        self.camera = camera
        self.takes = takes
        axes = equal_directions(cells).to(device)
        self.register_buffer("grid", axes)

        def hemisphere(n, phase):
            # Put the two families at different initial orientations. Both
            # cover the entire sphere and can include genuine back lights.
            r = equal_directions(n).to(axes)
            a, b = math.sin(phase), math.cos(phase)
            return r @ axes.new_tensor([[b, 0.0, -a], [0.0, 1.0, 0.0], [a, 0.0, b]])

        xyz = torch.cat([hemisphere(fixed, 0.0), hemisphere(camera, math.pi / 3)])
        self.direction = torch.nn.Parameter(xyz)
        self.width = torch.nn.Parameter(
            axes.new_full((len(xyz),), math.log(min(0.86, 2.1 / math.sqrt(len(xyz)))))
        )
        self.energy = torch.nn.Parameter(
            axes.new_full(xyz.shape, math.log(4 * math.pi / len(xyz)))
        )
        self.exposure = torch.nn.Parameter(axes.new_zeros(takes - 1, 3))
        self.dimmer = torch.nn.Parameter(axes.new_zeros(takes - 1, len(xyz)))

    @torch.no_grad()
    def meter(self, key):
        """Reserve one fixed emitter for a triangulated corneal measurement."""
        if key is None:
            return
        if key.frame not in ("head", "camera") or not 0.0 < key.radius <= 1.0:
            raise ValueError("Invalid measured light")
        i = 0 if key.frame == "head" else self.fixed
        axis = self.direction.new_tensor(key.toward)
        power = self.energy.new_tensor(key.power)
        if (
            not torch.isfinite(axis).all()
            or axis.norm() < 1.0e-5
            or not torch.isfinite(power).all()
            or not (power > 0.0).all()
        ):
            raise ValueError("Invalid direction or power")
        self.direction[i] = F.normalize(axis, dim=0)
        self.energy[i] = power.log()
        self.width[i] = math.log(key.radius)
        self.key_index = i

    @torch.no_grad()
    def protect(self):
        """The inverse skin solver cannot rotate a measured reflection."""
        if self.key_index is not None:
            for t in (self.width, self.energy, self.direction):
                if t.grad is not None:
                    t.grad[self.key_index] = 0.0

    def directions(self, w):
        static = self.direction[: self.fixed]
        tracked = self.direction[self.fixed :] @ w[:3, :3]
        return F.normalize(torch.cat([static, tracked]), dim=1)

    def rays(self, seen, clip, w):
        if not 0 <= clip < self.takes:
            raise ValueError("Unknown take")
        toward = self.directions(w)
        power = self.energy.exp()
        if clip:
            power = (
                power * (self.exposure[clip - 1] + self.dimmer[clip - 1, :, None]).exp()
            )
        sigma = self.width.exp()
        # Match the disk's tangent variance and the finite sampling cell.
        kern = (self.grid @ toward.T) / (
            0.25 * sigma.square()[None] + 1.5 / len(self.grid)
        )
        weight = kern.softmax(0)
        return Rays(
            toward[None],
            power[None],
            sigma,
            seen.shade @ weight,
            seen.veil @ weight,
            seen.depth @ weight,
        )

    @torch.no_grad()
    def project(self):
        self.direction.copy_(F.normalize(self.direction, dim=1))
        projected = self.width.clamp(math.log(0.17), math.log(0.95))
        if self.key_index is not None:
            projected[self.key_index] = self.width[self.key_index]
        self.width.copy_(projected)
        clipped = self.energy.clamp(-6.0, 2.1)
        if self.key_index is not None:
            clipped[self.key_index] = self.energy[self.key_index]
        self.energy.copy_(clipped)
        self.dimmer.clamp_(-0.75, 0.75)
        self.exposure.clamp_(-0.2, 0.2)

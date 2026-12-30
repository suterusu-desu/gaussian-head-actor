"""Gradient-based split, clone and prune in the measured tangent plane."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..rig import quat_to_rotmat
from .population import Population
from .wetting import unit


@dataclass(frozen=True)
class Allocation:
    parent: torch.Tensor
    split: int
    cloned: int
    pruned: int


def _remap(optimizer, before, values, parents, reset):
    after = nn.Parameter(values, requires_grad=before.requires_grad)
    refs = [
        (group, i)
        for group in optimizer.param_groups
        for i, item in enumerate(group["params"])
        if item is before
    ]
    state = {}
    for key, value in optimizer.state.get(before, {}).items():
        if not isinstance(value, torch.Tensor) or not value.ndim:
            state[key] = value
        elif value.shape == before.shape:
            state[key] = value[parents].clone()
            state[key][reset] = 0
        else:
            raise ValueError("density update needs row-aligned optimizer moments")
    return before, after, refs, state


class Density:
    def __init__(self, population: Population):
        self.population = population
        self.trace = population.rest.new_zeros(len(population), 4)

    @torch.no_grad()
    def collect(self, frame):
        if not hasattr(frame.means2d, "absgrad"):
            raise ValueError("collect after a visible render and backward pass")
        g = frame.means2d.absgrad[0].norm(dim=1)
        radius = frame.radii[0].amax(-1)
        if g.shape != (len(self.trace),) or not torch.isfinite(g).all():
            raise ValueError("stale or non-finite projection gradient")
        self.trace[:, 0] += g
        self.trace[:, 1] += g.square()
        self.trace[:, 2] += (radius > 0).float()
        self.trace[:, 3] = torch.maximum(radius, self.trace[:, 3])

    @torch.no_grad()
    def update(self, optimizer, max_add: int, *, prune=True, lips=None) -> Allocation:
        """Reallocate the population and preserve Adam state on untouched rows.

        Returns new-to-old indices for any external attachment metadata. Both
        children retain the fitted material. Their optimizer moments restart.
        """
        m = self.population
        if max_add < 0 or len(m) != len(self.trace):
            raise ValueError("invalid allocation budget or stale gradient trace")
        grad, var, seen, radius = self.trace.T
        alpha = m.logit.sigmoid()
        score = (grad + 0.45 * var.sqrt()) / (seen + 25.0) ** 0.65
        score = score * torch.where(m.seam, 1.8, 1.0)
        eligible = (seen > 1) & (grad > 1.0e-10) & (alpha > 0.04)
        keep = (
            ~((alpha < 0.0028) & (seen > 30) & (grad < 1.0e-14) & ~m.seam)
            if prune
            else torch.ones_like(eligible)
        )
        if not keep.any():
            raise ValueError("refusing to prune every Gaussian")
        count = min(max_add, int(eligible.sum()))
        chosen = torch.argsort(
            score.masked_fill(~eligible, -1), descending=True, stable=True
        )[:count]
        base = torch.where(keep)[0]
        joint = torch.cat((base, chosen))
        anchor = (keep.cumsum(0) - 1)[chosen]
        row = torch.arange(count, device=joint.device)
        old = {name: getattr(m, name) for name in m.fields}
        trained = {k: p[joint].clone() for k, p in old.items()}
        static = {k: getattr(m, k)[joint].clone() for k in m.site_buffers}
        # Principal tangent among the three material axes. A narrow fiber
        # can clone, but does not acquire a new procedurally generated shaft.
        local = quat_to_rotmat(m.q_local[chosen])
        lengths = local[:, :2, :].norm(dim=1) * m.log_scale[chosen].exp()
        large, axis = lengths.max(1)
        direction = unit(local[row, :2, axis])
        split = large > 0.20
        distance = (torch.where(split, 0.52, 0.22) * large).clamp_max(0.31)
        shift = torch.cat(
            (direction * distance[:, None], torch.zeros_like(distance[:, None])), 1
        )
        ratio = torch.where(split, 0.74, 0.96)
        mass = 1 - (1 - alpha[chosen].clamp(0.00001, 0.99999)) ** (0.5 / ratio)
        for sign, i in ((-1, anchor), (1, len(base) + row)):
            trained["offset"][i] += sign * shift
            static["initial_offset"][i] += sign * shift
            trained["log_scale"][i, axis] += ratio.log()
            trained["logit"][i] = torch.logit(mass.clamp(0.00001, 0.99999))

        # Validate optimizer layout before changing either object.
        reset = torch.zeros_like(joint, dtype=torch.bool)
        reset[anchor] = True
        reset[len(base) :] = True
        updates = [
            (m, name, *_remap(optimizer, before, trained[name], joint, reset))
            for name, before in old.items()
        ]
        if lips is not None:
            ids = torch.full_like(m.face, -1)
            ids[lips.site] = torch.arange(len(lips.site), device=ids.device)
            use = torch.where(ids[joint] >= 0)[0]
            source = ids[joint[use]]
            coeff = lips.coefficients
            updates.append(
                (
                    lips,
                    "coefficients",
                    *_remap(
                        optimizer, coeff, coeff[source].clone(), source, reset[use]
                    ),
                )
            )
            lips.site = use
            for key in ("opposite", "tri", "bary", "normal", "initial"):
                setattr(lips, key, getattr(lips, key)[source])
        for owner, name, before, after, refs, state in updates:
            setattr(owner, name, after)
            for group, i in refs:
                group["params"][i] = after
            if before in optimizer.state:
                optimizer.state.pop(before)
                optimizer.state[after] = state
        for name, value in static.items():
            setattr(m, name, value)
        m._bind()
        self.trace = m.rest.new_zeros(len(m), 4)
        return Allocation(
            joint, int(split.sum()), int((~split).sum()), len(keep) - len(base)
        )

# SPDX-License-Identifier: MIT
"""Bind a differential relief field to an existing moving chart.

Heights are material coordinates. A new metric at each pose converts their
differentials into the two tangent-frame slopes. The volume rendering and all
contact tests continue to use the original unmodified splats and mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree


@dataclass
class Differential:
    neighbors: torch.Tensor
    basis: torch.Tensor

    def gradient(self, height):
        if height.shape != (len(self.neighbors),):
            raise ValueError("expected one height per sample")
        return torch.einsum(
            "nk,nkj->nj", height[self.neighbors] - height[:, None], self.basis
        )


@dataclass
class Stencil:
    neighbors: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def build(cls, material, groups, *, width, neighbors=32):
        """Use a fixed intrinsic neighborhood even where surfaces touch.

        material is an N by D embedding. It can include positions on both
        a rest and a stretched reference sheet, plus signed distance to the
        crease. groups assigns integer chart labels such as separate upper
        and lower eyelids. No point consults samples from a different chart.
        """
        k = neighbors
        shape = tuple(material.shape)
        if (
            len(shape) != 2
            or len(material) == 0
            or shape[1] == 0
            or groups.shape != (len(material),)
        ):
            raise ValueError("empty or inconsistent material sample set")
        if not isinstance(k, int) or k < 2 or not np.isfinite(width) or width <= 0:
            raise ValueError("expected positive width and at least two neighbors")
        if material.dtype not in (torch.float32, torch.float64):
            raise ValueError("expected float or double material coordinates")
        if groups.dtype.is_floating_point or groups.is_complex():
            raise ValueError("expected integer chart labels")
        k = min(k, len(material))
        samples = material.detach().cpu().numpy() / width
        if not np.isfinite(samples).all():
            raise ValueError("non-finite material coordinates")
        layers = groups.detach().cpu().numpy()
        nn = np.broadcast_to(np.arange(len(samples))[:, None], (len(samples), k)).copy()
        wt = np.zeros(nn.shape)
        for layer in np.unique(layers):
            rows = np.flatnonzero(layers == layer)
            if len(rows) == 1:
                wt[rows, 0] = 1
                continue
            d, j = cKDTree(samples[rows]).query(
                samples[rows], min(len(rows), k), workers=2
            )
            nn[rows, : j.shape[1]] = rows[j]
            wt[rows, : j.shape[1]] = np.exp(-0.5 * d**2)
        return cls(
            torch.as_tensor(nn, device=material.device, dtype=torch.long),
            material.new_tensor(wt / np.maximum(wt.sum(1, keepdims=True), 1e-12)),
        )

    def differential(self, points, frames, *, regularization=0.02):
        """Weighted local affine fit with a relative slope prior.

        Uses both tangent columns of the current posed surface frame. It does
        not transfer coefficients across the arbitrary triangle tangent axes.
        """
        if points.shape != (len(self.neighbors), 3) or frames.shape != (
            len(points),
            3,
            3,
        ):
            raise ValueError("inconsistent points or frames")
        if not np.isfinite(regularization) or regularization < 0:
            raise ValueError("invalid slope prior")
        delta = points[self.neighbors] - points[:, None]
        xy = delta @ frames[:, :, :2]
        wt = xy * self.weight[..., None]
        cov = xy.transpose(1, 2) @ wt
        a = cov[:, 0, 0]
        b = cov[:, 1, 1]
        d = cov[:, 0, 1]
        rho = regularization * (a + b) + torch.finfo(points.dtype).eps
        a, b = a + rho, b + rho
        det = (a * b - d * d).clamp_min(torch.finfo(points.dtype).eps ** 2)
        inv = torch.stack((b, -d, -d, a), 1).view(-1, 2, 2) / det[:, None, None]
        return Differential(self.neighbors, wt @ inv)

    def smooth(self, x):
        if x.shape != (len(self.neighbors),):
            raise ValueError("invalid height array")
        return (x[self.neighbors] * self.weight).sum(1)

    def chord_energy(self, points):
        """Weighted mean squared edge length, invariant to rigid motion."""
        if points.shape != (len(self.neighbors), 3):
            raise ValueError("expected one position per sample")
        d = points[self.neighbors] - points[:, None]
        return (d.square().sum(2) * self.weight).sum(1)


def limited(gradient, *, limit=1.5):
    """Smoothly bound slope magnitude without rotating a crease."""
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("expected positive slope limit")
    return gradient / (1.0 + gradient.square().sum(-1, True) / limit**2).sqrt()


@dataclass
class Relief:
    """A fitted membrane and its local tensile allowance.

    Subtract slopes(points, frames) from the normal channel before bend().
    Points and heights must share units. A pose never changes pigmentation,
    coverage or surface contact.
    """

    stencil: Stencil
    height: torch.Tensor
    rest_energy: torch.Tensor
    allowance: torch.Tensor

    @classmethod
    def bind(cls, stencil, points, frames, height, *, minimum=0.09):
        """Estimate slack from the excess area of a height graph."""
        if not 0 < minimum < 1:
            raise ValueError("invalid relative strain allowance")
        if not torch.isfinite(height).all():
            raise ValueError("non-finite relief height")
        grad = stencil.differential(points, frames).gradient(height)
        excess = (1.0 + grad.square().sum(1)).sqrt() - 1.0
        slack = minimum + stencil.smooth(stencil.smooth(excess))
        return cls(stencil, height, stencil.chord_energy(points), slack)

    def strength(self, points):
        """Continuous strain relaxation with zero first derivative at rest.

        A material crease naturally becomes less steep as the metric stretches.
        Unresolved buckling also flattens as tension exceeds local slack.
        This is a constitutive approximation, independent of control values.
        """
        span = self.stencil.chord_energy(points)
        ratio = (span / self.rest_energy.clamp_min(1.0e-12)).sqrt()
        tensile = torch.relu(ratio - 1.0)
        factor = 1.0 / (1.0 + (tensile / self.allowance).square())
        return self.stencil.smooth(self.stencil.smooth(factor))

    def slopes(self, points, frames, *, limit=1.5):
        grad = self.stencil.differential(points, frames).gradient(self.height)
        return limited(grad, limit=limit) * self.strength(points)[:, None]


@torch.no_grad()
def lid_stencil(surface, *, width=0.46, neighbors=29):
    """Build one registered neighborhood graph in BoundSurface.margin order.

    Use the rest and full mechanical closure probes to distinguish neighboring
    tissues on a folded sheet. The rest geometry, albedo, and fitted height
    remain unchanged. No observed blink sequence or posed target is used.
    """
    from gaussian_head_actor.raw.surface_field import _distance

    rig = surface.rig
    rest = surface.rest
    ids = surface.margin
    span = float((rig.J_rest[2] - rig.J_rest[3]).norm()) / 60.0
    seeds = np.flatnonzero(rig.G["eyelid_thickness"])
    if not len(ids) or not len(seeds) or span <= 0 or not math.isfinite(span):
        raise ValueError("missing tarsal markers or invalid interocular span")
    from ..native import blink_sample

    closed = blink_sample(rig, 1.0, rest=rest)
    corners = surface.tri[ids]
    bary = surface.bary[ids]
    tri = corners.cpu().numpy()
    weights = bary.cpu().numpy()
    sign = np.where(rig.G["eye_sockets"], -1.0, 1.0)

    def sample(vertices):
        distance = _distance(vertices.cpu().numpy(), rig.F_np, seeds, seeds)[0]
        signed = ((sign * distance)[tri] * weights).sum(1) / span
        points = (vertices[corners] * bary[:, :, None]).sum(1) / span
        return points, rest.new_tensor(signed)[:, None]

    start, first = sample(rest)
    end, last = sample(closed)
    material = torch.cat((0.88 * start, 0.37 * end, 0.68 * first, 0.29 * last), 1)
    return Stencil.build(material, surface.part[ids], width=width, neighbors=neighbors)

"""Lip contact and local DC response derived from opposed material surfaces."""

from __future__ import annotations

import torch
from scipy.spatial import cKDTree
from torch import nn

from .independence import interpolate
from .wetting import dot, smooth


class LipSeal:
    """Calibrate paired pressure support once on the neutral cage in mm.

    Share displacement across contacting pairs, fading into mobile skin.
    Release continuously as the central opening grows. Never move teeth,
    tongue or a lip vertex in the stored rest shape.
    """

    def __init__(self, rest, groups, *, distance=1.45, release=(1.5, 3.25)):
        self.release = release
        self.rest = rest
        u = torch.where(groups["upper_lip"] > 0.5)[0]
        l = torch.where(groups["lower_lip"] > 0.5)[0]
        if not len(u) or not len(l) or release[1] <= release[0]:
            raise ValueError("missing lips or invalid release interval")
        gap = torch.cdist(rest[u], rest[l], compute_mode="donot_use_mm_for_euclid_dist")
        a, b = torch.where(gap < distance)
        if not len(a):
            raise ValueError("no neutral contact pairs")
        self.pairs = torch.stack((u[a], l[b]))
        centers = rest[self.pairs].mean(0)
        x = centers[:, 0]
        self.middle = (x - x.mean()).abs() <= 0.24 * (x.max() - x.min()).clamp_min(1.0)
        if not self.middle.any():
            raise ValueError("unsupported central lip contact")
        support = (
            (groups["skin"] > 0.25)
            & (groups["tongue"] < 0.01)
            & (groups["teeth"] < 0.01)
        )
        support &= (groups["upper_teeth_and_gums"] < 0.01) & (
            groups["lower_teeth_and_gums"] < 0.01
        )
        lo, hi = centers.amin(0) - 6.0, centers.amax(0) + 6.0
        self.ids = torch.where(support & (rest >= lo).all(1) & (rest <= hi).all(1))[0]
        delta = rest[self.ids, None] - centers[None]
        radius = delta.norm(dim=2).amin(1)
        self.weight = smooth((5.5 - radius) / 4.0)[:, None]
        self.mix = (-delta.square().sum(2) / (2 * 2.8**2)).softmax(1)

    def __call__(self, posed):
        delta = posed - self.rest
        pair = delta[self.pairs]
        aperture = (pair[1, self.middle, 1] - pair[0, self.middle, 1]).mean()
        low, high = self.release
        pressure = 1.0 - smooth((aperture - low) / (high - low))
        target = self.mix @ pair.mean(0)
        correction = (target - delta[self.ids]) * self.weight * pressure
        return posed.index_add(0, self.ids, correction)


class Vermilion(nn.Module):
    """Soft 3D opposition and normal tilt on lip sites, never opacity."""

    def __init__(self, rest, faces, face, bary, upper, lower, normal, key):
        super().__init__()
        weight = upper - lower
        attached = interpolate(weight[:, None], faces, face, bary)[:, 0]
        ids = torch.where(attached.abs() > 0.36)[0]
        if not len(ids):
            raise ValueError("missing lip sites")
        position = interpolate(rest, faces, face[ids], bary[ids])
        n = min(24, int((weight > 0.36).sum()), int((weight < -0.36).sum()))
        if not n:
            raise ValueError("missing opposition")
        table = torch.empty(len(ids), n, dtype=torch.long, device=rest.device)
        for is_upper in (False, True):
            use = torch.where((attached[ids] > 0) == is_upper)[0]
            opposite = torch.where((weight if not is_upper else -weight) > 0.36)[0]
            tree = cKDTree(rest[opposite].detach().cpu().numpy())
            _, nearest = tree.query(position[use].detach().cpu().numpy(), k=n)
            table[use] = opposite[
                torch.as_tensor(nearest, device=rest.device).reshape(-1, n)
            ]
        self.register_buffer("site", ids)
        self.register_buffer("opposite", table)
        self.register_buffer("tri", faces[face[ids]])
        self.register_buffer("bary", bary[ids])
        self.register_buffer("normal", interpolate(normal, faces, face[ids], bary[ids]))
        self.register_buffer("key", key)
        self.coefficients = nn.Parameter(rest.new_zeros(len(ids), 3))
        self.register_buffer("initial", self.proximity(rest))

    def proximity(self, v):
        x = (v[self.tri] * self.bary[:, :, None]).sum(1)
        d = (x[:, None] - v[self.opposite]).square().sum(2)
        nearest = (d * (-d / 0.092).softmax(1)).sum(1, keepdim=True)
        return torch.cat(
            (torch.exp(-nearest / (2 * 0.805**2)), torch.exp(-nearest / (2 * 3.08**2))),
            1,
        )

    def forward(self, vertices, rotation):
        moved = (rotation[self.site] @ self.normal[:, :, None]).squeeze(2)
        basis = torch.cat(
            (
                self.initial - self.proximity(vertices),
                dot(moved - self.normal, self.key),
            ),
            1,
        )
        return 0.11 * dot(basis, self.coefficients.tanh())

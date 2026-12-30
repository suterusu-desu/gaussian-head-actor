# SPDX-License-Identifier: MIT
"""Conservative barycentric exchange over one registered tissue sheet."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _ramp(t, a, b):
    x = ((t - a) / (b - a)).clamp(0, 1)
    return x.square() * (3 - 2 * x)


def _area(vertices, faces):
    a, b, c = vertices[faces].unbind(1)
    return torch.linalg.cross(b - a, c - a).norm(dim=1)


@dataclass(frozen=True)
class Quadrature:
    """Positive chart-local projection through shared barycentric nodes."""

    nodes: torch.Tensor
    bary: torch.Tensor
    area: torch.Tensor
    count: int

    def project(self, x, weight):
        w = (self.area * weight).reshape(-1, 1)
        packed = torch.cat([w * x, w], dim=1)
        values = x.new_zeros((self.count, packed.shape[1]))
        bary = self.bary[..., None]
        values.index_add_(
            0,
            self.nodes.flatten(),
            (bary * packed[:, None]).flatten(0, 1),
        )
        hits = values[:, -1:]
        average = values[:, :-1] / torch.where(hits > 0, hits, 1)
        return (bary * average[self.nodes]).sum(1)

    def exchange(self, x, fraction):
        """Sum(area * x) is invariant per chart, even with varying fractions.

        Each node redistributes precisely its incident mass. Applying the
        same fraction in the gather and return makes the transfer symmetric.
        """
        return torch.lerp(x, self.project(x, fraction), fraction[:, None])

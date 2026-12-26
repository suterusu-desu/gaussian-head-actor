# SPDX-License-Identifier: MIT
"""Bound diffuse corrections in the intrinsic chart of each eyelid.

A neutral fit can partially replace a missing scleral glint or a cast shadow
by a high-contrast mark on a moving lid. Reconstruct only the correction to
the actual registered surface color. An intrinsic neighborhood sees the same
tissue in both the rest and closure probes. The fitted field is static and
can be used by an unmodified material renderer in every pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .relief import Stencil, lid_stencil


def _distance(log_change, level, tint):
    # Direct and reflected radiance are additive in the photograph. An
    # intrinsically plausible diffuse correction changes chromaticity much
    # less than mean irradiance. Treat those directions separately.
    mean = log_change.mean(-1, keepdim=True)
    color = (log_change - mean).square().mean(-1, keepdim=True)
    return (mean / level).square() + color / (tint * tint)


@dataclass(frozen=True)
class LidPigment:
    """Camera-independent correction distances, in margin order."""

    index: torch.Tensor
    measured: torch.Tensor
    graph: Stencil

    @classmethod
    @torch.no_grad()
    def bind(cls, surface, *, width=0.71, neighbors=53):
        i = surface.margin
        graph = lid_stencil(surface, width=width, neighbors=neighbors)
        return cls(i, surface.seed[i], graph)

    @torch.no_grad()
    def estimate(self, pigment, *, level=0.56, tint=0.18):
        """Return a robust albedo and material-space confidence.

        pigment contains linear reflectances in self.index order. The logarithmic
        ratio preserves observed pores and lash color. Neighborhood averages
        test whether a local correction has surrounding support.
        """
        if not all(math.isfinite(v) and v > 0.0 for v in (level, tint)):
            raise ValueError("invalid log-contrast tolerance")
        if (
            pigment.shape != (len(self.index), 3)
            or self.measured.shape != pigment.shape
            or len(self.graph.neighbors) != len(pigment)
            or not pigment.is_floating_point()
            or not self.measured.is_floating_point()
            or not torch.isfinite(pigment).all()
            or not torch.isfinite(self.measured).all()
            or (pigment < 0.0).any()
            or (self.measured < 0.0).any()
        ):
            raise ValueError("expected finite nonnegative measured colors")
        # A relative floor avoids singular hue estimates in dark pigments.
        floor = 0.025 * self.measured.mean(-1, keepdim=True).clamp_min(1.0e-4)
        anchor = self.measured + floor
        shift = torch.log((pigment + floor) / anchor)
        prior = _distance(shift, 1.65 * level, 1.65 * tint)
        mass = (1.0 + prior).reciprocal()
        nb, weight = self.graph.neighbors, self.graph.weight

        def fit(confidence):
            w = weight[..., None] * confidence[nb]
            # A vanishing neighborhood reverts to the measured material.
            return (w * shift[nb]).sum(1) / (0.075 + w.sum(1))

        center = fit(mass)
        for _ in range(2):
            residual = _distance(shift - center, level, tint)
            center = fit(mass / (1.0 + residual))
        local = _distance(shift - center, level, tint)
        preserve = (1.0 + local.square() + prior.square()).reciprocal()
        target = anchor * torch.exp(torch.lerp(center, shift, preserve)) - floor
        return target.clamp(0.0, 0.95), preserve

    @torch.no_grad()
    def project(self, material, *, strength=1.0, normals=0.0):
        """Apply once after fitting, changing neither layout nor coverage."""
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in (strength, normals)):
            raise ValueError("invalid material confidence")
        index = self.index
        before = 0.95 * material.color[index].sigmoid()
        pigment, support = self.estimate(before)
        if strength:
            after = torch.lerp(before, pigment, strength)
            material.color[index] = torch.logit(
                (after / 0.95).clamp(1.0e-6, 1.0 - 1.0e-6)
            )
        if normals:
            material.normal[index] *= 1.0 - normals * (1.0 - support)
        return support

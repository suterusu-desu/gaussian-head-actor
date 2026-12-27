# SPDX-License-Identifier: MIT
"""A light-sweep constraint on attached material. Never an additional light."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gaussian_capture.relight.olat.reflectance import Reflectance, scale


@dataclass(frozen=True)
class Meter:
    """One detached target in the rest material frame per observed site.

    Missing observations, fibers and the two sides of internal contact
    boundaries have exactly zero weight. No measured colour is added at
    render time. The regularizer is discarded after estimation.
    """

    material: torch.Tensor
    direction: torch.Tensor
    albedo: torch.Tensor
    normal: torch.Tensor
    roughness: torch.Tensor
    specular: torch.Tensor
    report: dict

    @classmethod
    @torch.no_grad()
    def read(cls, path, surface, coating):
        registered = Reflectance.load(path)
        ids = torch.where(surface.thin)[0]

        def cpu(x):
            return x.detach().cpu().numpy()

        values = registered.sample(
            cpu(surface.rest), cpu(surface.tri[ids]), cpu(surface.bary[ids])
        )
        # Median-scale calibration on the registered surface. Do not let
        # lashes or other unresolved dark structures set absolute power.
        overlap = values.material_confidence * (1.0 - cpu(coating.brow[ids]))
        ratio = scale(cpu(coating.pigment[ids]), values.albedo, overlap)
        n = coating.reference[ids]

        def put(x):
            data = surface.rest.new_zeros((len(surface.tri), *x.shape[1:]))
            data[ids] = torch.as_tensor(x, dtype=data.dtype, device=data.device)
            return data

        axis = n.new_tensor(values.normals)
        attached = (n.mT @ axis[..., None]).squeeze(2)
        cosine = attached[:, 2]
        # A surface behind a fold or seen edge-on cannot replace the
        # measured tangent response on this side of the shell.
        trust = ((cosine - 0.86) / 0.13).clamp(0.0, 1.0)
        slope = attached[:, :2] / cosine[:, None].clamp_min(0.5)
        slope = slope / (slope.norm(dim=1, keepdim=True) / 0.15).clamp_min(1.0)
        diff = put(overlap * cpu(trust))
        if not (diff > 0).any():
            raise ValueError(
                "No aligned moving-light constraints on the attached shell"
            )
        geom = put(values.confidence * cpu(trust))
        with Path(path).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        return cls(
            diff,
            geom,
            put(np.clip(ratio * values.albedo, 0.001, 0.93)),
            put(slope),
            put(values.roughness),
            put(np.clip(ratio * values.specular, 0.0, 0.13)),
            {
                "sha256": sha,
                "power_scale": ratio,
                "normal_sites": int((geom > 0).sum()),
                "material_sites": int((diff > 0).sum()),
            },
        )

    @torch.no_grad()
    def initialize(self, coat):
        # Only a starting direction. A clipped log-ratio preserves pigment
        # gradients if the lamp metering encountered unmodelled bounce.
        i = self.material > 0.0
        step = ((self.albedo[i] + 0.005) / (coat.pigment[i] + 0.005)).log()
        base = coat.pigment[i] * torch.exp(
            0.55 * self.material[i, None] * step.clamp(-0.3, 0.3)
        )
        coat.color[i] = torch.logit((base / 0.95).clamp(1.0e-4, 0.9999))
        j = self.direction > 0.0
        coat.normal[j] = torch.lerp(
            coat.normal[j], self.normal[j], 0.5 * self.direction[j, None]
        )

    def error(self, index, channels):
        """Apply once per sampled site, separately from camera projection."""
        w = self.material[index]
        slope = self.direction[index]
        delta = ((channels.albedo + 0.015) / (self.albedo[index] + 0.015)).log()
        pigment = (delta.square() + 0.05**2).sqrt().mean(1) - 0.05
        response = (
            0.025 * pigment
            + 0.072 * (channels.roughness - self.roughness[index]).square()
            + 1.1 * (channels.specular - self.specular[index]).square()
        )
        angular = (channels.normal - self.normal[index]).square().sum(1)
        return (w * response + 0.068 * slope * angular).mean()

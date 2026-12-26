# SPDX-License-Identifier: MIT
"""Neutral observations. Material and registration fits share the exact train split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gaussian_capture.backing import PhotographicBacking
from gaussian_capture.sampling import angular_weights, draw_epoch
from gaussian_capture.visibility import observation_ids


def _frames(path, shape):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(frames, np.ndarray):
        frames.close()
        raise TypeError("Use one RGB .npy file in the calibrated view order")
    if frames.dtype != np.uint8 or frames.shape != shape:
        raise ValueError(f"Expected calibrated uint8 frames shaped {shape}")
    return frames


def training_takes(bundle, ids):
    """Contiguous clip IDs in training order, independent of unused takes."""
    all_takes = bundle.manifest.get("metadata", {}).get("take_ids")
    if all_takes is None:
        all_takes = np.zeros(bundle.num_views, dtype=int)
    if np.shape(all_takes) != (bundle.num_views,):
        raise ValueError("Expected a take id for each view")
    take = np.asarray(all_takes)[ids]
    names = list(dict.fromkeys(take.tolist()))
    return names, [names.index(i) for i in take], all_takes


class Photographs:
    """Two registered RGB stacks. All tensors and statistics omit reserved images."""

    def __init__(
        self, bundle, targets: Path, originals: Path, *, device, background=None
    ):
        width, height = bundle.resolution
        if width != height or width < 32:
            raise ValueError(
                "The actor renderer requires square views at least 32 pixels wide"
            )
        self.size = width
        shape = (bundle.num_views, height, width, 3)
        ids = observation_ids(bundle)
        self.ids = ids
        self.names, clips, takes = training_takes(bundle, ids)
        self.clips = dict(zip(ids, clips, strict=True))
        self.rows = {i: k for k, i in enumerate(ids)}
        x = _frames(targets, shape)[ids]
        self.backing = PhotographicBacking(
            _frames(originals, shape), shape, ids, device
        )
        self.raster = torch.as_tensor(x, device=device)
        self.w, self.k = [
            torch.as_tensor(np.array(a[ids]), device=device, dtype=torch.float32)
            for a in (bundle.W, bundle.K)
        ]
        if background is None:
            # A replacement plate is usually constant. Use the median of
            # per-frame corner medians so a clipped lock cannot shift black.
            bands = np.stack(
                [
                    x[:, i : i + 4, j : j + 4]
                    for i in (0, width - 4)
                    for j in (0, width - 4)
                ],
                1,
            )
            background = (
                np.median(np.median(bands.reshape(len(x), -1, 3), 1), 0) / 255.0
            )
        bg = np.asarray(background, dtype=np.float32)
        if bg.shape != (3,) or not np.isfinite(bg).all() or np.any((bg < 0) | (bg > 1)):
            raise ValueError("Expected a finite RGB background between zero and one")
        self.background = self.w.new_tensor(bg)
        if torch.any((self.backing.colors - self.background).norm(dim=-1) < 0.20):
            raise ValueError(
                "The replacement plate and native backing have too little contrast"
            )
        self.weights = angular_weights(bundle.W, ids, takes, crossing=0.2)

    def epoch(self, rng, *, balance=0.72):
        if not 0 <= balance <= 1:
            raise ValueError("Invalid balancing strength")
        probability = balance * self.weights + (1.0 - balance) / len(self.ids)
        return draw_epoch(self.ids, rng, probability if balance else None)

    def __getitem__(self, j):
        i = self.rows[j]
        return self.w[i], self.k[i], self.clips[j], self.raster[i].float() / 255.0

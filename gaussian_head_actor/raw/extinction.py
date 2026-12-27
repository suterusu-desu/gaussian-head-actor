# SPDX-License-Identifier: MIT
"""Calibrate the projected hair footprint on a finished neutral lighting archive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from gaussian_capture.bundle import read_bundle

from ..volumetric.relight.archive import load_fit, save_fit
from ..volumetric.relight.extinction import calibrate
from ..volumetric.relight.photographs import Photographs
from ..volumetric.relight.surface import BoundSurface
from .intrinsics import _refresh_fold


def fit_neutral_extinction(bundle, actor, material, *, targets, originals, out):
    """Reuse the original training split and write a new lighting archive."""
    if Path(out).suffix.lower() != ".npz" or Path(out).exists():
        raise ValueError("Specify a new .npz output file")
    capture = read_bundle(bundle)
    surface = BoundSurface.open(actor, capture)
    result = load_fit(material, surface)
    with np.load(material, allow_pickle=False) as source:
        report = json.loads(str(source["manifest"].item())).get("fit", {})
    if not isinstance(report, dict):
        raise TypeError("Invalid training record")
    photos = Photographs(capture, targets, originals, device=surface.device)
    if len(photos.names) != result.studio.takes or (
        "takes" in report and report["takes"] != photos.names
    ):
        raise ValueError("Expected the original training take order")
    result.extinction = calibrate(result, photos)
    report["extinction"] = {
        "views": len(photos.ids),
        "eligible": len(result.extinction.coefficients),
        "active": len(result.extinction.index),
    }
    _refresh_fold(result, photos, report)
    return save_fit(out, result, metadata=report)

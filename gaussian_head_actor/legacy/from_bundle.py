# SPDX-License-Identifier: MIT
"""Build a historical surface/1 binding with the retired fixed-radius sampler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from gaussian_capture.bundle import read_bundle

from ..raw.contour import Contour, TrainingViews
from ..raw.from_bundle import (
    ACTOR,
    _context,
    _load_rig,
    bind,
    carry_directions,
    observations,
    verify,
)
from ..volumetric.context import AssetContext, file_sha256
from .surface_field import sample


def from_bundle(
    bundle,
    head,
    *,
    model,
    groups,
    atlas,
    observed,
    out,
    density=4.0,
    seed=31,
    workers=4,
    envelope=False,
    contour_frames: np.ndarray | str | Path | None = None,
    socket_lining=False,
    short_back=False,
    surface_ears=False,
    ear_density=None,
    balance_cut=False,
):
    if balance_cut and not short_back:
        raise ValueError("--balance-cut requires --short-back")
    if surface_ears and not envelope:
        raise ValueError("--surface-ears requires --envelope")
    if short_back and (not envelope or contour_frames is None):
        raise ValueError("--short-back requires --envelope and --contour-frames")
    b = read_bundle(bundle)
    head, model, groups, out = [
        Path(path).resolve() for path in (head, model, groups, out)
    ]
    if contour_frames is not None:
        if not envelope:
            raise ValueError("A measured contour requires envelope sampling")
        if isinstance(contour_frames, (str, Path)):
            frames = np.load(contour_frames, allow_pickle=False, mmap_mode="r")
            if not isinstance(frames, np.ndarray):
                frames.close()
                raise TypeError("Expected a .npy array of calibrated frames")
            contour_frames = frames
    record = verify(b, head, model)
    if (out / "actor.json").exists() or (out / "field.npz").exists():
        raise FileExistsError("Choose an empty destination for the fitted actor")
    rgb, mass = observations(b, observed)
    ctx = AssetContext(
        gnm_model=model,
        vertex_groups_dir=groups,
        subject=head / "subject.npz",
        openxr_map=head / "controls.npz",
    )
    rig = _load_rig(ctx, head)
    surface = sample(
        rig, head, atlas, density, seed, envelope=envelope, ear_density=ear_density
    )
    contour = None
    if contour_frames is not None:
        contour = Contour(
            TrainingViews.from_bundle(b, contour_frames),
            head,
            Path(atlas),
            short_back=short_back,
            balance_cut=balance_cut,
        )
    field = bind(
        rig,
        b.splats,
        surface,
        rgb,
        mass,
        workers,
        envelope=envelope,
        contour=contour,
        socket_lining=socket_lining,
        surface_ears=surface_ears,
    )
    carry_directions(field, observed, b.num_splats)
    if not all(np.isfinite(v).all() for v in field.values()):
        raise ValueError("Nonfinite actor fields")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "field.npz").open("xb") as f:
        np.savez(f, **field)
    names, counts = np.unique(field["part"], return_counts=True)
    report = {
        "schema": ACTOR,
        "native_review": record["reviewed"],
        "source": record["source"],
        "hashes": {
            "subject": record["files"]["subject.npz"],
            "openxr_map": record["files"]["controls.npz"],
            "gnm_model": record["model"],
            "rest_field": file_sha256(out / "field.npz"),
        },
        "vertex_group_hashes": {
            p.name: file_sha256(p) for p in sorted(groups.glob("*.npz"))
        },
        "samples": len(field["part"]),
        "deforming": int(field["count"]),
        "materials": {str(i): int(n) for i, n in zip(names, counts, strict=True)},
    }
    if ear_density is not None:
        report["ear_density_per_mm2"] = float(ear_density)
    if surface_ears:
        report["ear_tissue"] = "envelope"
    if short_back:
        report["presentation"] = "short-back"
    if balance_cut:
        report["balance_cut"] = True
    if "socket_rows" in field:
        start, end = field["socket_rows"]
        report["posterior_lid_samples"] = int(end - start)
    with (out / "actor.json").open("x", encoding="utf-8") as f:
        json.dump(_context(model, groups, head, out) | report, f, indent=2)
    return report

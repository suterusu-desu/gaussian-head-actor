"""Unconstrained 3D Gaussian reconstruction in the calibrated neutral cameras."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from gaussian_capture import growth as _growth
from gaussian_capture.growth import GROWTH, grow_cloud

from ..volumetric.raster import ensure_gsplat
from ..volumetric.train.data import DEFAULT_NEUTRAL_CHECK
from ..volumetric.train.freespace import (
    train_freespace_3dgs,
    upgrade_freespace_sh3,
    usable_points,
)
from ..volumetric.train.losses import PLAIN
from .carve import carve, matte_coverage, seed

_grow = _growth._grow

BG = np.array([38, 41, 46], np.float32) / 255.0
SLACK = 3.0  # mm a splat may lie outside the visual hull. Loose strands wander this far between frames


def write_npz(path: Path, **data):
    """Commit a fitted stage only after validating and closing its archive."""
    for key, value in data.items():
        x = np.asarray(value)
        if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
            raise ValueError(f"Invalid array {key} for {path}")
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def read_scene(scene_file, neutral_file):
    with np.load(scene_file, allow_pickle=False) as data:
        W, K = data["W"].astype("f"), data["K"].astype("f")
        x = data["p" if "p" in data else "xyz"].astype("f")
        rgb = data["rgb"]
    # Copy-on-write permits tensor views without granting writes to the photographs.
    im = np.load(neutral_file, mmap_mode="c")
    n = len(im)
    if K.shape == (3, 3):
        K = np.tile(K, (n, 1, 1))
    if W.shape != (n, 4, 4) or K.shape != (n, 3, 3) or not n:
        raise ValueError("Expected W and K for every neutral camera")
    if im.shape != (n, 720, 720, 3) or im.dtype != np.uint8:
        raise ValueError("Expected 720px RGB uint8 neutral video frames")
    if x.ndim != 2 or x.shape[1] != 3 or rgb.shape != x.shape or len(x) < 5 or rgb.dtype != np.uint8:
        raise ValueError("Expected xyz in millimetres and matching uint8 RGB")
    if not all(np.isfinite(a).all() for a in (W, K, x)):
        raise ValueError("Non-finite calibration")
    return W, K, x, rgb, im


def read_takes(scene_file, count):
    """The take of every camera, from the letters that start its frame name."""
    with np.load(scene_file, allow_pickle=False) as data:
        names = data["names"] if "names" in data else [""] * count
    return np.array([re.match(r"\D*", str(name)).group() for name in names])


def reconstruct(W, K, points, colors, images, *, steps=4290, bg=0.802, holdout=DEFAULT_NEUTRAL_CHECK,
                outside=None, device="cuda"):
    """Retain the original field pipeline's schedule and rasterizer overrides."""
    return grow_cloud(
        W, K, points, colors, images, steps=steps, bg=bg, holdout=holdout,
        outside=outside, device=device, growth=GROWTH, rasterize=ensure_gsplat()[0],
    )


def run_cloud(ctx, scene, neutral, out, *, matte=None, steps=4290, fusion=10, sh=8, background=0.802,
              error_budget=40_000, refinement=PLAIN, hull=False):
    ensure_gsplat(ctx.gsplat_cuda_dir)
    W, K, x, rgb, frames = read_scene(scene, neutral)
    if not 0.5 <= background <= 1.0 or min(sh, fusion, steps) < 1:
        raise ValueError("Use a light backdrop, positive iteration counts and fresh output")
    if hull and not matte:
        raise ValueError("Carving the visual hull needs mattes")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hold = DEFAULT_NEUTRAL_CHECK
    if (out / "cloud.npz").exists():
        raise FileExistsError(out / "cloud.npz")
    targets = np.load(matte, mmap_mode="c") if matte else frames
    # The combined training array ends with both neutral orbits in camera order.
    if len(targets) == 1152 + len(frames):
        targets = targets[1152:]
    if targets.shape[:3] != frames.shape[:3] or targets.shape[3:] not in ((3,), (4,)) or targets.dtype != np.uint8:
        raise ValueError("Expected RGB or straight RGBA matte frames with neutral dimensions")
    outside = room = None
    if hull:
        room = int(usable_points(x)[1].sum())  # the same number of splats as without the hull
        ids = [i for i in range(len(W)) if i not in hold]
        coverage = matte_coverage(targets, frames, ids, BG)
        solid = carve(coverage, W[ids], K[ids], read_takes(scene, len(W))[ids])
        x, rgb = seed(solid, x, rgb, [frames[i] for i in ids], coverage, W[ids], K[ids])
        outside = lambda points: solid.distance(points) > SLACK
        del coverage
    first = reconstruct(W, K, x, rgb, frames, steps=steps, bg=background, holdout=hold, outside=outside)
    write_npz(out / "grown.npz", **first)
    print("Fusing additional views", flush=True)
    fit = train_freespace_3dgs(W, K, frames, x, rgb, init_cloud=first, holdout=hold, epochs=fusion,
                               bg_value=background, error_budget=error_budget, room=room, outside=outside)
    write_npz(out / "fused.npz", **fit)
    print("Fitting SH3", len(fit["x"]), flush=True)
    full = upgrade_freespace_sh3(fit, W, K, targets, bg_rgb=BG if matte else (background,) * 3,
                                  holdout=hold, epochs=sh, original_u8=frames if matte else None,
                                  refinement=refinement)
    write_npz(out / "cloud.npz", **full)
    print("Trained free SH3 field", len(full["x"]), flush=True)

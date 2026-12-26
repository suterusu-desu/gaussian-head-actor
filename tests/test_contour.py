# SPDX-License-Identifier: MIT
"""Calibrated cylinder, deliberately wrong crop and a reserved camera."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from gaussian_head_actor.raw.contour import TrainingViews, measure


def setup():
    width, height = 256, 192
    step = np.arange(80) * 2 * np.pi / 80
    circle = np.stack([22.0 * np.sin(step), 0.0 * step, -22.0 * np.cos(step)], 1)
    mesh = np.concatenate(
        [circle + np.array([0, y, 0]) for y in np.arange(-40, 16, 1.4)]
    )
    n = 12
    views = np.repeat(np.eye(4)[None], n, axis=0)
    k = np.repeat(
        np.array([[[720.0, 0, width / 2], [0, 720.0, height / 2], [0, 0, 1]]]),
        n,
        axis=0,
    )
    photos = []
    point = np.vstack([circle + [0, -50, 0], circle + [0, 2, 0]])
    for i, ang in enumerate(np.arange(n) * 2.0 * np.pi / n):
        co, si = np.cos(ang), np.sin(ang)
        views[i, :3, :3] = [[co, 0, si], [0, 1, 0], [-si, 0, co]]
        views[i, :3, 3] = [0, 8, 260]
        projected = point @ (k[i] @ views[i, :3, :3]).T + k[i] @ views[i, :3, 3]
        xy = projected[:, :2] / projected[:, 2:]
        image = Image.new("RGB", (width, height), (36, 38, 42))
        outline = xy[ConvexHull(xy).vertices]
        ImageDraw.Draw(image).polygon([tuple(v) for v in outline], fill=(200, 158, 127))
        photos.append(np.array(image))
    split = {"train": list(range(n - 1)), "heldout": [n - 1]}
    bundle = SimpleNamespace(
        W=views, K=k, resolution=(width, height), num_views=n, splits=split
    )
    return mesh, bundle, np.stack(photos)


def test_training_photographs_recover_a_single_physical_crop():
    mesh, bundle, photos = setup()
    views = TrainingViews.from_bundle(bundle, photos)

    def guess(x):
        return np.full(len(x), 6.0)

    y = measure(mesh, np.zeros(3), 35.0, guess, views)
    cut = mesh[:, 1] - y
    # The measured height moves toward the true cut, preserving the prior
    # where appearance and silhouette do not give a unique solution.
    assert np.mean(abs(cut - 2.0)) < 2.0
    assert np.all(cut < 5.0)
    # No sampling, calibration or normalization may use the reserved image.
    photos[-1] = 0
    bundle.W[-1] = np.nan
    repeat = measure(mesh, np.zeros(3), 35.0, guess, views)
    np.testing.assert_array_equal(y, repeat)


def test_invalid_splits_and_calibration():
    _mesh, bundle, photos = setup()
    with pytest.raises(ValueError, match="calibrated"):
        TrainingViews.from_bundle(bundle, photos[:5])
    with pytest.raises(ValueError, match="calibrated"):
        TrainingViews.from_bundle(bundle, photos.astype(float))
    bundle.splits["heldout"].append(3)
    with pytest.raises(ValueError, match="overlap"):
        TrainingViews.from_bundle(bundle, photos)
    bundle.splits["heldout"].pop()
    cam = TrainingViews.from_bundle(bundle, photos)
    bundle.W[1, 0, 0] = -1.4
    with pytest.raises(ValueError, match="rigid"):
        cam.selected()
    bundle.W[1] = np.eye(4)
    bundle.K[2, 0, 0] = -3
    with pytest.raises(ValueError, match="rigid"):
        cam.selected()


def test_unobserved_contour_fails_closed():
    mesh, bundle, photos = setup()
    views = TrainingViews.from_bundle(bundle, np.zeros_like(photos))
    with pytest.raises(ValueError, match="silhouette"):
        measure(mesh, np.zeros(3), 35.0, lambda x: np.full(len(x), 6.0), views)

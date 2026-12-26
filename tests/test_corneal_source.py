# SPDX-License-Identifier: MIT
"""Recover a single finite source through a posed, binocular rig."""

import math

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.relight.corneal_source import estimate_key
from gaussian_head_actor.volumetric.relight.ocular import (
    Globe,
    camera_samples,
    dot,
    finite_disk,
    transport,
    unit,
)
from gaussian_head_actor.volumetric.relight.render import encode


def _scene(frame, *, rgb8=False):
    target = torch.tensor([0.0, 0.0, 65.0], dtype=torch.float64)
    centers = target + target.new_tensor([[-7.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    marks = target.new_tensor(
        [[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, -6.0], [3.0, 0.0, -5.0]]
    )
    g = Globe.fit(centers[:, None] + marks, target.new_full((2, 1), 4.4))
    x = torch.arange(128)
    y = torch.arange(96)
    xx, yy = torch.meshgrid(x, y, indexing="xy")
    xy = torch.stack([xx, yy], -1).to(target) + 0.5
    k = target.new_tensor([[240.0, 0.0, 64.0], [0.0, 240.0, 48.0], [0.0, 0.0, 1.0]])
    axis = unit(target.new_tensor([0.25, -0.18, -1.0]))
    power = target.new_tensor([2.4, 2.0, 2.2])
    radius = target.new_tensor(0.24)
    rows = []
    for angle in [-30, -18, -9, 0, 9, 18, 30]:
        q = math.radians(angle)
        c, s = math.cos(q), math.sin(q)
        w = torch.eye(4, dtype=target.dtype)
        r = target.new_tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        w[:3, :3] = r
        w[:3, 3] = target - r @ target
        origin, view = camera_samples(xy, w, k)
        light = r.T @ axis if frame == "camera" else axis
        pixel = target.new_full((*xy.shape[:2], 3), 0.015)
        for side in range(2):
            hit = transport(g[side], origin, view)
            emission = finite_disk(dot(hit.specular, light), radius, 0.0006)
            pixel += power * emission * hit.fresnel * hit.corneal_weight
        image = encode(pixel).clamp(0, 1)
        if rgb8:
            rows.append(((image * 255).round().byte().numpy(), w.numpy(), k.numpy()))
        else:
            rows.append((image.float(), w.float(), k.float()))
    return g, rows, axis, power, radius


@pytest.mark.parametrize("frame", ["head", "camera"])
def test_independent_directional_power_and_frame(frame):
    g, rows, axis, power, radius = _scene(frame, rgb8=frame == "head")
    key = estimate_key(g, iter(rows))
    assert key and key.frame == frame
    assert key.views >= 5 and key.median_error_px < 0.4
    np.testing.assert_allclose(key.toward, axis, atol=0.025)
    np.testing.assert_allclose(key.radius, radius, atol=0.03)
    np.testing.assert_allclose(key.power, power, rtol=0.18)
    if frame == "camera":
        with pytest.raises(ValueError, match="needs a view"):
            key.lamp()
        w = rows[0][1]
        lamp = key.lamp(w)
        np.testing.assert_allclose(
            lamp.toward, axis.numpy() @ w[:3, :3].numpy(), atol=0.025
        )
    else:
        lamp = key.lamp()
        assert lamp.toward == key.toward
    assert lamp.power == key.power and lamp.radius == key.radius


def test_missing_or_obscured_reflections_have_no_default():
    g, rows, *_ = _scene("head")
    assert estimate_key(g, rows[:3]) is None
    assert estimate_key(g, ((image * 0, w, k) for image, w, k in rows)) is None
    shape = rows[0][0].shape[:2]
    assert estimate_key(g, ((*row, torch.zeros(shape)) for row in rows)) is None
    assert estimate_key(g, ((*row, torch.zeros(*shape, 2)) for row in rows)) is None


def test_native_inputs_must_match():
    g, rows, *_ = _scene("head")
    image, w, k = rows[0]
    with pytest.raises(ValueError, match="coverage"):
        estimate_key(g, [(image, w, k, image)])
    with pytest.raises(ValueError, match="pinhole"):
        estimate_key(g, [(image, w, k * 0)])
    with pytest.raises(ValueError, match="sRGB"):
        estimate_key(g, [(image + 2, w, k)])
    with pytest.raises(ValueError, match="source frame"):
        estimate_key(g, rows, frame="world")

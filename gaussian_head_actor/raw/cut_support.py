# SPDX-License-Identifier: MIT
"""Use negative space in registered views to trim the sides of an open bust.

The solver measures backing clearance in the training images. It moves
one boundary on the existing cervical surface and leaves the rig fixed.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
    median_filter,
)
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .contour import _polar, _project, _rim_points, _spline


def _ramp(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def _sample(vertices, faces, level, origin, angles):
    edge = _rim_points(vertices, faces, level)
    phi = _polar(edge, origin)[0]
    if np.diff(np.sort(np.r_[phi, phi.min() + 2 * np.pi])).max() > np.pi / 5:
        raise ValueError("Incomplete radial support on the bust")
    return np.column_stack(
        [np.interp(angles, phi, v, period=2 * np.pi) for v in edge.T]
    )


def _backing(frame, uv, margin):
    """Distance outside the photographed silhouette on a bounded sensor tile."""
    h, w = frame.shape[:2]
    lower = np.floor(uv.min(0) - margin).astype(int).clip(0)
    upper = np.minimum(np.ceil(uv.max(0) + margin).astype(int), [w, h])
    if np.any(upper <= lower):
        raise ValueError("Bust projects outside the sensor")
    crop = frame[lower[1] : upper[1], lower[0] : upper[0]]
    paper = frame[-4:, : min(16, w // 8)].reshape(-1, 3)
    rgb = np.median(paper, axis=0).astype("f4")
    fg = median_filter(
        (abs(crop - rgb).sum(-1) > 29).astype("u1"), size=3, mode="nearest"
    )
    if not fg.any():
        raise ValueError("Expected registered tissue at the open edge")
    if fg.all():
        return np.zeros(len(uv))
    d = gaussian_filter(distance_transform_edt(1 - fg), 1.0)
    return map_coordinates(d, (uv - lower)[:, ::-1].T, order=1, mode="nearest")


def _cost(views, ring, span, origin):
    # Balance angular density. A long dwell may improve an observation
    # but does not become a new direction.
    ids, w, k = views.selected(include_poles=True)
    axes = w[:, 2, :3]
    counts = cKDTree(axes).query_ball_point(axes, 0.09, return_length=True)
    weight = 1.0 / counts
    if weight.sum() < 6 or np.ptp(axes[:, 0]) < 1.0:
        raise ValueError("Insufficient distinct views for the bust silhouette")
    distinct = weight.sum()
    weight /= distinct
    ref = ring.shape[0] // 2
    shape = ring.shape[:2]
    cost = np.zeros(shape)
    hits = np.zeros(shape[1])
    h, width = views.frames.shape[1:3]
    for j, r, lens, p in zip(ids, w, k, weight, strict=True):
        u = _project(ring.reshape(-1, 3), (lens @ r[:3])[None])[0]
        depth = r[2, :3] @ origin + r[2, 3]
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError("Invalid pivot depth")
        size = lens[0, 0] * span / depth
        uv = np.clip(u, [0, 0], [width - 1, h - 1])
        if not np.array_equal(u.reshape(*shape, 2)[ref], uv.reshape(*shape, 2)[ref]):
            raise ValueError("Cropped reference bust")
        if not np.isfinite(size) or size <= 0:
            raise ValueError("Invalid projected pivot spacing")
        distance = _backing(views.frames[j], uv, max(5, round(0.25 * size)))
        distance += np.linalg.norm(u - uv, axis=1)
        excess = np.maximum(0, (distance.reshape(shape) - 1.25) / size)
        hits += p * (excess[ref] > 0.006)
        cost += p * np.minimum(excess, 0.2) ** 2
    # Suppress observations attributable to one poorly localized frame.
    return cost * _ramp((hits - 0.025) / 0.12) * _ramp(hits * distinct - 1.0)


def _withdraw(cost, steps, angles, knots):
    """Recover a smooth, low-rank, nonpositive change in surface distance."""
    y = _spline(angles, knots)
    d = np.eye(knots) - np.roll(np.eye(knots), 1, axis=0)
    lap = d.T @ d
    curve = CubicSpline(steps, cost, axis=0).c
    index = np.arange(len(angles))

    def loss(x):
        dy = y @ x
        i = np.searchsorted(steps, dy).clip(1, len(steps) - 1) - 1
        t = dy - steps[i]
        a, b, c, h = curve[:, i, index]
        value = ((a * t + b) * t + c) * t + h
        gradient = (3 * a * t + 2 * b) * t + c
        weight = 0.17 * len(angles) / knots
        reg = 0.065 * dy @ dy + weight * np.sum((lap @ x) ** 2)
        deriv = y.T @ (gradient + 0.13 * dy) + 2 * weight * lap @ (lap @ x)
        return value.sum() + reg, deriv

    opt = minimize(
        loss,
        np.zeros(knots),
        jac=True,
        method="L-BFGS-B",
        bounds=[(steps[0], 0.0)] * knots,
        options={"ftol": 1e-12},
    )
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError("Unable to resolve open-edge support")
    arc = np.arccos(np.cos(np.arange(knots) * 2 * np.pi / knots))
    # The front lip and the separate low-camera posterior constraint stay
    # authoritative. Limit recession at the two profile extremes.
    side = _ramp((arc - 0.44) / 0.58) * _ramp((2.36 - arc) / 0.48)
    cap = 0.085 * (1.0 - 0.65 * _ramp((arc - 1.14) / 0.49))
    return np.maximum(opt.x * side, -cap)


def balanced(vertices, faces, level, prior, origin, span, views, fits):
    """One stationary boundary shared by all cameras, lights and poses."""
    angles = np.linspace(-np.pi, np.pi, 300, endpoint=False)
    steps = np.linspace(-0.10, 0.10, 17)
    trace = np.stack(
        [_sample(vertices, faces, level - s * span, origin, angles) for s in steps]
    )
    cost = _cost(views, trace, span, origin)
    knots = 24
    coeff = _withdraw(cost, steps, angles, knots)
    phi = _polar(vertices, origin)[0]
    taper = _ramp(2.0 - abs(level) / (0.45 * span))
    shape = _spline(phi, knots)
    pull = taper * (shape @ coeff) * span
    proposal = level - pull
    if not fits(proposal):
        # A crossing triangle can enter the posterior arc as its edge
        # changes. Keep the back and a one-knot neighbourhood stationary
        # and recheck the full contour, including the moving endpoints.
        stop = 2 * np.pi / 3 - 2 * np.pi / knots
        proposal = level - pull * _ramp((stop - abs(phi)) / (np.pi / 6))
        if not fits(proposal):
            raise ValueError("Side trim lost the low-view clearance")
    # Return only area lost when shortening the back. Find the largest
    # continuous, central return consistent with all low witnesses.
    lift = (
        taper
        * (
            shape[:, knots // 2]
            + 0.13 * (shape[:, knots // 2 - 1] + shape[:, knots // 2 + 1])
        )
        * (0.095 * span)
    )

    def change(x):
        return np.maximum(proposal - lift * x, prior)

    if fits(change(1.0)):
        return change(1.0)
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2.0
        if fits(change(mid)):
            lo = mid
        else:
            hi = mid
    return change(lo)

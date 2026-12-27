# SPDX-License-Identifier: MIT
"""Measure a single open bust contour from a training orbit.

The silhouette and the exterior-to-underside colour transition are distinct
observations. The latter can sit well inside the former. A robust chart fit
adjusts positions only along the registered surface. No per-camera cuts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gaussian_capture.bundle import SplatBundle
from gaussian_capture.visibility import observation_ids
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
    median_filter,
)
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .neckline import _segments, metric_level, rows


@dataclass(frozen=True)
class TrainingViews:
    """Raw calibrated RGB against an even backing, in full bundle order.

    Cameras are OpenCV world-to-camera matrices in millimetres. Only the
    validated training split is read. Frames may be a memory-mapped array.
    """

    frames: np.ndarray
    W: np.ndarray
    K: np.ndarray
    train: np.ndarray

    @classmethod
    def from_bundle(cls, bundle: SplatBundle, frames: np.ndarray) -> TrainingViews:
        width, height = bundle.resolution
        if (
            frames.shape != (bundle.num_views, height, width, 3)
            or frames.dtype != np.uint8
        ):
            raise ValueError("Expected calibrated uint8 RGB frames in bundle order")
        return cls(frames, bundle.W, bundle.K, observation_ids(bundle))

    def selected(self, *, include_poles=False):
        w, k, ids = np.asarray(self.W), np.asarray(self.K), np.asarray(self.train)
        n = len(self.frames)
        if (
            self.frames.ndim != 4
            or self.frames.shape[-1] != 3
            or self.frames.dtype != np.uint8
            or min(self.frames.shape[1:3]) < 32
            or w.shape != (n, 4, 4)
            or k.shape != (n, 3, 3)
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(ids) < 3
            or ids.min() < 0
            or ids.max() >= n
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Invalid calibrated training sequence")
        ids = np.sort(ids)
        w, k = w[ids].astype(float), k[ids].astype(float)
        rotation = w[:, :3, :3]
        if (
            not np.isfinite(w).all()
            or not np.isfinite(k).all()
            or not np.allclose(w[:, 3], [0, 0, 0, 1], atol=1.0e-5)
            or not np.allclose(k[:, 2], [0, 0, 1], atol=1.0e-5)
            or not np.allclose(
                rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1.0e-3
            )
            or not np.allclose(np.linalg.det(rotation), 1.0, atol=1.0e-3)
            or np.any(k[:, 0, 0] <= 0)
            or np.any(k[:, 1, 1] <= 0)
        ):
            raise ValueError("Expected rigid cameras and positive focal lengths")
        if include_poles:
            return ids, w, k
        # Exclude angles from which the head occludes its own lower rim or
        # the neck is seen almost exactly along its axis.
        keep = (w[:, 2, 1] < 0.57) & (w[:, 2, 1] > -0.93)
        if keep.sum() < 3:
            raise ValueError("Too few training views of the open edge")
        return ids[keep], w[keep], k[keep]


def _basis(t, order=8):
    phase = t[:, None] * np.arange(1, order + 1)
    return np.column_stack([np.ones(len(t)), np.cos(phase), np.sin(phase)])


def _polar(vertices, origin):
    x, y, z = (vertices - origin).T
    radius = np.hypot(x, z)
    return np.arctan2(x, -z), y + 0.65 * radius, radius


def _chart(mesh, origin, span, t):
    angle, height, radius = _polar(mesh, origin)

    def features(p, h):
        return np.c_[np.sin(p) * span, np.cos(p) * span, h]

    if len(mesh) < 20:
        raise ValueError("Insufficient registered tissue")
    tree = cKDTree(features(angle, height))

    def position(y):
        dist, nn = tree.query(features(t, y), k=20)
        # Moving least squares on the shoulder, periodic in azimuth.
        around = ((angle[nn] - t[:, None] + np.pi) % (2 * np.pi) - np.pi) * span
        a = np.stack([around, height[nn] - y[:, None], np.ones_like(dist)], axis=2)
        m = a.transpose(0, 2, 1) / (1.0 + (dist[:, None, :] / (0.018 * span)) ** 2)
        h = m @ a
        h[:, 0, 0] += 1.0e-7
        h[:, 1, 1] += 1.0e-7
        r = np.linalg.solve(h, m @ radius[nn][:, :, None])[:, 2, 0]
        return origin + np.c_[np.sin(t) * r, y - 0.65 * r, -np.cos(t) * r]

    return position


def _project(x, projection):
    uv = x @ projection[:, :3, :3].transpose(0, 2, 1) + projection[:, None, :3, 3]
    if (uv[:, :, 2] <= 0.0).any():
        raise ValueError("Open edge lies behind a camera")
    return uv[:, :, :2] / uv[:, :, 2:] - 0.5


def _spline(angle, knots=36):
    """Nonnegative periodic cubic weights, with four local controls per angle."""
    t = np.asarray(angle)[:, None] - np.arange(knots) * (2 * np.pi / knots)
    r = abs((t + np.pi) % (2 * np.pi) - np.pi) * (knots / (2 * np.pi))
    return (np.maximum(2 - r, 0) ** 3 - 4 * np.maximum(1 - r, 0) ** 3) / 6


def _preserve(request, risk):
    """Project nonnegative strip withdrawals into per-camera area budgets.

    The rows of risk are projected foreground area per unit withdrawal,
    divided by the allowed loss. Relative entropy keeps unsupported controls
    exactly zero. Its dual has nonnegative camera pressures and an analytic
    gradient. The last rescaling enforces feasibility even at early stopping.
    """
    if (risk @ request <= 1).all():
        return request

    def dual(pressure):
        amount = request * np.exp(-risk.T @ pressure)
        return amount.sum() + pressure.sum(), 1.0 - risk @ amount

    result = minimize(
        dual,
        np.zeros(len(risk)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(risk),
    )
    amount = request * np.exp(-risk.T @ result.x)
    if not np.isfinite(amount).all():
        raise ValueError("Invalid photographic support projection")
    return amount / max(1.0, (risk @ amount).max())


@dataclass
class _Observation:
    """Training evidence local to the predicted contour, measured in pixels."""

    xy: np.ndarray
    slope: np.ndarray
    weight: np.ndarray
    distance: np.ndarray
    top_left: np.ndarray

    def query(self, xy):
        q = xy - self.top_left
        return map_coordinates(self.distance, q[:, ::-1].T, order=1, mode="nearest")

    def normal_distance(self, xy):
        dx = self.query(xy + [1.2, 0]) - self.query(xy - [1.2, 0])
        dy = self.query(xy + [0, 1.2]) - self.query(xy - [0, 1.2])
        return self.query(xy), np.c_[dx, dy] / 2.4


def _support(angle, span, rim, inside, observations, cameras, origin, mm, budget):
    """Withdraw a short strip where several photographs show clear backing.

    A lip measured against a darker lining does not have to be a silhouette.
    Conversely, a strip on *either* side projecting into known background
    cannot be supported by an opaque shell. Score the area swept out by the
    strip using the same fixed cameras as the lip fit. Inconsistent orbits
    must not turn one extreme view into a cut through visible material.
    """
    tangent = (np.roll(rim, -1, 1) - np.roll(rim, 1, 1)) * 0.5
    travel = (rim - inside) / (0.02 * span)
    signed = tangent[:, :, 0] * travel[:, :, 1] - tangent[:, :, 1] * travel[:, :, 0]
    valid = np.empty(signed.shape, bool)
    outer = np.empty_like(signed)
    inner = np.empty_like(signed)
    for i, obs in enumerate(observations):
        p, q = rim[i], inside[i]
        lo = obs.top_left + 1
        hi = obs.top_left + np.array(obs.distance.shape[::-1]) - 2
        valid[i] = ((p >= lo) & (p <= hi) & (q >= lo) & (q <= hi)).all(1)
        outer[i] = obs.query(p)
        inner[i] = obs.query(q)

    # Repeated photographs from one bearing count as one witness. Include
    # range to distinguish lenses with the same axis but different parallax.
    eye = -np.einsum("nij,ni->nj", cameras[:, :3, :3], cameras[:, :3, 3]) - origin
    radius = np.linalg.norm(eye, axis=1)
    if (radius <= 0).any():
        raise ValueError("A camera coincides with the trim origin")
    pose = np.c_[eye / radius[:, None], np.log(radius / np.median(radius))]
    weight = 1.0 / cKDTree(pose).query_ball_point(pose, 0.045, return_length=True)
    # Ignore the antialiasing fringe. A masked or out-of-frame measurement
    # supplies neither permission to cut nor an extrapolated distance.
    clear = np.clip((np.minimum(outer, inner) - 1.0) / 2.0, 0.0, 1.0)
    area = abs(signed) * valid
    votes = area * weight[:, None]
    # The distant return often lies well inside the foreground behind the
    # visible sheet. Do not treat such an overlap as an observed second lip.
    seen = np.where(signed >= 0, 1.0, np.clip(1 + outer * mm / (0.06 * span), 0, 1))
    support = (votes * seen).sum(0)
    spill = (votes * clear).sum(0) / np.maximum(support, 1e-8)
    witnesses = (weight[:, None] * valid * (clear > 0.5)).sum(0)
    pressure = np.where(witnesses >= 1.5, np.clip((spill - 0.125) / 0.375, 0, 1), 0)
    basis = _spline(angle)
    request = 0.045 * span * (basis.T @ pressure) / basis.sum(0)
    # Bound the first-order loss of supported area separately in each
    # camera. Multiply the allowed strip width by half the projected
    # perimeter, in that camera's pixel units.
    length = np.linalg.norm(tangent, axis=-1)
    allowance = 0.5 * budget * span * (length * valid / mm).sum(1)
    loss = (area * seen * (1.0 - clear)) @ basis
    return _preserve(request, loss / np.maximum(allowance[:, None], 1e-8))


def _observe(frame, xy, facing, span, mm):
    height, width = frame.shape[:2]
    v0 = np.rint(xy).astype(int)
    radius = max(3, round(0.35 * span / np.median(mm)))
    lo = np.maximum([0, 0], v0.min(0) - radius - 8)
    hi = np.minimum([width, height], v0.max(0) + radius + 9)
    if min(hi - lo) < 8:
        raise ValueError("Training frame misses the entire bust edge")
    patch = frame[lo[1] : hi[1], lo[0] : hi[0]].astype("f4") / 255.0
    # The visible silhouette includes both the exterior and any dark lining.
    bg = np.median(frame[-3:, :9].reshape(-1, 3), axis=0) / 255.0
    mask = median_filter((abs(patch - bg).sum(-1) > 0.09), size=3)
    if not mask.any() or mask.all():
        raise ValueError("No silhouette against a uniform backing")
    dist = distance_transform_edt(~mask) - distance_transform_edt(mask) + mask - 0.5
    # A separate image gradient detects the near lip where the image goes
    # from outside skin to a darker underside, even away from background.
    gray = patch @ np.array([0.56, 0.34, 0.10], dtype="f4")
    gx = -gaussian_filter(gray, 0.95, order=(0, 1))
    gy = -gaussian_filter(gray, 0.95, order=(1, 0))
    xx, yy = (v0 - lo).T
    high, wide = gray.shape
    valid = (facing > 0.19) & (xx > 5) & (xx < wide - 5) & (yy > 5) & (yy < high - 5)
    xx = xx.clip(0, wide - 1)
    shift = np.arange(-radius, radius + 1)
    scan = (yy[:, None] + shift).clip(0, high - 1)
    du = gx[scan, xx[:, None]]
    dv = gy[scan, xx[:, None]]
    strength = dv + 0.36 * np.minimum(abs(du), 2 * np.maximum(0.0, dv))
    local = strength / np.hypot(1.0, shift * mm[:, None] / (0.085 * span))
    score = local * ((scan >= 2) & (scan < high - 2))
    idx = np.arange(len(xx))
    j = score.argmax(1)
    y = scan[idx, j]
    slope = -np.clip(gx[y, xx] / np.maximum(0.015, gy[y, xx]), -2.0, 2.0)
    delta = (y[:, None] + np.arange(-2, 3)).clip(0, high - 1)
    intensity = np.maximum(gy[delta, xx[:, None]], 0)
    center = (delta * intensity).sum(1) / np.maximum(0.001, intensity.sum(1))
    weight = np.clip((strength[idx, j] - 0.018) / 0.074, 0.0, 1.0) * np.clip(
        (facing - 0.19) / 0.42, 0.0, 1.0
    )
    return _Observation(
        np.c_[xx, center] + lo, slope, weight * valid, dist.astype("f4"), lo
    )


def measure(
    vertices: np.ndarray,
    origin: np.ndarray,
    span: float,
    limit: Callable[[np.ndarray], np.ndarray],
    views: TrainingViews,
    *,
    support_budget: float = 0.0,
) -> np.ndarray:
    """Fit a signed vertex coordinate. Keep the nonpositive side of its zero.

    Positive ``support_budget`` enables a second inward-only pass where
    independent cameras see backing through the proposed rim. The budget
    is the equivalent mean strip width as a fraction of ``span``, e.g.
    0.01 for 1%. It bounds a first-order projected area estimate per
    camera. Disagreeing orbits can still have visible silhouette errors.
    Zero retains the original joint lip and silhouette fit.
    """
    if not np.isfinite(support_budget) or not 0 <= support_budget <= 1:
        raise ValueError("Expected a support budget in [0, 1]")
    v = np.asarray(vertices, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or origin.shape != (3,)
        or span <= 0
        or not np.isfinite(span)
        or not np.isfinite(v).all()
        or not np.isfinite(origin).all()
    ):
        raise ValueError("Invalid registered surface")
    ids, w, k = views.selected()
    projection = k @ w[:, :3]
    look = w[:, 2, :3]
    t = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    radial = np.c_[np.sin(t), np.zeros(len(t)), -np.cos(t)]
    design = _basis(t)
    initial = limit(origin + span * radial) - origin[1] + 0.65 * span
    if initial.shape != (len(t),) or not np.isfinite(initial).all():
        raise ValueError("Invalid initial crop")
    position = _chart(v[v[:, 1] > origin[1] - 0.8 * span], origin, span, t)
    # Sample the seed where the surface actually lies, even for a purely
    # height-based initial cut on a cylindrical neck.
    probe = position(initial)
    initial = limit(probe) - origin[1] + 0.65 * _polar(probe, origin)[2]
    if initial.shape != (len(t),) or not np.isfinite(initial).all():
        raise ValueError("Invalid height on the measured surface")
    start = np.linalg.lstsq(design, initial, rcond=None)[0]
    start_x = position(initial)
    facing = -look @ radial.T
    mm = (look @ start_x.T + w[:, 2, 3, None]) / k[:, 0, 0, None]
    xy = _project(start_x, projection)
    obs = [
        _observe(views.frames[i], uv, cos, span, scale)
        for i, uv, cos, scale in zip(ids, xy, facing, mm, strict=True)
    ]
    target = np.stack([m.xy for m in obs])
    slope = np.stack([m.slope for m in obs])
    edge_weight = np.stack([m.weight for m in obs])
    if np.count_nonzero(edge_weight.sum(axis=0) > 0) < len(t) // 3:
        raise ValueError("Insufficient measured exterior edge coverage")

    def error(u):
        z = u - target
        return (z[:, :, 1] - z[:, :, 0] * slope) * mm / np.hypot(1.0, slope)

    # Avoid making long stationary holds count as many distinct cameras.
    motion = np.linalg.norm(np.gradient(look, axis=0), axis=1)
    pitched = np.abs(look[:, 1])
    camera = (0.36 + 0.64 * np.clip(motion / 0.03, 0, 1.3)) * np.where(
        pitched > 0.025, 2.1, 1.0
    )
    edge_weight *= np.maximum(0.18, np.sqrt(np.maximum(facing, 0.0)))
    edge_weight *= np.where(pitched[:, None] > 0.66, 0.25, 1.0)
    freq = np.r_[0, np.tile(np.arange(1, 9), 2)] / 8
    penalty = (0.002 + 0.019 * freq**4) * len(t)
    beta = start.copy()
    for _ in range(12):
        z = design @ beta
        uv = _project(position(z), projection)
        shift = (
            _project(position(z + 0.10), projection)
            - _project(position(z - 0.10), projection)
        ) / 0.20
        d0 = error(uv)
        a0 = (shift[:, :, 1] - shift[:, :, 0] * slope) * mm / np.hypot(1.0, slope)
        vals, grad = zip(
            *(m.normal_distance(p) for m, p in zip(obs, uv, strict=True)), strict=True
        )
        grad = np.stack(grad)
        d1 = np.stack(vals) * mm
        a1 = (shift * grad).sum(-1) * mm
        tangent = (np.roll(uv, -1, 1) - np.roll(uv, 1, 1)) * 0.5
        length = np.linalg.norm(tangent, axis=-1)
        cosine = (tangent * grad).sum(-1) / np.maximum(
            length * np.linalg.norm(grad, axis=-1), 1.0e-3
        )
        # Suppress self-occluded edges, in particular the hidden far rim.
        inset = np.maximum(0.0, -d1 - 0.01 * span)
        support = 0.60 * np.minimum(length, 3.0) * np.exp(-0.5 * (cosine / 0.54) ** 2)
        support /= 1.0 + (inset / (0.083 * span)) ** 4
        support *= np.where(facing > 0.0, 1.0, np.where(d1 > 0.0, 0.72, 0.48))
        support *= np.where((facing < 0.0) & (pitched[:, None] > 0.41), 0.03, 1.0)
        support *= np.clip((a1 + 0.1) / 0.85, 0.0, 1.0)
        # Lateral support extrema receive an explicit silhouette constraint.
        for sign in (-1.0, 1.0):
            i = np.arange(len(ids))
            j = (sign * uv[:, :, 0]).argmax(axis=1)
            support[i, j] += 11.0 * (
                (sign * grad[i, j, 0] > 0.36) & (d1[i, j] > -0.23 * span)
            )
        height, width = views.frames.shape[1:3]
        support *= ((uv > 1.0) & (uv < np.array([width, height]) - 2)).all(2)
        weights = np.vstack([edge_weight, support * 1.50]) * np.tile(
            camera[:, None], (2, 1)
        )
        residual = np.vstack([d0, d1])
        jac = np.vstack([a0, a1])
        weights /= np.maximum(1.0, weights.sum(0))
        weights /= np.hypot(1.0, residual / (0.038 * span))
        h = design.T @ ((weights * jac**2).sum(0)[:, None] * design)
        rhs = -design.T @ (weights * jac * residual).sum(0)
        beta += 0.66 * np.linalg.solve(
            h + np.diag(penalty), rhs + penalty * (start - beta)
        )

    # When the camera orbits disagree, retain more measured cloud support
    # around the shoulder tips. At the rear use only bounded evidence from
    # below, because an unconstrained fit can collapse the neck in depth.
    def transition(lo, hi):
        a = np.clip((abs(t) - np.deg2rad(lo)) / np.deg2rad(hi - lo), 0.0, 1.0)
        return a * a * (3.0 - 2.0 * a)

    front = 1.0 - transition(46, 74)
    rear = transition(112, 142)
    blend = 0.4 * front + 0.45 * (1.0 - rear - front)
    lower = look[:, 1] < -0.41
    pull = 0.0
    if lower.sum() >= 3:
        excess = np.median(d1[lower][:, rear > 0.95])
        pull = np.clip(0.2 * excess, 0.0, 0.022 * span)
    smooth = initial + (1.0 - blend) * (design @ beta - initial) - pull * rear
    coeff = np.linalg.lstsq(_basis(t, 16), smooth, rcond=None)[0]
    phi, u, _ = _polar(v, origin)
    level = u - _basis(phi, 16) @ coeff
    if support_budget == 0:
        return level
    nominal = _basis(t, 16) @ coeff
    rim = _project(position(nominal), projection)
    inside = _project(position(nominal - 0.02 * span), projection)
    trim = _support(t, span, rim, inside, obs, w, origin, mm, support_budget)
    # Local to the cut and its tangent rows. Leave distant landmarks
    # unchanged, including the polar singularity near the axis of the rig.
    band = np.clip(2.0 - abs(level) / (0.4 * span), 0.0, 1.0)
    return level + band * (_spline(phi) @ trim)


def _low_profiles(views):
    # Include the steep cameras excluded from the lip fit. The face must be
    # above the bust in the image and the camera on its front side.
    ids, w, k = views.selected(include_poles=True)
    x, y, z = w[:, 2, :3].T
    low = (y < -0.4) & (z > abs(x)) & (w[:, 1, 1] > 0) & (abs(w[:, 0, 1]) < 0.2)
    bearings = w[low, 2, :3]
    counts = cKDTree(bearings).query_ball_point(bearings, 0.04, return_length=True)
    if (1.0 / counts).sum() < 2.5 or np.linalg.norm(np.ptp(bearings, axis=0)) < 0.1:
        raise ValueError("Short back requires distinct, upright low frontal views")
    profiles = []
    for i in ids[low]:
        frame = views.frames[i]
        h, width = frame.shape[:2]
        corners = frame[-4:, : min(16, width // 8)].reshape(-1, 3)
        background = np.median(corners, axis=0).astype("f4")
        mask = abs(frame - background).sum(-1) > 29
        bottom = np.where(mask.any(0), h - 1 - mask[::-1].argmax(0), -1)
        profiles.append(median_filter(bottom, size=3, mode="nearest"))
    return k[low] @ w[low, :3], np.stack(profiles), counts


def _rim_points(vertices, faces, level):
    # The extrema need not be at the midpoints of the intersected edges.
    ids, ends = _segments(faces, level)
    p, q = (ends @ vertices[faces[ids]]).transpose(1, 0, 2)
    return np.vstack([p + t * (q - p) for t in (0, 0.25, 0.5, 0.75)])


def _short_back(vertices, faces, prior, origin, span, views, *, balance=False):
    """Fit one oblique plane at bind time, preserving the front neckline.

    This is a presentation choice. When sweeps disagree it can expose more
    of the inward surface in a rear photograph. No camera enters posing.
    """
    projection, bottom, counts = _low_profiles(views)
    height = views.frames.shape[1]

    def pressure(edge):
        theta, _, _ = _polar(edge, origin)
        back = (edge[:, 2] - origin[2] > 0.46 * span) & (np.cos(theta) < -0.5)
        if not back.any():
            raise ValueError("Missing posterior bust edge")
        u, v = _project(edge[back], projection).transpose(2, 0, 1)
        if u.min() < 1 or u.max() >= bottom.shape[1] - 2:
            raise ValueError("Posterior edge outside the calibrated image")
        i = np.arange(len(bottom))[:, None]
        j = u.astype(np.int64)
        a, b = bottom[i, j], bottom[i, j + 1]
        if np.minimum(a, b).min() < 1 or np.maximum(a, b).max() >= height - 1:
            raise ValueError("Missing lower silhouette or cropped backing")
        return (v - (a + (u - j) * (b - a))).max(axis=1)

    rim = _rim_points(vertices, faces, prior)
    if np.sum((pressure(rim) > 1) / counts) < 1.5:
        return prior

    # A fixed rise per unit of posterior depth gives the cut a consistent
    # style. Only its distance is fitted. The lower bound leaves the near
    # lip untouched even within the smooth join between the two cuts.
    n = np.array([0.0, 1.0, 1.45])
    n /= np.linalg.norm(n)
    front = rim[:, 2] < origin[2] - 0.24 * span
    if not front.any():
        raise ValueError("Missing anterior bust edge")
    blend = 0.06 * span
    lo = float(np.max(rim[front] @ n)) + blend
    hi = float(np.max(rim @ n)) + blend
    height_field = vertices @ n

    def cut(distance):
        plane = metric_level(vertices, faces, height_field - distance)
        joint = np.maximum(blend - abs(prior - plane), 0)
        level = np.maximum(prior, plane) + joint**2 / (4 * blend)
        # Keep distant chart coordinates exactly, including protected tissue.
        fade = np.clip((plane + 0.35 * span) / (0.1 * span), 0.0, 1.0)
        return prior + fade**2 * (3 - 2 * fade) * (level - prior)

    def fits(candidate):
        return np.max(pressure(_rim_points(vertices, faces, candidate))) <= -1

    chosen = cut(lo)
    if not fits(chosen):
        raise ValueError("Cannot shorten the back without cutting the front")
    # Keep the outermost tested plane leaving one pixel for antialiasing.
    for _ in range(16):
        mid = (lo + hi) / 2
        proposal = cut(mid)
        if fits(proposal):
            chosen, lo = proposal, mid
        else:
            hi = mid
    if balance:
        from .cut_support import balanced

        chosen = balanced(vertices, faces, chosen, prior, origin, span, views, fits)
    return chosen


@dataclass(frozen=True)
class Contour:
    """Optional measured trim for bind. No changes to the fitted rig."""

    views: TrainingViews
    head: Path
    atlas: Path
    support_budget: float = 0.0
    short_back: bool = False
    balance_cut: bool = False

    def attach(self, rig, surface, limit):
        from ..volumetric.base_rig import PART_NECK
        from .surface_field import project

        vertices, faces = rig.V_rest_np, rig.F_np
        origin = rig.J_rest_np[0]
        span = float(np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3]))
        coordinate = measure(
            vertices,
            origin,
            span,
            limit,
            self.views,
            support_budget=self.support_budget,
        )
        level = metric_level(vertices, faces, coordinate)
        if self.balance_cut and not self.short_back:
            raise ValueError("A balanced cut requires a short back")
        if self.short_back:
            level = _short_back(
                vertices, faces, level, origin, span, self.views, balance=self.balance_cut
            )
        phi = (level[faces[surface["face"]]] * surface["bary"]).sum(axis=1)
        retain = phi < -8.0
        if not np.all(surface["part"][~retain] == PART_NECK):
            raise ValueError("The measured contour touches protected tissue")
        face, bary, tangent, scales, _ = rows(vertices, faces, level)
        triangles = faces[face]
        if (
            not rig.G["skin_exterior"][triangles].all()
            or np.any(rig.W_lbs_np[0][triangles].mean(1) <= 0.015)
            or rig.G["ears"][triangles].any()
        ):
            raise ValueError("Contour samples escape the cervical surface")
        ring = project(
            rig,
            self.head,
            self.atlas,
            face,
            bary,
            np.zeros(len(face), "i4"),
            scales,
            np.full(len(face), 0.91, "f4"),
            np.full(len(face), PART_NECK, "i4"),
            tangent=tangent,
        )
        pieces = {
            k: np.concatenate([value[retain], ring[k].astype(value.dtype, copy=False)])
            for k, value in surface.items()
        }
        start = int(retain.sum())
        return pieces, {
            "neck_level": level.astype("f4"),
            "neck_rows": np.array([start, start + len(face)]),
        }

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
from scipy.spatial import cKDTree

from .neckline import metric_level, rows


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

    def selected(self):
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


@dataclass
class _Observation:
    """Training evidence local to the predicted contour, measured in pixels."""

    xy: np.ndarray
    slope: np.ndarray
    weight: np.ndarray
    distance: np.ndarray
    top_left: np.ndarray

    def normal_distance(self, xy):
        def query(pos):
            q = pos - self.top_left
            return map_coordinates(self.distance, q[:, ::-1].T, order=1, mode="nearest")

        dx = query(xy + [1.2, 0]) - query(xy - [1.2, 0])
        dy = query(xy + [0, 1.2]) - query(xy - [0, 1.2])
        return query(xy), np.c_[dx, dy] / 2.4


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
) -> np.ndarray:
    """Fit a signed vertex coordinate. Keep the nonpositive side of its zero."""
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
    return u - _basis(phi, 16) @ coeff


@dataclass(frozen=True)
class Contour:
    """Optional measured trim for bind. No changes to the fitted rig."""

    views: TrainingViews
    head: Path
    atlas: Path

    def attach(self, rig, surface, limit):
        from ..volumetric.base_rig import PART_NECK
        from .surface_field import project

        vertices, faces = rig.V_rest_np, rig.F_np
        origin = rig.J_rest_np[0]
        span = float(np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3]))
        level = metric_level(
            vertices, faces, measure(vertices, origin, span, limit, self.views)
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

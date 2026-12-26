# SPDX-License-Identifier: MIT
"""An open bust edge shared by rig-bound tissue and a moving occluder.

Values below zero are inside the retained material. Interpolate the same
scalar on the same triangle for the surface, the thin edge rows and shadows.
A sloped cut stays single-valued when the neck turns out onto a shoulder.
No closing plane is constructed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _validate(faces, level):
    f = np.asarray(faces)
    y = np.asarray(level)
    if (
        f.ndim != 2
        or f.shape[1:] != (3,)
        or f.dtype.kind not in "iu"
        or not len(f)
        or y.ndim != 1
        or f.min() < 0
        or f.max() >= len(y)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid triangle or trim coordinate")
    return f.astype(np.int64, copy=False), y.astype(np.float64, copy=False)


def metric_level(vertices, faces, limit):
    """Normalize a per-vertex height excess to approximate surface millimeters.

    The gradient on each triangle is obtained from its inverse first
    fundamental form. Average its magnitude by area to avoid a different
    crossing on the two sides of an edge.
    """
    f, y = _validate(faces, limit)
    v = np.asarray(vertices, dtype=np.float64)
    if v.shape != (len(y), 3) or not np.isfinite(v).all():
        raise ValueError("Invalid trim mesh")
    a, b, c = v[f].transpose(1, 0, 2)
    e, g = b - a, c - a
    vals = y[f]
    area = np.linalg.norm(np.cross(e, g), axis=1)
    norm = np.linalg.norm(
        (vals[:, 1:2] - vals[:, :1]) * g - (vals[:, 2:] - vals[:, :1]) * e, axis=1
    )

    def total(values):
        return np.bincount(f.ravel(), weights=np.repeat(values, 3), minlength=len(y))

    magnitude = total(norm) / np.maximum(total(area), 1.0e-12)
    return y / np.maximum(magnitude, 0.35)


@dataclass(frozen=True)
class Trim:
    """References to posed rig vertices, evaluated after every deformation."""

    triangles: np.ndarray
    edges: np.ndarray
    fraction: np.ndarray

    def positions(self, posed):
        a, b = posed[self.edges[:, 0]], posed[self.edges[:, 1]]
        return a + (b - a) * self.fraction[:, None]

    def tensors(self, reference):
        """Upload constant topology once. Keep per-pose interpolation differentiable."""
        import torch

        return Trim(
            torch.as_tensor(self.triangles, device=reference.device, dtype=torch.long),
            torch.as_tensor(self.edges, device=reference.device, dtype=torch.long),
            torch.as_tensor(
                self.fraction, device=reference.device, dtype=reference.dtype
            ),
        )


def clip(faces, level):
    """Clip winding-preserving triangles without manufacturing an underside.

    Original indices refer to the full rig. Additional triangle indices
    address the intersection positions returned by Trim.positions.
    """
    faces, level = _validate(faces, level)
    values = level[faces]
    crossing = (values.min(1) < 0) & (values.max(1) >= 0)
    retain = faces[(values < 0).all(1)]
    extra = []
    edges = {}
    weight = []
    for f in faces[crossing]:
        polygon = []
        for a, b in zip(f, np.roll(f, -1), strict=True):
            if level[a] < 0:
                polygon.append(a)
            if (level[a] < 0) != (level[b] < 0):
                i, j = sorted([a, b])
                if level[i] == 0 or level[j] == 0:
                    polygon.append(i if level[i] == 0 else j)
                    continue
                if (i, j) not in edges:
                    edges[(i, j)] = len(level) + len(edges)
                    weight.append(level[i] / (level[i] - level[j]))
                polygon.append(edges[(i, j)])
        v = list(dict.fromkeys(polygon))
        extra.extend([[v[0], v[s], v[s + 1]] for s in range(1, len(v) - 1)])
    faces = np.concatenate(
        [retain, np.asarray(extra, dtype=faces.dtype).reshape(-1, 3)]
    )
    return Trim(
        faces,
        np.asarray(list(edges), dtype=np.int64).reshape(-1, 2),
        np.asarray(weight),
    )


def _segments(faces, level):
    """Order triangle-plane intersections around a single manifold loop."""
    y = level[faces]
    ids = np.flatnonzero((y.min(1) < 0) & (y.max(1) >= 0))
    if not len(ids):
        raise ValueError("No trim on this mesh")
    z = y[ids]
    i, j = np.where((z < 0) != (np.roll(z, -1, axis=1) < 0))
    u = z[i, j] / (z[i, j] - z[i, (j + 1) % 3])
    edge = np.zeros((len(u), 3))
    edge[np.arange(len(j)), j] = 1.0 - u
    edge[np.arange(len(j)), (j + 1) % 3] = u
    ends = edge.reshape(-1, 2, 3)
    flip = z[i, j].reshape(-1, 2)[:, 0] >= 0
    ends[flip] = ends[flip, ::-1]
    corners = faces[ids]
    pairs = np.stack([corners[i, j], corners[i, (j + 1) % 3]], 1).reshape(-1, 2, 2)
    pairs = np.sort(pairs, axis=2)
    pairs[flip] = pairs[flip, ::-1]
    links = pairs[:, :, 0] * len(level) + pairs[:, :, 1]
    first = {k: i for i, k in enumerate(links[:, 0])}
    order = []
    s = 0
    while links[s, 0] in first:
        first.pop(links[s, 0])
        order.append(s)
        s = first.get(links[s, 1], -1)
        if s == -1:
            break
    if len(order) != len(ids) or links[order[-1], 1] != links[order[0], 0]:
        raise ValueError("Expected one closed, consistently oriented cut")
    return ids[order], ends[order]


def rows(vertices, faces, level, *, bands=None):
    """Evenly sample narrow tangent rows just inside the measured edge.

    Returns original face IDs, convex barycentrics, first tangent, scales
    and inward distance for each site. Band tuples specify distance, maximum
    center spacing, longitudinal sigma, and transverse sigma in millimeters.
    """
    faces, level = _validate(faces, level)
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.shape != (len(level), 3) or not np.isfinite(vertices).all():
        raise ValueError("Invalid trim mesh")
    if bands is None:
        bands = [
            (0.33, 0.32, 0.37, 0.185),
            (0.63, 0.37, 0.40, 0.265),
            (1.0, 0.40, 0.46, 0.32),
        ]
        bands.extend(
            (s, 0.54, 0.57, min(0.56, s * 0.23)) for s in np.arange(1.45, 8.8, 0.47)
        )
    if len(bands) == 0 or not np.isfinite(bands).all() or np.min(bands) <= 0:
        raise ValueError("Expected positive finite trim settings")
    batches = []
    for depth, spacing, tu, tv in bands:
        idx, ends = _segments(faces, level + depth)
        points = ends @ vertices[faces[idx]]
        tangents = points[:, 1] - points[:, 0]
        lengths = np.linalg.norm(tangents, axis=1)
        offsets = np.r_[0, lengths.cumsum()]
        if offsets[-1] <= 1.0e-8:
            raise ValueError("Degenerate cut")
        count = int(np.ceil(offsets[-1] / spacing))
        arc = (np.arange(count) + 0.5) * (offsets[-1] / count)
        seg = np.searchsorted(offsets, arc, side="right") - 1
        t = ((arc - offsets[seg]) / lengths[seg])[:, None]
        coeff = ends[seg, 0] * (1.0 - t) + ends[seg, 1] * t
        scales = np.broadcast_to([tu, tv, 0.36 * min(tu, tv)], (count, 3))
        batches.append(
            (idx[seg], coeff, _unit(tangents[seg]), scales, np.full(count, depth))
        )
    return tuple(np.concatenate(col) for col in zip(*batches, strict=True))

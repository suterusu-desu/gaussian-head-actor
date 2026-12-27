# SPDX-License-Identifier: MIT
"""Additional registered tissue behind the wet eyelid margin.

An oblique ray can miss the recessed pigment shell AND the exterior lid.
The far side of an opaque head then looks like a completely valid alpha.
Here the backing is the actual skinned socket wall. No camera, image mask,
or runtime visibility decision is involved in allocating the samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..volumetric.base_rig import (
    PART_LID_LOWER,
    PART_LID_UPPER,
    SCLERA_SIDE_INDICES,
)
from .field_eyes import _sample
from .surface_field import _distance, coverage_area, normals, unit


@dataclass(frozen=True)
class SocketRows:
    """Mapping for transferring per-site material from an existing field.

    old maps each original row to its new row. New rows use ordinary upper
    or lower lid bindings. donors indexes only the original rows and stays
    on the same eye, bank, and posterior side of the contact loop.
    """

    old: np.ndarray
    added: np.ndarray
    donors: np.ndarray


def support_clearance(points, surface):
    """Lower bound in mm on separation from a globe's convex hull.

    Inputs use globe-centered coordinates. For x and any vertex y, the
    projection along x gives |x| - max(x.y)/|x|. Lift y onto a common
    sphere in 4-D. A nearest-neighbor query from (x,0) now returns the
    maximizer exactly without materializing the full dot-product matrix.
    A positive result separates x from every convex combination of the
    vertices, including the actual triangles of the corneal cap.
    """
    p, v = np.asarray(points, float), np.asarray(surface, float)
    if not len(v) or p.ndim != 2 or v.ndim != 2 or p.shape[1] != 3 or v.shape[1] != 3:
        raise ValueError("expected sites and a nonempty globe in three dimensions")
    squared = (v * v).sum(1)
    lifted = np.column_stack((v, np.sqrt(squared.max() - squared)))
    i = cKDTree(lifted).query(np.pad(p, ((0, 0), (0, 1))))[1]
    radial = np.linalg.norm(p, axis=1)
    return np.where(
        radial > 0, ((p - v[i]) * p).sum(1) / np.maximum(radial, 1.0e-12), -np.inf
    )


@torch.no_grad()
def clearance_probes(rig, corners, bary):
    """Minimum support clearance of barycentric sites on synthetic poses.

    Test open and unfolding tissue as well as the joint extreme of closure
    plus two-axis gaze. The probe set is finite, not a proof for every
    possible control trajectory. No runtime clipping or carrier motion.
    """
    rest = rig.V_rest
    weights = rest.new_zeros(68)
    for s in ("l", "r"):
        weights[rig.openxr_names.index("eyes_closed_" + s)] = 1
    layers = []
    for name in ("left", "right"):
        member = rig.G[name]
        sites = np.flatnonzero(member[corners].all(1))
        globe = np.flatnonzero(member & rig.G["eye_exteriors"])
        marks = np.array(SCLERA_SIDE_INDICES[name])
        if not len(globe) or not np.isin(marks, globe).all():
            raise ValueError("invalid registered globe or side markers")
        layers.append((sites, globe, marks))
    if not np.array_equal(
        np.sort(np.concatenate([s for s, _, _ in layers])), np.arange(len(corners))
    ):
        raise ValueError("socket sites must belong to exactly one eye")
    result = np.full(len(corners), np.inf)
    for closure in (0.0, 0.5, 1.0):
        grid = np.linspace(-1.0, 1.0, 7 if closure == 1.0 else 3)
        for u in grid:
            for v in grid:
                vertices, _, _ = rig.forward(
                    rest.new_zeros(383),
                    rest.new_tensor([30.0 * u, 22.0 * v]),
                    openxr_68=closure * weights,
                )
                posed = vertices.detach().cpu().numpy()
                x = (posed[corners] * bary[..., None]).sum(1)
                for ids, globe, marks in layers:
                    origin = posed[marks].mean(0)
                    value = support_clearance(x[ids] - origin, posed[globe] - origin)
                    result[ids] = np.minimum(result[ids], value)
    return result


def _enclosed(rig, corners):
    """Can none of these triangles supply a safe site even at rest?

    A convex hull containing all three corners also contains the entire
    triangle. This is a sufficient certificate for a no-op, independent
    of the chosen sampling density. Ambiguous or partial coverage still
    requires the normal pose sweep and a nonempty set of safe samples.
    """
    from scipy.spatial import ConvexHull, QhullError

    assigned = np.zeros(len(corners), dtype=int)
    for side in ("left", "right"):
        member = rig.G[side]
        mask = member[corners].all(1)
        if not mask.any():
            continue
        assigned[mask] += 1
        vertices = rig.V_rest_np
        globe = vertices[member & rig.G["eye_exteriors"]]
        if len(globe) < 4:
            return False
        try:
            planes = ConvexHull(globe).equations
        except QhullError:
            return False
        ids = np.unique(corners[mask])
        for start in range(0, len(ids), 128):
            points = vertices[ids[start : start + 128]]
            if not np.all(points @ planes[:, :3].T + planes[:, 3] < -1e-6):
                return False
    return bool(np.all(assigned == 1))


def _donors(rig, field, face, part, x):
    count = int(field["count"])
    src = field["face"][:count]
    posterior = rig.G["eye_sockets"][rig.F_np].all(1)
    donor = np.full((len(x), 9), -1, dtype=np.int64)
    for side in ("left", "right"):
        bank = rig.G[side][rig.F_np].all(1)
        for kind in (PART_LID_UPPER, PART_LID_LOWER):
            sub = (part == kind) & bank[face]
            if not sub.any():
                continue
            use = (field["part"][:count] == kind) & bank[src] & posterior[src]
            ids = np.flatnonzero(use)
            if not len(ids):
                raise ValueError("no registered pigment on this socket bank")
            k = np.minimum(np.arange(1, 10), len(ids))
            near = cKDTree(field["x"][ids]).query(x[sub], k=k)[1]
            donor[sub] = ids[near]
    if (donor < 0).any():
        raise ValueError("unassigned socket pigment")
    return donor


def _insert(field, additions, donor):
    """Preserve the deforming prefix and rigid suffix of the field."""
    n0 = int(field["count"])
    n = len(field["x"])
    amount = len(donor)
    extra = {"H", "tangent", "line_confidence"}
    metadata = {"rest", "neck_level", "neck_rows"}
    out = {}
    for key, val in field.items():
        if key == "count":
            out[key] = np.int64(n0 + amount)
        elif key in metadata:
            out[key] = val
        elif key in additions or key in extra:
            if not val.ndim or len(val) != n:
                raise ValueError(f"unaligned field {key}")
            if key in additions:
                rows = additions[key].astype(val.dtype, copy=False)
            else:
                rows = np.zeros((amount, *val.shape[1:]), dtype=val.dtype)
            out[key] = np.concatenate([val[:n0], rows, val[n0:]])
        else:
            raise ValueError(f"unknown site or metadata field {key}")
    out["socket_rows"] = np.asarray([n0, n0 + amount], dtype=np.int64)
    rows = np.arange(n + amount)
    return out, SocketRows(
        np.r_[rows[:n0], rows[n0 + amount :]], rows[n0 : n0 + amount], donor
    )


@torch.no_grad()
def complete_sockets(rig, field, *, seed=151):
    """Sample missing socket triangles and return (new_field, transfer_map).

    Call once on the bound field, before material or visibility fitting.
    Recompute all shadow caches after insertion. Original deforming IDs
    stay fixed. Rigid indices shift by len(transfer_map.added). Their
    order, source IDs, supports, transforms and material stay unchanged.
    """
    from ..volumetric.native import blink_sample

    if "socket_rows" in field or (rig.closure is None and not getattr(rig, "native", False)):
        raise ValueError("expected an unextended field with fitted lid closure")
    f, v = rig.F_np, rig.V_rest_np
    if not np.array_equal(field["rest"], v):
        raise ValueError("socket field and rest cage differ")
    n0 = int(field["count"])
    if not 0 < n0 <= len(field["face"]):
        raise ValueError("invalid deforming prefix")
    missing = rig.G["eye_sockets"][f].all(1)
    missing[field["face"][:n0]] = False
    if not missing.any() or _enclosed(rig, f[missing]):
        return field, SocketRows(
            np.arange(len(field["face"])), np.empty(0, int), np.empty((0, 9), int)
        )
    upper, lower = [np.concatenate(m) for m in zip(*rig.eye_rims, strict=True)]
    a, b = (z[f].mean(1) for z in _distance(v, f, upper, lower))
    depth = np.minimum(a, b)
    span = np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3])
    if not np.isfinite(depth[missing]).all() or not np.isfinite(span) or span <= 0:
        raise ValueError("missing eyelid boundary or interocular scale")
    poses = [
        blink_sample(rig, phase).cpu().numpy()
        for phase in (0.5, 1.0)
    ]
    area, factor = coverage_area(v, f, missing, poses)
    rng = np.random.default_rng(seed)
    near = depth < 0.23 * span
    # Keep optical depth comparable at each density. Extra tessellation
    # near the rim follows the membrane as it folds into the socket.
    strata = []
    for band, density in ((near, 4.8), (~near, 2.4)):
        active = missing & band & (area > 1.0e-4)
        if active.any():
            strata.append(
                _sample(area, active, density, 2, rng, 1, 1.31 / np.sqrt(density), 0.94)
            )
    if not strata:
        raise ValueError("no usable posterior socket triangles")
    samples = [np.concatenate(items) for items in zip(*strata, strict=True)]
    face, bary = samples[:2]
    # One fixed material-space selection for all cameras and poses.
    safe = clearance_probes(rig, f[face], bary) >= 0.12
    if not safe.any():
        raise ValueError("no socket support clears the posed globe")
    face, bary, kind, rad, opacity = (z[safe] for z in samples)
    part = np.where(a[face] <= b[face], PART_LID_UPPER, PART_LID_LOWER)
    corners = f[face]
    x = (v[corners] * bary[..., None]).sum(1)
    n = unit((normals(v, f)[corners] * bary[..., None]).sum(1))
    across = unit(np.cross(n, v[corners[:, 1]] - v[corners[:, 0]]))
    rot = np.stack([np.cross(across, n), across, n], axis=2)
    if (np.linalg.det(rot) < 0.99).any():
        raise ValueError("degenerate socket tangent")
    q = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    rad *= factor[face]
    donor = _donors(rig, field, face, part, x)
    pigment = np.median(field["reflectance_seed"][donor], axis=1)
    additions = {
        "x": x,
        "q": q,
        "s": np.column_stack((rad, rad, 0.36 * rad)),
        "o": opacity,
        "face": face,
        "bary": bary,
        "kind": kind,
        "part": part,
        "source_id": np.full(len(face), -1),
        "c": pigment,
        "reflectance_seed": pigment,
        "tissue_confidence": np.ones(len(face)),
    }
    return _insert(field, additions, donor)

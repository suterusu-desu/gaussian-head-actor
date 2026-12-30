"""Bind captured anisotropic volumes and measured shafts to a surface."""

from __future__ import annotations

import numpy as np
import torch
from gaussian_capture.freespace import snap_to_triangles
from scipy.spatial import cKDTree
from torch import nn

from ..rig import rotmat_to_quat
from .blink import _carry, pose_lashes, tarsal_rotation
from .harmonics import C0, Gaussians
from .independence import interpolate
from .population import Population
from .wetting import unit


def _segment(points):
    a, b = points[:, :-1].flatten(0, 1), points[:, 1:].flatten(0, 1)
    length = (b - a).norm(dim=1)
    if (length <= 1.0e-6).any():
        raise ValueError("zero length measured shaft interval")
    return (a + b) / 2, unit(b - a), length


class Shafts(nn.Module):
    """Measured centerlines supply both root motion and independent real volumes."""

    def __init__(self, neutral, closed=None):
        super().__init__()
        if not len(neutral.points):
            raise ValueError("no measured shafts")
        if closed is not None and (
            closed.points.shape != neutral.points.shape
            or not torch.equal(closed.face, neutral.face)
            or not torch.allclose(closed.bary, neutral.bary)
        ):
            raise ValueError("measured endpoints need the same rooted strand order")
        p = neutral.points
        n = p.shape[1] - 1
        self.register_buffer("face", neutral.face)
        self.register_buffer("bary", neutral.bary)
        self.register_buffer("points", p)
        self.register_buffer("radius", neutral.radius)
        self.register_buffer("color", neutral.color)
        self.register_buffer("closed", None if closed is None else closed.points)
        self.intervals = n

    def seed(self):
        x, d, length = _segment(self.points)
        # Complete each measured tangent to a proper ellipsoid frame.
        axis = torch.eye(3, device=x.device, dtype=x.dtype)[d.abs().argmin(1)]
        y = unit(torch.linalg.cross(axis, d))
        frame = torch.stack((d, y, torch.linalg.cross(d, y)), 2)
        r = (self.radius[:, 1:] + self.radius[:, :-1]).flatten() * 0.5
        if (r <= 0).any():
            raise ValueError("measured shaft widths must be positive")
        scale = torch.stack((0.53 * length, 0.82 * r, 0.82 * r), 1)
        color = self.color.repeat_interleave(self.intervals, 0)
        display = torch.where(
            color <= 0.0031308,
            12.92 * color,
            1.055 * color.clamp_min(0.0031308).pow(1 / 2.4) - 0.055,
        )
        sh = x.new_zeros(len(x), 16, 3)
        sh[:, 0] = (display - 0.5) / C0
        return Gaussians(x, rotmat_to_quat(frame), scale, r.new_full(r.shape, 0.86), sh)

    def pose(self, population, vertices, centers, *, points=None):
        ids = population.segment[population.lash]
        if (ids < 0).any() or (ids >= len(self.face) * self.intervals).any():
            raise ValueError("invalid adaptive shaft binding")
        _, start, _ = _segment(self.points)
        if points is None:
            if self.closed is None:
                raise ValueError(
                    "supply a measured closed endpoint or articulated centerlines"
                )
            roots = interpolate(vertices, population.faces, self.face, self.bary)
            origin = self.points[:, 0]
            centers = centers[torch.cdist(origin, centers).argmin(1)]
            rotation = _carry(
                self.points[:, 1] - origin, self.closed[:, 1] - self.closed[:, 0]
            )
            identity = torch.eye(
                3, device=vertices.device, dtype=vertices.dtype
            ).expand_as(rotation)
            down = vertices.new_tensor([0.0, 1.0, 0.0])
            tarsal = tarsal_rotation(
                centers, origin, self.closed[:, 0], roots, identity, rotation, down
            )
            points = pose_lashes(self.points, roots, tarsal)
            # Interpolate measured bending beyond rigid root carriage.
            endpoint = pose_lashes(self.points, self.closed[:, 0], rotation)
            span = self.closed[:, 0, 1] - origin[:, 1]
            phase = (roots[:, 1] - origin[:, 1]) / torch.where(
                span.abs() > 0.1, span, torch.ones_like(span)
            )
            points = (
                points + (self.closed - endpoint) * phase.clamp(0, 1)[:, None, None]
            )
        if points.shape != self.points.shape:
            raise ValueError("mismatched articulated shafts")
        live, direction, _ = _segment(points)
        return live[ids], _carry(start, direction)[ids]


def nearest_binding(xyz, vertices, faces, *, neighbors=32):
    """Find the closest point among local triangle candidates in batches."""
    if not len(xyz) or not len(faces) or neighbors < 1:
        raise ValueError("empty source or carrier")
    tree = cKDTree(vertices[faces].mean(1))
    count = min(neighbors, len(faces))
    result = []
    for i in range(0, len(xyz), 4096):
        x = xyz[i : i + 4096]
        _, candidates = tree.query(x, k=count)
        candidates = candidates.reshape(-1, count)
        distances, bary = snap_to_triangles(x, vertices, faces, candidates)
        index = np.argmin(distances, axis=1)
        row = np.arange(len(x))
        weights = np.maximum(0.0, bary[row, index])
        weights /= weights.sum(1, keepdims=True)
        result.append((candidates[row, index], weights, distances[row, index]))
    return tuple(np.concatenate(a) for a in zip(*result))


def exterior(bundle, rig, *, shafts=None, retain=None):
    """Direct one-to-one binding. No uniform resampling or baked skin color.

    The closest surface may be a globe or oral triangle; those sites do not
    enter the outer volume. The surviving anchor is a *single* skin triangle.
    A caller may supply additional source-domain evidence such as a measured
    fiber mask. Returns original primitive indices for provenance.
    """
    if (
        bundle.manifest.get("units") != "millimeters"
        or bundle.manifest.get("axes") != "opencv_xright_ydown_zforward"
    ):
        raise ValueError("expected a registered metric capture frame")
    vertices = rig.surface.detach().cpu().numpy()
    faces = rig.faces.detach().cpu().numpy()
    groups = {k: v.detach().cpu().numpy() for k, v in rig.surface_groups.items()}
    tri = vertices[faces]
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    eligible = np.flatnonzero(area > 1.0e-6)
    sp = bundle.splats
    ids, bary, _ = nearest_binding(sp["x"], vertices, faces[eligible])
    ids = eligible[ids]

    def group(key):
        return groups[key][faces[ids]]

    keep = group("skin").mean(1) > 0.5
    keep &= group("mouth_sock").mean(1) < 0.5
    upper, lower = group("upper_lip").max(1) > 0.5, group("lower_lip").max(1) > 0.5
    # No interpolation across a collapsed neutral lip seam.
    keep &= ~(upper & lower)
    if retain is not None:
        if retain.dtype != np.bool_ or retain.shape != keep.shape:
            raise ValueError("expected a bool source visibility mask")
        keep &= retain
    row = np.flatnonzero(keep)

    def t(array):
        return torch.as_tensor(array, device=rig.rest.device, dtype=rig.rest.dtype)

    x, q, s, o, c = (t(sp[name][row]) for name in "xqsoc")
    h = x.new_zeros(len(row), 16, 3)
    h[:, 0] = (c - 0.5) / C0
    if "H" in sp:
        high = t(sp["H"][row])
        if high.shape[1:] not in ((3, 3), (8, 3), (15, 3)):
            raise ValueError("expected SH degree one through three")
        h[:, 1 : 1 + high.shape[1]] = high
    cloud = Gaussians(x, q, s, o.reshape(-1), h)
    face = torch.as_tensor(ids[row], device=x.device, dtype=torch.long)
    bc = t(bary[row])
    seam = torch.as_tensor((upper | lower)[row], device=x.device)
    if shafts is not None:
        cloud = Gaussians.join(cloud, shafts.seed())
        face = torch.cat((face, shafts.face.repeat_interleave(shafts.intervals)))
        bc = torch.cat((bc, shafts.bary.repeat_interleave(shafts.intervals, 0)))
        seam = torch.nn.functional.pad(seam, (0, len(face) - len(row)))
    lash = torch.arange(len(face), device=x.device) >= len(row)
    population = Population(
        rig.surface, rig.faces, face, bc, cloud, lash=lash, seam=seam
    )
    population.segment[lash] = torch.arange(int(lash.sum()), device=x.device)
    return population, row

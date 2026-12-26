# SPDX-License-Identifier: MIT
"""Fit fiber profiles from paired, registered training views at a fixed neutral pose."""

from __future__ import annotations

import math

import numpy as np
import torch
from gaussian_capture.relight.fiber_inverse import (
    ProfileSolver,
    chart_coordinates,
    depth_confidence,
    linear_response,
    luma,
    plate_features,
)
from gaussian_capture.relight.fiber_profile import occupancy, projection

from ...raw.likeness_transport import Transport
from ..base_rig import quat_to_rotmat
from .fiber_profiles import (
    FiberProfiles,
    available,
)
from .render import decode, rasterize


class _Views:
    def __init__(self, actor, photos, frame, draw):
        self.actor = actor
        self.p = actor.boundary.pose(frame.snapshot)
        self.photos, self.draw = photos, draw
        self.i = i = available(actor)
        if not len(i):
            raise ValueError("No eligible fiber sites")
        self.transport = Transport(self.p, i)
        self.scale = self.p.s[i]
        self.matrix = quat_to_rotmat(self.p.q[i]) * self.scale[:, None, :]
        self.center = self.p.x[i].mean(0)
        self.ids = sorted(photos.ids)
        self.samples = set(self.ids)
        self.neighbors = {
            j: [
                t
                for t in (j - 2, j - 1, j + 1, j + 2)
                if t in self.samples and photos.clips[t] == photos.clips[j]
            ]
            for j in self.ids
        }
        self.cache = {}

    def original(self, j):
        if j not in self.samples:
            raise ValueError("Unknown training view")
        b = self.photos.backing
        return b.frames[b.indices[j]].float() / 255.0

    def descriptor(self, j):
        if j not in self.cache:
            if len(self.cache) >= 8:
                self.cache.pop(next(iter(self.cache)))
            w, k, _, _ = self.photos[j]
            self.cache[j] = (w, k, plate_features(self.original(j))[2])
        return self.cache[j]

    def trace(self, j, *, measure=False):
        p, ids = self.p, self.i
        w, k, _, dark = self.photos[j]
        photo = self.original(j)
        clean = ((dark - photo).abs().amax(-1) <= 2.01 / 255.0) & (
            photo.amax(-1) < 0.995
        )
        shifted = getattr(self.actor, "extinction", None)
        opacity = p.o if shifted is None else shifted.sample(p, w, k)
        metadata = {}
        active = p.o.new_zeros(len(p.x), 1)
        active[ids] = 1.0
        rendered, _ = self.draw(
            p.x, p.q, p.s, opacity, active, w, k, self.photos.size, metadata=metadata
        )
        mass = rendered[..., 0]
        good = (mass > 0.996) & clean
        y, x = torch.where((mass > 0) if measure else good)
        xy = torch.stack((x, y), 1)
        row, col, weight, _ = self.transport(metadata, xy)
        total = mass.new_zeros(len(x)).index_add_(0, row, weight)
        if (total - mass[y, x]).abs().gt(0.002).any():
            raise ValueError("Inconsistent fiber coverage in calibration")
        return w, k, metadata, xy, row, col, weight, good

    def coordinates(self, stride, physical_width):
        # The projected image gradient g pulls back as (J R diag(s))^T g.
        # Its outer product is invariant to either contrast polarity.
        moment = self.scale.new_zeros(len(self.i), 3, 3)
        seen = self.scale.new_zeros(len(self.i))
        pure = torch.zeros_like(seen)
        for j in self.ids[::stride]:
            w, k, meta, xy, row, col, weight, good = self.trace(j, measure=True)
            gradient, confidence, _ = plate_features(self.original(j))
            x, y = xy.unbind(1)
            seen.index_add_(0, col, weight)
            mask = good[y, x][row]
            col, row, weight = col[mask], row[mask], weight[mask]
            pure.index_add_(0, col, weight)
            depth = meta["depths"][0, self.i]
            uv = meta["means2d"][0, self.i]
            jac = (k[:2] - uv[:, :, None] * k[2]) @ w[:3, :3]
            transform = (jac @ self.matrix) / depth[:, None, None].clamp_min(1e-6)
            g = gradient[y, x][row]
            v = (transform[col] * g[..., None]).sum(1)
            score = weight * confidence[y, x][row] / (0.12 + v.square().sum(1))
            moment.index_add_(
                0, col, score[:, None, None] * v[:, :, None] * v[:, None, :]
            )
        # Use the registered local line in the carrier's own frame. The
        # fitted shading tangent can deviate from that measured structure.
        surface = self.actor.surface
        line = surface.local_axis[torch.searchsorted(surface.fibers, self.i)]
        normal, width, coherence = chart_coordinates(
            moment, line, self.scale, physical_width=physical_width
        )
        self.cross = (self.matrix @ normal[..., None]).squeeze(-1)
        self.width = width
        return normal, width, coherence, pure * stride, pure / seen.clamp_min(1e-8)

    def record(self, solver, j, channels, seen, importance, contrast):
        w, k, meta, xy, row, col, weight, _ = self.trace(j)
        if not len(row):
            return
        x, y = xy.unbind(1)
        photo = self.original(j)
        target = luma(decode(photo[y, x]))
        uv = meta["means2d"][0, self.i]
        distance = meta["depths"][0, self.i]
        slope, inverse = projection(
            self.cross, w, distance, k, uv, meta["conics"][0, self.i], self.width
        )
        mean = ((xy[row].to(w) + 0.5 - uv[col]) * slope[col]).sum(1)
        probability = occupancy(mean, inverse[col])
        center = self.center @ w[2, :3] + w[2, 3]
        z = distance[col] - center
        moments = z.new_zeros(len(x), 3)
        moments.index_add_(
            0,
            row,
            weight[:, None] * torch.stack((torch.ones_like(z), z, z.square()), 1),
        )
        mass, total, square = moments.unbind(1)
        depth = total / mass.clamp_min(1e-7)
        deviation = (square / mass.clamp_min(1e-7) - depth.square()).clamp_min(0).sqrt()
        confidence = depth_confidence(
            xy,
            center + depth,
            deviation,
            distance[col],
            row,
            w,
            k,
            self.descriptor(j)[2],
            [self.descriptor(t) for t in self.neighbors[j]],
        )
        rays = self.actor.studio.rays(seen, self.photos.clips[j], w)
        visibility = (rays.shade * rays.veil.clamp(0.002, 1.0).pow(-0.63)).clamp(
            0.0, 1.0
        )
        eye = -(w[:3, :3].T @ w[:3, 3])
        view = torch.nn.functional.normalize(eye - self.p.x[self.i], dim=1)
        response = linear_response(
            self.p.axis[self.i], view, channels, rays, visibility
        )
        solver.accumulate(
            response,
            (row, col, weight, probability, confidence, xy),
            photo.shape[:2],
            target,
            importance,
            contrast=contrast,
        )


@torch.no_grad()
def calibrate(
    actor,
    photos,
    *,
    width_mm=0.084,
    stride=3,
    groups=10,
    backend="auto",
    size=1280,
    slices=64,
    draw=rasterize,
):
    """Return a separate fitted material. The input actor is left untouched.

    Use Photographs built from the original and matted stacks. Only its
    training IDs participate. Two full linearizations precede optional
    interlaced subsets. Their curvature borrows the full multiview support
    to stabilize infrequently seen sites.

    Calibrate after freezing the material and any camera extinction. This
    needs a dense registered angular sweep. Isolated or repeated cameras
    can leave the optical response underdetermined. Check held-out views
    and moving-light playback before enabling the result.
    """
    ids = list(photos.ids)
    if (
        len(ids) < 2
        or len(set(ids)) != len(ids)
        or not math.isfinite(width_mm)
        or width_mm <= 0
        or type(stride) is not int
        or stride < 1
        or type(groups) is not int
        or groups < 0
        or backend not in ("auto", "torch", "cuda")
    ):
        raise ValueError("Invalid fiber calibration or training views")
    if len(photos.names) != actor.studio.takes:
        raise ValueError("Expected the original training take count")
    weights = np.asarray(photos.weights, dtype=float)
    if (
        weights.shape != (len(ids),)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid angular weights")
    weight = dict(zip(ids, len(ids) * weights / weights.sum(), strict=True))
    frame = actor.pose()
    views = _Views(actor, photos, frame, draw)
    normal, width, coherence, coverage, share = views.coordinates(
        min(stride, len(ids)), width_mm
    )
    channels = actor.material.channels(views.i)
    solver = ProfileSolver(channels.specular, width, coherence, coverage, share)
    frame.prepare_studio(size=size, slices=slices)
    seen = frame.seen[views.i]
    for sweep in range(2):
        for j in views.ids:
            views.record(solver, j, channels, seen, float(weight[j]), 0.79)
        solver.advance(sweep=sweep)
    groups = min(groups, len(ids))
    for step, offset in enumerate(np.random.default_rng(518643).permutation(groups)):
        subset = views.ids[offset::groups]
        progress = step / max(1, groups - 1)
        for j in subset:
            views.record(
                solver, j, channels, seen, float(weight[j]), 0.82 - 0.04 * progress
            )
        solver.advance(fraction=len(subset) / len(ids), progress=progress)
    reflectance, polarity, supported = solver.material()
    table = torch.cat((normal, width[:, None], reflectance, polarity), 1)
    table[~supported] = 0.0
    return FiberProfiles(actor, table, backend=backend)

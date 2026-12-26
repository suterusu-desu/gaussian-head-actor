# SPDX-License-Identifier: MIT
"""Bind physical measurements to a fitted volume without learning pose offsets.

All geometry is in the coordinate system of the registered cage, in mm.
An observation of an unoriented line is stored *relative to the carrier's
rotation*. The surface tangent follows the attached triangle even when
the principal axes of an almost circular footprint exchange places.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from gaussian_capture.relight.light import Visibility, equal_directions
from gaussian_capture.relight.occlusion import Medium, Scene

from ..base_rig import (
    CORNEAL_APEX_INDEX,
    LIMBUS_POINT_INDEX,
    PART_CORNEA,
    PART_EAR,
    PART_EYE_INNER,
    PART_HAIR,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_NECK,
    PART_SKIN,
    SCLERA_SIDE_INDICES,
    OfficialGNMRig,
    quat_to_rotmat,
)
from ..context import file_sha256
from .frames import KIND_OF_PART, longest_axis, tangent_frames
from .ocular import Globe, dot, unit
from .render import Pose, decode, rasterize


def material_axis(rotation, scale, measured=None, confidence=None, *, full_weight=0.06):
    """One axial line per carrier, expressed in its *local* orientation."""
    axis = longest_axis(rotation, scale)
    if measured is not None:
        if full_weight <= 0 or confidence is None:
            raise ValueError(
                "measured lines require confidence and a positive threshold"
            )
        direction = unit(measured)
        aligned = torch.where(dot(axis, direction) < 0, -direction, direction)
        w = (confidence[:, None] / full_weight).clamp(0, 1)
        axis = unit(torch.lerp(axis, aligned, w))
    return (rotation.transpose(1, 2) @ axis[..., None]).squeeze(-1)


def oriented_frames(frame, normal):
    """Keep handedness when replacing a normal, even for grazing tangents."""
    t, b, _ = frame.unbind(-1)
    y = torch.linalg.cross(normal, t)
    # If N is parallel to T, B is orthogonal to both.
    y = unit(torch.where(dot(y, y) < 1.0e-8, b - dot(b, normal) * normal, y))
    return torch.stack([torch.linalg.cross(y, normal), y, normal], dim=-1)


def lid_distances(rig, tri, bary):
    """Geodesic distance to the contact loop and to the anterior crest."""
    from ...raw.surface_field import _distance

    up, lo = [np.concatenate(s) for s in zip(*rig.eye_rims, strict=True)]
    v, f = rig.V_rest_np, rig.F_np
    a, b = _distance(v, f, up, lo)
    band = rig.G["eyelid_thickness"]
    c, d = _distance(
        v, f, np.flatnonzero(band & (a < b)), np.flatnonzero(band & (a >= b))
    )
    faces = tri.cpu().numpy()

    def aggregate(dist):
        # Non-lid islands can be disconnected.
        finite = bary.new_tensor(np.minimum(dist[faces], 1.0e4))
        return (finite * bary).sum(dim=-1)

    return aggregate(np.minimum(a, b)), aggregate(np.minimum(c, d))


def eye_markers(vertices):
    idx = torch.as_tensor(
        [
            [
                *SCLERA_SIDE_INDICES[side],
                CORNEAL_APEX_INDEX[side],
                LIMBUS_POINT_INDEX[side],
            ]
            for side in ("left", "right")
        ],
        device=vertices.device,
    )
    # The two side landmarks are nearly aligned with the vertical axis.
    # Their projected X ordering can invert between fits. Keep the authored
    # pair order for BOTH unwrapping and ray sampling.
    return idx


def eye_coordinates(geometry, points):
    """Measure the iris plane on the underlying sheet, independent of frames."""
    side = (points[:, None] - geometry.center[None]).square().sum(-1).argmin(1)
    coord = geometry[side].local(points)
    central = (coord[:, 2] > 0) & (
        coord[:, :2].norm(dim=-1) < 0.45 * geometry.limbus[side, 0]
    )
    planes = []
    for i in range(2):
        seen = coord[central & (side == i), 2]
        if not len(seen):
            raise ValueError("no anterior samples for one iris")
        planes.append(seen.median())
    return side, coord, torch.stack(planes)[:, None]


def interface_normals(x, frame, globe, inner, side, margin, margin_side, wet, crest):
    """A thin liquid interface can face out even as the hood turns inward."""
    n = frame[:, :, 2].clone()
    g = globe[side]
    normal = unit(x[inner] - g.center)
    cap = unit(x[inner] - g.apex)
    h = dot(x[inner] - g.center, g.axis) - g.plane
    n[inner] = unit(torch.lerp(normal, cap, torch.sigmoid(h / 0.35)))
    radial = unit(x[margin] - globe.center[margin_side])
    factor = torch.maximum(
        torch.exp(-(wet[margin] / 1.1).square()),
        0.38 * torch.exp(-(crest[margin] / 1.85).square()),
    )
    before = n[margin]
    cos = dot(before, radial)
    blend = (factor[:, None] * (0.79 + 0.17 * (1.0 - cos))).clamp_max(0.94)
    n[margin] = unit(torch.lerp(before, radial, blend))
    return oriented_frames(frame, n)


@dataclass
class Snapshot:
    """Time-local geometry and its matching shadow casters."""

    pose: Pose
    vertices: torch.Tensor
    surfaces: torch.Tensor
    globe: Globe
    lift_scale: torch.Tensor
    medium_variance: float | None = None

    def shadows(self):
        p = self.pose
        h = p.hair
        media = Medium(p.x[h], p.q[h], p.s[h], p.o[h], self.medium_variance)
        return Scene(p.center, p.radius, self.vertices, self.surfaces, media)

    def visibility(self, *, size=1024, samples=3, slices=32):
        """Match the ray test for a static rest, an intermediate pose and a lamp."""
        p = self.pose
        step = 2.0 * p.radius / size
        normal = p.frame[:, :, 2].masked_fill(p.hair[:, None], 0.0)
        return {
            "xyz": p.x,
            "normals": normal,
            "draw": rasterize,
            "size": size,
            "medium_size": min(size, 896),
            "lift": self.lift_scale * (0.27 + step * 0.67),
            "bias": step * 0.55 + 0.125 * self.lift_scale,
            "medium_lift": 0.95,
            "slices": slices,
            "samples": samples,
        }

    @torch.no_grad()
    def grid(self, count=128, *, directions=None, spread=0.035, **kwargs):
        """Recompute visibility AND blocker distance at the same time sample."""
        if directions is None:
            directions = equal_directions(count).to(self.pose.x)
        scene = self.shadows()
        options = self.visibility(**kwargs)
        values = [
            tuple(x.half() for x in scene.cast(axis, spread=spread, **options))
            for axis in directions
        ]
        vis = Visibility(
            *(torch.stack(column, 1) for column in zip(*values, strict=True))
        )
        return directions, vis

    def rays(self, lamp, **kwargs):
        return self.shadows().rays(lamp, **self.visibility(**kwargs))


class BoundSurface:
    """Rig and calibrated geometry for a surface actor from the bundle command."""

    @classmethod
    def open(cls, manifest, bundle=None, *, device="cuda"):
        from ...raw.field_model import SurfHeadAvatar
        from ...raw.from_bundle import load_actor
        from .archive import binding_id

        context = load_actor(manifest, bundle)
        rig = OfficialGNMRig(context, device=device)
        with np.load(context.rest_field, allow_pickle=False) as field:
            model = SurfHeadAvatar(rig, field, volumetric=True).requires_grad_(False)
            surface = cls(model, field, file_sha256(manifest))
        surface.binding_id = binding_id(manifest)
        return surface

    @torch.no_grad()
    def __init__(self, model, field, identity):
        if not model.registered:
            raise ValueError("expected registered geometry")
        self.identity = identity
        self.model = model
        self.rig = r = model.rig
        self.rest = r.V_rest
        self.device = self.rest.device
        self.part = part = model.part_id
        self.kind = torch.full_like(part, -1)
        for label, kind in KIND_OF_PART.items():
            self.kind[part == label] = kind
        if (self.kind < 0).any():
            raise ValueError("unrecognized material")
        self.tri = r.F[model.binding]
        self.bary = self.rest.new_tensor(field["bary"])
        self.seed = decode(self.rest.new_tensor(field["reflectance_seed"]))
        self.inner = torch.where(part == PART_EYE_INNER)[0]
        self.coat = part == PART_CORNEA
        self.hair = part == PART_HAIR
        self.fibers = torch.where(self.hair)[0]
        self.tissue_confidence = (
            self.rest.new_tensor(field["tissue_confidence"])
            if "tissue_confidence" in field
            else None
        )
        self.margin = torch.where((part == PART_LID_UPPER) | (part == PART_LID_LOWER))[
            0
        ]
        self.thin = (part == PART_SKIN) | (part == PART_EAR) | (part == PART_NECK)
        self.thin[model.free_idx] = False
        x, q, s, *_ = self.geometry()
        self.center = (self.rest.amax(0) + self.rest.amin(0)) * 0.5
        self.radius = 1.03 * float(
            torch.cat([x, self.rest]).sub(self.center).norm(dim=1).max()
        )
        self.markers = eye_markers(self.rest)
        g = Globe.fit(self.rest[self.markers], x.new_zeros(2, 1))
        self.side, self.iris_xy, self.iris_depth = eye_coordinates(g, x[self.inner])
        self.nearest = (
            (x[self.margin, None] - g.center[None]).square().sum(-1).argmin(1)
        )
        self.wet, self.crest = lid_distances(r, self.tri, self.bary)
        t, w = None, None
        if "tangent" in field:
            t = x.new_tensor(field["tangent"])[self.fibers]
            w = x.new_tensor(field["line_confidence"])[self.fibers]
        self.local_axis = material_axis(
            quat_to_rotmat(q[self.fibers]), s[self.fibers], t, w
        )
        # Only represented surfaces cast opaque shadows. Discarding the
        # visible samples on a sheet must also trim its caster.
        self.face_mask = torch.zeros(len(r.F), device=self.device, dtype=torch.bool)
        self.face_mask[
            model.binding[~(self.hair | self.coat | (part == PART_EYE_INNER))]
        ] = True
        self.trim = None
        if "neck_level" in field:
            from ...raw.neckline import clip

            level = field["neck_level"]
            if level.shape != (len(self.rest),) or not np.isfinite(level).all():
                raise ValueError("Invalid stored trim coordinates")
            values = level[r.F_np]
            crossing = (values.min(1) < 0) & (values.max(1) >= 0)
            if not crossing.any() or not r.G["skin_exterior"][r.F_np[crossing]].all():
                raise ValueError("Invalid trim boundary")
            # A narrow sliver of retained material may have no sample center.
            # Include that crossing face, then clip it to the exact posed rim.
            used = self.face_mask.cpu().numpy() | crossing
            self.trim = clip(r.F_np[used], level).tensors(self.rest)
        self.lift = x.new_ones(len(x))
        self.lift[self.hair] = 0.0
        self.lift[self.margin] = 0.46
        self.lift[self.inner] = 1.6

    def geometry(
        self, expression=None, gaze=None, controls=None, rotation=None, translation=None
    ):
        """A single deformation query, independent of the observing camera."""
        fast = all(
            v is None for v in (expression, gaze, controls, rotation, translation)
        )
        if expression is not None and controls is not None:
            raise ValueError("specify expression or OpenXR controls")
        if expression is None:
            expression = self.rest.new_zeros(383)
        if gaze is None:
            gaze = self.rest.new_zeros(2)
        eye = torch.eye(4, device=self.device, dtype=self.rest.dtype)
        x, q, s, o, _, vertices, _ = self.model.forward_field(
            expression,
            gaze,
            eye,
            rotation,
            translation,
            neutral_fast=fast,
            openxr_68=controls,
            geometry_only=True,
        )
        return x, q, s, o.masked_fill(self.coat, 0.0), vertices

    @torch.no_grad()
    def pose(self, **kwargs):
        x, q, s, o, vertices = self.geometry(**kwargs)
        frame = tangent_frames(vertices, self.rig.F, self.tri, self.bary)
        rotation = quat_to_rotmat(q)
        axis = longest_axis(rotation, s)
        axis[self.fibers] = (
            rotation[self.fibers] @ self.local_axis[..., None]
        ).squeeze(-1)
        # Use the measured, subdivided tangent plane where one was
        # supplied, with its outward sign fixed by the carrier.
        n = rotation[:, :, 2]
        smooth = frame[:, :, 2]
        out = torch.where(dot(n, smooth) < 0, -n, n)
        frame = oriented_frames(frame, torch.where(self.thin[:, None], out, smooth))
        globe = Globe.fit(vertices[self.markers], self.iris_depth)
        frame = interface_normals(
            x,
            frame,
            globe,
            self.inner,
            self.side,
            self.margin,
            self.nearest,
            self.wet,
            self.crest,
        )
        center = self.center
        radius = self.radius
        if kwargs.get("translation") is not None or kwargs.get("rotation") is not None:
            center = 0.5 * (vertices.amin(0) + vertices.amax(0))
            radius = max(radius, 1.03 * float((x - center).norm(dim=1).max()))
        p = Pose(x, q, s, o, frame, axis, self.hair, frame[:, :, 2], center, radius)
        if self.trim is None:
            faces = self.rig.F[self.face_mask]
        else:
            faces = self.trim.triangles
            vertices = torch.cat([vertices, self.trim.positions(vertices)])
        return Snapshot(p, vertices, faces, globe, self.lift)

"""Consume a registered v4 head in the capture frame without importing a fitter."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..raw.surface_transfer import _subdivide
from ..rig import ordered_eye_rims, polar_decompose_3x3
from ..volumetric.context import file_sha256
from ..volumetric.native import reviewed, validate_pair
from .blink import sweep
from .contact import LipSeal
from .controls import ControlBank, gaze_rotation
from .independence import EyeIsolation, Subdivision, cage_bands, lid_support
from .motion import NativePose


@dataclass(frozen=True)
class Pose:
    vertices: Tensor
    eye_rotation: Tensor
    rims: Tensor
    cage: Tensor | None = None
    log_gain: Tensor | None = None
    light_rotation: Tensor | None = None
    lash_pose: tuple[Tensor, Tensor] | None = None
    eye_shift: Tensor | None = None


def _rim_edges(paths, children):
    # Each pair of adjacent child quads shares its parent's edge point.
    child = children.reshape(-1, 4, 4)
    start = child[:, :, 0].reshape(-1)
    end = np.roll(child[:, :, 0], -1, axis=1).reshape(-1)
    stride = int(max(start.max(), end.max())) + 1
    key = np.minimum(start, end).astype(np.int64) * stride + np.maximum(start, end)
    order = np.argsort(key)
    a, b = paths[..., :-1], paths[..., 1:]
    edges = np.minimum(a, b).astype(np.int64) * stride + np.maximum(a, b)
    i = np.searchsorted(key[order], edges)
    if (i >= len(key)).any() or not np.array_equal(key[order[i]], edges):
        raise ValueError("eyelid path leaves the control edges")
    ids = child[:, :, 1].reshape(-1)[order[i]]
    out = np.empty((*paths.shape[:-1], paths.shape[-1] * 2 - 1), np.int64)
    out[..., ::2] = paths
    out[..., 1::2] = ids
    return out


def _surface_stencil(quad, count, refined, device, rims):
    first, q1 = _subdivide(quad, count)
    second, q2 = _subdivide(q1, first.shape[0])
    if not np.array_equal(q2, refined):
        raise ValueError("refined quad order differs from the bind cage")
    matrix = (second @ first).tocoo()
    index = torch.as_tensor(
        np.stack((matrix.row, matrix.col)), device=device, dtype=torch.long
    )
    weights = torch.as_tensor(matrix.data, device=device, dtype=torch.float32)
    stencil = Subdivision(
        torch.sparse_coo_tensor(
            index, weights, matrix.shape, check_invariants=True
        ).coalesce()
    )
    return stencil, _rim_edges(_rim_edges(rims, q1), q2)


class Rig:
    def __init__(
        self,
        rest,
        faces,
        groups,
        basis,
        xr,
        weights,
        joints,
        rims,
        *,
        refine=None,
        surface=None,
        triangles=None,
        surface_groups=None,
        surface_rims=None,
        identity=None,
        subject_sha256=None,
    ):
        self.subdivide = refine if refine is not None else Subdivision()
        self.rest = rest
        self.groups = groups
        self.cage_tri = faces
        self.surface = surface if surface is not None else rest
        self.faces = triangles if triangles is not None else faces
        self.surface_groups = surface_groups if surface_groups is not None else groups
        self.identity = identity
        self.subject_sha256 = subject_sha256
        if (
            basis.shape != (383, len(rest), 3)
            or xr.shape != (68, len(rest), 3)
            or weights.shape != (4, len(rest))
            or joints.shape != (4, 3)
            or rims.shape[:2] != (2, 2)
            or rims.min() < 0
            or rims.max() >= len(rest)
            or not torch.allclose(
                weights.sum(0), torch.ones_like(weights[0]), atol=1.0e-5
            )
        ):
            raise ValueError("invalid expression, joint or eyelid bind")
        self.basis, self.xr, self.weights, self.joints = basis, xr, weights, joints
        self.rims = rims
        self.surface_rims = rims if surface_rims is None else surface_rims
        # Neck and cranium are protected independently of the part assigned
        # to any volume sample. Measure height from the supplied bind.
        neck = (weights[0] > 0.01) | (rest[:, 1] > joints[1, 1])
        bands = cage_bands(groups, neck)
        self.lids = lid_support(groups, xr, bands)
        # Preserve even small corner displacements on the ordered contact
        # loops. The protection pass still rejects nonocular vertices.
        for side in (0, 1):
            self.lids[rims[side].flatten()] = rest.new_tensor([1.0 - side, side])
        owners = (self.surface[:, 0] < joints[1, 0]).long()
        self.isolation = EyeIsolation(
            self.subdivide, self.faces, self.lids, bands, owners=owners
        )
        self.contact = LipSeal(rest, groups)
        self.upper = torch.where(groups["upper_teeth_and_gums"] > 0.5)[0]
        self.lower = torch.where(groups["lower_teeth_and_gums"] > 0.5)[0]

    @classmethod
    def load(cls, folder, model_path, *, device="cpu", level=2):
        folder = Path(folder)
        if level not in (0, 2):
            raise ValueError("expected cage or registered level 2")
        record = json.loads((folder / "head.json").read_text(encoding="utf-8"))
        if (
            record["axes"] != "opencv_xright_ydown_zforward"
            or record["units"] != "millimeters"
        ):
            raise ValueError("expected metric registered head coordinates")
        reviewed(folder, record)

        def load(name):
            with np.load(folder / (name + ".npz"), allow_pickle=False) as z:
                return dict(z)

        subject, controls, bind = map(load, ("subject", "controls", "neutral"))
        validate_pair(
            subject, controls, model_path, bind["vertices"].astype(np.float32)
        )
        with np.load(model_path, allow_pickle=False) as z:
            weight = z["skinning_weights"]

        def t(x, dtype=torch.float32):
            return torch.as_tensor(x, device=device, dtype=dtype)

        def groups(m):
            return dict(zip(m["group_names"], t(m["groups"])))

        rim = ordered_eye_rims(
            bind["vertices"],
            bind["triangles"],
            dict(zip(bind["group_names"], bind["groups"] > 0.5)),
        )
        if len(rim) != 2 or any(min(len(a), len(b)) < 2 for a, b in rim):
            raise ValueError("missing ordered lid contours")
        opts = {}
        if level:
            mesh = load("surface")
            stencil, paths = _surface_stencil(
                bind["quads"],
                len(bind["vertices"]),
                mesh["quads"],
                device,
                np.asarray(rim[::-1]),
            )
            surface = t(mesh["vertices"])
            if (stencil(t(subject["v"])) - surface).abs().max() > 0.001:
                raise ValueError("registered surface and Catmull-Clark bind disagree")
            opts = dict(
                refine=stencil,
                surface=surface,
                triangles=t(mesh["triangles"], torch.long),
                surface_groups=groups(mesh),
                surface_rims=t(paths, torch.long),
            )
        return cls(
            t(subject["v"]),
            t(bind["triangles"], torch.long),
            groups(bind),
            t(subject["basis"]),
            t(controls["basis_cap"]),
            t(weight),
            t(subject["joints"]),
            t(np.asarray(rim[::-1]), torch.long),
            identity=subject["identity"],
            subject_sha256=file_sha256(folder / "subject.npz"),
            **opts,
        )

    def _pose(self, cage, rotation, surface=None):
        if surface is None:
            surface = self.surface + self.subdivide(cage - self.rest)
        return Pose(surface, rotation, surface[self.surface_rims], cage)

    def native(self, frame: NativePose):
        """Raw, absolute upstream playback. No artistic controller or extra head joint."""
        pose = self._pose(frame.skin(self.rest, self.basis, self.weights), frame.eyes)
        pivot = self.joints[2:]
        shift = (
            (frame.eyes @ pivot[..., None]).squeeze(-1) + frame.local[2:, :3, 3] - pivot
        )
        return replace(pose, eye_shift=shift)

    def raw(self, controls: Tensor, rotation: Tensor | None = None):
        """Unmodified OpenXR dictionary for comparison on the bare and dressed head."""
        if controls.shape != (68,) or not torch.isfinite(controls).all():
            raise ValueError("need 68 native OpenXR weights")
        vertices = self.rest + (controls @ self.xr.flatten(1)).view_as(self.rest)
        if rotation is None:
            rotation = torch.eye(
                3, device=vertices.device, dtype=vertices.dtype
            ).expand(2, -1, -1)
        if (
            rotation.shape != (2, 3, 3)
            or not torch.isfinite(rotation).all()
            or not torch.allclose(
                rotation.transpose(1, 2) @ rotation,
                torch.eye(3, device=vertices.device, dtype=vertices.dtype).expand(
                    2, -1, -1
                ),
                atol=2.0e-5,
            )
            or torch.linalg.det(rotation).min() < 0.9999
        ):
            raise ValueError("expected two rigid eye rotations")
        return self._pose(vertices, rotation)

    def authored(
        self, controls: Tensor, bank: ControlBank, eyes, *, independent_gaze=None
    ):
        if controls.shape != (24,) or not torch.isfinite(controls).all():
            raise ValueError("expected 24 finite authoring controls")
        if self.rest.is_cuda and torch.get_float32_matmul_precision() != "highest":
            raise ValueError("use full FP32 for the native expression basis")
        angles = (
            controls[13:15].expand(2, -1)
            if independent_gaze is None
            else independent_gaze
        )
        rotation = gaze_rotation(angles)
        face, left, right = bank.branches(controls, independent_gaze=angles)
        opened = controls.clone()
        opened[3:5] = 0
        _, start_l, start_r = bank.branches(opened, independent_gaze=angles)
        expr = torch.stack((face, left, right, start_l, start_r))
        delta = (expr @ self.basis.flatten(1)).reshape(5, -1, 3)
        base = self.rest + delta[0]
        # Keep upper teeth skull-fixed. The lower arch is a single rigid body.
        base = base.index_copy(0, self.upper, self.rest[self.upper])
        if len(self.lower) >= 3:
            ref = self.rest[self.lower]
            drift = base[self.lower] - ref
            center = ref.mean(0)
            local = ref - center
            cross = (local + drift - drift.mean(0)).T @ local
            # Normalize before Newton polar iteration. A raw mm^2 moment
            # can be six orders of magnitude larger than a rotation.
            norm = cross.norm().clamp_min(1.0e-8)
            r, _ = polar_decompose_3x3((cross / norm)[None], assume_proper=True)
            arch_motion = local @ (
                r[0] - torch.eye(3, device=ref.device, dtype=ref.dtype)
            ).T + drift.mean(0)
            rigid = ref + torch.where(
                drift.abs().amax() > 0, arch_motion, torch.zeros_like(arch_motion)
            )
            base = base.index_copy(0, self.lower, rigid)
        base = self.contact(base)
        lower = (face[200:] @ self.basis[200:].flatten(1)).reshape_as(base)
        branches = []
        for j, eye in enumerate(eyes):
            i = torch.where(self.isolation.cage[:, j] > 0)[0]
            phase = controls[3 + j].clamp(0, 1)
            start = self.rest[i] + delta[3 + j, i]
            closed = self.rest[i] + lower[i] + self.xr[12 + j, i]
            raw = self.rest[i] + delta[1 + j, i]
            contact = (
                self.groups["eyelid_thickness"][i]
                + self.groups["eyelid_shrinkwrap"][i]
                + 0.64 * self.groups["eyelid_keepabove"][i]
            ).clamp(0, 1)[:, None]
            axis = eye.basis[:, 2]
            arc = sweep(
                start,
                closed,
                raw,
                phase,
                eye.center,
                axis,
                rotation[j] @ axis,
                eye.dimensions,
                contact,
            )
            branches.append(base.index_copy(0, i, arc))
        # Subdivide deltas to retain the exact stored neutral, including the
        # last few microns of numerical differences in the static conversion.
        surface = self.surface + self.isolation.combine(
            base - self.rest, *(b - self.rest for b in branches)
        )
        cage = base
        for j, branch in enumerate(branches):
            cage = cage + (branch - base) * self.isolation.cage[:, j : j + 1]
        return self._pose(cage, rotation, surface)

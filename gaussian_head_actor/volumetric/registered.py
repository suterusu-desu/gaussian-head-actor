# SPDX-License-Identifier: MIT
"""Local, separately drivable eye closures compiled against a neutral cage."""

from __future__ import annotations

import numpy as np
import torch


class LidMotion:
    """Replace only the two closure components in a full-rank PCA control map.

    All other controls use the unmodified fitted subject basis. The closure
    travels around the eye, not through the straight chord of its sphere. A
    midpoint corrector captures any remaining canthus contact. The index
    sets, centres and wet rims are part of the external rig, never a screen
    space eyelid matte.
    """

    def __init__(self, data, names, weights, groups, count):
        device = weights.device

        def array(key, shape, dtype=torch.float32):
            a = data[key]
            if a.shape != shape or not np.all(np.isfinite(a)):
                raise ValueError(f"Invalid fitted blink field {key}")
            if dtype == torch.long and a.dtype.kind not in "iu":
                raise ValueError(f"Nonintegral fitted indices in {key}")
            return torch.as_tensor(a, device=device, dtype=dtype)

        self.rows = array("blink_rows", (2,), torch.long)
        if self.rows.tolist() != [names.index("eyes_closed_" + s) for s in ("l", "r")]:
            raise ValueError("Closure controls disagree with the mapping")
        self.inverse = array("blink_inverse", (383, 2))
        self.controls = weights.index_select(0, self.rows)
        expected = torch.eye(68, device=device)[:, self.rows]
        if not torch.allclose(weights @ self.inverse, expected, atol=2.0e-5):
            raise ValueError("Closure decoder does not isolate the named controls")
        self.regional = "regional_delta" in data
        if self.regional:
            self.control_inverse = array("control_inverse", (383, 68))
            if not torch.allclose(
                weights @ self.control_inverse, torch.eye(68, device=device), atol=2e-5
            ):
                raise ValueError(
                    "Control inverse does not isolate the named directions"
                )
            self.delta = array("regional_delta", (68, count, 3)).reshape(68, -1)
            idx = data["lining_ids"]
            n = len(idx)
            self.lining = array("lining_ids", (n,), torch.long)
            if (
                not n
                or idx.min() < 0
                or idx.max() >= count
                or len(np.unique(idx)) != n
                or not groups["mouth_sock"][idx].all()
            ):
                raise ValueError("Invalid mouth lining support")
            self.strength = array("lining_weight", (n,))
            if not ((self.strength >= 0) & (self.strength <= 1)).all():
                raise ValueError("Invalid mouth lining weights")
            self.coords = array("lining_coords", (n, 4))
            self.low, self.high = [
                torch.as_tensor(
                    np.flatnonzero(groups[k + "_teeth_and_gums"]), device=device
                )
                for k in ("lower", "upper")
            ]
            self.arch = array("arch_fit", (4, len(self.low)))
            self.down = array("down", (3,))
        self.curves = []
        self.rims = []
        used = np.zeros(count, bool)
        for side in ("left", "right"):

            def ids(suffix, side=side):
                key = side + "_" + suffix
                n = len(data[key])
                a = array(key, (n,), torch.long)
                sel = data[key]
                if (
                    n == 0
                    or sel.min() < 0
                    or sel.max() >= count
                    or len(np.unique(sel)) != n
                    or not np.all(groups[side][sel] & groups["skin"][sel])
                ):
                    raise ValueError(f"Invalid lid support: {side} {suffix}")
                return a

            vertices = ids("ids")
            sel = data[side + "_ids"]
            if used[sel].any():
                raise ValueError("Overlapping blink controls")
            used[sel] = True
            centre = array(side + "_centre", (3,))
            delta = array(side + "_delta", (len(vertices), 3))
            mid = array(side + "_mid", (len(vertices), 3))
            self.curves.append((vertices, centre, delta, mid))
            self.rims.append((ids("upper"), ids("lower")))
        self.rims.reverse()  # renderer iteration order is right, left

    def separate(self, expr, weights, openxr):
        if openxr is not None:
            closure = openxr[self.rows]
            rest = openxr.index_fill(0, self.rows, 0.0) @ weights
        else:
            closure = (expr @ self.inverse).clamp(0.0, 1.0)
            rest = expr - closure @ self.controls
            # Roundoff from projecting a pure control must not activate scalp
            # coefficients. Preserve every component of a genuine mixed pose.
            tol = 16 * torch.finfo(expr.dtype).eps * expr.abs().amax()
            rest = torch.where(rest.abs().amax() <= tol, torch.zeros_like(rest), rest)
        return rest, closure.clamp(0.0, 1.0)

    def condition(self, nonblink, openxr, offset):
        if not self.regional:
            return offset
        active = nonblink @ self.control_inverse if openxr is None else openxr
        active = active.index_fill(0, self.rows, 0.0)
        offset = offset + (active @ self.delta).reshape(-1, 3)
        lower = offset[self.low]
        opening = torch.median((lower - offset[self.high].mean(0)) @ self.down)
        u = ((opening - 1.0) / 5.0).clamp(0, 1)
        amount = u.square() * (3 - 2 * u) * self.strength
        transport = self.coords @ (self.arch @ lower)
        change = (transport - offset[self.lining]) * amount[:, None]
        return offset.index_add(0, self.lining, change)

    def pose(self, rest, offset, amounts):
        result = rest + offset
        for weight, (ids, centre, delta, mid) in zip(
            amounts.unbind(), self.curves, strict=True
        ):
            start = rest[ids] - centre
            norm = lambda v: torch.linalg.vector_norm(v, dim=-1, keepdim=True)
            target = start + delta
            here = start + weight * delta
            r = norm(here)
            desired = torch.lerp(norm(start), norm(target), weight)
            diff = weight * delta + here * ((desired - r) / r.clamp_min(1.0e-7))
            diff = diff + 4 * weight * (1 - weight) * mid
            result = result.index_add(0, ids, diff)
        return result


class GlobeContact:
    """Transport lid clearance with the rotating cornea, in skull coordinates.

    For every nearby surface point, track the increase in the globe support
    function along its radial direction. A Lipschitz upper envelope spreads
    positive displacements along both sides of the wet rim. Tangential smoothing
    avoids following the individual facets of the cornea. Zero rotation is
    exactly the identity, including on a fitted closure.
    """

    def __init__(self, rest, joints, groups):
        self.stencils = []
        for j, name in enumerate(("left", "right"), start=2):

            def indices(mask, name=name):
                return torch.as_tensor(
                    np.flatnonzero(groups[name] & mask), device=rest.device
                )

            eye = rest[indices(groups["eye_exteriors"])] - joints[j]
            if not len(eye):
                raise ValueError("No external globe surface")
            radius = torch.linalg.vector_norm(eye, dim=1).median()
            skin = indices(groups["skin"])
            r = torch.linalg.vector_norm(rest[skin] - joints[j], dim=1)
            ids = skin[r < 1.6 * radius]
            pos = rest[ids] - joints[j]
            direction = torch.nn.functional.normalize(pos, dim=1)
            close = torch.linalg.vector_norm(pos, dim=1) < 1.3 * radius
            if not close.any():
                raise ValueError("No skin in contact with the globe")
            dist = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
            kernel = torch.softmax(-0.5 * (dist / (0.13 * radius)).square(), dim=1)
            rays = direction[close]
            support = rays @ eye.T
            self.stencils.append(
                (j, ids, direction, rays, eye, support, 0.18 * dist[:, close], kernel)
            )

    def pose(self, vertices, rotations):
        identity = torch.eye(3, device=vertices.device, dtype=vertices.dtype)
        for j, ids, direction, rays, eye, support, cost, kernel in self.stencils:
            change = (rays @ (rotations[j] - identity)) @ eye.T
            delta = (support + change).amax(1) - support.amax(1)
            extension = (delta[None] - cost).amax(1).clamp_min(0)
            distance = 1.14 * (kernel @ extension)
            vertices = vertices.index_add(0, ids, distance[:, None] * direction)
        return vertices


def joint_positions(joints, parents, rotations, shift):
    """Accumulate displacements, preserving bind positions at identity exactly.

    The point represented by each joint is acted on by its parent. Round-off
    from subtracting two large translations must not displace an attached
    strand when the only moving joint is inside the face.
    """
    delta = rotations - torch.eye(3, device=joints.device, dtype=joints.dtype)
    motion = []
    for i, parent in enumerate(parents):
        if parent < 0:
            motion.append(shift)
        else:
            bone = joints[i] - joints[parent]
            motion.append(motion[parent] + delta[parent] @ bone)
    return joints + torch.stack(motion)


def displacement_skinning(bind, joints, weights, parents, rotations, shift):
    """Rest-relative FK/LBS avoids moving vertices by rounding J - J at rest."""
    identity = torch.eye(3, device=bind.device, dtype=bind.dtype)
    delta = rotations - identity
    offsets = []
    for i, parent in enumerate(parents):
        if parent < 0:
            t = shift - delta[i] @ joints[i]
        else:
            t = offsets[parent] + (delta[parent] - delta[i]) @ joints[i]
        offsets.append(t)
    R = torch.einsum("jv,jkl->vkl", weights, delta)
    T = weights.T @ torch.stack(offsets)
    return bind + (torch.einsum("vkl,vl->vk", R, bind) + T)

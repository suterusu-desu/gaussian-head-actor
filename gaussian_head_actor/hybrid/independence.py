"""Anatomical independence on the final subdivided mesh and every splat."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import torch
from torch import Tensor

from .wetting import smooth


def interpolate(vertex: Tensor, faces: Tensor, face: Tensor, bary: Tensor):
    return (vertex[faces[face.long()]] * bary[:, :, None]).sum(1)


def cage_bands(groups: Mapping[str, Tensor], neck: Tensor) -> dict[str, Tensor]:
    """Build semantic protection without relying on Gaussian part labels."""
    g = groups
    result = {
        "neck": neck,
        "nose": g["nose_region"],
        "chin": g["chin_region"],
        "lips": g["upper_lip"] + g["lower_lip"],
        "oral": g["teeth"] + g["tongue"] + g["mouth_sock"],
        "ears": g["ears"],
    }
    for area in ("cheek", "infraorbital", "zygomatic", "brow", "parotid"):
        result[area] = g["left_" + area + "_region"] + g["right_" + area + "_region"]
    return {key: v.float().clamp(0, 1) for key, v in result.items()}


def lid_support(
    groups: Mapping[str, Tensor], xr: Tensor, bands: Mapping[str, Tensor]
) -> Tensor:
    """Use actual blink and ipsilateral gaze displacement, limited to the orbital tissue."""
    if xr.ndim != 3 or xr.shape[0] != 68 or xr.shape[2] != 3:
        raise ValueError("expected native [68,V,3] displacement in mm")
    movable = []
    g = groups
    stop = torch.stack(list(bands.values())).amax(0) > 0.5
    for j, side in enumerate(("left", "right")):
        orbital = (
            g["eye_sockets"]
            + g["eyelid_keepabove"]
            + g["eyelid_shrinkwrap"]
            + g["eyelid_thickness"]
            + g[side + "_orbital_region"]
        )
        allowed = (g[side] > 0.5) & (orbital > 0.05) & ~stop & (g["eyes"] < 0.01)
        blink = smooth((xr[12 + j].norm(dim=1) - 0.005) / 0.7)
        follow = smooth((xr[14 + j : 22 : 2].norm(dim=2).amax(0) - 0.015) / 0.45)
        movable.append(torch.maximum(blink, follow) * allowed)
    return torch.stack(movable, 1)


class Subdivision:
    """Ordered sparse row sums for a fixed Catmull-Clark stencil.

    Identity and dense matrices are accepted for small synthetic meshes.
    """

    def __init__(self, matrix: Tensor | None = None):
        self.matrix = matrix
        if matrix is not None:
            if matrix.ndim != 2 or not matrix.is_floating_point():
                raise ValueError("expected a rectangular subdivision matrix")
            if matrix.layout != torch.strided:
                a = matrix.to_sparse_coo().coalesce()
                i, j = a.indices()
                self.lengths = torch.bincount(i, minlength=a.size(0))
                self.col = j
                self.value = a.values()
                if not torch.isfinite(self.value).all() or (self.value < 0).any():
                    raise ValueError("invalid subdivision weights")
            elif not torch.isfinite(matrix).all() or (matrix < 0).any():
                raise ValueError("invalid subdivision weights")
            unity = self(
                torch.ones(
                    (matrix.size(1), 1), device=matrix.device, dtype=matrix.dtype
                )
            )
            if not torch.allclose(unity, torch.ones_like(unity), atol=2.0e-5):
                raise ValueError("subdivision does not preserve constants")

    def __call__(self, value: Tensor):
        if self.matrix is None:
            return value
        if self.matrix.layout == torch.strided:
            return self.matrix @ value
        terms = value[self.col] * self.value[:, None]
        return torch.segment_reduce(terms, "sum", lengths=self.lengths)


class EyeIsolation:
    """Separate before nonlinear inference, then again before face Jacobians.

    A site barely touching a moving corner will still receive its triangle's
    rotation. Freeze the whole star of every protected or mixed-side host.
    """

    def __init__(
        self,
        subdivide: Subdivision,
        faces: Tensor,
        support: Tensor,
        bands: Mapping[str, Tensor],
        *,
        owners: Tensor | None = None,
    ):
        if support.ndim != 2 or support.shape[1] != 2 or not len(bands):
            raise ValueError("expected two ocular supports and named protected regions")
        if (
            not torch.isfinite(support).all()
            or (support < 0).any()
            or (support.sum(1) > 1).any()
        ):
            raise ValueError("invalid cage support")
        self.subdivide = subdivide
        self.faces = faces.long()
        self.keys = tuple(bands)
        cage = torch.stack(list(bands.values()), 1).to(support)
        if len(cage) != len(support) or not torch.isfinite(cage).all():
            raise ValueError("invalid protection field")
        self.cage = support * (cage.amax(1, keepdim=True) <= 0.5)
        self.bands = subdivide(cage)
        if faces.min() < 0 or faces.max() >= len(self.bands):
            raise IndexError("invalid surface face")
        permitted = subdivide(self.cage) > 0
        overlap = permitted[self.faces].any(1).all(1)
        blocked = (self.bands.amax(1)[self.faces] > 0.5).any(1) | overlap
        if owners is not None:
            # Never permit an opposite-side host on a mixed seam.
            if owners.shape != (len(permitted),):
                raise ValueError("invalid anatomical sides")
            side = owners[self.faces]
            permitted = permitted & (owners[:, None] == owners.new_tensor([0, 1]))
            blocked = blocked | (side.amin(1) != side.amax(1))
        permitted[self.faces[blocked].flatten()] = False
        self.permitted = permitted
        self.by_face = permitted[self.faces].any(1)

    def combine(self, base: Tensor, left: Tensor, right: Tensor) -> Tensor:
        """Combine absolute *cage* positions. An occluded neighbor cannot leak."""
        value = self.subdivide(base)
        for j, pose in enumerate((left, right)):
            delta = self.subdivide((pose - base) * self.cage[:, j : j + 1])
            value = value + torch.where(self.permitted[:, j : j + 1], delta, 0.0)
        return value

    def site_bands(self, face: Tensor, bary: Tensor):
        if (
            bary.shape != (len(face), 3)
            or not torch.isfinite(bary).all()
            or (bary < 0).any()
            or not torch.allclose(bary.sum(1), torch.ones_like(bary[:, 0]), atol=1.0e-5)
        ):
            raise ValueError("expected convex triangle weights")
        return dict(zip(self.keys, interpolate(self.bands, self.faces, face, bary).T))


@dataclass(frozen=True)
class Displacement:
    changed: int
    outside: int
    maxima: dict[str, float]


def assert_independent(
    reference, posed, allowed: Tensor, *, require_motion=True
) -> Displacement:
    """Check all centers, orientations, scales, opacity, DC and SH1–3 individually."""
    if allowed.ndim != 1 or allowed.dtype != torch.bool:
        raise ValueError("one bool permission per physical Gaussian required")

    def fields(cloud):
        return (
            cloud.x,
            cloud.q,
            cloud.scale,
            cloud.opacity,
            cloud.sh[:, :1],
            cloud.sh[:, 1:],
        )

    deltas = []
    for a, b in zip(fields(reference), fields(posed)):
        if (
            len(a) != len(allowed)
            or b.shape != a.shape
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError("population mismatch or non-finite material")
        deltas.append((a - b).abs().reshape(len(a), -1).amax(1))
    change = torch.stack(deltas, 1)
    changed = change.amax(1) > 0
    outside = changed & ~allowed
    maxima = (change * ~allowed[:, None]).amax(0)
    names = ("center", "quaternion", "scale", "opacity", "dc", "high")
    result = Displacement(
        int(changed.sum()), int(outside.sum()), dict(zip(names, maxima.tolist()))
    )
    if outside.any() or change[:, 3].any() or (require_motion and not changed.any()):
        raise AssertionError(f"ocular independence failure {result}")
    return result


@torch.no_grad()
def check_commands(materialize: Callable, held: Tensor, allowed: Tensor):
    """Cloud-only locality helper. Use check_actor to also reject inert gaze."""
    if held.ndim != 2 or held.shape[1] != 24 or not len(held):
        raise ValueError("expected held [N,24] authoring controls")
    results = []
    for controls in held:
        reference = materialize(controls)
        assert_independent(
            reference,
            materialize(controls),
            torch.zeros_like(allowed[:, 0]),
            require_motion=False,
        )
        for side in (0, 1):
            other = controls.clone()
            other[3 + side] = 1.0 if controls[3 + side] < 0.5 else 0.0
            results.append(
                assert_independent(reference, materialize(other), allowed[:, side])
            )
        for yaw, pitch in ((-30.0, 0.0), (26.0, -16.0), (0.0, 20.0)):
            other = controls.clone()
            other[13:15] = other.new_tensor((yaw, pitch))
            results.append(
                assert_independent(
                    reference, materialize(other), allowed.any(1), require_motion=False
                )
            )
    return results


@torch.no_grad()
def check_actor(
    evaluate: Callable,
    held: Tensor,
    site_support: Tensor,
    surface_support: Tensor,
    *,
    midline: float,
):
    """Test actual bare vertices, globe rotation, and all Gaussian fields.

    evaluate(command) returns a pose and materialized Gaussian population.
    Hemisphere assignment uses the canonical centers independently of
    anatomical or part membership, including all long external filaments.
    """
    if held.ndim != 2 or held.shape[1] != 24 or not len(held):
        raise ValueError("non-empty held controls required")
    canonical = evaluate(torch.zeros_like(held[0]))[1]
    sides = (canonical.x[:, 0] < midline).long()
    output = []
    for command in held:
        initial, original = evaluate(command)
        repeat, twice = evaluate(command)
        if not torch.equal(initial.vertices, repeat.vertices) or not torch.equal(
            initial.eye_rotation, repeat.eye_rotation
        ):
            raise AssertionError("non-deterministic bare pose")
        assert_independent(
            original, twice, torch.zeros_like(site_support[:, 0]), require_motion=False
        )
        for j in (0, 1):
            for close in (0.0, 0.5, 1.0):
                a = command.clone()
                a[3 + j] = close
                current, posed = evaluate(a)
                difference = (current.vertices != initial.vertices).any(1)
                if (difference & ~surface_support[:, j]).any():
                    raise AssertionError("blink changed protected subdivided vertices")
                if not torch.equal(current.eye_rotation, initial.eye_rotation):
                    raise AssertionError("wink moved the eyeball")
                allowed = site_support[:, j] & (sides == j)
                output.append(
                    assert_independent(
                        original,
                        posed,
                        allowed,
                        require_motion=bool(a[3 + j] != command[3 + j]),
                    )
                )
        for yaw, pitch in ((-30.0, 0.0), (26.0, -16.0), (0.0, 20.0)):
            a = command.clone()
            a[13:15] = a.new_tensor((yaw, pitch))
            current, posed = evaluate(a)
            if (a[13:15] != command[13:15]).any():
                for j in (0, 1):
                    if torch.equal(current.eye_rotation[j], initial.eye_rotation[j]):
                        raise AssertionError("gaze produced no optical rotation")
            changed = (current.vertices != initial.vertices).any(1)
            if (changed & ~surface_support.any(1)).any():
                raise AssertionError("gaze changed protected subdivided vertices")
            output.append(
                assert_independent(
                    original, posed, site_support.any(1), require_motion=False
                )
            )
            for j in (0, 1):
                wink = a.clone()
                wink[3 + j] = 0.0 if a[3 + j] > 0.5 else 1.0
                single, volume = evaluate(wink)
                if (
                    (single.vertices != current.vertices).any(1)
                    & ~surface_support[:, j]
                ).any():
                    raise AssertionError("wink with gaze crossed the orbital boundary")
                if not torch.equal(single.eye_rotation, current.eye_rotation):
                    raise AssertionError("wink changed a held gaze")
                output.append(
                    assert_independent(posed, volume, site_support[:, j] & (sides == j))
                )
    return output

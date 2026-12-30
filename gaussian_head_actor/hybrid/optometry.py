"""Photographic calibration of paired globe geometry, light and pigment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import least_squares
from torch import Tensor

from .eye import EyeShape, KeyLight
from .manifold import Camera


@dataclass(frozen=True)
class Landmarks:
    """Image measurements in calibrated pixel coordinates, y increasing down."""

    camera: Camera
    pupil: Tensor  # (2,)
    limbus: Tensor  # (n,2) points on the apparent iris boundary
    highlight: Tensor  # (2,) centroid of the reflected area source
    highlight_edge: Tensor  # (m,2)
    rotation: Tensor  # gaze rotation in head coordinates
    lids: Tensor  # (k,3) external vertices, open and closed


def _array(value):
    return value.detach().double().cpu().numpy()


def _unit(value):
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1.0e-12)


def _dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def fit_shapes(
    priors: list[EyeShape],
    observations: list[list[Landmarks]],
    key: KeyLight,
    *,
    clearance=0.15,
    max_evaluations=100,
):
    """Fit metric shells and a shared key to one or several gaze observations.

    The native rim is a constraint only. No skin vertex is moved. The solve
    uses a bounded drift from each measured pivot and optical axis. It returns
    per-view signed lid distances for inspection, including unsupported poses.
    """
    if (
        not priors
        or len(priors) != len(observations)
        or any(not seq for seq in observations)
    ):
        raise ValueError("need measurements for each eye")
    for prior in priors:
        prior.validate()
    data = []
    for seq in observations:
        shots = []
        for obs in seq:
            if len(obs.limbus) < 3 or len(obs.highlight_edge) < 3 or len(obs.lids) < 1:
                raise ValueError("insufficient optical boundary measurements")
            pixels = torch.cat(
                (obs.pupil[None], obs.limbus, obs.highlight[None], obs.highlight_edge),
                0,
            )
            xy = _array(pixels)
            K, W = _array(obs.camera.K), _array(obs.camera.W)
            rays = _unit(np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(K).T @ W[:3, :3])
            shots.append(
                (
                    _array(obs.camera.origin),
                    rays,
                    len(obs.limbus),
                    _array(obs.rotation),
                    _array(obs.lids),
                )
            )
        data.append(shots)

    original = [
        (_array(p.center), _array(p.basis()), _array(p.dimensions)) for p in priors
    ]
    reference = _unit(_array(key.direction))
    right = np.eye(3)[np.abs(reference).argmin()]
    right = _unit(np.cross(reference, right))
    tangents = np.stack((right, np.cross(reference, right)))
    limits = np.array([0.8, 0.68, 0.76, 0.115, 0.08, 0.15, 0.37, 0.36, 0.35, 0.29])

    def decode(params):
        results = []
        for (center, basis, dims), u in zip(
            original, params[:-3].reshape(-1, 10) * limits
        ):
            axis = _unit(basis[:, 2] + basis[:, :2] @ u[3:5])
            x = _unit(np.cross(axis, basis[:, 1]))
            results.append(
                (
                    center + u[:3],
                    np.stack((x, np.cross(x, axis), axis), 1),
                    dims + u[5:],
                )
            )
        return results, _unit(reference + params[-3:-1] @ tangents), params[-1]

    def residual(params, diagnose=False):
        eyes, source, angle = decode(params)
        errors = [params[:-3] * 1.45]
        gaps = []
        for (center, basis, dims), views, (_, _, prior) in zip(eyes, data, original):
            radius, offset, dome, plane, iris = dims

            def join(v):
                r, d, c = v[:3]
                axial = (r * r + d * d - c * c) / (2 * d)
                return np.sqrt(max(0.01, r * r - axial * axial))

            errors.append(
                np.array(
                    [
                        4.0 * (join(dims) - join(prior)),
                        3.0 * (offset + dome - prior[1] - prior[2]),
                    ]
                )
            )
            for origin, rays, count, rot, lids in views:
                A = rot @ basis
                axis = A[:, 2]
                cap_center = center + offset * axis
                diff = cap_center - origin
                cap = dome**2 - (np.cross(diff, rays) ** 2).sum(1)
                z = _dot(diff, rays) - np.sqrt(np.maximum(1.0e-6, cap))[:, None]
                hit = origin + rays * z
                n = _unit(hit - cap_center)
                cos = -_dot(n, rays)
                eta = 1.0 / 1.336
                ref = (
                    eta * rays
                    + (eta * cos - np.sqrt(1.0 - eta**2 * (1.0 - cos**2))) * n
                )
                position = hit + ref * (plane - _dot(hit - center, axis)) / _dot(
                    ref, axis
                ).clip(max=-1.0e-5)
                uv = (position - center) @ A[:, :2]
                errors.append(uv[0] * 9.5)
                errors.append((np.linalg.norm(uv[1 : count + 1], axis=1) - iris) * 1.35)
                errors.append(np.minimum(cap, 0.0) * 0.65)
                refl = rays + 2.0 * cos * n
                errors.append((refl[count + 1] - source) * 11.0)
                arc = np.arccos(
                    np.clip(_dot(refl[count + 2 :], source), -0.99999, 0.99999)
                )
                errors.append((arc[:, 0] - angle) * 1.45)
                shield = np.minimum(
                    np.linalg.norm(lids - center, axis=1) - radius,
                    np.linalg.norm(lids - cap_center, axis=1) - dome,
                )
                gaps.append(shield)
                errors.append(7 * np.minimum(np.sort(shield)[:16] - clearance, 0.0))
        return gaps if diagnose else np.concatenate(errors)

    n = len(priors) * 10 + 2
    result = least_squares(
        residual,
        np.r_[np.zeros(n), float(key.radius)],
        bounds=(np.r_[np.full(n, -1.0), 0.01], np.r_[np.ones(n), 1.3]),
        loss="soft_l1",
        max_nfev=max_evaluations,
    )
    if not np.isfinite(result.cost):
        raise ArithmeticError("optical fit diverged")
    eyes, source, angle = decode(result.x)
    t = priors[0].center.new_tensor
    measured = [
        EyeShape(t(center), t(A[:, 2]), t(A[:, 1]), t(dims)) for center, A, dims in eyes
    ]
    for eye in measured:
        eye.validate()
    return (
        measured,
        KeyLight(t(source), key.radiance, t(angle)),
        residual(result.x, True),
    )


@dataclass(frozen=True)
class Exposure:
    """A photograph with *unoccluded* iris and sclera samples marked.

    Masks must exclude the lid margin, lashes and reflections. Gain can
    supply a per-pixel estimate of diffuse illumination to remove.
    """

    camera: Camera
    rotation: Tensor
    color: Tensor
    iris: Tensor
    sclera: Tensor
    gain: Tensor | float = 1.0


def _chart(samples, shape, *, periodic=False):
    h, w = shape
    acc = np.zeros((h, w, 4))
    for uv, colors, weight in samples:
        xy = (uv + 1) * np.array([w if periodic else w - 1, h - 1]) * 0.5
        if periodic:
            xy[:, 0] -= 0.5
        corner = np.floor(xy).astype(np.int64)
        rgba = np.c_[colors, np.ones(len(colors))]
        for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
            dest = corner + [x, y]
            mass = np.prod(1.0 - np.abs(xy - dest), axis=1) * weight
            i, j = dest.T
            np.add.at(
                acc,
                (j.clip(0, h - 1), i % w if periodic else i.clip(0, w - 1)),
                rgba * mass[:, None],
            )
    seen = acc[:, :, 3] > 1.0e-4
    if not seen.any():
        raise ValueError("no visible pigment in source photos")
    rgb = acc[:, :, :3] / np.maximum(1.0e-8, acc[:, :, 3:])
    yy, xx = np.mgrid[:h, :w]
    if not periodic:
        # Unobserved superior iris receives a homologous radial sample.
        mirror = ~seen & seen[::-1]
        rgb[mirror] = rgb[::-1][mirror]
        known = seen | mirror
    else:
        known = seen
    method = ("nearest", "wrap" if periodic else "nearest", "nearest")
    nearest = distance_transform_edt(
        ~known, return_distances=False, return_indices=True
    )
    extended = rgb[tuple(nearest)]
    # Suppress extrapolated vessel streaks in regions without coverage.
    base = gaussian_filter(extended, (max(1, h / 40), max(1, h / 40), 0), mode=method)
    distance = distance_transform_edt(~known)
    fade = np.exp(-((distance / max(h / 24, 1)) ** 2))[:, :, None]
    return base + (extended - base) * fade, seen


@torch.no_grad()
def measure_pigment(shape: EyeShape, photos: list[Exposure], *, resolution=257):
    """Accumulate visibility-qualified, refracted samples in eye coordinates.

    Returns the two RGB charts and **measured support** separately. Unseen
    data continued across a chart boundary never counts as a measurement.
    """
    from .eye import trace

    if resolution < 5:
        raise ValueError("invalid chart resolution")
    iris, sclera = [], []
    for shot in photos:
        cam = shot.camera
        if (
            shot.color.shape != (cam.height, cam.width, 3)
            or shot.iris.shape != shot.color.shape[:2]
            or shot.sclera.shape != shot.iris.shape
        ):
            raise ValueError("mismatched eye photograph or support")
        if (shot.iris & shot.sclera).any():
            raise ValueError("iris and sclera masks must be disjoint")
        ids = torch.where((shot.iris | shot.sclera).flatten())[0]
        rays = cam.rays(ids)
        path = trace(
            cam.origin,
            rays,
            shape.center,
            shot.rotation @ shape.basis(),
            shape.dimensions,
            shape.center.new_tensor([0.32, 0.18, 0.94, 0.82]),
        )
        gain = torch.as_tensor(shot.gain).to(shot.color)
        color = shot.color.reshape(-1, 3)[ids] / gain.expand_as(shot.color).reshape(
            -1, 3
        )[ids].clamp_min(0.1)
        valid = path.valid & torch.isfinite(color).all(1) & (color.amax(1) < 1.5)
        for mask, uv, out, tissue in (
            (shot.iris, path.iris_uv, iris, path.iris_weight),
            (shot.sclera, path.sclera_uv, sclera, 1 - path.iris_weight),
        ):
            take = (
                valid
                & mask.flatten()[ids]
                & (tissue[:, 0] > 0.3)
                & (uv.abs().amax(1) <= 1)
            )
            out.append((_array(uv[take]), _array(color[take]), _array(tissue[take, 0])))
    tex, im = _chart(iris, (resolution, resolution))
    outer, sm = _chart(sclera, (resolution, 2 * resolution), periodic=True)

    def image(x):
        return shape.center.new_tensor(x).permute(2, 0, 1).contiguous()

    return image(tex), image(outer), im, sm

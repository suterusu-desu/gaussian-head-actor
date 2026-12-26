# SPDX-License-Identifier: MIT
"""Initialize a dominant studio lamp from measured binocular reflections.

The fit uses native, training-only photographs and the posed globe markers.
Recovered power and width are effective finite-emitter estimates. Sensor blur,
clipping, partial occlusion and exposure can bias them. They initialize a
single scene light, never an independently brightened iris or a texture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from gaussian_capture.relight.light import Lamp

from .ocular import Globe, camera_samples, dot, transport
from .render import decode


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    return torch.as_tensor(np.array(value, copy=True))


def _camera(value, n):
    matrix = _cpu(value).double()
    if matrix.shape != (n, n) or not torch.isfinite(matrix).all():
        raise ValueError("invalid native camera")
    return matrix


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-12)


def _triple(value):
    return tuple(map(float, value))


@dataclass(frozen=True)
class CornealKey:
    """A distant emitter in head or camera axes, in linear irradiance."""

    frame: str
    toward: tuple[float, float, float]
    power: tuple[float, float, float]
    radius: float
    views: int
    median_error_px: float

    def lamp(self, w=None):
        """Return a Lamp in the scene frame for a world-to-camera matrix W."""
        axis = self.toward
        if self.frame == "camera":
            if w is None:
                raise ValueError("camera-relative source needs a view")
            axis = _triple(np.asarray(axis) @ _camera(w, 4).numpy()[:3, :3])
        return Lamp(axis, self.power, radius=self.radius)


@dataclass(frozen=True)
class _Glint:
    ix: int
    side: int
    where: np.ndarray
    toward: np.ndarray
    radius: float
    power: np.ndarray
    confidence: float
    footprint: float
    w: np.ndarray
    k: np.ndarray


def _detect(g, frame, w, k, image, mask, index):
    """One independent glint estimate on a physical corneal aperture."""
    from scipy.ndimage import gaussian_filter, label, maximum_filter

    anchor = w[:3, :3] @ g.apex + w[:3, 3]
    radius = float(g.bulge[0])
    if anchor[2] <= radius:
        return None
    center = (k @ anchor)[:2] / anchor[2]
    scale = math.sqrt(float(k[:2, :2].det()))
    size = scale * radius / float(anchor[2])
    if size < 2.0:
        return None
    # Conservative pinhole bounds of the entire spherical cap.
    extent = (
        radius
        * (torch.linalg.norm(k[:2, :2], dim=1) + (center - k[:2, 2]).abs())
        / (anchor[2] - radius)
    )
    x0, y0 = (center - extent).floor().long().clamp_min(0).tolist()
    x1, y1 = (center + extent).ceil().long().tolist()
    y1 = min(y1, image.shape[0])
    x1 = min(x1, image.shape[1])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    yy, xx = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing="ij")
    xy = torch.stack([xx, yy], -1).to(w) + 0.5
    origin, view = camera_samples(xy, w, k)
    hit = transport(g, origin, view)
    # Discard the tangent annulus and boundary mixture for calibration only.
    usable = (
        (hit.corneal_weight[..., 0] > 0.96)
        & (hit.coordinate.norm(dim=-1) < 1.0)
        & (dot(hit.normal, view)[..., 0] > 0.5)
    )
    if mask is not None:
        coverage = _cpu(mask[y0:y1, x0:x1])
        if coverage.ndim == 3:
            coverage = coverage[..., index]
        usable &= coverage > 0.5
    valid = usable.numpy()
    if valid.sum() < 6:
        return None
    patch = _cpu(image[y0:y1, x0:x1])
    if patch.dtype == torch.uint8:
        patch = patch.double() / 255.0
    elif (
        not patch.is_floating_point()
        or not torch.isfinite(patch).all()
        or (patch < 0.0).any()
        or (patch > 1.0).any()
    ):
        raise ValueError("expected a native sRGB image")
    rgb = decode(patch).numpy()
    gray = rgb.min(2)
    contrast = gray - gaussian_filter(gray, max(size * 0.28, 0.9))
    high = np.where(valid, contrast, 0.0)
    peak = high.max()
    if peak < 0.035:
        return None
    maxima = (high == maximum_filter(high, size=max(3, int(size * 0.25)))) & (
        high > 0.65 * peak
    )
    # Numerically differentiate the mirror map in both native pixel axes.
    # In the orthographic limit this determinant tends to 4/R_px^2.
    direction = hit.specular.numpy()
    dy, dx = np.gradient(direction, axis=(0, 1))
    solid = np.linalg.norm(np.cross(dx, dy), axis=-1)
    best = None
    for yi, xi in zip(*np.where(maxima), strict=True):
        rho = np.hypot(xx.numpy() - x0 - xi, yy.numpy() - y0 - yi) / size
        region = (rho < 0.54) & valid
        surround = region & (rho > 0.28)
        if surround.sum() < 4:
            continue
        floor = np.percentile(rgb[surround], 30, axis=0)
        excess = np.maximum(rgb - floor, 0.0)
        flux = excess.min(2)
        height = flux[yi, xi]
        if height < 0.06:
            continue
        groups, _ = label(region & (flux > 0.15 * height))
        active = groups == groups[yi, xi]
        if active.sum() < 3:
            continue
        measure = solid[active] / hit.fresnel[..., 0].numpy()[active].clip(min=1.0e-7)
        energy = (excess[active] * measure[:, None]).sum(0)
        mass = flux[active] * measure
        if mass.sum() <= 0:
            continue
        pos = np.average(xy.numpy()[active], axis=0, weights=mass)
        o, v = camera_samples(torch.from_numpy(pos).to(w), w, k)
        d = transport(g, o, v).specular.numpy()
        # Over a uniform spherical disk, 1-cos(theta) is uniform in solid angle.
        m = np.average(1.0 - (direction[active] @ d).clip(-1.0, 1.0), weights=mass)
        width = math.acos(np.clip(1.0 - 2.0 * m, -1.0, 1.0))
        if not 0.0 < width < math.pi / 2:
            continue
        separation = np.linalg.norm(pos - xy.numpy()[yi, xi]) / size
        chroma = energy.min() / max(energy.max(), 1.0e-8)
        truncation = np.average(rho[active] > .45, weights=mass)
        score = height * chroma**2 / (1.0 + separation**2 / max(m, 1.0e-7))
        score *= (1.-truncation)**4 / width
        if best is None or score > best.confidence:
            best = _Glint(
                frame, index, pos, d, width, energy, score, size, w.numpy(), k.numpy()
            )
    return best


def _fit(globe, hits, frame, minimum):
    from scipy.optimize import least_squares

    cam = frame == "camera"
    side = np.array([z.side for z in hits])
    w = np.stack([z.w for z in hits])
    k = np.stack([z.k for z in hits])
    R = w[:, :3, :3]
    d = np.stack([z.toward for z in hits])
    if cam:
        d = (R @ d[..., None])[:, :, 0]
    radius = np.array([z.radius for z in hits])
    conf = np.array([z.confidence for z in hits])
    conf = (conf / max(np.median(conf), 1.0e-12)).clip(.01, 2.0)
    pigments = _unit(np.stack([q.power for q in hits]))
    scale = float(np.median(radius))
    # Prefer a consistent angular size and spectral ratio across views.
    # Bright skin at the edge of the opening has a similar peak value,
    # but almost never the same apparent emitter.
    def compatibility(index):
        size = np.log(radius[index,None]/radius[None])
        color = (pigments[index]@pigments.T).clip(-1.,1.)
        return np.exp((color-1.)/.018 - .5*(size/.29)**2)
    scores = []
    for ix in np.array_split(np.arange(len(d)), max(1, math.ceil(len(d)/256))):
        support=np.exp(((d[ix]@d.T).clip(-1.,1.)-1.)/(.5*scale**2))
        scores.extend((support*compatibility(ix))@conf)
    best = int(np.argmax(scores))
    initial = d[best]
    similarity=compatibility(np.array([best]))[0]
    conf=conf*similarity
    scale=radius[best]
    f0 = np.eye(3)[np.argmin(abs(initial))]
    e1 = _unit(np.cross(initial, f0))
    e2 = np.cross(initial, e1)
    c = -(R * w[:, :3, 3, None]).sum(1)
    apex = globe.apex.numpy()[side]
    bulge = globe.bulge.numpy()[side]
    position = np.stack([z.where for z in hits])
    footprint = 0.5 * scale * np.array([z.footprint for z in hits])

    def direction(offset):
        return _unit(initial + offset[0] * e1 + offset[1] * e2)

    def errors(offset):
        axis = direction(offset)
        light = axis @ R if cam else axis
        x = apex
        for _ in range(4):
            x = apex + bulge * _unit(_unit(c - x) + light)
        q = (k @ (R @ x[..., None] + w[:, :3, 3, None]))[:, :, 0]
        return q[:, :2] / q[:, 2:] - position

    def residual(offset):
        return (
            errors(offset) * conf[:, None] ** 0.5 / (footprint[:, None] + 0.5)
        ).ravel()

    result = least_squares(residual, np.zeros(2), loss="cauchy", max_nfev=64)
    if not result.success:
        return None
    delta = np.linalg.norm(errors(result.x), axis=1)
    scaled = delta / (footprint + 0.5)
    active = (scaled < 1.25) & (similarity > .15)
    views = len({g.ix for g, keep in zip(hits, active, strict=True) if keep})
    if views < minimum or active.mean() < 0.24:
        return None
    score = (conf / (1.0 + scaled**2)).mean()
    key = CornealKey(
        frame,
        _triple(direction(result.x)),
        _triple(np.median(np.stack([g.power for g in hits])[active], axis=0)),
        float(np.median(radius[active])),
        views,
        float(np.median(delta[active])),
    )
    return score, key


@torch.no_grad()
def estimate_key(globe: Globe, observations, *, frame="auto", minimum_views=4):
    """Estimate a dominant reflection from training images, or return None.

    Supply one static neutral Globe and an iterable of (image, W, K). Image
    is native H x W x 3 sRGB uint8 or normalized float. W is a 4 x 4 world
    to camera transform, K is 3 x 3 pinhole calibration in native pixels.
    An optional fourth value is an H x W or H x W x eyes camera coverage
    tensor, from the same physical volume integration as the pigments.

    Each input may be a NumPy array or torch tensor. Only the two small
    optical regions of each image are read. Do not pass held-out frames.
    Run separately for takes whose lighting is known to change.
    """
    if (
        frame not in ("auto", "camera", "head")
        or not isinstance(minimum_views, int)
        or minimum_views < 1
    ):
        raise ValueError("invalid source frame or view count")
    g = Globe(*(_cpu(x).double() for x in vars(globe).values()))
    if g.center.ndim != 2 or g.center.shape[1] != 3 or not len(g.center):
        raise ValueError("expected one posed globe per eye")
    if (
        not all(torch.isfinite(x).all() for x in vars(g).values())
        or (g.bulge <= 0.0).any()
    ):
        raise ValueError("invalid ocular geometry")
    hits = []
    for ix, view in enumerate(observations):
        if len(view) not in (3, 4):
            raise ValueError("expected image, W, K, and optional coverage")
        image, w, k = view[:3]
        mask = view[3] if len(view) == 4 else None
        if len(image.shape) != 3 or image.shape[-1] != 3:
            raise ValueError("expected H x W x RGB image")
        if mask is not None and tuple(mask.shape) not in (
            tuple(image.shape[:2]),
            (*image.shape[:2], len(g.center)),
        ):
            raise ValueError("invalid eye coverage")
        w, k = _camera(w, 4), _camera(k, 3)
        if (
            k[0, 0] <= 0.0
            or k[1, 1] <= 0.0
            or torch.det(k[:2, :2]) <= 0.0
            or not torch.allclose(k[2], k.new_tensor([0.0, 0.0, 1.0]))
        ):
            raise ValueError("invalid pinhole matrix")
        for i in range(len(g.center)):
            hit = _detect(g[i], ix, w, k, image, mask, i)
            if hit is not None:
                hits.append(hit)
    if len(hits) < minimum_views:
        return None
    frames = ("head", "camera") if frame == "auto" else (frame,)
    options = [_fit(g, hits, kind, minimum_views) for kind in frames]
    return max(
        (q for q in options if q), default=(0.0, None), key=lambda pair: pair[0]
    )[1]

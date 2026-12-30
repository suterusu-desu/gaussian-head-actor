"""Pinhole geometry shared by refracting eyes, dental meshes and 3DGS.

Lengths are millimetres. Rays are parametrized by camera z, not distance
along a unit ray. Pixel (x, y) is sampled at (x + 0.5, y + 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize


@dataclass(frozen=True)
class Camera:
    W: Tensor
    K: Tensor
    width: int
    height: int

    def __post_init__(self):
        w, k = self.W, self.K
        if w.shape != (4, 4) or k.shape != (3, 3) or self.width < 1 or self.height < 1:
            raise ValueError(
                "expected a 4x4 extrinsic, a 3x3 intrinsic and positive image dimensions"
            )
        if (
            w.device != k.device
            or w.dtype != k.dtype
            or w.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError(
                "camera matrices must have matching device and floating dtype"
            )
        if not torch.isfinite(w).all() or not torch.isfinite(k).all():
            raise ValueError("non-finite calibration")
        if (
            (k.diagonal()[:2] <= 0).any()
            or k[0, 1] != 0
            or k[1, 0] != 0
            or not torch.equal(k[2], k.new_tensor([0, 0, 1]))
        ):
            raise ValueError("expected a rectified pinhole camera")
        r = w[:3, :3]
        if (
            not torch.allclose(
                r.T @ r, torch.eye(3, device=w.device, dtype=w.dtype), atol=2e-5
            )
            or torch.det(r) < 0
            or not torch.equal(w[3], w.new_tensor([0, 0, 0, 1]))
        ):
            raise ValueError("world-to-camera transform must be rigid and right handed")

    @property
    def origin(self) -> Tensor:
        return -self.W[:3, :3].T @ self.W[:3, 3]

    def project(self, xyz: Tensor) -> Tensor:
        """Image coordinates followed by signed camera depth."""
        camera = xyz @ self.W[:3, :3].T + self.W[:3, 3]
        z = camera[..., 2:]
        xy = camera[..., :2] * self.K.diagonal()[:2] / torch.where(z == 0, 1, z)
        return torch.cat((xy + self.K[:2, 2], z), -1)

    def pixel(self, ids: Tensor) -> Tensor:
        return (
            torch.stack((ids % self.width, ids // self.width), -1).to(self.K.dtype)
            + 0.5
        )

    def rays(self, ids: Tensor) -> Tensor:
        xy = (self.pixel(ids) - self.K[:2, 2]) / self.K.diagonal()[:2]
        return torch.cat((xy, torch.ones_like(xy[..., :1])), -1) @ self.W[:3, :3]

    def window(
        self, left: int, top: int, width: int, height: int, scale: float = 1.0
    ) -> Camera:
        """Rectified crop or supersampling with no half-pixel translation."""
        if scale <= 0:
            raise ValueError("expected positive scale")
        k = self.K.clone()
        k[:2, 2] -= k.new_tensor([left, top])
        w, h = round(width * scale), round(height * scale)
        k[:2] *= k.new_tensor([[w / width], [h / height]])
        return Camera(self.W, k, w, h)


class Hit(NamedTuple):
    pixel: Tensor
    z: Tensor
    rgb: Tensor
    tag: Tensor | int


class Surface(NamedTuple):
    z: Tensor
    rgb: Tensor
    tag: Tensor


def nearest(camera: Camera, hits: list[Hit], background: Tensor | float) -> Surface:
    """Resolve metric ray hits before compositing. One hit per pixel per layer."""
    h, w = camera.height, camera.width
    z = camera.W.new_full((h * w,), torch.inf)
    rgb = (
        torch.as_tensor(background, device=z.device, dtype=z.dtype)
        .expand(h, w, 3)
        .reshape(-1, 3)
        .clone()
    )
    tag = torch.zeros((h * w,), dtype=torch.int32, device=z.device)
    for pixel, depth, color, kind in hits:
        if (
            pixel.ndim != 1
            or depth.shape != pixel.shape
            or color.shape != (len(pixel), 3)
        ):
            raise ValueError("surface must provide one z and RGB per hit")
        win = (depth > 0) & (depth < z[pixel])
        idx = pixel[win]
        z[idx] = depth[win]
        rgb[idx] = color[win]
        tag[idx] = kind if isinstance(kind, int) else kind[win].int()
    return Surface(z.view(h, w), rgb.view(h, w, 3), tag.view(h, w))


def barycentric(triangles: Tensor, xy: Tensor) -> Tensor:
    """Perspective-correct material weights at known triangle hits."""
    a, b, c = triangles.unbind(1)

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    d, e, p = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], xy - a[:, :2]
    det = cross(d, e)
    u, v = cross(p, e) / det, cross(d, p) / det
    w = torch.stack((1 - u - v, u, v), -1) / triangles[:, :, 2]
    return w / w.sum(1, keepdim=True)


class NormalField:
    """Sum each ordered triangle star directly, without unordered atomics."""

    def __init__(self, faces: Tensor, count: int):
        self.faces = faces.long()
        ids = self.faces.flatten()
        self.order = torch.argsort(ids, stable=True) // 3
        self.lengths = torch.bincount(ids, minlength=count)
        if self.lengths.numel() != count:
            raise ValueError("face index exceeds vertex count")

    def __call__(self, vertices: Tensor) -> Tensor:
        a, b, c = vertices[self.faces].unbind(1)
        normals = torch.linalg.cross(b - a, c - a)
        stars = torch.segment_reduce(normals[self.order], "sum", lengths=self.lengths)
        return normalize(stars, dim=-1)


def _cpu_scan(projected, faces, w, h, *, orthographic=False):
    """Bounded batches of triangle boxes with deterministic depth ties."""
    p = projected.detach().numpy()
    f = faces.numpy()
    ids = np.full(h * w, -1, np.int32)
    z = np.full(h * w, np.inf, p.dtype)
    tri = p[f]
    ok = (tri[:, :, 2] >= (0 if orthographic else 1)).all(1) & np.isfinite(tri).all(
        (1, 2)
    )
    source = np.flatnonzero(ok)
    tri = tri[ok]
    lo = np.ceil(np.clip(tri[:, :, :2].min(1) - 0.5, 0, [w, h])).astype(np.int64)
    hi = np.floor(np.clip(tri[:, :, :2].max(1) - 0.5, -1, [w - 1, h - 1])).astype(
        np.int64
    )
    shape = np.maximum(hi - lo + 1, 0)
    end = np.cumsum(shape[:, 0] * shape[:, 1])
    # A large triangle need not fit in a batch.
    for start in range(0, int(end[-1]) if len(end) else 0, 262144):
        sample = np.arange(start, min(start + 262144, end[-1]))
        i = np.searchsorted(end, sample, side="right")
        off = sample - np.where(i == 0, 0, end[i - 1])
        x = lo[i, 0] + off % shape[i, 0]
        y = lo[i, 1] + off // shape[i, 0]
        a, b, c = tri[i].transpose(1, 2, 0)
        bx, by = b[0] - a[0], b[1] - a[1]
        cx, cy = c[0] - a[0], c[1] - a[1]
        hx, hy = x + 0.5 - a[0], y + 0.5 - a[1]
        det = bx * cy - cx * by
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (hx * cy - hy * cx) / det
            v = (hy * bx - hx * by) / det
            if orthographic:
                depth = (1 - u - v) * a[2] + u * b[2] + v * c[2]
            else:
                depth = 1 / ((1 - u - v) / a[2] + u / b[2] + v / c[2])
        keep = (
            (abs(det) >= 1e-9)
            & (u >= -1e-6)
            & (v >= -1e-6)
            & (u + v <= 1.000001)
            & (depth > 0)
        )
        pix = (y * w + x)[keep]
        d = depth[keep].astype(p.dtype)
        face = source[i[keep]]
        # Keep the first face on an exact tie across and within batches.
        closer = d < z[pix]
        np.minimum.at(z, pix, d)
        win = closer & (d == z[pix])
        index, first = np.unique(pix[win], return_index=True)
        ids[index] = face[win][first]
    return torch.from_numpy(ids.reshape(h, w)), torch.from_numpy(z.reshape(h, w))


@torch.no_grad()
def scan(
    projected: Tensor, faces: Tensor, width: int, height: int
) -> tuple[Tensor, Tensor]:
    """Rasterize two-sided triangles. Near plane is 1 mm.

    Faces straddling the near plane are excluded. For macro work move the
    camera back and crop the calibrated frustum instead of entering the head.
    """
    if (
        projected.ndim != 2
        or projected.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype not in (torch.int32, torch.int64)
        or projected.device != faces.device
        or width < 1
        or height < 1
        or width * height >= 2**31
    ):
        raise ValueError("invalid projected mesh, device or raster dimensions")
    if faces.numel() and ((faces.min() < 0) or (faces.max() >= len(projected))):
        raise IndexError("triangle outside projected mesh")
    if projected.device.type == "cpu":
        return _cpu_scan(projected, faces, width, height)
    from ._kernels import idbuffer

    return idbuffer(projected, faces, width, height)

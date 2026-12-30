"""EWA visibility with a different opaque depth limit for each ray.

The CPU implementation is a small differentiable reference. CUDA uses
gsplat projection and tile sorting and stops at the nearest optical or
dental surface. An opaque surface behind a lash receives the transmitted
fraction of the ray even on silhouette pixels.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from ..rig import quat_to_rotmat
from .manifold import Camera, Surface


class Frame(NamedTuple):
    rgb: Tensor
    alpha: Tensor  # foreground 3DGS contribution only
    surface: Surface
    means2d: Tensor
    radii: Tensor
    depths: Tensor

    def visible(self, tag: int) -> Tensor:
        """Fraction of each pixel reaching the specified solid."""
        return (self.surface.tag == tag) * (1 - self.alpha[..., 0])


def _cpu_project(x, quat, scale, opacity, camera, eps, antialiased):
    p = camera.project(x)
    uv = p[:, :2].unsqueeze(0)
    z = p[:, 2]
    f = camera.K.diagonal()[:2]
    ratio = (uv[0] - camera.K[:2, 2]) / f
    # Limit the footprint Jacobian outside the calibrated frustum.
    size = x.new_tensor([camera.width, camera.height])
    pad = 0.15 * size
    ratio = ratio.clamp(
        (-camera.K[:2, 2] - pad) / f, (size - camera.K[:2, 2] + pad) / f
    )
    jac = torch.cat(
        (torch.eye(2, dtype=x.dtype).expand(len(x), -1, -1), -ratio[:, :, None]), dim=2
    )
    jac = jac * (f[None, :, None] / z[:, None, None].clamp_min(1))
    axes = camera.W[:3, :3] @ quat_to_rotmat(quat) * scale[:, None, :]
    footprint = jac @ axes
    cov = footprint @ footprint.transpose(-1, -2)
    smoothed = cov + eps * torch.eye(2, dtype=x.dtype)
    if antialiased:
        mass = (
            (torch.linalg.det(cov) / torch.linalg.det(smoothed))
            .clamp(1e-12, 1.0)
            .sqrt()
        )
        opacity = opacity * mass
    radius = torch.ceil(3.33 * smoothed.diagonal(dim1=1, dim2=2).sqrt()).detach()
    visible = (
        (z > 1)
        & (z < 5000)
        & ((uv[0] + radius) > 0).all(1)
        & ((uv[0] - radius) < size).all(1)
    )
    radius = radius * visible[:, None]
    return uv, z, torch.linalg.inv(smoothed), radius, opacity


def _cpu_composite(x, q, scale, opacity, rgb, camera, limit, eps, antialiased):
    uv, z, inv, radii, opacity = _cpu_project(
        x, q, scale, opacity, camera, eps, antialiased
    )
    order = torch.argsort(z.detach(), stable=True)
    uv.absgrad = torch.zeros_like(uv)
    h, w = limit.shape

    def tile(left, top):
        right, bottom = min(w, left + 16), min(h, top + 16)
        xy = uv[0].detach()
        use = (
            (radii > 0).all(-1)
            & ((xy + radii) > xy.new_tensor([left, top])).all(-1)
            & ((xy - radii) < xy.new_tensor([right, bottom])).all(-1)
        )
        i = order[use[order]]
        py, px = torch.meshgrid(
            torch.arange(top, bottom), torch.arange(left, right), indexing="ij"
        )
        pixel = py * w + px
        d = uv[0, i, None, None, :] - camera.pixel(pixel)[None]
        if d.requires_grad:

            def record(grad):
                uv.absgrad[0].index_add_(0, i, grad.abs().sum((1, 2)))

            d.register_hook(record)
        factor = 0.5 * torch.einsum("nhwi,nij,nhwj->nhw", d, inv[i], d)
        a = (opacity[i, None, None] * torch.exp(-factor)).clamp_max(0.999)
        keep = (
            (a >= 1 / 255)
            & (factor >= 0)
            & (z[i, None, None] < limit[top:bottom, left:right])
        )
        a = a * keep
        prefix = torch.cat((a.new_ones(1, *a.shape[1:]), (1 - a).cumprod(0)), 0)
        weight = prefix[:-1] * a * (prefix[1:] > 1.0e-4)
        fg = torch.einsum("nhw,nc->hwc", weight, rgb[i])
        return torch.cat((fg, (1 - weight.sum(0))[..., None]), -1)

    data = torch.cat(
        [
            torch.cat([tile(left, top) for left in range(0, w, 16)], dim=1)
            for top in range(0, h, 16)
        ],
        dim=0,
    )
    return data[..., :3], data[..., 3:], uv, radii[None].int(), z[None]


def integrate(
    x: Tensor,
    q: Tensor,
    scale: Tensor,
    opacity: Tensor,
    rgb: Tensor,
    camera: Camera,
    surface: Surface,
    *,
    eps: float = 0.15,
    antialiased: bool = True,
) -> Frame:
    """Render physical means, wxyz quaternions, scales, alpha and color.

    Surface and Gaussian radiance must use the same color encoding. Depth
    ordering is discrete. Gradients propagate through both colors and EWA
    footprints, including the effect of opacity on the solid underneath.
    """
    h, w = camera.height, camera.width
    n = len(x)
    for a, shape in [
        (x, (n, 3)),
        (q, (n, 4)),
        (scale, (n, 3)),
        (opacity, (n,)),
        (rgb, (n, 3)),
        (surface.z, (h, w)),
        (surface.rgb, (h, w, 3)),
    ]:
        if a.shape != shape or a.dtype != camera.W.dtype or a.device != camera.W.device:
            raise ValueError(
                f"expected {shape}, camera dtype and device for raster input"
            )
    if eps <= 0 or surface.tag.shape != (h, w):
        raise ValueError("invalid footprint variance or surface")
    if x.is_cuda:
        from ._kernels import composite

        if x.dtype != torch.float32:
            raise ValueError("CUDA visibility expects FP32")
    else:
        composite = _cpu_composite
    if not n:
        return Frame(
            surface.rgb,
            x.new_zeros(h, w, 1),
            surface,
            x.new_empty(1, 0, 2),
            x.new_empty(1, 0, 2, dtype=torch.int32),
            x.new_empty(1, 0),
        )
    fg, trans, uv, radii, depth = composite(
        x, q, scale, opacity, rgb, camera, surface.z, eps, antialiased
    )
    return Frame(fg + trans * surface.rgb, 1 - trans, surface, uv, radii, depth)

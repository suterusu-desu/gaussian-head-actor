"""CUDA visibility and EWA integration on PyTorch's current stream."""

from __future__ import annotations

from functools import lru_cache

import torch

from ..volumetric.accel.device import Program


@lru_cache
def _kernels(device):
    # The program owns the loaded module. Keep it alive with the bound functions.
    program = Program(device, "hybrid")
    f, i = torch.float32, torch.int32
    scan = program.bind_grid("idbuffer", f, i, int, int, int, torch.int64)
    blend = program.bind_grid(
        "blend", f, f, f, f, f, i, i, int, int, int, f, f, f, int, *([f] * 7)
    )
    arcs = program.bind_grid("arcs", f, int, f, int, f)
    shade = program.bind_grid("shade", f, f, int, int, f, f, f, f)
    shadow = program.bind_grid("shadow", f, i, f, int, int, int, f)
    pcf = program.bind_grid("pcf", f, f, f, int, int, int, f, f)
    return scan, blend, arcs, shade, shadow, pcf


def idbuffer(projected, faces, width, height):
    z = torch.full(
        (height, width), 0x7F80000000000000, device=projected.device, dtype=torch.int64
    )
    if len(faces):
        with torch.cuda.device(projected.device):
            scan = _kernels(projected.device)[0]
            scan(
                ((len(faces) + 255) // 256, 1),
                256,
                projected.contiguous(),
                faces.int().contiguous(),
                len(faces),
                width,
                height,
                z,
            )
    return z.int() - 1, z.view(torch.float32)[:, 1::2].contiguous()


class Composite(torch.autograd.Function):
    """Differentiate the ordered foreground and its transmitted radiance."""

    @staticmethod
    def forward(ctx, uv, conic, rgb, opacity, depth, order, offsets, surface):
        h, w = surface.shape
        color = uv.new_empty(h, w, 3)
        remain = uv.new_empty(h, w, 1)
        ctx.grid = ((w + 15) // 16, (h + 15) // 16)
        ctx.means = uv
        data = [
            p.contiguous()
            for p in (uv, conic, rgb, opacity, depth, order, offsets, surface)
        ]
        with torch.cuda.device(uv.device):
            blend = _kernels(uv.device)[1]
            blend(
                ctx.grid,
                256,
                *data[:7],
                order.numel(),
                w,
                h,
                data[-1],
                color,
                remain,
                0,
                *([remain] * 7),
            )
        ctx.save_for_backward(*data, color, remain)
        return color, remain

    @staticmethod
    def backward(ctx, dc, dt):
        uv, quad, rgb, opacity, depth, order, offsets, surface, color, remain = (
            ctx.saved_tensors
        )
        h, w = surface.shape
        grads = [torch.zeros_like(p) for p in (uv, quad, rgb, opacity, uv)]
        with torch.cuda.device(uv.device):
            blend = _kernels(uv.device)[1]
            blend(
                ctx.grid,
                256,
                uv,
                quad,
                rgb,
                opacity,
                depth,
                order,
                offsets,
                order.numel(),
                w,
                h,
                surface,
                color,
                remain,
                1,
                dc.contiguous(),
                dt.contiguous(),
                *grads,
            )
        ctx.means.absgrad = grads[-1]
        return *grads[:4], None, None, None, None


def composite(x, q, scale, opacity, rgb, camera, z, eps, antialiased):
    from gaussian_capture.raster import ensure_gsplat

    ensure_gsplat()
    from gsplat.cuda._wrapper import (
        fully_fused_projection,
        isect_offset_encode,
        isect_tiles,
    )

    h, w = z.shape
    radii, uv, depth, conic, comp = fully_fused_projection(
        x,
        None,
        q,
        scale,
        camera.W[None],
        camera.K[None],
        w,
        h,
        eps2d=eps,
        packed=False,
        near_plane=1.0,
        far_plane=5000.0,
        opacities=opacity,
        calc_compensations=antialiased,
    )
    if comp is not None:
        opacity = opacity * comp[0]
    tw, th = (w + 15) // 16, (h + 15) // 16
    _, pairs, order = isect_tiles(
        uv, radii, depth, 16, tw, th, packed=False, n_images=1
    )
    if not order.numel():
        zero = (x.sum() + rgb.sum() + opacity.sum()) * 0
        return zero.expand(h, w, 3), (zero + 1).expand(h, w, 1), uv, radii, depth
    start = isect_offset_encode(pairs, 1, tw, th)
    color, t = Composite.apply(uv, conic, rgb, opacity, depth, order, start, z)
    return color, t, uv, radii, depth

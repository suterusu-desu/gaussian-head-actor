# SPDX-License-Identifier: MIT
"""The optical interface of a posed eye.

The artist supplies pigment. The four rig landmarks define optics. Occlusion
and pixel mass come from the very same volume integral as skin. This module
never adds camera-facing geometry or a highlight with its own opacity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from gaussian_capture.relight.shading import along, gather


def unit(v):
    return F.normalize(v, dim=-1)


def dot(a, b):
    return torch.sum(a * b, dim=-1, keepdim=True)


@dataclass
class Globe:
    """Geometry in world units, with a tangent frame attached to the globe."""

    center: torch.Tensor
    radius: torch.Tensor
    pole: torch.Tensor
    axis: torch.Tensor
    right: torch.Tensor
    down: torch.Tensor
    limbus: torch.Tensor
    plane: torch.Tensor
    bulge: torch.Tensor
    apex: torch.Tensor
    depth: torch.Tensor

    @classmethod
    def fit(cls, marks, depth):
        """Two opposing scleral points, corneal pole, and one point at the limbus.

        All four must be advected with the same joint as the inner tissue.
        Depth is the signed distance from the center to the fitted iris plane,
        with a trailing singleton dimension.
        """
        if marks.shape[-2:] != (4, 3) or depth.shape != marks.shape[:-2] + (1,):
            raise ValueError("expected [...,4,3] globe markers and [...,1] iris depths")
        a, b, p, m = marks.unbind(-2)
        c = 0.5 * (a + b)
        radius = 0.5 * torch.linalg.vector_norm(a - b, dim=-1, keepdim=True)
        axis = unit(p - c)
        right = unit((b - a) - axis * dot(b - a, axis))
        down = unit(torch.linalg.cross(right, axis))
        h = dot(m - c, axis)
        r = (m - c) - axis * h
        limbus = r.norm(dim=-1, keepdim=True)
        bulge = dot(p - m, p - m) / (2 * dot(p - m, axis)).clamp_min(1.0e-6)
        apex = p - axis * bulge
        return cls(c, radius, p, axis, right, down, limbus, h, bulge, apex, depth)

    def __getitem__(self, mask):
        return Globe(*(v[mask] for v in vars(self).values()))

    def local(self, x):
        return torch.cat(
            [dot(x - self.center, v) for v in (self.right, self.down, self.axis)], -1
        )


@dataclass
class OpticalSample:
    contact: torch.Tensor
    coordinate: torch.Tensor
    corneal: torch.Tensor
    corneal_weight: torch.Tensor
    outer: torch.Tensor
    normal: torch.Tensor
    outgoing: torch.Tensor
    specular: torch.Tensor
    incident: torch.Tensor
    fresnel: torch.Tensor


def bend(outgoing, normal, ior=1.336):
    """From air into the aqueous compartment with a single effective index."""
    if not math.isfinite(ior) or ior < 1.0:
        raise ValueError("expected a finite index of refraction >= 1")
    c = dot(outgoing, normal).clamp(0, 1)
    t = (1 - (1 - c.square()) / ior**2).clamp_min(1.0e-8).sqrt()
    incoming = -outgoing / ior + (c / ior - t) * normal
    rs = (c - ior * t) / (c + ior * t).clamp_min(1.0e-8)
    rp = (t - ior * c) / (t + ior * c).clamp_min(1.0e-8)
    return incoming, 0.5 * (rs.square() + rp.square())


def sphere_ray(offset, view, radius):
    """Front intersection by point-to-line distance, stable at long focal length."""
    perp = offset - view * dot(offset, view)
    disc = radius.square() - dot(perp, perp)
    return perp + disc.clamp_min(1.0e-12).sqrt() * view, disc


def transport(g, origin, view, *, ior=1.336):
    """Tangent-plane chart of the refracted ray reconstructed from a posed globe."""
    view = unit(view)
    cap, mask = sphere_ray(origin - g.apex, view, g.bulge)
    sclera, _ = sphere_ray(origin - g.center, view, g.radius)
    contact = g.apex + cap
    h = dot(contact - g.center, g.axis)
    valid = (mask > 0) & (dot(origin - contact, view) > 0.0)
    trusted = valid & (h >= g.plane)
    # At the limbus a spherical cap and spherical globe are only first-order
    # approximations. Fade over a small fraction of the measured limbal radius.
    width = g.limbus * 0.085
    f = ((h - g.plane) / width.clamp_min(1.0e-6) + 0.62).clamp(0.0, 1.0)
    f = f.square() * (3 - 2 * f) * valid
    outward = unit(sclera)
    interface = unit(cap)
    v, F0 = bend(view, interface, ior)
    a = -dot(v, g.axis)
    t = (h - g.depth) / a.clamp_min(0.06)
    inside = contact + t * v
    pos = g.local(inside)[..., :2] / g.limbus
    pos = torch.where((a > 0.06) & valid & (t > 0.0), pos, pos.new_full((), 2.0))
    reflection = unit(2 * dot(view, interface) * interface - view)
    return OpticalSample(
        contact, pos, trusted, f, outward, interface, view, reflection, v, F0
    )


def camera_samples(xy, w, k):
    """World-space camera centre and unit outgoing directions for pixel centres."""
    v = F.pad(xy, (0, 1), value=1.0)
    d = torch.einsum("...ij,...j->...i", torch.linalg.inv(k), v)
    return -(w[..., :3, 3, None] * w[..., :3, :3]).sum(-2), -unit(
        (w[..., :3, :3] * d[..., None]).sum(-2)
    )


def sample_chart(colors, side, xy):
    """Bilinear lookup into a pair of registered tissue maps."""
    if not len(side):
        return colors.new_empty((0, colors.shape[1]))
    grid = xy.reshape(1, 1, -1, 2).expand(2, -1, -1, -1)
    rgb = F.grid_sample(colors, grid, align_corners=False, padding_mode="border")[
        :, :, 0
    ].permute(0, 2, 1)
    return rgb[side, torch.arange(len(side), device=side.device)]


def finite_disk(cosine, spread, variance):
    """Smooth disk of unit flux per solid angle, including the point-light limit.

    Put u = 1 - cos(theta). A ring is exactly 2 pi du. Integration of the
    smoothed indicator for u in [0, 2] gives the softplus difference below.
    The width can include the projected pixel footprint or a surface slope
    variance. It is independent of lamp power.
    """
    cutoff = (1.0 - torch.cos(spread)).clamp_min(0.0)
    width = (variance + 0.12 * cutoff).clamp_min(1.0e-7)
    norm = (
        2.0
        * math.pi
        * width
        * (F.softplus(cutoff / width) - F.softplus((cutoff - 2.0) / width))
    )
    return torch.sigmoid(
        ((cosine.clamp(-1.0, 1.0) - 1.0) + cutoff) / width
    ) / norm.clamp_min(1.0e-12)


def glint(sample, rays, *, variance=0.001):
    """Radiance of the corneal interface. Test visibility at the surface hit.

    The *recessed* iris and the *outer* face of the cornea have different
    visibility near the moving upper lid. Do not use a neutral iris atlas
    to shadow a posed reflection.
    """
    mu = along(rays.toward, sample.specular)
    density = finite_disk(mu, rays.spread, variance)
    factor = sample.corneal_weight * sample.fresnel
    return gather(factor * density * rays.shade, rays.power)


def refracted_pigment(
    sample, side, iris, sclera, *, offset=None, log_scale=None, transition=0.12
):
    """Sample a measured pair of linear iris maps and measured adjacent sclera."""
    if not 0 < transition <= 1:
        raise ValueError("transition must be in (0, 1]")
    xy = sample.coordinate
    if offset is not None:
        xy = xy - offset[side]
    if log_scale is not None:
        xy = xy * log_scale.exp()
    weight = ((1.0 - xy.norm(dim=-1, keepdim=True)) / transition).clamp(0.0, 1.0)
    weight = weight.square() * (3.0 - 2.0 * weight) * sample.corneal_weight
    return torch.lerp(sclera[side], sample_chart(iris, side, xy), weight)


def camera_grid(xy, w, k, samples=1):
    """Return the center and outgoing directions of a regular subpixel grid.

    xy is the actual pixel center (i+0.5, j+0.5). Returned directions are
    [n,samples**2,3]. Average radiance before applying the display curve.
    """
    if not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")
    t = (torch.arange(samples, device=xy.device, dtype=xy.dtype) + 0.5) / samples - 0.5
    offsets = torch.cartesian_prod(t, t)
    return camera_samples(xy[:, None] + offsets, w, k)

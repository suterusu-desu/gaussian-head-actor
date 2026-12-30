"""Moving-lid shadow, tear meniscus and anisotropic eyelash visibility."""

from __future__ import annotations

import torch
from torch.nn.functional import normalize

from ..rig import quat_to_rotmat


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def unit(a):
    return normalize(a, dim=-1)


def smooth(t):
    x = t.clamp(0.0, 1.0)
    return x * x * (3 - 2 * x)


def distances(globe, margin, center, radius):
    """Continuous chord distance along both moving lid polylines."""
    if (
        margin.ndim != 3
        or margin.shape[0] != 2
        or margin.shape[1] < 2
        or margin.shape[2] != 3
    ):
        raise ValueError("expected [upper, lower] ordered rim points")
    anchors = unit(margin - center).contiguous()
    if globe.is_cuda and len(globe):
        from ._kernels import _kernels

        out = globe.new_empty(len(globe), 2)
        with torch.cuda.device(globe.device):
            arcs = _kernels(globe.device)[2]
            arcs(
                ((len(globe) + 127) // 128, 1),
                128,
                globe.contiguous(),
                len(globe),
                anchors,
                anchors.shape[1],
                out,
            )
        return out * radius
    a = anchors[:, :-1]
    chord = anchors[:, 1:] - a
    d = dot(chord, chord).clamp_min(1.0e-10)
    pieces = []
    for block in globe.split(8192):
        q = block[:, None, None, :]
        t = (dot(q - a, chord) / d).clamp(0.0, 1.0)
        separation = (q - unit(a + t * chord)).norm(dim=-1)
        pieces.append(separation.amin(2))
    return torch.cat(pieces) * radius


@torch.no_grad()
def attenuation(hit, direction, shafts):
    """Shadow reflected rays with the moved Gaussian shafts themselves."""
    x, q, s, o = shafts
    if not len(hit) or not len(x):
        return hit.new_ones((len(hit), 1))
    if q.shape != (len(x), 4) or s.shape != x.shape or o.shape != (len(x),):
        raise ValueError("invalid shaft cloud")
    mat = (
        quat_to_rotmat(q).transpose(1, 2) / s[:, :, None].clamp_min(0.006)
    ).contiguous()
    if hit.is_cuda:
        from ._kernels import _kernels

        out = hit.new_empty(len(hit), 1)
        with torch.cuda.device(hit.device):
            shade = _kernels(hit.device)[3]
            shade(
                ((len(hit) + 127) // 128, 1),
                128,
                hit.contiguous(),
                direction.contiguous(),
                len(hit),
                len(x),
                x.contiguous(),
                mat,
                o.contiguous(),
                out,
            )
        return out
    blocks = []
    for p, d in zip(hit.split(256), direction.split(256)):
        through = p.new_ones((len(p), 1))
        for xx, M, op in zip(x.split(1024), mat.split(1024), o.split(1024)):
            diff = xx - p[:, None]
            t = dot(diff, d[:, None])
            mask = (t > 0.03) & (t < 17) & ((dot(diff, diff) - t.square()) < 3.5)
            u = torch.einsum("nij,pnj->pni", M, diff)
            v = torch.einsum("nij,pj->pni", M, d)
            occ = dot(u, v)
            sep = dot(u, u) - occ.square() / dot(v, v).clamp_min(1.0e-9)
            alpha = op[None, :, None] * torch.exp(-0.5 * sep.clamp_min(0))
            through *= (
                1.0 - alpha.clamp_max(0.999) * mask * (sep < 13) * (occ > 0)
            ).prod(1)
        blocks.append(through)
    return torch.cat(blocks)


def junction(origin, direction, z, center, axis, globe, offset, cornea, widths):
    """Round the sphere junction with two updates along the incident ray."""
    radius, depth, width, wet = widths
    for n in range(3):
        hit = origin + z * direction
        g = hit - center
        b = g - offset * axis
        q, p = g.norm(dim=1, keepdim=True) - globe, b.norm(dim=1, keepdim=True) - cornea
        weight = (0.5 + 0.5 * (q - p) / radius).clamp(0.0, 1.0)
        sdf = torch.lerp(q, p, weight) - radius * weight * (1.0 - weight)
        gradient = torch.lerp(unit(g), unit(b), weight)
        if n < 2:
            z = z + (sdf / (-dot(gradient, direction)).clamp_min(0.11)).clamp(
                -0.37, 0.041
            )
    join = (globe.square() + offset.square() - cornea.square()) / (2.0 * offset)
    h = dot(g, axis) - join
    return (
        z,
        hit,
        unit(g),
        unit(gradient),
        smooth(0.5 + (h - depth) / width),
        smooth(0.5 + h / wet),
    )


def lid_film(distance, globe, view, normal, margin, light, angle, ior):
    """Concave lower meniscus lit by the same source as the corneal dome."""
    upper, lower = distance.split(1, 1)
    shade = (1.0 - 0.405 * torch.exp(-upper / 1.34)) * (
        1.0 - 0.156 * torch.exp(-lower / 0.97)
    )
    corner = torch.exp(-(upper + lower) * 0.265)
    tint = 1.0 + (0.47 * corner + 0.12 * torch.exp(-lower / 1.43)) * normal.new_tensor(
        [0.50, -0.06, -0.22]
    )
    tangent = unit(margin[1, -1] - margin[1, 0])
    chord = unit(torch.linalg.cross(tangent.expand_as(globe), globe))
    slope = 1.02 * torch.exp(-lower / 0.268)
    film = unit(normal * torch.cos(slope) - chord * torch.sin(slope))
    incident = (-dot(view, film)).clamp(0.0, 1.0)
    direction = view + film * 2.0 * incident
    key = smooth((dot(direction, light) - torch.cos(angle) + 0.07) / 0.14)
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    fresnel = (f0 + (1.0 - f0) * (1.0 - incident) ** 5).clamp_max(0.16)
    return (
        shade,
        tint,
        (0.38 * key + 0.016) * fresnel * torch.exp(-(lower / 0.46).square()) / f0,
    )

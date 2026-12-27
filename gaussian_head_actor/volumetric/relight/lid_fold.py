# SPDX-License-Identifier: MIT
"""Conservative subfold transport as the upper lid unrolls.

An open-eye photograph cannot distinguish occlusion of the dry fold from
pigment on the surface behind it. Use the measured *same-side* dry return
as a prior for newly exposed area. Separate the material correction from
a conservative quadrature over the moving thin sheet. Neither step changes
the opacity, visibility, contact, silhouette or binding of any sample.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch


def _ramp(t, a, b):
    x = ((t - a) / (b - a)).clamp(0, 1)
    return x.square() * (3 - 2 * x)


def _area(vertices, faces):
    a, b, c = vertices[faces].unbind(1)
    return torch.linalg.cross(b - a, c - a).norm(dim=1)


@dataclass(frozen=True)
class Quadrature:
    """Positive chart-local projection through shared barycentric nodes."""

    nodes: torch.Tensor
    bary: torch.Tensor
    area: torch.Tensor
    count: int

    def project(self, x, weight):
        w = (self.area * weight).reshape(-1, 1)
        packed = torch.cat([w * x, w], dim=1)
        values = x.new_zeros((self.count, packed.shape[1]))
        bary = self.bary[..., None]
        values.index_add_(
            0,
            self.nodes.flatten(),
            (bary * packed[:, None]).flatten(0, 1),
        )
        hits = values[:, -1:]
        average = values[:, :-1] / torch.where(hits > 0, hits, 1)
        return (bary * average[self.nodes]).sum(1)

    def exchange(self, x, fraction):
        """Sum(area * x) is invariant per chart, even with varying fractions.

        Each node redistributes precisely its incident mass. Applying the
        same fraction in the gather and return makes the transfer symmetric.
        """
        return torch.lerp(x, self.project(x, fraction), fraction[:, None])


@dataclass(frozen=True)
class SkinTransfer:
    """Secondary exchange on the adjoining dry skin only."""

    sites: torch.Tensor
    sheet: Quadrature
    fraction: torch.Tensor

    def apply(self, value):
        local = self.sheet.exchange(value[self.sites], self.fraction)
        return value.index_copy(0, self.sites, local)


class SkinBand:
    """Two rings on the skin side of the moving crease.

    A crease can intersect the boundary between the lid and skin charts.
    Find its neighbours by connectivity and mark a narrow interocular-
    scaled band. No skin material can diffuse onto the lid, or vice versa.
    """

    @classmethod
    def build(cls, surface, charts, span):
        tri = surface.tri.long()
        distance = surface.wet / span
        dry = (charts == 1) & (distance > 0.074)
        marked = charts.new_zeros(len(surface.rest), dtype=torch.bool)
        marked[tri[(charts == 6) & (distance > 0.082)].flatten()] = True
        skin = torch.where(dry)[0]
        for _ in range(2):
            ids = skin[marked[tri[skin]].any(1)]
            marked[tri[ids].flatten()] = True
        blend = _ramp(distance[ids], 0.08, 0.125) * (
            1 - _ramp(distance[ids], 0.14, 0.178)
        )
        if not blend.any():
            return None
        return cls(surface, ids, blend)

    def __init__(self, surface, ids, blend):
        self.sites = ids
        self.blend = blend
        tri = surface.tri[ids].long()
        b = surface.bary[ids].clamp_min(0)
        if (b.sum(1) < 1e-6).any():
            raise ValueError("Missing skin support along the crease")
        self.bc = b / b.sum(1, True)
        centers = surface.rig.J_rest[2:4]
        xyz = (surface.rest[tri] * self.bc[..., None]).sum(1)
        self.side = side = (xyz[:, None] - centers).square().sum(-1).argmin(1)
        keys = torch.cat([side[:, None], tri], 1)
        faces, self.index, self.count = torch.unique(
            keys, dim=0, return_inverse=True, return_counts=True
        )
        self.faces = faces[:, 1:]
        labels, nodes = torch.unique(
            tri + len(surface.rest) * side[:, None], return_inverse=True
        )
        self.nodes = nodes.view_as(tri)
        self.n_nodes = len(labels)

    def pose(self, vertices, side, exposure):
        # A single noisy release should not blur the whole boundary.
        weight = exposure.new_zeros(2).index_add_(0, side, exposure)
        count = weight.new_zeros(2).index_add_(0, side, torch.ones_like(exposure))
        strength = _ramp(weight / count.clamp_min(1), 0.025, 0.38)
        area = (_area(vertices, self.faces) / self.count)[self.index]
        sheet = Quadrature(self.nodes, self.bc, area, self.n_nodes)
        return SkinTransfer(self.sites, sheet, self.blend * strength[self.side])


@dataclass(frozen=True)
class Unfolding:
    sites: torch.Tensor
    pigment: torch.Tensor
    dilution: torch.Tensor
    sheet: Quadrature
    diffusion: torch.Tensor
    skin: SkinTransfer | None = None

    def prepare(self, channels):
        i = self.sites
        q = self.dilution[:, None]
        value = torch.lerp(channels.albedo[i], self.pigment, q)
        channels.albedo = channels.albedo.index_copy(0, i, value)
        channels.normal = channels.normal.index_copy(0, i, (1 - q) * channels.normal[i])
        limit = torch.minimum(channels.scatter[i], 1 - value)
        channels.scatter = channels.scatter.index_copy(0, i, limit)

    def attenuate(self, bias):
        return bias.index_copy(
            0, self.sites, bias[self.sites] * (1 - self.dilution[:, None])
        )

    def distribute(self, terms):
        i = self.sites
        for key, v in terms.items():
            energy = v[i]
            if key == "body":
                energy = self.sheet.exchange(energy, 0.38 * self.diffusion)
            rate = 0.84 if key == "body" else 0.61
            terms[key] = v.index_copy(
                0, i, self.sheet.exchange(energy, rate * self.diffusion)
            )
            if self.skin is not None:
                terms[key] = self.skin.apply(terms[key])


def _estimate(position, pigment, support, side, wet):
    """Robust, local measured albedo. Never cross a medial or lower margin."""
    result = pigment.clone()
    for group in (0, 1):
        donors = torch.where(support & (side == group))[0]
        if len(donors) < 8:
            raise ValueError("Insufficient dry upper lid samples for fold transport")
        for idx in torch.where(side == group)[0].split(512):
            distance, near = torch.cdist(
                position[idx],
                position[donors],
                compute_mode="donot_use_mm_for_euclid_dist",
            ).topk(min(288, len(donors)), largest=False)
            samples = pigment[donors[near]]
            y = samples @ samples.new_tensor([0.245, 0.648, 0.107])
            estimates = []
            for quantile in (0.32, 0.5):
                pivot = y.kthvalue(max(1, round(quantile * y.shape[1])), 1).values
                weight = (
                    -0.5 * ((y - pivot[:, None]) / 0.067).square()
                    - 0.025 * distance.square()
                )
                estimates.append((weight.softmax(1)[..., None] * samples).sum(1))
            result[idx] = torch.lerp(*estimates, _ramp(wet[idx], 0.7, 2.2)[:, None])
    return result


class LidFold:
    """Cache donor neighbourhoods and topology once per immutable fitted material."""

    @torch.no_grad()
    def __init__(self, surface, coating, *, strip=None):
        rest = surface.rest
        charts = coating.charts
        self.sites = i = torch.where((charts == 6) | (charts == 7))[0]
        self.upper = u = charts[i] == 6
        tri = surface.tri[i].long()
        self.tri = tri
        b = surface.bary[i].clamp_min(0)
        if not len(i) or (b.sum(1) < 1e-6).any():
            raise ValueError("Need supported lid charts")
        self.bc = b / b.sum(1, True)
        pos = (rest[tri] * self.bc[..., None]).sum(1)
        # Use the two ocular pivots to partition the rest pose, independent
        # of head translation, current gaze and camera.
        centers = surface.rig.J_rest[2:4]
        self.side = side = (pos[:, None] - centers).square().sum(-1).argmin(1)
        chart = 2 * (charts[i] - 6) + side
        _, nodes = torch.unique(tri + chart[:, None] * len(rest), return_inverse=True)
        self.nodes = nodes.reshape_as(tri)
        self.n_nodes = int(self.nodes.max()) + 1
        keys = torch.cat([chart[:, None], tri], 1)
        unique, self.index, self.density = torch.unique(
            keys, dim=0, return_inverse=True, return_counts=True
        )
        self.faces = unique[:, 1:].long()
        self.uppers = unique[:, 0] < 2
        self.reference = self.mass(_area(rest, self.faces), len(rest))
        self.wet = wet = surface.wet[i[u]]
        self.crest = h = surface.crest[i[u]]
        self.band = 1 - _ramp(surface.wet[i], 1.4, 6.0)
        self.pigment = dye = coating.channels(i).albedo.detach().clone()
        support = (wet - h > 0.75) & (h > 2) & (h < 6.8)
        dye[u] = _estimate(pos[u], dye[u], support, side[u], wet)
        self.strip = None
        self.skin = None
        if strip is not None:
            from .dry_lid import Opening, checked, coordinates, interpolate

            if strip.device != rest.device:
                raise ValueError("Expected dry lid strip on the same device")
            self.strip = checked(strip).detach().clone()
            group, x, span = coordinates(surface, self)
            self.opening = Opening(surface, span)
            measured = interpolate(self.strip, group, x)
            self.skin = SkinBand.build(surface, charts, span)
            relative = wet / span
            dry = _ramp(relative, 0.018, 0.06)
            self.dorsal = _ramp(relative, 0.02, 0.067)
            dye[u] = torch.lerp(dye[u], measured, 0.88 * dry[:, None])

    def mass(self, areas, n):
        support = areas[self.uppers]
        return areas.new_zeros(n).index_add_(
            0, self.faces[self.uppers].flatten(), support.repeat_interleave(3)
        )

    def pose(self, vertices):
        area = _area(vertices, self.faces)
        sheet = Quadrature(
            self.nodes, self.bc, (area / self.density)[self.index], self.n_nodes
        )
        u = self.upper
        ratio = self.mass(area, len(self.reference)) / self.reference.clamp_min(1e-7)
        scale = (ratio[self.tri[u]] * self.bc[u]).sum(1).clamp_min(1)
        opened = (1 - scale.reciprocal() - 0.002).clamp_min(0)
        release = 1 - (1 - opened).square()
        wet, crest = self.wet, self.crest
        support = self.bc.new_zeros(len(self.sites))
        support[u] = _ramp(wet, 0.28, 1.6)
        signal = torch.zeros_like(support)
        signal[u] = release
        av = sheet.project(signal[:, None], support)[u, 0]
        cover = _ramp(wet, 0.45, 1.68) * _ramp(crest, 6.2, 3.35)
        q = ((0.34 * release + 0.66 * av) * cover).clamp(0, 1)
        signal[u] = 1 - (1 - q).pow(1.34)
        under = _ramp(wet, 0.13, 1.50) * _ramp(crest, 5.2, 3.5)
        support[u] = _ramp(wet - crest, 0.03, 1.09)
        broad = sheet.project(signal[:, None], 1.0)[u, 0]
        dry = sheet.project(signal[:, None], support)[u, 0]
        mixed = (0.67 * broad + 0.33 * dry) * under
        strength = signal.clone()
        strength[u] = (1 - (1 - signal[u]) * (1 - mixed).square()).clamp(0, 1)
        # Winking must leave the opposite lid untouched, including diffusion.
        active = strength.new_zeros(2).scatter_reduce_(0, self.side, strength, "amax")
        diffusion = self.band * active[self.side]
        if self.strip is not None:
            # Transport the release through adjacent triangles of this lid.
            near = sheet.project(strength[:, None], 1.0)
            far = sheet.project(near, 1.0)
            reach = torch.maximum(near[u, 0], far[u, 0])
            free = 1.0 - (0.92 * reach * self.dorsal).clamp(0, 1)
            strength[u] = 1 - (1 - strength[u]) * free.pow(1.8)
            # Chart boundaries can contain alternating bright and dark
            # pigments that were indistinguishable while the eye was open.
            influence = strength[:, None]
            for _ in range(4):
                influence = sheet.project(influence, 1.0)
            rate = (3.0 * influence[u, 0]).clamp(0, 1)
            diffusion[u] = torch.maximum(diffusion[u], rate)
        extra = None
        if self.skin is not None:
            extra = self.skin.pose(vertices, self.side[u], strength[u])
        if self.strip is not None:
            gain = self.opening.release(vertices)
            strength = strength * gain[self.side]
            diffusion = diffusion * gain[self.side]
            if extra is not None:
                extra = replace(extra, fraction=extra.fraction * gain[self.skin.side])
        return Unfolding(self.sites, self.pigment, strength, sheet, diffusion, extra)

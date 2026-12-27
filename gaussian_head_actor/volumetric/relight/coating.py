# SPDX-License-Identifier: MIT
"""Light-linear coating for a moving, measured surface field.

Intrinsic colour is initialized from the registered unlit atlas. Lobe
orientation and pigment move in the material frame. There is no per-view
colour, pose lookup table, emission, or residual radiance path.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from gaussian_capture.relight.shading import along, gather, projected_bias, shade

from ..base_rig import (
    PART_EAR,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_LIP_LOWER,
    PART_LIP_UPPER,
    PART_NECK,
    PART_SKIN,
    quat_to_rotmat,
)
from .frames import bend
from .material import Material
from .radiometry import Receivers
from .render import PIXEL_VARIANCE


def material_labels(surface):
    """Use distinct support charts on opposite sides of a contact."""
    label = torch.zeros_like(surface.part, dtype=torch.long)
    for i, part in enumerate(
        (
            PART_SKIN,
            PART_LIP_UPPER,
            PART_LIP_LOWER,
            PART_EAR,
            PART_NECK,
            PART_LID_UPPER,
            PART_LID_LOWER,
        ),
        1,
    ):
        label[surface.part == part] = i
    label[surface.model.free_idx] = 0
    return label


def local_moment(moment, rest_frame, frame):
    """Push the rest vector through the local rotation, excluding strain."""
    local = rest_frame.transpose(1, 2) @ moment[..., None]
    return (frame @ local).squeeze(-1)


def energy(channels, normal, axis, view, rays, reverse, moment, geometric):
    """Direct energy plus transmission from the opposite side of a thin sheet.

    The hole at a trimmed edge is open. Its inward surface queries its own
    blockers and reflects diffusely. Lifting the outward query through the
    sheet would give false illumination on that inner wall.
    """
    # A fiber receiver is itself inside the attenuating volume. Preserve
    # the opaque component even when reducing self extinction under the
    # film. In particular a blocked ray always stays black.
    strands = channels.hair[:, None]
    v = rays.veil.clamp(0.002, 1.0)
    visibility = torch.where(strands, rays.shade * v.pow(-0.63), rays.shade).clamp(
        0.0, 1.0
    )
    actual = replace(rays, shade=visibility)
    result = shade(
        channels, normal, axis, view, actual, parts=True, multi_lobe=True, bias=moment
    )
    # Approximate the finite emitter's clipped-cosine integral at grazing
    # incidence. This term vanishes outside the penumbra of its terminator.
    cosine = along(rays.toward, normal)
    width = (0.65 * rays.spread[None]).clamp_min(1.0e-6)
    rim = (width - cosine.abs()).clamp_min(0.0).square() / (4.0 * width)
    bounce = channels.albedo * gather(rim * visibility, rays.power) / math.pi
    incoming = along(rays.toward, -geometric).clamp_min(0.0)
    inner = channels.albedo * gather(incoming * visibility, rays.power) / math.pi
    result["body"] = torch.where(
        reverse[:, None], inner, result["body"] + bounce * ~strands
    )
    for key in ("highlight", "through"):
        result[key] = result[key].masked_fill(reverse[:, None], 0.0)
    return result


def initial_color(surface):
    """Use the de-lit seed on tissue. Hair has a photographed colour seed."""
    p = surface.part
    seed = surface.seed.clone()
    k = p == PART_SKIN
    skin = seed[k].median(dim=0).values
    # The seed on a folded lid can include eyelash occlusion. Trust the
    # original wet margin and blend towards its own tissue further back.
    upper = p == PART_LID_UPPER
    low = p == PART_LID_LOWER
    far = torch.sigmoid((surface.wet[upper] - 0.65) * 6.0)[:, None]
    seed[upper] = torch.lerp(seed[upper], torch.maximum(seed[upper], 0.6 * skin), far)
    seed[low] = torch.maximum(seed[low], 0.42 * skin)
    seed[surface.hair] = seed[surface.hair].clamp(0.001, 0.032) * 0.45
    return seed.clamp(0.0003, 0.93)


class Coating(Material):
    """Fit intrinsic quantities only. All geometry remains on its carrier."""

    def __init__(self, surface, snapshot, *, conserve=True):
        super().__init__(surface.kind, surface.tri, surface.bary, len(surface.rest))
        self.conserve = conserve
        del self.residual
        zero = surface.rest.new_zeros
        self.receivers = Receivers.build(surface.part == PART_NECK)
        self.register_buffer("reference", snapshot.pose.frame.detach())
        self.register_buffer("charts", material_labels(surface))
        self.register_buffer("filaments", surface.fibers)
        self.register_buffer("local_axis", surface.local_axis)
        self.register_buffer("wet", surface.wet)
        self.register_buffer("coat_mask", surface.coat)
        self.register_buffer("pigment", initial_color(surface))
        self.set_albedo(self.pigment)
        self.register_buffer(
            "rim",
            ((self.charts == 6) | (self.charts == 7))
            * torch.exp(-surface.wet.square() / 0.64),
        )
        self.register_buffer("tissue", surface.thin)
        self.register_buffer("mouth", (self.charts == 2) | (self.charts == 3))
        brow = torch.zeros_like(surface.hair)
        for key in ("left_brow_region", "right_brow_region"):
            group = torch.as_tensor(surface.rig.G[key], device=surface.device)
            brow |= group[surface.tri].any(1)
        tone = surface.model.sh0[:, 0].mean(1).detach() * 0.28209479177387814
        self.register_buffer(
            "brow", ((self.charts == 1) & brow) * torch.sigmoid((0.31 - tone) * 26.0)
        )
        self.moment = torch.nn.Parameter(torch.zeros_like(surface.rest))
        self.register_parameter("site_moment", None)
        self.turn = torch.nn.Parameter(torch.zeros_like(surface.local_axis))
        measured = surface.seed[surface.hair].mean(-1)
        self.fiber_f0 = torch.nn.Parameter(
            torch.logit((1.2 * measured / 0.09).clamp(0.02, 0.75))
        )
        self.opacity = torch.nn.Parameter(zero(len(surface.fibers)))
        self.log_scale = torch.nn.Parameter(zero(len(self.kind)))

    def finish(self, snapshot):
        """Use the same coverage for all viewpoints, shadows and light sources."""
        p = snapshot.pose
        f = self.filaments
        # Hair transmittance is optimized in linear light. A sigmoid shift
        # preserves a zero-coverage site as exactly zero.
        base = p.o[f]
        adjusted = torch.sigmoid(
            torch.logit(base.clamp(1.0e-5, 1.0 - 1.0e-5)) + self.opacity
        )
        opaque = p.o.index_copy(0, f, torch.where(base > 0, adjusted, base))
        axis = F.normalize(self.local_axis + 0.35 * self.turn.tanh(), dim=-1)
        tangent = (quat_to_rotmat(p.q[f]) @ axis[..., None]).squeeze(2)
        new = replace(
            p,
            o=opaque,
            s=p.s * self.log_scale[:, None].exp(),
            axis=p.axis.index_copy(0, f, tangent),
        )
        return replace(
            snapshot,
            pose=new,
            medium_variance=PIXEL_VARIANCE if self.conserve else None,
        )

    def channels(self, index=slice(None)):
        ch = super().channels(index)
        hairs = ch.hair
        spec = ch.specular.new_zeros(len(self.kind))
        spec = spec.index_copy(
            0, self.filaments, 0.003 + 0.094 * self.fiber_f0.sigmoid()
        )
        ch.specular = torch.where(hairs, spec[index], ch.specular)
        ch.roughness = torch.where(hairs, ch.roughness.clamp(0.195, 0.37), ch.roughness)
        w = self.rim[index]
        ch.coat = torch.lerp(ch.coat, torch.full_like(w, 0.37), w)
        ch.coat_roughness = torch.lerp(ch.coat_roughness, torch.full_like(w, 0.235), w)
        skin = self.tissue[index]
        b = self.brow[index]
        ch.roughness = torch.where(skin, ch.roughness.clamp(0.425, 0.735), ch.roughness)
        ch.roughness = torch.lerp(ch.roughness, torch.full_like(w, 0.73), b)
        dry = skin | self.mouth[index] | (self.charts[index] >= 6)
        ch.coat = torch.where(dry, ch.coat.clamp_max(0.23), ch.coat) * (1.0 - b)
        ch.coat_roughness = torch.where(
            dry, ch.coat_roughness.clamp_min(0.215), ch.coat_roughness
        )
        ch.specular = ch.specular * (1.0 - 0.82 * b)
        ch.scatter = torch.where(
            (skin | self.mouth[index])[:, None], 0.65 * ch.scatter, ch.scatter
        )
        return ch

    def enable_detail(self):
        """Allocate an optional rest-space vector per site, initially inert."""
        if self.site_moment is None:
            self.site_moment = torch.nn.Parameter(
                torch.zeros_like(self.color), requires_grad=False
            )
        return self.site_moment

    def check_detail(self):
        p = self.site_moment
        if p is not None and (
            not torch.isfinite(p).all()
            or torch.any(p[~self.tissue] != 0)
            or torch.any(p.norm(dim=1) > 1.501)
        ):
            raise ValueError("Invalid site moment on the bound surface")

    def bias(self, index, frame, albedo):
        corners = self.corners[index].long()
        raw = (self.moment[corners] * self.bary[index, ..., None]).sum(1)
        if self.site_moment is not None:
            # Combine in the rest frame before imposing a *single* energy bound.
            raw = raw + self.site_moment[index] * self.tissue[index, None]
        moved = local_moment(raw, self.reference[index], frame)
        return projected_bias(moved, albedo) * (self.charts[index, None] > 0)

    def shade(self, pose, w, index, light, *, fold=None):
        """light takes receiver indices and returns incident rays at those sites."""
        frame = pose.frame[index]
        geo = frame[:, :, 2]
        origin = -(w[:3, :3].T @ w[:3, 3])
        view = F.normalize(origin - pose.x[index], dim=-1)
        pick, reverse = self.receivers.select(index, geo, view)
        channels = self.channels(index)
        if fold is not None:
            fold.prepare(channels)
        n = bend(frame, channels.normal)
        bias = self.bias(index, frame, channels.albedo)
        if fold is not None:
            bias = fold.attenuate(bias)
        terms = energy(
            channels, n, pose.axis[index], view, light(pick), reverse, bias, geo
        )
        if fold is not None:
            fold.distribute(terms)
        return terms, channels

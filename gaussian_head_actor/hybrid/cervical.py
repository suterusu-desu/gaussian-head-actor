"""Cervical skin responding to jaw, lip and alar travel in physical space."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn

from .manifold import NormalField
from .wetting import dot, smooth, unit


@dataclass(frozen=True)
class Landmarks:
    jaw: Tensor
    center: Tensor  # [upper,lower] x sample IDs
    corners: Tensor  # [left,right] x sample IDs
    alae: Tensor  # [left,right] x sample IDs


def recruitment(delta: Tensor, landmarks: Landmarks) -> Tensor:
    """Measure two sets of contraction modes in +Y down, -Z anterior mm."""
    top, low = delta[landmarks.center].mean(1)
    j = delta[landmarks.jaw].mean(0)
    span = delta[landmarks.corners].mean(1)
    spread = span[:, 0] * span.new_tensor([1.0, -1.0])
    lift = -span[:, 1] + 0.42 * j[1]
    gap = low[1] - top[1]
    ala = -delta[landmarks.alae, 1].mean(1)
    effort = smooth((j[1] - 0.6) / 18.0).expand(2)
    gape = smooth((gap - 0.85) / 11.5).expand(2)
    sideways = smooth((spread - 0.42) / 6.2)
    up = smooth((lift - 0.54) / 7.3)
    pull = 0.6 * sideways + 0.4 * up
    strain = smooth((ala - 1.4) / 5.1)
    press = smooth((0.28 * j[1] - low[1] - 1.5) / 4.8).expand(2)
    purse = smooth((-spread - 0.52) / 4.8)
    jut = smooth((0.54 * j[2] - low[2] - 1.0) / 6.2).expand(2)
    drop = smooth((low[1] - j[1] - 1.8) / 5.7).expand(2)
    return torch.stack(
        (
            effort,
            effort * pull,
            effort * purse,
            gape * (1 - effort),
            pull * (1 - effort),
            up * (1 - gape),
            strain,
            press,
            purse * (1 - effort),
            jut * (1 - effort),
            drop * (1 - effort),
            strain * drop,
        ),
        1,
    )


def articulate(vertices, head_weight, pivot, rotation, translation=None):
    """Blend a rigid root transform over the neck before triangle transport."""
    if (
        head_weight.shape != (len(vertices),)
        or (head_weight < 0).any()
        or (head_weight > 1).any()
    ):
        raise ValueError("one skinning weight in [0,1] per vertex required")
    moved = (vertices - pivot) @ rotation.T + pivot
    if translation is not None:
        moved = moved + translation
    return torch.lerp(vertices, moved, head_weight[:, None])


class Platysma(nn.Module):
    """A small learned field shared by every population on the moving throat.

    Supply support only on external neck skin, explicit knots from the same
    layer, and all skin faces for deterministic normals. An optional horizon
    stencil is [supported vertices, directions, samples] in surface vertex IDs.
    """

    def __init__(self, rest, faces, support, knots, *, center_x, light, horizon=None):
        super().__init__()
        if (
            support.shape != (len(rest),)
            or (support < 0).any()
            or (support > 1).any()
            or not support.any()
        ):
            raise ValueError("invalid neck support")
        if (
            knots.ndim != 1
            or not len(knots)
            or knots.min() < 0
            or knots.max() >= len(rest)
            or (support[knots] <= 0).any()
        ):
            raise ValueError("knots must be inside the neck support")
        ids = torch.where(support > 0)[0]
        n = NormalField(faces, len(rest))(rest)
        self.register_buffer("faces", faces)
        self.normal = NormalField(faces, len(rest))
        self.register_buffer("index", ids)
        self.register_buffer("knots", knots)
        self.register_buffer("center_x", torch.as_tensor(center_x).to(rest))
        self.register_buffer("weight", support[ids, None])
        self.register_buffer("normal0", n[ids])
        self.register_buffer("key", unit(light))
        self.register_buffer("mix", smooth(0.5 + (rest[knots, :1] - center_x) / 14.0))
        if horizon is not None:
            if (
                horizon.ndim != 3
                or len(horizon) != len(ids)
                or horizon.min() < 0
                or horizon.max() >= len(rest)
            ):
                raise ValueError("bad cervical horizon")
        self.register_buffer("horizon", horizon)
        self.register_buffer("ambient", self.shadow(rest, self.normal0))
        tree = cKDTree(rest[knots].detach().cpu().numpy())
        k = min(44, len(knots))
        _, nbr = tree.query(rest[ids].detach().cpu().numpy(), k=k)
        grid = torch.as_tensor(nbr, device=rest.device, dtype=torch.long).reshape(-1, k)
        self.register_buffer("grid", grid)
        nearby = knots[grid]
        sep = rest[nearby] - rest[ids, None]
        facing = dot(n[nearby], n[ids, None]).clamp(-1, 1)
        dist = dot(sep, sep) + 1.3 * dot(sep, n[ids, None]).square() + 7 * (1 - facing)
        self.register_buffer("broad", (-0.5 * dist / 2.84**2).softmax(1))
        self.register_buffer("fine", (-0.5 * dist / 1.92**2).softmax(1))
        self.field = nn.Parameter(rest.new_zeros(len(knots), 12, 4))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.normal = NormalField(self.faces, len(self.normal.lengths))
        return self

    def shadow(self, vertices, normals):
        if self.horizon is None:
            return normals[:, :1] * 0.0
        delta = vertices[self.horizon] - vertices[self.index, None, None]
        d = dot(delta, delta) + 0.055
        h = dot(delta, normals[:, None, None])
        ridge = (h - 0.034) * torch.rsqrt(d) * torch.rsqrt(1.0 + d * 0.0016)
        return ridge.amax(2).relu().square().mean(1)

    def forward(self, vertices: Tensor, activation: Tensor):
        if activation.shape != (2, 12):
            raise ValueError("expected two 12-mode contraction vectors")
        strength = torch.lerp(activation[1], activation[0], self.mix)
        bounded = strength / strength.norm(dim=1, keepdim=True).clamp_min(1.0)
        values = (bounded[:, None, :] @ self.field).squeeze(1)[self.grid]
        move = (values[:, :, :3] * self.broad).sum(1)
        tone = (values[:, :, 3:] * self.fine).sum(1)
        shift = 0.81 * move / torch.sqrt(1 + dot(move, move))
        posed = vertices.index_add(0, self.index, self.weight * shift)
        n = self.normal(posed)[self.index]
        shadow = self.shadow(posed, n)
        irradiance = 0.25 * (dot(n, self.key) - dot(self.normal0, self.key)) - 0.53 * (
            shadow - self.ambient
        )
        effort = (self.broad * strength[self.grid].amax(-1, keepdim=True)).sum(1)
        change = 0.33 * torch.tanh(
            (0.234 * torch.tanh(tone) + irradiance * smooth(effort / 0.36)) / 0.33
        )
        log_gain = vertices.new_zeros(len(vertices), 1).index_copy(
            0, self.index, self.weight * change
        )
        return posed, log_gain

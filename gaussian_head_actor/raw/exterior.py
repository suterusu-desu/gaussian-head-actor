# SPDX-License-Identifier: MIT
"""Estimate a smooth neutral capture correction. The fitting package owns the cage.

A continuous vector field is shared across both sides of thin anatomy.
The silhouette compares like-for-like backing plates. Nuisance photometry
and temporary opacity estimates are discarded, never saved as materials.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gaussian_capture.bundle import read_bundle
from gaussian_capture.losses import at_rate, make_optimizer, sobel_edge_loss, ssim_map

from ..volumetric.base_rig import (
    PART_EAR,
    PART_EYE_INNER,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_LIP_LOWER,
    PART_LIP_UPPER,
    PART_NECK,
    PART_SKIN,
)
from ..volumetric.relight.photographs import Photographs
from ..volumetric.relight.render import rasterize
from ..volumetric.relight.surface import BoundSurface


class Lattice:
    """Tensor-product cubic B-spline evaluated at fixed material coordinates."""

    def __init__(self, v, spacing):
        if spacing <= 0 or not np.isfinite(spacing):
            raise ValueError("Invalid lattice spacing")
        g = (v - v.amin(0)) / spacing + 2.0
        self.h = spacing
        self.shape = shape = (g.amax(0).long() + 4).tolist()
        count = int(np.prod(shape))
        if not 1 <= count < 2**24:
            raise ValueError("Implausible displacement grid extent")
        r = torch.arange(4, device=v.device)
        index = (g.long()[:, None] - 1) + torch.cartesian_prod(r, r, r)
        self.index = (
            (index[:, :, 0] * shape[1] + index[:, :, 1]) * shape[2] + index[:, :, 2]
        ).int()
        d = (index - g[:, None]).abs()
        cubic = (
            (2.0 - d).clamp_min(0).pow(3) - 4.0 * (1.0 - d).clamp_min(0).pow(3)
        ) / 6.0
        self.weight = cubic.prod(2)
        self.d = v.new_zeros(count, 3)

    def field(self):
        return (self.d[self.index] * self.weight[:, :, None]).sum(1)

    def strain(self):
        x = self.d.reshape(*self.shape, 3)
        return sum((x.diff(dim=j) / self.h).square().mean() for j in range(3))


def smooth(x):
    u = x.clamp(0, 1)
    return u.square() * (3 - 2 * u)


def movable(rig, tri, blocked):
    """Lock contact anatomy plus one topological ring before optimization."""
    active = rig.G["skin_exterior"].copy()
    for name in (
        "eyes",
        "eye_sockets",
        "eyelid_thickness",
        "lower_lip",
        "upper_lip",
        "mouth_sock",
        "eyelid_keepabove",
        "left_orbital_region",
        "right_orbital_region",
    ):
        if name in rig.G:
            active &= ~rig.G[name]
    use = torch.as_tensor(active, device=tri.device, dtype=torch.bool)
    use[blocked.flatten()] = False
    use[tri[~use[tri].all(1)].flatten()] = False
    return use


def outer(a):
    return (a.part == PART_SKIN) | (a.part == PART_EAR) | (a.part == PART_NECK)


class Shell:
    def __init__(self, a, p):
        v = self.v = a.rest
        tri = a.rig.F
        keep = outer(a)
        self.skin = torch.where(keep)[0]
        self.sample = a.tri[keep]
        self.bary = a.bary[keep, :, None]
        active = movable(a.rig, tri, a.tri[~keep & ~a.hair])
        ear = torch.as_tensor(a.rig.G["ears"], device=v.device)
        if not active.any():
            raise ValueError("No supported exterior surface")
        edges = torch.stack([tri.flatten(), tri[:, [1, 2, 0]].flatten()], 1)
        edges = torch.unique(torch.sort(edges, dim=1)[0], dim=0)
        self.face = tri[active[tri].any(1)]
        base = self.normal(v)
        self.area = F.normalize(base, dim=1)
        self.area0 = base.norm(dim=1).clamp_min(1.0e-6)
        self.edges = edge = edges[active[edges].any(1)]
        j, k = edge.T
        self.degree = (
            torch.bincount(edge.flatten(), minlength=len(v))
            .clamp_min(1)[:, None]
            .float()
        )
        self.length = (v[j] - v[k]).norm(dim=1).clamp_min(0.3)[:, None]
        self.bound = active[:, None].float()
        self.ref = p
        neck = torch.as_tensor(a.rig.W_lbs_np[0], device=v.device)
        left, right = a.rig.J_rest[2:4]
        span = float((left - right).norm())
        if not np.isfinite(span) or span <= 0:
            raise ValueError("Invalid interocular distance")
        self.coarse = Lattice(v, span * 0.28)
        self.fine = Lattice(v, span * 0.125)
        # A small fraction of the orbital separation over the face. Larger
        # freedom over the mobile lower boundary and folded auricle.
        self.budget = span * (
            0.027 + 0.094 * ear[:, None] + 0.12 * (neck * 4.0).clamp(0, 1)[:, None]
        )
        x, y, _ = ((v - 0.5 * (left + right)) / span).T
        rim = torch.maximum(smooth((x.abs() - 0.38) / 0.51), smooth((y - 1.08) / 0.62))
        gain = (
            torch.maximum(0.22 + 0.78 * rim, smooth((-y - 0.35) / 0.46))[:, None]
            * self.bound
        )
        for _ in range(6):
            gain = self.bound * torch.lerp(gain, self.average(gain), 0.6)
        self.guard = gain
        self.budget += span * 0.035 * self.bound * smooth((y - 1.71) / 0.60)[:, None]

    def normal(self, x):
        a, b, c = x[self.face].unbind(1)
        return torch.linalg.cross(b - a, c - a)

    def average(self, x):
        j, k = self.edges.T
        return (
            torch.zeros_like(x).index_add_(0, k, x[j]).index_add_(0, j, x[k])
            / self.degree
        )

    def predict(self):
        a, b = self.coarse, self.fine
        v = (a.field() + 0.75 * b.field()) * self.guard
        z = v * self.budget / (self.budget.square() + v.square().sum(1, True)).sqrt()
        area = self.normal(self.v + z)
        ratio = area.norm(dim=1) / self.area0
        cosine = (F.normalize(area, dim=1) * self.area).sum(1)
        j, k = self.edges.T
        strain = ((z[j] - z[k]) / self.length).norm(dim=1)
        reg = (
            0.18 * F.relu(strain - 0.27).square().mean()
            + 0.004 * strain.square().mean()
            + 0.009 * a.strain()
            + 0.042 * b.strain()
        )
        reg = (
            reg
            + 0.32 * F.relu(0.86 - cosine).square().mean()
            + 0.28 * F.relu((ratio - 1).abs() - 0.245).square().mean()
        )
        reg = reg + 0.00016 * (z / self.budget).square().sum(1).mean()
        reg = reg + 0.62 * F.relu(0.78 - cosine).square().sum() / 800.0
        x = self.ref.x
        dx = (z[self.sample] * self.bary).sum(1)
        return x.index_copy(0, self.skin, x[self.skin] + dx), z, reg


def view_basis(cameras):
    # A temporary broad achromatic exposure predictor, shared by the sites
    # on each triangle, to avoid mistaking illumination changes for motion.
    u, v, w = cameras[:, 2, :3].unbind(1)
    return torch.stack(
        [
            u,
            v,
            w,
            u * v,
            u * w,
            v * w,
            u * u - v * v,
            w * w - 1.0 / 3,
            torch.ones_like(u),
        ],
        1,
    )


def blur(x, k=13):
    return F.avg_pool2d(x.permute(2, 0, 1), k, 4, k // 2)


def observation_loss(image, alpha, parts, target, fg, reliability, appearance):
    # Learn a soft preference for exposed tissue over hair from the
    # initialization, using a single direction in RGB. No segmentation
    # labels, hue threshold or pose-dependent mask are needed.
    hair, skin = appearance
    basis = skin - hair
    tissue = (
        (target - hair) @ basis / (basis.square().sum().clamp_min(0.005) * 0.52)
    ).clamp(0, 1)
    diff = (
        torch.stack([alpha - fg, parts[:, :, 1] - tissue * fg], 2)
        * reliability[..., None]
    )
    err = image - target
    geom = (
        1.75 * diff[:, :, 0].square().mean()
        + 0.76 * diff[:, :, 1].square().mean()
        + 1.65 * blur(diff).square().mean()
        + 0.94 * blur(diff, 41).square().mean()
    )
    return (
        0.41 * (err.square() + 0.00004).sqrt().mean()
        + 1.85 * err.square().mean()
        + 0.195 * (1 - ssim_map(image, target).mean())
        + 0.166 * sobel_edge_loss(image, target)
        + 3.75 * blur(err).square().mean()
        + geom
    )


def estimate(actor, photos, epochs, seed):
    """Solve one displacement on the cage, using neutral training views only."""
    from gsplat.cuda._wrapper import spherical_harmonics

    p = actor.pose().pose
    m = actor.model
    shell = Shell(actor, p)
    rng = np.random.default_rng(seed)
    dye = m.sh0[:, 0].detach().clone() * 0.28209479177387814
    dye[actor.part == PART_EYE_INNER] *= 0.67
    skin = outer(actor)
    active = skin.clone()
    for part in (PART_LID_UPPER, PART_LID_LOWER, PART_LIP_UPPER, PART_LIP_LOWER):
        active |= actor.part == part
    center = dye[actor.part == PART_SKIN].median(dim=0).values
    hair = dye[actor.hair].median(dim=0).values if len(actor.fibers) else center * 0.25
    coeff = actor.rest.new_zeros(len(actor.rest), 9)
    basis = view_basis(photos.w)
    fixed = m.shN[actor.hair].contiguous()
    p0 = p.o.clamp(0.001, 0.999).logit()
    alpha = torch.zeros_like(p0)
    left, right = actor.rig.J_rest[2:4]
    cut = (actor.part == PART_NECK) & (
        p.x[:, 1] > actor.rig.J_rest[0, 1] - 0.64 * (left - right).norm()
    )
    change = actor.hair | cut
    size = p.s.clone()
    size[skin] *= 0.85
    group = torch.stack([actor.hair, skin], 1).float()
    opt = make_optimizer(
        [
            (shell.coarse.d, 0.175),
            (shell.fine.d, 0.114),
            (dye, 0.0082),
            (coeff, 0.017),
            (alpha, 0.038),
        ]
    )
    step = 0
    total = epochs * len(photos.ids)
    bg = photos.background
    for epoch in range(epochs):
        for j in photos.epoch(rng, balance=0.74 if epoch else 0.0):
            at_rate(opt, 0.07 + 0.93 * min(1.0, 1.7 * (1.0 - step / total)))
            opt.zero_grad(set_to_none=True)
            x, _, pen = shell.predict()
            w, k, _, target = photos[j]
            o = (p0 + alpha).sigmoid().masked_fill(actor.coat, 0.0)
            gain = (coeff @ basis[photos.rows[j]]).clamp(-0.72, 0.72)
            col = dye * (
                1.0 + (gain[actor.tri] * actor.bary).sum(1, True) * active[:, None]
            )
            if len(actor.fibers):
                direction = F.normalize(x[actor.fibers] + w[:3, :3].T @ w[:3, 3], dim=1)
                sh = torch.cat([dye[actor.hair, None] / 0.28209479177387814, fixed], 1)
                shade = spherical_harmonics(3, direction, sh)
                col = col.index_copy(0, actor.fibers, shade)
            payload = torch.cat([col.clamp_min(0), group], 1)
            y, al = rasterize(x, p.q, size, o, payload, w, k, photos.size)
            im = y[:, :, :3] + (1 - al[..., None]) * bg
            fg, trust = photos.backing.matte(j, target, bg)
            loss = observation_loss(
                im, al, y[:, :, 3:], target, fg[:, :, 0], trust[:, :, 0], (hair, center)
            )
            loss = loss + pen + 0.001 * coeff.square().mean()
            loss.backward()
            with torch.no_grad():
                if step < 0.045 * total:
                    shell.coarse.d.grad.zero_()
                if step < 0.23 * total:
                    shell.fine.d.grad.zero_()
                alpha.grad[~change] = 0.0
                dye.grad[~(active | actor.hair)] = 0.0
                opt.step()
                dye.clamp_(0.001, 1.1)
                alpha.clamp_(-1.9, 1.55)
            step += 1
        if not torch.isfinite(loss):
            raise ValueError("Exterior solve diverged")

    with torch.no_grad():
        return shell.predict()[1].cpu().numpy()


def write_evidence(out, record, vertices, delta):
    if vertices.shape != delta.shape or not np.isfinite(delta).all():
        raise ValueError("Invalid exterior update")
    arrays = {
        "schema": "exterior-registration/1",
        "units": "millimeters",
        "vertices": vertices,
        "delta": delta,
        "subject": record["hashes"]["subject"],
        "controls": record["hashes"]["openxr_map"],
        "splat_npz": record["source"]["splat_npz"],
        "cameras": record["source"]["cameras"],
    }
    with Path(out).open("xb") as f:
        np.savez_compressed(f, **arrays)
    norm = np.linalg.norm(delta, axis=1)
    return {
        "max_mm": float(norm.max()),
        "mean_mm": float(norm.mean()),
        "vertices": len(vertices),
    }


def exterior_evidence(bundle, actor, *, targets, originals, out, epochs=8, seed=0):
    if epochs < 1:
        raise ValueError("Expected a positive epoch count")
    if Path(out).exists():
        raise FileExistsError("Choose a new proposal file")
    calibrated = read_bundle(bundle)
    surface = BoundSurface.open(actor, calibrated)
    record = json.loads(Path(actor).read_text(encoding="utf-8"))
    photos = Photographs(calibrated, targets, originals, device=surface.device)
    update = estimate(surface, photos, epochs, seed)
    return write_evidence(out, record, surface.rest.cpu().numpy(), update)

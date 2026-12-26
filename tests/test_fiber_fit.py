# SPDX-License-Identifier: MIT
"""Calibrate an analytic stack using only the authorized training rows."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gaussian_capture.relight.fiber_profile import band_light, occupancy

from gaussian_head_actor.volumetric.relight.fiber_fit import calibrate
from gaussian_head_actor.volumetric.relight.fiber_profiles import COLUMNS, FiberProfiles
from gaussian_head_actor.volumetric.relight.render import encode


def stack():
    n = 6
    xyz = torch.tensor([[0.0, 0.0, 4.0]]).repeat(n, 1)
    axis = torch.tensor([[0.0, 1.0, 0.0]]).repeat(n, 1)
    p = SimpleNamespace(
        x=xyz,
        q=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        s=torch.ones(n, 3),
        o=torch.full((n,), 0.85),
        axis=axis,
    )
    surface = SimpleNamespace(
        hair=torch.ones(n, dtype=torch.bool),
        tissue_confidence=torch.zeros(n),
        inner=torch.empty(0, dtype=torch.long),
        local_axis=axis,
        fibers=torch.arange(n),
        binding_id="c" * 64,
    )

    def channels(i):
        return SimpleNamespace(
            albedo=torch.full((len(i), 3), 0.02),
            roughness=torch.full((len(i),), 0.25),
            specular=torch.full((len(i),), 0.04),
        )

    def light(i):
        return SimpleNamespace(
            toward=torch.tensor([[[0.0, 0.0, -1.0]]]),
            power=torch.tensor([[[1.0, 1.0, 1.0]]]),
            spread=torch.tensor([0.12]),
            shade=torch.ones(len(i), 1),
            veil=torch.ones(len(i), 1),
        )

    material = torch.nn.Module()
    material.conserve = True
    material.channels = channels
    actor = SimpleNamespace(
        surface=surface,
        charts=SimpleNamespace(index=torch.zeros(n, dtype=torch.long)),
        material=material,
        boundary=SimpleNamespace(pose=lambda snap: snap),
        studio=SimpleNamespace(takes=1, rays=lambda seen, c, w: light(seen)),
        pose=lambda: SimpleNamespace(
            snapshot=p, seen=torch.arange(n), prepare_studio=lambda **kwargs: None
        ),
    )
    return actor, p, light


class Photos:
    size = 13

    def __init__(self, plate):
        self.ids = [0, 1, 3, 4]
        self.names = ["capture"]
        self.clips = {j: 0 for j in self.ids}
        self.weights = np.full(4, 0.25)
        self.backing = SimpleNamespace(
            indices={j: i for i, j in enumerate(self.ids)},
            frames=plate[None].repeat(4, 1, 1, 1),
        )
        self.w = torch.eye(4)
        self.k = torch.tensor([[20.0, 0.0, 6.5], [0.0, 20.0, 6.5], [0.0, 0.0, 1.0]])
        self.log = []

    def __getitem__(self, j):
        assert j in self.ids
        self.log.append(j)
        return (
            self.w,
            self.k,
            0,
            self.backing.frames[self.backing.indices[j]].float() / 255.0,
        )


def fixture():
    actor, p, light = stack()
    n = len(p.x)
    x, y = torch.meshgrid(torch.arange(13) - 6, torch.arange(13) - 6, indexing="xy")
    z = 25.0 + 0.09
    mass = 1.0 - (1.0 - 0.85 * torch.exp(-0.5 * (x.square() + y.square()) / z)).pow(n)

    def draw(x, q, s, o, value, w, k, size, *, metadata):
        metadata.update(
            tile_size=16,
            means2d=k[:2, 2].expand(1, n, 2),
            depths=x[None, :, 2],
            conics=torch.tensor([1.0 / z, 0.0, 1.0 / z]).expand(1, n, 3),
            opacities=o[None],
            isect_offsets=torch.zeros(1, 1, 1, dtype=torch.int32),
            flatten_ids=torch.arange(n, dtype=torch.int32),
        )
        return mass[..., None], mass

    profile = torch.zeros(n, COLUMNS)
    profile[:, 0] = 1.0
    profile[:, 3] = 0.084
    profile[:, 4:13] = torch.linspace(0.02, 0.06, 9)
    truth = FiberProfiles(actor, profile)
    base = truth.basis(actor, p, torch.eye(4), light)

    def exposure(fit):
        value = band_light(base, fit.reflectance, fit.polarity)
        mean = 5.0 * x / z
        probability = occupancy(mean, torch.tensor((1.0 - 25.0 / z + 0.084**2) ** -0.5))
        return probability @ value[0]

    target = exposure(truth)
    photo = Photos((encode(target) * 255.0).round().byte())
    profile[:, 4:13] = 0.04
    return actor, photo, draw, profile, target, exposure


def test_held_out_view_never_used_and_recovered_axis_is_measured():
    actor, photos, draw, table, target, exposure = fixture()
    before = exposure(FiberProfiles(actor, table))
    fit = calibrate(actor, photos, stride=1, groups=2, draw=draw)
    assert set(photos.log) == set(photos.ids) and 2 not in photos.log
    assert (fit.normal[:, 0].abs() > 0.999).all()
    assert not hasattr(actor, "fiber_profiles")
    # Align the sign of the material coordinate only for this scalar check.
    aligned = table.clone()
    aligned[:, 4:13] = torch.where(
        fit.normal[:, 0:1] > 0, fit.reflectance, fit.reflectance.flip(1)
    )
    after = exposure(FiberProfiles(actor, aligned))
    assert (after - target).square().mean() < 0.5 * (before - target).square().mean()


def test_undeclared_photographs_are_rejected():
    actor, photos, draw, *_ = fixture()
    with pytest.raises(ValueError):
        calibrate(actor, photos, stride=0, draw=draw)
    with pytest.raises(ValueError):
        calibrate(actor, photos, width_mm=float("nan"), draw=draw)
    photos.names.append("unused")
    with pytest.raises(ValueError, match="take count"):
        calibrate(actor, photos, draw=draw)
    photos.names.pop()
    photos.ids = [0, 0, 1]
    with pytest.raises(ValueError):
        calibrate(actor, photos, draw=draw)

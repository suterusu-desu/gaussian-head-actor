# SPDX-License-Identifier: MIT
"""A measured, globe-attached scleral gradient is optional and light-independent."""

from dataclasses import replace

import pytest
import torch

from gaussian_head_actor.volumetric.relight.ocular import Globe, unit
from gaussian_head_actor.volumetric.relight.optical import (
    OpticalMaterial,
    OpticalObservation,
    OpticalSamples,
    scleral_distance,
)
from gaussian_head_actor.volumetric.relight.optical_fit import fit_optics
from gaussian_head_actor.volumetric.relight.render import encode


def material():
    return OpticalMaterial(
        torch.full((2, 3, 4, 4), 0.04),
        torch.tensor([[0.30, 0.20, 0.16]]).expand(2, -1),
        torch.zeros(2, 2),
        torch.zeros(1),
        torch.tensor([0.15]),
        torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ).validate()


def samples():
    n = 44
    energy = torch.linspace(0.15, 0.9, n).reshape(-1, 1, 1).expand(-1, 3, 3)
    return OpticalSamples(
        torch.arange(n) % 2,
        torch.ones(n, 1),
        energy,
        torch.ones(n, 1, 2) * 2.0,
        torch.zeros(n, 1),
        torch.zeros(n, 1),
        torch.zeros(n, 3),
        torch.linspace(0.0, 1.0, n)[:, None],
    )


def test_legacy_material_roundtrip_and_optional_anchors():
    seed = material()
    arrays = seed.arrays()
    assert "optical_profile" not in arrays
    restored = OpticalMaterial.from_arrays(arrays)
    assert restored.profile is None
    q = samples()
    old = replace(q, distance=None)
    assert old[:2].distance is None
    torch.testing.assert_close(old.radiance(restored), q.radiance(seed))
    profile = torch.tensor([[0.5, 0.4, 0.3], [0.4, 0.3, 0.2]])
    m = replace(seed, profile=profile)
    other = OpticalMaterial.from_arrays(m.arrays())
    torch.testing.assert_close(other.profile, profile)
    with pytest.raises(ValueError, match="missing registered"):
        old.radiance(other)
    with pytest.raises(ValueError):
        replace(m, profile=profile[:1]).arrays()
    with pytest.raises(ValueError):
        replace(m, profile=profile * 3).arrays()


def test_profile_is_attached_to_globe_and_bounded():
    marks = torch.tensor(
        [[-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, -4.5], [2.0, 0.0, -3.5]]
    )
    g = Globe.fit(marks, torch.tensor([3.0]))
    outward = unit(marks[3] - g.center)
    assert scleral_distance(g, outward).abs().max() < 1.0e-6
    assert scleral_distance(g, -g.axis) == 1.0
    rotation = marks.new_tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    moved = Globe.fit(marks @ rotation + 9.0, g.depth)
    n = unit(torch.tensor([1.0, 0.4, -1.0]))
    torch.testing.assert_close(
        scleral_distance(moved, n @ rotation), scleral_distance(g, n)
    )
    q = samples()
    mat = replace(material(), profile=torch.tensor([[0.5, 0.4, 0.3], [0.4, 0.3, 0.2]]))
    colors = q.scleral_pigment(mat)
    torch.testing.assert_close(colors[0, 0], mat.sclera[0])
    torch.testing.assert_close(colors[-1, 0], mat.profile[1])
    assert (colors >= 0.0).all() and (colors <= 0.5).all()
    same = replace(q, energy=q.energy * 0.125)
    torch.testing.assert_close(same.radiance(mat), q.radiance(mat) * 0.125)


def test_scleral_fit_from_varied_light_and_missing_support():
    seed = material()
    goal = replace(seed, profile=torch.tensor([[0.5, 0.32, 0.26], [0.4, 0.26, 0.23]]))
    q = samples()
    target = encode(q.radiance(goal))
    obs = OpticalObservation(q, torch.zeros_like(target), target)

    def fit(observation):
        return fit_optics(
            seed, [observation], warmup=0, steps=0, profile_steps=80, batch_size=128
        )

    def error(m):
        return (encode(q.radiance(m)) - target).abs().mean()

    fitted = fit(obs)
    assert fitted.profile is not None and seed.profile is None
    assert error(fitted) < 0.14 * error(seed)
    torch.testing.assert_close(target, encode(q.radiance(goal)))
    assert (
        fit(replace(obs, samples=replace(q, distance=q.distance * 0))).profile is None
    )
    with pytest.raises(ValueError):
        fit(replace(obs, samples=replace(q, distance=None)))

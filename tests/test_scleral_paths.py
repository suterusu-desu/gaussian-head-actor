# SPDX-License-Identifier: MIT
"""Lighting, pose, archive and export checks on two synthetic globes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from gaussian_capture.relight.light import Lamp
from test_matched_optics import observed
from test_optical import draw, fixture, rays

from gaussian_head_actor.volumetric.relight.cap_visibility import cap_lamp
from gaussian_head_actor.volumetric.relight.delivery import _globe_color
from gaussian_head_actor.volumetric.relight.matched_optics import ApertureFit
from gaussian_head_actor.volumetric.relight.optical import OpticalMaterial
from gaussian_head_actor.volumetric.relight.scleral_paths import ScleralPaths


def coating(seed):
    p = seed.sclera.new_tensor(
        [[0.55, 0.49, 0.45], [0.63, 0.61, 0.58], [0.6, 0.45, 0.4]]
    )
    mix = seed.sclera.new_tensor(
        [[0.2, 0.1, 0.3, 0.1, 0.2, 0.1], [0.3, 0.2, 0.1, 0.2, 0.1, 0.1]]
    )
    return replace(seed, shell=torch.stack([p, p * 0.8]), diffusion=mix).validate()


def test_optional_material_archive_is_validated():
    layer, s, _, _ = fixture()
    old = layer.seed
    assert OpticalMaterial.from_arrays(old.arrays()).shell is None
    m = coating(old)
    archive = m.arrays()
    restored = OpticalMaterial.from_arrays(archive)
    for key, value in archive.items():
        assert (value == restored.arrays()[key]).all()
    del archive["optical_shell"]
    with pytest.raises(ValueError, match="both"):
        OpticalMaterial.from_arrays(archive)
    for altered in (
        replace(m, shell=m.shell[:1]),
        replace(m, shell=m.shell * 2),
        replace(m, diffusion=m.diffusion * 0.7),
        replace(m, diffusion=m.diffusion * float("nan")),
    ):
        with pytest.raises(ValueError):
            altered.validate()
    g = s.globe[layer.side]
    proxy = SimpleNamespace(
        inner=layer.inner, side=layer.side, iris_xy=g.local(s.pose.x[layer.inner])
    )
    pigments = _globe_color(proxy, s, restored)
    white = proxy.iris_xy[:, 0].abs() > 2.0
    assert pigments.shape == (len(layer.inner), 3)
    assert pigments.min() >= 0 and pigments.max() <= 1
    torch.testing.assert_close(pigments[~white], _globe_color(proxy, s, old)[~white])
    assert not torch.equal(pigments[white], _globe_color(proxy, s, old)[white])


def test_shadowed_wet_exterior_and_near_field():
    layer, s, _, _ = fixture()
    m = coating(layer.seed)
    camera = replace(s.pose, x=s.pose.x.clone())
    camera.x[layer.inner, 2] -= 0.8
    paths = ScleralPaths.bind(s, layer, camera)
    paths.prepare(rays().toward[0], size=96, slices=32)
    assert paths.seen.shade[0, 0] == 0 and paths.seen.shade[-1, 0] == 1
    back = replace(rays(), toward=-rays().toward)
    basis = paths.basis(rays(0.0), back)
    assert not basis.any()

    def power(distance):
        lamp = Lamp((0.0, 0.0, -1.0), (1.0, 0.9, 0.8), distance=distance)
        source = s.rays(lamp, size=96)[layer.inner]
        cap = cap_lamp(s, lamp, size=96, samples=3)
        wet = cap(paths.point, paths.normal)
        assert wet.shade[0, 0] == 0
        if distance == 70.0:
            assert not torch.equal(source.power, wet.power)
        return paths.irradiance(source, wet, m.diffusion)

    assert torch.isfinite(power(70.0)).all()
    torch.testing.assert_close(power(None), power(1.0e8), atol=1.0e-6, rtol=1.0e-5)


def test_volume_integral_is_linear_even_at_partial_coverage():
    layer, s, w, k = fixture()
    m = coating(layer.seed)
    paths = ScleralPaths.bind(s, layer, s.pose)

    def sample(gain):
        source = rays(gain)
        shell = paths.irradiance(source, source, m.diffusion)
        return layer.project(
            s, w, k, 25, source, shell_energy=shell, draw=draw, shadow_size=96
        )

    black = sample(0.0)
    assert not black.compose(m).any()
    a, b, c = sample(0.23), sample(0.84), sample(1.07)
    assert torch.equal(a.alpha, b.alpha)
    torch.testing.assert_close(
        a.compose(m) + b.compose(m), c.compose(m), rtol=1.0e-5, atol=1.0e-6
    )
    old = layer.project(s, w, k, 25, rays(0.23), draw=draw, shadow_size=96)
    assert torch.equal(old.alpha, a.alpha)
    assert torch.equal(old.compose(layer.seed), a.compose(layer.seed))
    with pytest.raises(ValueError, match="irradiance"):
        old.compose(m)
    closed = replace(s, pose=replace(s.pose, o=s.pose.o * 0.0))
    none = layer.project(
        closed,
        w,
        k,
        25,
        rays(),
        draw=draw,
        shell_energy=paths.irradiance(rays(), rays(), m.diffusion),
    )
    assert len(none.pixel) == 0 and not none.compose(m).any()


def test_fit_and_replay_agree_with_detached_exterior(monkeypatch):
    f, p, m, a, source = observed()
    f.actor.eyes = coating(f.actor.eyes)
    fit = ApertureFit.bind(f)
    f.scleral_paths().seen = torch.ones(len(f.actor.layer.inner))
    monkeypatch.setattr(
        "gaussian_head_actor.volumetric.relight.integration.Integration.build",
        lambda *args, **kwargs: p,
    )
    expected = f.studio(p.w, p.k, p.size)
    rgb, alpha, _ = fit.image(p, 0)
    assert torch.equal(alpha, expected.alpha)
    assert torch.equal(rgb, expected.color)
    rgb[12, 2].sum().backward()
    torch.testing.assert_close(m.grad[0], a.expand(3))
    assert m.grad[1:].abs().max() == 0
    assert source.grad is None and f.actor.eyes.iris.grad is None
    f.snapshot = replace(f.snapshot)
    with pytest.raises(ValueError, match="stale"):
        f.scleral_paths()

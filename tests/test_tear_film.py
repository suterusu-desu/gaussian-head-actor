# SPDX-License-Identifier: MIT
"""Check the visible-slope integral against resolved angular quadrature."""

from types import SimpleNamespace

import pytest
import torch
from gaussian_capture.relight.light import Rays

from gaussian_head_actor.volumetric.relight.ocular import bend, glint
from gaussian_head_actor.volumetric.relight.tear_film import angular_filter, reflect


def _sweep():
    mu = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    n = torch.stack([(1.0 - mu.square()).sqrt(), 0.0 * mu, mu], -1)
    v = n.new_tensor([[0.0, 0.0, 1.0]]).expand_as(n)
    _, f = bend(v, n)
    return SimpleNamespace(
        normal=n,
        outgoing=v,
        corneal_weight=torch.ones_like(f),
        fresnel=f,
        specular=2.0 * mu[:, None] * n - v,
    )


def _emitter(d, radius, rgb):
    ones = d.new_ones(len(d), 1)
    return Rays(
        d[:, None, :],
        d.new_tensor([[rgb]]),
        d.new_tensor([radius]),
        ones,
        ones,
        ones * 0.0,
    )


@pytest.mark.parametrize("radius", [0.0, 0.2, 0.31])
@pytest.mark.parametrize("placement", ["back", "per_site"])
def test_resolved_sphere_and_silhouette(radius, placement):
    sample = _sweep()
    d = -sample.outgoing[:1] if placement == "back" else sample.specular
    light = _emitter(d, radius, [1.0, 0.8, 0.2])
    original, analytic = reflect(sample, light)
    torch.testing.assert_close(original, glint(sample, light, variance=0.006))
    torch.testing.assert_close(analytic, sample.fresnel)
    value, rho = reflect(sample, light, slope=0.071)
    resolved, target = reflect(sample, light, slope=0.071, order=25)
    assert torch.isfinite(value).all() and (value >= 0.0).all()
    assert (rho >= 0.0).all() and (rho <= 1.0).all()
    assert (rho - target).abs().max() < 0.002
    assert (value - resolved).abs().max() < 0.008 * resolved.max()
    # The tangent no longer mirrors a complete, singular source.
    assert value[0].max() < original[0].max() * 0.75
    assert torch.isclose(rho[-1], analytic[-1], atol=0.0001)


def test_additivity_occlusion_and_transmission():
    sample = _sweep()
    a = _emitter(sample.specular, 0.24, [1.0, 0.2, 0.0])
    b = _emitter(-sample.outgoing[:1], 0.11, [0.0, 0.3, 0.8])
    mix = Rays(
        torch.cat([a.toward, b.toward.expand_as(a.toward)], 1),
        torch.cat([a.power, b.power], 1),
        torch.cat([a.spread, b.spread]),
        torch.cat([a.shade, b.shade.expand_as(a.shade)], 1),
        torch.cat([a.veil, b.veil.expand_as(a.veil)], 1),
        torch.cat([a.depth, b.depth.expand_as(a.depth)], 1),
    )

    def result(lights):
        return reflect(sample, lights, slope=0.067)

    x, r0 = result(a)
    y, r1 = result(b)
    total, r2 = result(mix)
    assert x[:, 0].sum() > 0.0 and y[:, 2].sum() > 0.0
    torch.testing.assert_close(r0, r1)
    torch.testing.assert_close(r1, r2)
    torch.testing.assert_close(total, x + y)
    mix.shade.zero_()
    blocked, r3 = result(mix)
    assert not blocked.any()
    torch.testing.assert_close(r0, r3)
    mix.shade.fill_(1.0)
    mix.power.zero_()
    dark, r4 = result(mix)
    assert not dark.any()
    torch.testing.assert_close(r0, r4)


def test_invalid_quadrature():
    sample = _sweep()
    lamp = _emitter(sample.specular, 0.21, [1.0, 1.0, 1.0])
    for options in (
        {"slope": -0.02},
        {"slope": float("nan")},
        {"variance": -1},
        {"order": 0},
    ):
        with pytest.raises(ValueError, match="quadrature"):
            reflect(sample, lamp, **options)


@pytest.mark.parametrize("slope", [0.018, 0.026, 0.032, 0.038, 0.044])
def test_glancing_point_highlight_cannot_exceed_mirror_peak(slope):
    sample = _sweep()
    lamp = _emitter(sample.specular, 0.0, [1.0, 0.8, 0.2])
    mirror, _ = reflect(sample, lamp)
    width = angular_filter(slope)
    value, _ = reflect(sample, lamp, slope=slope, variance=width)
    resolved, _ = reflect(sample, lamp, slope=slope, variance=width, order=23)
    assert (value <= mirror).all()
    assert (resolved <= mirror).all()
    assert (value - resolved).abs().max() < 0.004 * resolved.max()

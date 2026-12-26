# SPDX-License-Identifier: MIT
"""Control diffuse leakage on a folded sheet, preserving the moving field."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_head_actor.volumetric.relight.lid_pigment import LidPigment
from gaussian_head_actor.volumetric.relight.relief import Stencil


def _margin():
    count = 37
    t = torch.linspace(-1.0, 1.0, count)
    # The two crests are spatially coincident, but have distinct labels.
    pos = torch.cat([t, t])[:, None]
    group = torch.arange(len(pos)) // count
    graph = Stencil.build(pos, group, width=0.31, neighbors=19)
    tone = torch.tensor([[0.25, 0.14, 0.086], [0.17, 0.059, 0.033]])
    seed = tone[group] * (0.85 + 0.15 * torch.cos(22.0 * pos))
    i = torch.arange(len(pos)) * 2
    return LidPigment(i, seed, graph)


def test_isolated_glints_and_blotted_shadows_revert_to_their_source_chart():
    prior = _margin()
    signal = prior.measured.clone()
    signal[7] = 0.89
    signal[26] = 0.005
    corrected, w = prior.estimate(signal)
    assert (w[[7, 26]] < 0.02).all()
    torch.testing.assert_close(corrected, prior.measured, rtol=0.03, atol=0.001)
    signal[:37] = signal[:37] * 0.22
    other, confidence = prior.estimate(signal)
    assert torch.equal(other[37:], corrected[37:])
    assert torch.equal(confidence[37:], w[37:])
    assert not torch.equal(other[:37], corrected[:37])


def test_preserves_coherent_exposure_and_measured_detail():
    prior = _margin()
    measured = prior.measured
    signal = measured * 1.18
    estimate, support = prior.estimate(signal)
    assert (support > 0.99).all()
    torch.testing.assert_close(estimate, signal, rtol=0.001, atol=0.0001)
    exact, confidence = prior.estimate(measured)
    torch.testing.assert_close(exact, measured)
    assert (confidence == 1.0).all()


def test_projection_is_scoped_and_can_be_disabled():
    prior = _margin()
    count = 2 * len(prior.index)
    field = SimpleNamespace(
        color=torch.zeros(count, 3),
        normal=torch.ones(count, 2) * 0.1,
        opacity=torch.linspace(0.2, 0.98, count),
    )
    field.color[prior.index] = torch.logit(prior.measured / 0.95)
    field.color[prior.index[10]] = 3.0
    kept = {k: v.clone() for k, v in vars(field).items()}
    prior.project(field, strength=0.0)
    for name, value in kept.items():
        assert torch.equal(getattr(field, name), value)
    support = prior.project(field, normals=1.0)
    assert support[10] < 0.01
    assert field.normal[prior.index[10]].abs().max() < 0.001
    assert torch.equal(field.color[1::2], kept["color"][1::2])
    assert torch.equal(field.normal[1::2], kept["normal"][1::2])
    assert torch.equal(field.opacity, kept["opacity"])
    assert torch.isfinite(field.color).all()


def test_safe_in_dark_or_malformed_inputs():
    prior = _margin()
    x = torch.zeros_like(prior.measured)
    val, w = prior.estimate(x)
    assert torch.isfinite(val).all() and torch.isfinite(w).all()
    for value in (x - 1.0, x * float("nan"), x[:-1], x.int()):
        with pytest.raises(ValueError):
            prior.estimate(value)
    with pytest.raises(ValueError):
        prior.estimate(x, level=-0.1)
    with pytest.raises(ValueError):
        prior.project(None, strength=1.2)

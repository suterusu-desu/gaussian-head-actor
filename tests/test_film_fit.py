# SPDX-License-Identifier: MIT
"""One angular budget for the physical slope, quadrature and source."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_matched_optics import observed
from test_optical import fixture

from gaussian_head_actor.volumetric.relight.film_fit import _SLOPES, _select
from gaussian_head_actor.volumetric.relight.matched_optics import ApertureFit
from gaussian_head_actor.volumetric.relight.optical import OpticalMaterial
from gaussian_head_actor.volumetric.relight.tear_film import MAX_SLOPE, angular_filter


def test_measurement_requires_multiple_angles_and_peak_agreement():
    score = np.tile([0.03, 0.026, 0.024, 0.022, 0.02, 0.023], (12, 1))
    rank = np.full_like(score, 0.08)
    assert _select(score, rank) == _SLOPES[4]
    rank[:, 4] += 0.02
    assert _select(score, rank) == _SLOPES[3]
    # A bad angular sector cannot be outvoted by the front views.
    score[1::4, 1:] = 0.032
    assert _select(score, rank) == 0.0
    assert _select(score[:2], rank[:2]) == 0.0
    assert _select([], []) == 0.0
    score[2, 2] = np.nan
    with pytest.raises(ValueError):
        _select(score, rank)


def test_legacy_and_calibrated_interfaces_roundtrip():
    layer, _, _, _ = fixture()
    assert layer.seed.film_slope == 0.0
    old = OpticalMaterial.from_arrays(layer.seed.arrays())
    assert old.profile is None and old.slope is None
    for profile in (None, torch.full((2, 3), 0.4)):
        wet = replace(old, slope=torch.tensor([MAX_SLOPE]), profile=profile)
        record = wet.arrays()
        stored = OpticalMaterial.from_arrays(record)
        assert stored.film_slope == pytest.approx(MAX_SLOPE)
        assert (stored.profile is None) == (profile is None)
        for bad in ([0.05], [-0.01], [np.nan], [0.0, 0.0]):
            record["optical_slope"] = np.array(bad, dtype=np.float32)
            with pytest.raises(ValueError):
                OpticalMaterial.from_arrays(record)
    assert angular_filter(0.0) == 0.006
    assert angular_filter(MAX_SLOPE) == pytest.approx(0.005032)


def test_toggling_film_preserves_mixed_ray_alpha_and_transport(monkeypatch):
    frame, plan, _, _, _ = observed()
    fit = ApertureFit.bind(frame)
    shots = fit.trials(plan, 0, (0.0, MAX_SLOPE))
    assert torch.equal(shots[0].alpha, shots[1].alpha)
    assert torch.equal(shots[0].samples.coverage, shots[1].samples.coverage)
    assert not torch.equal(shots[0].samples.reflection, shots[1].samples.reflection)
    target = replace(frame.actor.eyes, slope=torch.tensor([MAX_SLOPE]))
    frame.actor.eyes = target
    monkeypatch.setattr(
        "gaussian_head_actor.volumetric.relight.integration.Integration.build",
        lambda *a, **k: plan,
    )
    image = frame.studio(plan.w, plan.k, plan.size)
    torch.testing.assert_close(shots[1].compose(target), image.color)
    torch.testing.assert_close(fit.image(plan, 0)[0], image.color)

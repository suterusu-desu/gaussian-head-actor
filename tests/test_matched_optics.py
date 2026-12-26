# SPDX-License-Identifier: MIT
"""Replay and fitting agree through partial coverage with an angled corneal layer."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_optical import fixture, rays

from gaussian_head_actor.volumetric.relight.matched_optics import ApertureFit
from gaussian_head_actor.volumetric.relight.physical import LitFrame


def observed():
    layer, snapshot, w, k = fixture()
    exterior = snapshot.pose.x.clone()
    exterior[layer.inner, 2] -= 0.32
    boundary = SimpleNamespace(
        inner=layer.inner,
        side=layer.side,
        pose=lambda s: replace(s.pose, x=exterior),
    )
    source = torch.tensor(0.76, requires_grad=True)

    def illuminate(v, take, w):
        bank = rays()
        return replace(bank, power=bank.power * source)

    def visibility(fn, exact, samples):
        assert exact == (0,) and samples == 16
        return lambda x, n: fn(torch.ones(len(x)))

    color = torch.full_like(snapshot.pose.x, 0.42, requires_grad=True)
    paint = replace(layer.seed, iris=layer.seed.iris.clone().requires_grad_())
    actor = SimpleNamespace(
        layer=layer,
        eyes=paint,
        studio=SimpleNamespace(key_index=0, rays=illuminate),
        boundary=boundary,
        material=SimpleNamespace(
            shade=lambda p, w, i, lamp: ({"site": color[i]}, None)
        ),
        charts=None,
    )
    cap = SimpleNamespace(snapshot=snapshot, lights=visibility)
    frame = LitFrame(actor, snapshot)
    frame.seen = torch.ones(len(snapshot.pose.x))
    frame.cap = cap
    weight = torch.tensor(0.34, requires_grad=True)

    def draw(view, features):
        assert torch.equal(view.x, exterior)
        assert torch.equal(view.o, snapshot.pose.o)
        z = features.new_zeros((25, 25, features.shape[1]))
        z[12, 2] = weight * features[0] + (1.0 - weight) * features[1]
        z[12, 22] = features[7]
        alpha = z.new_zeros((25, 25))
        alpha[12, 2] = alpha[12, 22] = 1.0
        return z, alpha

    plan = SimpleNamespace(w=w, k=k, index=torch.arange(len(color)), size=25, draw=draw)
    return frame, plan, color, weight, source


def test_exact_partial_occlusion_with_detached_eyes(monkeypatch):
    f, p, m, a, lamp = observed()
    fit = ApertureFit.bind(f)

    # Prove identical projected depth, opacity, and color to replay.
    def build(pose, w, k, size, charts, *, aperture, all_sites):
        assert all_sites and aperture
        assert torch.equal(pose.x, fit.camera.x)
        return p

    monkeypatch.setattr(
        "gaussian_head_actor.volumetric.relight.integration.Integration.build", build
    )
    expect = f.studio(p.w, p.k, p.size)
    plan = fit.integration(p.w, p.k, p.size)
    rgb, alpha, _ = fit.image(plan, 0)
    torch.testing.assert_close(alpha, expect.alpha, rtol=0, atol=0)
    torch.testing.assert_close(rgb, expect.color, rtol=0, atol=0)
    pixel = rgb[12, 2]
    through_eye = (pixel - a * m[0]) / (1.0 - a)
    pixel.sum().backward()
    torch.testing.assert_close(m.grad[0], a.expand(3))
    assert m.grad[1:].abs().max() == 0
    torch.testing.assert_close(a.grad, (m[0] - through_eye).sum())
    assert lamp.grad is None and f.actor.eyes.iris.grad is None


def test_explicit_pose_and_subset_validation():
    f, p, m, *_ = observed()
    fit = ApertureFit.bind(f)
    with pytest.raises(ValueError, match="subset"):
        fit.project(p, 0, m[:2])
    f.snapshot = replace(f.snapshot)
    with pytest.raises(ValueError, match="stale"):
        fit.project(p, 0, m)
    f.cap = None
    with pytest.raises(ValueError, match="prepare"):
        ApertureFit.bind(f)

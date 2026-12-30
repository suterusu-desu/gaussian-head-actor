# SPDX-License-Identifier: MIT
"""Tests of a folded chart at fixed shutter, opacity and camera."""

from types import SimpleNamespace

import pytest
import torch
from gaussian_capture.aperture_sampling import Aperture
from gaussian_capture.surface_sampling import Charts, Sampling

from gaussian_head_actor.legacy import lid_refit
from gaussian_head_actor.legacy.lid_refit import (
    _confidence,
    _Fold,
    _Footprints,
    _View,
    refit_upper_lids,
)
from gaussian_head_actor.volumetric.relight import integration
from gaussian_head_actor.volumetric.relight.integration import Integration


def test_exact_chart_transfer_and_area(monkeypatch):
    g = torch.Generator().manual_seed(22)
    count, size = 128, 16
    x = torch.rand((count, 3), generator=g)
    cam = SimpleNamespace(x=x, q=None, s=None, o=None)
    chart = Charts.from_labels(torch.arange(count) % 5)
    i = torch.where(chart.index == 3)[0]
    ind = torch.randint(count, (size * size * 3,), generator=g)
    pixel = torch.arange(size * size).repeat_interleave(3)
    phase = Sampling(
        chart,
        ind,
        pixel,
        torch.rand(len(pixel), generator=g),
        torch.randint(chart.count + 1, (size, size), generator=g),
        torch.rand((size, size), generator=g),
    )
    p = Integration(phase, None, None, size, torch.arange(count))
    # An independent dense positive camera integral for every chart.
    mat = torch.rand((size * size, count), generator=g)
    mat = mat / mat.sum(1, keepdim=True)

    def cast(x, q, s, o, payload, w, k, n):
        return (mat @ payload).view(n, n, -1), mat.new_ones((n, n))

    monkeypatch.setattr(lid_refit, "rasterize", cast)
    monkeypatch.setattr(integration, "rasterize", cast)
    op = _Footprints.bind(cam, p, i)
    color = x[i].clone().requires_grad_(True)
    expected = p.draw(cam, torch.zeros_like(x).index_copy(0, i, color))[0]
    torch.testing.assert_close(op(color), expected)
    torch.testing.assert_close(
        op.area(), torch.autograd.grad(expected.sum(), color)[0][:, 0]
    )
    with pytest.raises(ValueError):
        _Footprints.bind(cam, p, i[:0])
    with pytest.raises(ValueError):
        _Footprints.bind(cam, p, torch.arange(4))
    p.plan = Aperture(phase, 1)
    torch.testing.assert_close(_Footprints.bind(cam, p, i)(color), expected)
    with pytest.raises(ValueError):
        _Footprints.bind(cam, p, torch.where(chart.index == 1)[0])


def _field(material):
    i = torch.tensor([1, 3, 5, 7, 9, 11])
    x = material.color[i]
    support = torch.ones(len(i), 1)
    active = torch.tensor([[0.0], [0.0], [1.0], [0.5], [0.8], [0.9]])
    j = torch.arange(len(i))
    return _Fold(
        i,
        x,
        x * 0.8,
        support,
        active,
        torch.stack([j, j.roll(1)], 1),
        torch.full((len(i), 2), 0.5),
    )


def test_local_change_keeps_unobserved_tissue_and_rejects_invalid():
    q = torch.linspace(0.0, 1.0, 101)
    w = _confidence(torch.ones_like(q), q * 3.0)
    assert w[0] == 0.0 and (torch.diff(w) >= 0.0).all() and w[-1] > 0.99
    material = SimpleNamespace(color=torch.linspace(-4.0, 1.0, 36).reshape(12, 3))
    copy = material.color.clone()
    field = _field(material)
    y = field.constrain(field.seed(), torch.full_like(field.base, 0.35))
    assert torch.equal(y[:2], field.base[:2])
    with pytest.raises(ValueError):
        field.commit(material, y * torch.nan)
    assert torch.equal(material.color, copy)
    field.commit(material, y)
    assert torch.equal(material.color[:4], copy[:4])
    assert torch.equal(material.color[::2], copy[::2])
    assert torch.equal(material.color[field.site], y)
    with pytest.raises(ValueError):
        field.commit(material, y)


class _Tissue(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.color = torch.nn.Parameter(torch.full((12, 3), -1.0), requires_grad=False)

    def shade(self, p, w, i, light):
        return {"body": self.color[i].sigmoid()}, None


def test_conditioned_solve_uses_training_indices_only(monkeypatch):
    m = _Tissue()
    a = SimpleNamespace(material=m, studio=torch.nn.Module())
    scene = SimpleNamespace(
        globe=SimpleNamespace(axis=torch.tensor([[0.0, 0.0, -1.0]])), pose=None
    )
    frame = SimpleNamespace(actor=a, snapshot=scene)
    fit = SimpleNamespace(frame=frame, light=lambda op, take: None)
    p = SimpleNamespace(w=torch.eye(4).expand(4, -1, -1), ids=[8, 1, 4, 6])
    keys = []

    def bind(obj, obs):
        return _field(m)

    monkeypatch.setattr(_Fold, "bind", staticmethod(bind))

    class Op:
        w = None

        def __init__(self, site):
            self.site = site

        def __call__(self, x):
            return x[None]

    def observe(fit, photos, j, field):
        keys.append(j)
        n = len(field.site)
        c = m.color[field.site].sigmoid()
        return _View(
            Op(field.site),
            0,
            c,
            torch.arange(n),
            c,
            c.new_ones(c.shape) * 0.68,
            c.new_ones(n),
        )

    monkeypatch.setattr(_View, "observe", staticmethod(observe))
    old = m.color.clone()
    stats = refit_upper_lids(fit, p, views=3, epochs=4)
    assert stats["views"] == 3 and stats["sites"] == 4
    assert set(keys).issubset(p.ids) and len(set(keys)) == 3
    assert torch.equal(old[::2], m.color[::2]) and torch.equal(old[:4], m.color[:4])
    assert torch.all(m.color[[5, 7, 9, 11]] > old[[5, 7, 9, 11]])
    assert m.color.grad is None
    with pytest.raises(ValueError):
        refit_upper_lids(fit, p, epochs=1)
    m.requires_grad_(True)
    with pytest.raises(ValueError):
        refit_upper_lids(fit, p)

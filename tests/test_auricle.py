# SPDX-License-Identifier: MIT
"""Exercise training-only pinna metering without a GPU."""

from types import SimpleNamespace as NS

import pytest
import torch

from gaussian_head_actor.legacy import intrinsics
from gaussian_head_actor.volumetric.relight import auricle
from gaussian_head_actor.volumetric.relight.render import decode


def example():
    a = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rest = torch.cat((a, a + 0.01))
    tri = torch.tensor([[0, 1, 2], [3, 4, 5], [0, 1, 2], [0, 1, 2]])
    s = NS(
        rest=rest,
        tri=tri,
        bary=torch.full((4, 3), 1 / 3),
        hair=torch.tensor([False, False, True, False]),
    )
    return s, torch.tensor([4, 4, 0, 4])


def moments(signal, error, noise):
    z = torch.ones_like(error)
    return 40 * torch.stack(
        [z, z, error, error.square() + noise.square(), z * signal], 1
    )


def test_unobserved_and_distant_skin_cannot_vote():
    s, c = example()
    ids, q = auricle.sheet(s, c)
    assert ids.tolist() == [0, 1, 3]
    torch.testing.assert_close(q.area, torch.tensor([0.5, 1.0, 0.5]))
    col = torch.tensor([[0.1, 0.12, 0.14], [0.45, 0.3, 0.2], [0.1, 0.12, 0.14]])
    obs = moments(0.22, torch.zeros(3), torch.tensor([0.15, 0.15, 0.15]))
    hint = col.clone()
    hint[[0, 2]] *= 2
    col[2] *= 1.5
    hint[2] *= 1.5
    updated = auricle.calibrate(col, hint, q, obs)
    assert (updated[0] > col[0]).all() and (updated[2] < col[2]).all()
    torch.testing.assert_close(updated[1], col[1], atol=0, rtol=0)
    obs[0] = 0
    torch.testing.assert_close(
        auricle.calibrate(col, hint, q, obs)[0], col[0], atol=0, rtol=0
    )
    obs[1, 1] = float("nan")
    with pytest.raises(ValueError, match="measurements"):
        auricle.calibrate(col, hint, q, obs)


def test_deficit_is_conservative_and_chromaticity_preserving():
    s, c = example()
    _, q = auricle.sheet(s, c)
    color = torch.tensor([[0.12, 0.27, 0.32]]).repeat(3, 1)
    obs = moments(
        0.4, torch.tensor([0.10, -0.10, 0.10]), torch.tensor([0.01, 0.01, 0.20])
    )
    ratio = auricle.calibrate(color, color, q, obs) / color
    torch.testing.assert_close(ratio[:, :1].expand_as(ratio), ratio)
    assert 0.76 < ratio[1, 0] < 1 < ratio[2, 0] < ratio[0, 0] < 1.3
    obs[:, 1:] = 0
    torch.testing.assert_close(
        auricle.calibrate(color, color, q, obs), color, atol=0, rtol=0
    )


def test_bad_sheet():
    s, c = example()
    with pytest.raises(ValueError, match="chart"):
        auricle.sheet(s, c * 0)
    s.bary[0] = 0
    with pytest.raises(ValueError, match="support"):
        auricle.sheet(s, c)


def test_full_sensor_adjoint_uses_actual_order_and_occlusion(monkeypatch):
    s, c = example()
    ids, _ = auricle.sheet(s, c)
    x = torch.zeros((4, 3))
    scene = NS(x=x, q=x, s=x, o=torch.tensor([1.0, 1.0, 0.0, 1.0]))
    # Left ray is split between two sites. The second ear sits behind a
    # different layer. The last ray contains bright backdrop and is rejected.
    calls = []

    def ray(x, q, s, o, features, w, k, size):
        assert size == 2
        assert torch.equal(o, scene.o * 0.9)
        r = features.new_tensor(
            [[0.6, 0, 0, 0.4], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0.7, 0, 0]]
        )
        return (r @ features).view(2, 2, -1), r.sum(-1).view(2, 2)

    def studio(w, k, size, take):
        calls.append(take)
        return NS(color=decode(torch.full((2, 2, 3), 0.32)))

    frame = NS(prepare_studio=lambda: None, studio=studio, snapshot=NS(pose=scene))
    model = NS(
        pose=lambda: frame,
        boundary=None,
        extinction=NS(sample=lambda p, w, k: p.o * 0.9),
    )

    class Photos:
        size = 2
        weights = (0.5, 0.25, 0.25)
        ids = (8, 3, 5)
        backing = NS(
            indices={3: 2, 5: 0, 8: 1},
            frames=torch.tensor([51, 102, 204])[:, None, None, None].expand(3, 2, 2, 3),
        )

        def __getitem__(self, j):
            return None, None, j, None

    photos = Photos()
    v, n = auricle.votes(model, photos, ids, draw=ray)
    assert n == 3 and calls == [8, 3, 5]
    v /= 3 * (720.0 / 2) ** 2
    torch.testing.assert_close(v[:, 0], torch.tensor([0.6, 0.7, 0.4]))
    torch.testing.assert_close(v[:, 1], torch.tensor([0.6, 0, 0.4]))
    assert v[1, 1:].abs().sum() == 0
    assert torch.isclose(v[0, 2] / v[0, 1], torch.tensor(0.13))
    photos.ids = [3, 5]
    with pytest.raises(ValueError, match="views"):
        auricle.votes(model, photos, ids, draw=ray)


def test_finish_only_attached_chart_and_only_once(monkeypatch):
    s, c = example()
    color = torch.full((4, 3), 0.29)
    coat = NS(
        charts=c,
        channels=lambda ids: NS(albedo=color[ids]),
        color=torch.logit(color / 0.95),
        pigment=color.clone(),
    )
    saved = coat.color.clone()
    m = NS(surface=s, material=coat, studio=NS(takes=1))
    photos = NS(names=["turn"])

    def observe(actor, frames, ids):
        assert frames is photos and actor is m
        assert ids.tolist() == [0, 1, 3]
        return moments(0.36, torch.tensor([0.1, 0.0, -0.07]), torch.zeros(3)), 3

    record = {}
    monkeypatch.setattr(auricle, "votes", observe)
    monkeypatch.setattr(intrinsics, "_resume", lambda *a: (m, photos, record))
    monkeypatch.setattr(intrinsics, "save_fit", lambda out, actor, metadata: metadata)
    args = {
        "out": "new.npz",
        "measure_ears": True,
        "targets": "matte",
        "originals": "original",
    }
    updated = intrinsics.finish_neutral("bundle", "surface", "material", **args)
    assert updated["ear_measurement"]["changed"] == 2
    assert updated["ear_measurement"]["views"] == 3
    assert (coat.color[0] > saved[0]).all() and (coat.color[3] < saved[3]).all()
    assert torch.equal(coat.color[1:3], saved[1:3])
    with pytest.raises(ValueError, match="already"):
        intrinsics.finish_neutral("bundle", "surface", "material", **args)
    m.fiber_profiles = object()
    with pytest.raises(ValueError, match="before"):
        auricle.measure(m, photos)

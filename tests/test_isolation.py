# SPDX-License-Identifier: MIT
from types import SimpleNamespace as Packet

import pytest
import torch

from gaussian_head_actor.legacy import intrinsics
from gaussian_head_actor.volumetric.relight import isolation as iso


def contrasts():
    skin = torch.tensor([[0.66, 0.44, 0.30]]).repeat(100, 1)
    dark = torch.tensor([[0.085, 0.086, 0.091]]).repeat(100, 1)
    return skin, dark


def test_separation_uses_observed_channels_and_neutral_backing():
    skin, dark = contrasts()
    for x, y in [(skin, dark), (skin.flip(1), dark.flip(1))]:
        gate = iso.Separation.measure(x, y)
        assert gate.evidence(x).min() == 1
        assert gate.evidence(y).max() == 0
        assert gate.evidence(torch.full_like(x, 0.8)).max() == 0
    with pytest.raises(ValueError, match="separation"):
        iso.Separation.measure(skin, skin)
    with pytest.raises(ValueError, match="anchor"):
        iso.Separation.measure(skin, dark[:30])
    with pytest.raises(ValueError, match="dark"):
        iso.Separation.measure(skin, dark * 7)


def test_nearby_missed_tissue_only():
    mass = torch.zeros(12, 12)
    mass[3, 5] = 1
    alpha = mass.clone()
    alpha[5, 6] = 0.9
    band = iso.band(mass, alpha, 2)
    assert band[3, 5] == 0 and band[6, 5] == 0 and band[2, 5] == 1
    assert float(band[5, 6]) == pytest.approx(0.1)


def test_adjoint_excludes_hidden_fibres_and_reserved_images():
    # Pixel 0 is a solid surface, pixel 1 the adjacent skin-coloured
    # overrun. Both see two filaments, the second behind the first.
    skin, dark = contrasts()
    gate = iso.Separation.measure(skin, dark)
    size = 6
    ids = [5, 2, 9]
    images = (skin[:1] * 255).to(torch.uint8).expand(len(ids), size, size, 3)
    backing = Packet(
        indices={j: i for i, j in enumerate(ids)},
        frames=images,
        colors=torch.full((len(ids), 3), 0.8),
    )
    w = torch.eye(4).repeat(3, 1, 1)
    w[:, 2, 3] = 1
    photos = Packet(
        ids=ids,
        rows=backing.indices,
        w=w,
        k=torch.eye(3).repeat(3, 1, 1),
        backing=backing,
        size=size,
    )
    v = torch.zeros(4, 3)
    hair = torch.tensor([False, True, True, True])
    scene = Packet(x=v, q=v, s=v, o=torch.tensor([1.0, 0.5, 0.5, 0.5]), hair=hair)

    def draw(x, q, s, o, rgb, w, k, n):
        # Sample 0 exactly blocks sample 3. Samples 1 and 2 see a
        # transmittance of 1 and .5 respectively in the adjacent pixel.
        pos = torch.arange(n * n).reshape(n, n)
        weights = torch.stack(
            [(pos == j) * v for v, j in zip(o, [0, 1, 1, 0], strict=True)], -1
        )
        tr = torch.cumprod(
            torch.cat((torch.ones(n, n, 1), 1 - weights[:, :, :-1]), -1), dim=-1
        )
        visible = weights * tr
        return visible @ rgb, visible.sum(dim=2)

    def measure(extinction=None):
        return iso.votes(
            scene,
            torch.arange(1, 4),
            ~hair,
            6.0,
            v[0],
            photos,
            gate,
            draw=draw,
            extinction=extinction,
        )

    response, peak, count = measure()
    assert torch.equal(response[2], torch.zeros(3))
    assert torch.equal(response[0], 2 * response[1])
    assert response[1, 0] > 0 and peak[0] > 0.9
    assert count.tolist() == [3, 3, 0]
    # In exactly one view, remove the first sheet. The next sheet now
    # receives its full share of that ray. Incident density stays fixed.
    photos.k[0, 1, 1] = 2.0

    def peaks(p, w, k):
        assert p is scene
        o = p.o.clone()
        if k[1, 1] == 2:
            o[1] = 0
        return o

    adjusted, _, hits = measure(Packet(sample=peaks))
    torch.testing.assert_close(adjusted[0], response[0] * 2 / 3)
    torch.testing.assert_close(adjusted[1], response[1] * 4 / 3)
    assert hits.tolist() == [2, 3, 0] and scene.o[1] == 0.5
    backing.colors[:] = skin[:3]
    with pytest.raises(ValueError, match="ambiguous"):
        measure()
    photos.ids = [2]
    with pytest.raises(ValueError, match="several"):
        measure()


def test_protected_strands_and_distant_components():
    vote = torch.zeros(70, 3)
    vote[:, 2] = 10
    vote[-3:, :2] = 5
    vote[1, 2] = 0
    peak = vote[:, 0] / 10
    hits = peak * 10
    strength, anchor = iso.choice((vote, peak, hits), torch.zeros(70))
    assert strength[1] == 0 and not anchor[1]
    assert torch.all(anchor[2:-3]) and not anchor[-3:].any()
    assert (strength[-3:] == 1).all()
    xyz = torch.zeros(70, 3)
    xyz[-1, 0] = 120.0
    color = torch.full((70, 3), -5.0)
    shine = torch.full((70,), -2.0)
    color[-3:] = torch.tensor([0.5, 1.0, -3.0])
    shine[-3:] = 2.0
    # Preserve an already weak specular component.
    shine[-2] = -5.0
    a, b = iso.repair(xyz, color, shine, strength, anchor, 60.0)
    assert torch.equal(a[:-3], color[:-3]) and torch.equal(a[-1], color[-1])
    assert torch.equal(b[:-3], shine[:-3]) and b[-1] == shine[-1]
    assert b[-2] == shine[-2] and b[-3] == shine[0]
    assert a[-3].sigmoid().mean() <= color[0].sigmoid().mean() + 1e-6
    assert (a[-2].max() - a[-2].min()) < 0.5
    with pytest.raises(ValueError, match="independent"):
        iso.repair(xyz, color, shine, strength, anchor & False, 60.0)
    with pytest.raises(ValueError, match="overlapping"):
        iso.repair(xyz, color, shine, strength, anchor | True, 60.0)
    same = iso.repair(xyz, color, shine, strength * 0, anchor, 60.0)
    assert torch.equal(same[0], color) and torch.equal(same[1], shine)


def test_archive_does_not_apply_twice(monkeypatch):
    old = Packet(studio=Packet(takes=2))
    photos = Packet(names=["ring", "meridian"])
    record = {"takes": photos.names}
    monkeypatch.setattr(intrinsics, "_resume", lambda *a: (old, photos, record))
    monkeypatch.setattr(iso, "isolate", lambda obj, stack: {"changed": 64})
    monkeypatch.setattr(intrinsics, "save_fit", lambda path, model, metadata: metadata)
    opts = {"targets": "matte", "originals": "photo", "out": "new.npz"}

    def finish(**args):
        return intrinsics.finish_neutral("bundle", "actor", "material", **opts, **args)

    with pytest.raises(ValueError, match="Choose"):
        finish()
    assert finish(isolate_fibers=True)["fiber_isolation"] == {"changed": 64}
    with pytest.raises(ValueError, match="already applied"):
        finish(isolate_fibers=True)


def test_no_stale_optical_dependencies():
    with pytest.raises(ValueError, match="directional profiles"):
        iso.isolate(Packet(fiber_profiles=object()), None)
    with pytest.raises(ValueError, match="Stale camera extinction"):
        iso.isolate(
            Packet(surface=Packet(binding_id="new"), extinction=Packet(binding="old")),
            None,
        )

# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import pytest
import torch

from gaussian_head_actor.legacy.lid_fold import LidFold
from gaussian_head_actor.volumetric.relight.quadrature import Quadrature


def sample():
    # Two disjoint sheets per orbit. Each has a different measured return.
    eyes = torch.tensor([[-30.0, 0, 0], [30.0, 0, 0]])
    offsets = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0]])
    centers = eyes.repeat(2, 1)
    centers[2:, 1] += 4
    rest = (centers[:, None] + offsets).reshape(-1, 3)
    tri = torch.arange(12).reshape(4, 3).repeat_interleave(12, dim=0)
    wet = torch.full((48,), 4.5)
    wet[::12] = 2.5
    rig = SimpleNamespace(J_rest=torch.cat([torch.zeros_like(eyes), eyes]))
    s = SimpleNamespace(
        tri=tri,
        bary=torch.full((48, 3), 1.0 / 3),
        rest=rest,
        rig=rig,
        wet=wet,
        crest=torch.full_like(wet, 3.0),
    )
    dye = torch.full((48, 3), 0.4)
    dye[::12] = 0.03
    dye[12:24] *= 0.5
    c = SimpleNamespace(
        charts=torch.tensor([6, 6, 7, 7]).repeat_interleave(12),
        channels=lambda ids: SimpleNamespace(albedo=dye[ids]),
    )
    return s, c, dye


def test_local_area_transport():
    s, c, dye = sample()
    fold = LidFold(s, c)
    original = s.rest.clone()
    assert torch.count_nonzero(fold.pose(original).dilution) == 0
    deformed = original.clone()
    deformed[2, 1] *= 3
    p = fold.pose(deformed)
    assert torch.count_nonzero(p.dilution[12:]) == 0
    assert torch.count_nonzero(p.diffusion[12:24]) == 0
    assert p.dilution[0] > 0
    channels = SimpleNamespace(
        albedo=dye.clone(), normal=torch.ones(48, 2), scatter=torch.ones_like(dye) * 0.1
    )
    p.prepare(channels)
    assert dye[0, 0] < channels.albedo[0, 0] <= 0.401
    torch.testing.assert_close(channels.albedo[12:], dye[12:], rtol=0, atol=0)
    assert (channels.normal[0] < 1).all()
    assert (p.attenuate(torch.ones_like(dye))[0] < 1).all()
    assert (s.rest == original).all()


def test_per_sheet_energy_and_black():
    s, c, _ = sample()
    fold = LidFold(s, c)
    deformed = s.rest.clone()
    deformed[2, 1] *= 3
    p = fold.pose(deformed)
    a = torch.arange(144).reshape(48, 3).float() / 144
    b = a.flip(1).square()
    terms = {"body": a, "through": b, "highlight": a + b, "black": a * 0}
    p.distribute(terms)
    assert torch.count_nonzero(terms["black"]) == 0
    assert not torch.equal(a, terms["body"])
    for name, before in [("body", a), ("through", b), ("highlight", a + b)]:
        q = p.sheet.area[:, None]
        for j in range(0, 48, 12):
            cell = slice(j, j + 12)
            torch.testing.assert_close(
                (before[cell] * q[cell]).sum(0), (terms[name][cell] * q[cell]).sum(0)
            )


def test_mass_and_linearity_under_nonuniform_sampling():
    gen = torch.Generator().manual_seed(23)
    x, y = torch.rand((2, 300, 3), dtype=torch.float64, generator=gen)
    tri = torch.randint(0, 25, (300, 3), generator=gen)
    area, confidence = torch.rand((2, 300), dtype=x.dtype, generator=gen)
    bc = x / x.sum(1, keepdim=True)
    q = Quadrature(tri, bc, area, 33)

    def f(v):
        return q.exchange(v, confidence)

    torch.testing.assert_close(f(x + y), f(x) + f(y))
    torch.testing.assert_close(
        (area[:, None] * x).sum(0), (area[:, None] * f(x)).sum(0)
    )
    torch.testing.assert_close(f(x * 0 + 1), x * 0 + 1)


def test_insufficient_data_is_not_mirrored():
    s, c, _ = sample()
    s.wet[:12] = 0
    with pytest.raises(ValueError, match="Insufficient dry"):
        LidFold(s, c)


def test_finish_binds_once_and_preserves_source_record(monkeypatch):
    import pytest

    from gaussian_head_actor.legacy import intrinsics

    result = SimpleNamespace(studio=SimpleNamespace(takes=2), lid_fold=None)
    result.enable_lid_fold = lambda: setattr(result, "lid_fold", "bound")
    record = {"training": [1.25], "takes": ["level", "low"]}
    photo = SimpleNamespace(names=list(record["takes"]))
    monkeypatch.setattr(intrinsics, "_resume", lambda *args: (result, photo, record))
    monkeypatch.setattr(
        intrinsics,
        "save_fit",
        lambda path, model, metadata: (path, model.lid_fold, metadata),
    )
    options = {"originals": "rgb", "targets": "matte", "out": "out.npz", "lid_fold": True}

    def stage():
        return intrinsics.finish_neutral("bundle", "binding", "source", **options)

    result.studio.takes = 3
    with pytest.raises(ValueError, match="take count"):
        stage()
    assert result.lid_fold is None
    result.studio.takes = 2
    assert stage() == ("out.npz", "bound", record)
    with pytest.raises(ValueError, match="already enabled"):
        stage()

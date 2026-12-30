# SPDX-License-Identifier: MIT
"""Fresh and incremental refinements use the same measured optical solve."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor import cli
from gaussian_head_actor.legacy import archive, refine_optics
from gaussian_head_actor.legacy import intrinsics


@pytest.mark.parametrize("resume", [False, True])
def test_optical_extension_dispatch(tmp_path, monkeypatch, resume):
    material = tmp_path / "input.npz"
    out = tmp_path / "output.npz"
    meta = {"takes": [2, 7], "saved": True}
    np.savez(material, manifest=json.dumps({"fit": meta}))
    data = material.read_bytes()
    instance = SimpleNamespace(calibrate_eyes=lambda *a, **k: {"checked": True})
    photos = SimpleNamespace(ids=[8, 1], names=[2, 7])
    surface = SimpleNamespace(device="cpu")
    solver = SimpleNamespace(solve=lambda step: (None, None), stats=[], key=None)
    calls = []

    def do_fit(actor, photos, **options):
        calls.append((actor, photos))
        return {"lids": {"sites": 4}}

    monkeypatch.setattr(refine_optics, "refine_optics", do_fit)
    monkeypatch.setattr(intrinsics, "read_bundle", lambda b: None)
    monkeypatch.setattr(intrinsics.BoundSurface, "open", lambda a, b: surface)
    monkeypatch.setattr(intrinsics, "Photographs", lambda *a, **k: photos)
    monkeypatch.setattr(intrinsics, "Inversion", lambda *a: solver)
    monkeypatch.setattr(intrinsics, "LitActor", lambda *a: instance)
    monkeypatch.setattr(archive, "load_fit", lambda *a: instance)

    def save(path, actor, metadata):
        assert path == out and actor is instance
        return metadata

    monkeypatch.setattr(intrinsics, "save_fit", save)
    args = (
        ["legacy-surface", "neutral-optics", "bundle", "actor", str(material)]
        if resume
        else ["legacy-surface", "neutral-fit", "bundle", "actor", "--refine-optics"]
    )
    args += ["--targets", "plate", "--originals", "frames", "--out", str(out)]
    report = cli.execute(cli.build_parser().parse_args(args))
    assert report["optics"]["lids"]["sites"] == 4
    assert calls == [(instance, photos)]
    if resume:
        assert report["saved"]
    else:
        assert report["eyes"]["checked"]
    assert material.read_bytes() == data
    out.touch()
    with pytest.raises(ValueError):
        cli.execute(cli.build_parser().parse_args(args))


def test_schedule_and_original_order_are_checked():
    actor = SimpleNamespace(studio=SimpleNamespace(takes=2))
    photos = SimpleNamespace(names=[0])
    with pytest.raises(ValueError, match="take"):
        refine_optics.refine_optics(actor, photos)
    with pytest.raises(ValueError, match="schedule"):
        refine_optics.refine_optics(actor, photos, lid_views=0, film_views=0)
    with pytest.raises(ValueError, match="schedule"):
        refine_optics.refine_optics(actor, photos, lid_epochs=1)

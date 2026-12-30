# SPDX-License-Identifier: MIT
"""Synthetic camera-only calibration. No devices, photographs or actor assets."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor import cli
from gaussian_head_actor.legacy import archive
from gaussian_head_actor.legacy import extinction as command
from gaussian_head_actor.legacy.matched_optics import ApertureFit
from gaussian_head_actor.legacy.optical import OpticalMaterial
from gaussian_head_actor.legacy.physical import LitFrame
from gaussian_head_actor.volumetric.relight import integration
from gaussian_head_actor.volumetric.relight.extinction import (
    CameraExtinction,
    calibrate,
)
from gaussian_head_actor.volumetric.relight.radiometry import SoftboxStudio
from gaussian_head_actor.volumetric.relight.render import Pose


def setup():
    # One eligible sheet, one mixed with tissue, one unrelated solid.
    hair = torch.tensor([True, True, False])
    surface = SimpleNamespace(
        hair=hair,
        tissue_confidence=torch.tensor([0.05, 0.2, 0.0]),
        binding_id="a" * 64,
        device=torch.device("cpu"),
    )
    x = torch.tensor([[0.0, 0.0, 4.0]]).repeat(3, 1)
    q = torch.tensor([[1.0, 1.0, 0.0, 0.0]]).repeat(3, 1) / 2**0.5
    frame = torch.eye(3).repeat(3, 1, 1)
    scale = torch.tensor([[1.6, 0.7, 0.025]]).repeat(3, 1)
    p = Pose(
        x,
        q,
        scale,
        torch.tensor([0.35, 0.2, 0.3]),
        frame,
        frame[:, :, 0],
        hair,
        frame[:, :, 2],
        torch.zeros(3),
        1.0,
    )
    w = torch.eye(4)
    k = torch.tensor([[8.0, 0.0, 16.0], [0.0, 8.0, 16.0], [0.0, 0.0, 1.0]])
    return surface, p, w, k


def test_camera_changes_only_the_eligible_sheet():
    s, p, w, k = setup()
    before = p.o.clone()
    fit = CameraExtinction(s, torch.tensor([[0.0, 1.0]]))
    out = fit.sample(p, w, k)
    assert out[0] < before[0] * 0.4
    assert torch.equal(out[1:], before[1:])
    assert torch.equal(before, p.o)
    neutral = replace(p, q=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1))
    torch.testing.assert_close(fit.sample(neutral, w, k), before)
    assert (fit.sample(p, w, k * 3)[0] > out[0]).item()


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(2, 2),
        torch.tensor([[0.0, 1.01]]),
        torch.tensor([[float("nan"), 0.3]]),
        torch.ones(1, 2, dtype=torch.float64),
    ],
)
def test_reject_malformed_table(bad):
    s, *_ = setup()
    with pytest.raises(ValueError, match="coefficients"):
        CameraExtinction(s, bad)


def test_reject_missing_confidence():
    s, *_ = setup()
    s.tissue_confidence = None
    with pytest.raises(ValueError, match="confidence"):
        CameraExtinction(s, torch.ones(1, 2))


def test_calibrate_uses_full_order_and_training_rows():
    s, p, w, k = setup()
    ids = [7, 2]
    used = []

    class Photos:
        background = torch.full((3,), 0.02)
        size = 32
        backing = SimpleNamespace(
            indices={7: 1, 2: 0},
            frames=torch.full((2, 32, 32, 3), 180, dtype=torch.uint8),
            colors=torch.full((2, 3), 0.8),
        )

        def __getitem__(self, j):
            used.append(j)
            return w, k, 0, torch.full((32, 32, 3), 0.04)

    photos = Photos()
    photos.ids = ids
    actor = SimpleNamespace(
        surface=s,
        pose=lambda: SimpleNamespace(snapshot=p),
        boundary=SimpleNamespace(pose=lambda p: p),
    )

    def draw(x, q, s, opacity, feature, w, k, n):
        assert len(opacity) == 3 and n == 32
        assert torch.is_grad_enabled()
        trans = (1.0 - opacity).cumprod(0)
        product = torch.cat([torch.ones(1), trans[:-1]]) * opacity
        return (product @ feature).expand(n, n, 1), product.sum().expand(n, n)

    before = p.o.clone()
    fitted = calibrate(actor, photos, draw=draw)
    assert used == ids and fitted.index.tolist() == [0]
    assert fitted.sample(p, w, k)[0] < p.o[0]
    assert torch.equal(p.o, before)
    photos.ids = [2, 2]
    with pytest.raises(ValueError, match="training"):
        calibrate(actor, photos, draw=draw)


@pytest.mark.parametrize("mode", ["replay", "fit", "calibration"])
def test_visibility_and_sorted_draw_share_the_filtered_peak(monkeypatch, mode):
    from gaussian_head_actor.legacy import physical

    s, p, w, k = setup()
    fit = CameraExtinction(s, torch.tensor([[0.0, 1.0]]))
    records = {}
    expected = fit.sample(p, w, k)

    def visible(point, *args):
        records["visible"] = point.o
        return torch.arange(3)

    def plan(x, q, s, o, *args, **kwargs):
        records["quadrature"] = o
        return SimpleNamespace(
            required=lambda ids: ids, integrate=lambda payload, draw: draw(payload)
        )

    def rasterize(x, q, s, o, features, *args):
        records["draw"] = o
        return features, o

    monkeypatch.setattr(integration, "visible", visible)
    monkeypatch.setattr(integration, "sample_surface", plan)
    monkeypatch.setattr(integration, "rasterize", rasterize)
    monkeypatch.setattr(physical, "rasterize", rasterize)

    def project(snap, w, k, size, rays, *, features, draw, **options):
        return draw(p.x, p.q, p.s, p.o, features, w, k, size)

    actor = SimpleNamespace(
        extinction=fit,
        charts=object(),
        material=SimpleNamespace(shade=lambda *args: ({"body": p.x}, None)),
        eyes=SimpleNamespace(film_slope=0.0),
        boundary=SimpleNamespace(pose=lambda s: s.pose),
        layer=SimpleNamespace(inner=torch.tensor([2]), project=project),
    )
    frame = LitFrame(actor, SimpleNamespace(pose=p))
    if mode == "fit":
        frame.cap = SimpleNamespace(snapshot=frame.snapshot)
        frame.seen = object()
        solver = ApertureFit.bind(frame)
        result = solver.integration(w, k, 32, aperture=False, all_sites=False)
        result.draw(solver.camera, p.x)
    else:
        frame._pass(
            w,
            k,
            32,
            lambda ids: None,
            None,
            samples=1,
            aperture=False,
            calibrating=mode == "calibration",
        )
    assert "draw" in records
    assert ("quadrature" in records) == (mode != "calibration")
    assert ("visible" in records) == (mode != "replay")
    for o in records.values():
        torch.testing.assert_close(o, expected)
    assert frame.snapshot.pose is p
    assert not torch.equal(p.o, expected)


def test_archive_round_trip_and_missing_table(tmp_path, monkeypatch):
    s, *_ = setup()

    class Coating(torch.nn.Module):
        def __init__(self, *args, conserve=True):
            super().__init__()
            self.conserve = conserve
            self.log_scale = self.opacity = torch.zeros(3)

    s.pose = lambda: None
    monkeypatch.setattr(archive, "Coating", Coating)
    monkeypatch.setattr(
        archive, "LitActor", lambda *args: SimpleNamespace(extinction=None)
    )
    eyes = OpticalMaterial(
        torch.full((2, 3, 4, 4), 0.3),
        torch.full((2, 3), 0.5),
        torch.zeros(2, 2),
        torch.zeros(1),
        torch.tensor([0.15]),
        torch.eye(3),
    )
    actor = SimpleNamespace(
        surface=s, material=Coating(), studio=SoftboxStudio(1), eyes=eyes
    )
    old = tmp_path / "old.npz"
    archive.save_fit(old, actor)
    assert archive.load_fit(old, s).extinction is None
    actor.extinction = CameraExtinction(s, torch.tensor([[0.02, 0.87]]))
    path = tmp_path / "new.npz"
    archive.save_fit(path, actor)
    restored = archive.load_fit(path, s)
    assert restored.extinction.index.tolist() == [0]
    torch.testing.assert_close(
        restored.extinction.coefficients, actor.extinction.coefficients
    )
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f if k != "camera_extinction"}
    broken = tmp_path / "broken.npz"
    np.savez(broken, **data)
    with pytest.raises(ValueError, match="extinction"):
        archive.load_fit(broken, s)
    s.binding_id = "b" * 64
    with pytest.raises(ValueError, match="binding"):
        archive.save_fit(tmp_path / "other.npz", actor)


def test_cli_immutable_and_take_order(tmp_path, monkeypatch):
    src = tmp_path / "material.npz"
    out = tmp_path / "out.npz"
    np.savez(src, manifest=json.dumps({"fit": {"takes": [4], "prior": 1}}))
    before = src.read_bytes()
    s, *_ = setup()
    photos = SimpleNamespace(names=[4], ids=[6, 1])
    actor = SimpleNamespace(studio=SimpleNamespace(takes=1))
    monkeypatch.setattr(command, "read_bundle", lambda x: object())
    monkeypatch.setattr(command.BoundSurface, "open", lambda *a: s)
    monkeypatch.setattr(command, "Photographs", lambda *a, **k: photos)
    monkeypatch.setattr(command, "load_fit", lambda *a: actor)
    monkeypatch.setattr(
        command, "calibrate", lambda *a: CameraExtinction(s, torch.tensor([[0.0, 0.9]]))
    )
    monkeypatch.setattr(command, "save_fit", lambda path, a, metadata: metadata)
    args = cli.build_parser().parse_args(
        [
            "legacy-surface",
            "neutral-extinction",
            "bundle",
            "actor",
            str(src),
            "--targets",
            "dark",
            "--originals",
            "raw",
            "--out",
            str(out),
        ]
    )
    result = cli.execute(args)
    assert result["prior"] == 1 and result["extinction"] == {
        "views": 2,
        "eligible": 1,
        "active": 1,
    }
    photos.names = [5]
    with pytest.raises(ValueError, match="take"):
        cli.execute(args)
    out.touch()
    with pytest.raises(ValueError, match="new"):
        cli.execute(args)
    assert src.read_bytes() == before

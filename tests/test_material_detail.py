# SPDX-License-Identifier: MIT
"""Incremental material refinement has no independent image targets."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor import cli
from gaussian_head_actor.legacy import archive
from gaussian_head_actor.legacy import intrinsics
from gaussian_head_actor.volumetric.relight import detail


def test_detail_phase_and_support():
    gray = torch.full((23, 32, 3), 0.5)
    pattern = gray.clone()
    pattern[11, 13] += 0.2
    weight = torch.ones_like(gray[..., 0])
    f = detail.contrast_error
    assert f(pattern, pattern, weight) == 0
    assert f(pattern, gray, 0 * weight) == 0
    wrong = 1.0 - pattern
    assert f(pattern, wrong, weight) > f(gray, pattern, weight) > 0
    wrong.requires_grad_(True)
    loss = f(wrong, pattern, weight)
    loss.backward()
    assert torch.isfinite(wrong.grad).all() and wrong.grad.abs().sum() > 0
    torch.testing.assert_close(loss, f(pattern, wrong, weight))


def test_resume_detail(tmp_path, monkeypatch):
    source, dst = tmp_path / "old.npz", tmp_path / "new.npz"
    np.savez(source, manifest=json.dumps({"fit": {"takes": [4], "prior": 8}}))
    old = source.read_bytes()
    actor = SimpleNamespace(studio=SimpleNamespace(takes=1))
    photos = SimpleNamespace(names=[4], ids=[2, 8, 13])
    monkeypatch.setattr(intrinsics, "read_bundle", lambda b: None)
    monkeypatch.setattr(
        intrinsics.BoundSurface, "open", lambda *a: SimpleNamespace(device="cpu")
    )
    monkeypatch.setattr(archive, "load_fit", lambda *a: actor)
    monkeypatch.setattr(intrinsics, "Photographs", lambda *a, **k: photos)
    monkeypatch.setattr(intrinsics, "save_fit", lambda p, a, metadata: metadata)

    class Solver:
        def __init__(self, obj, views, *, site_moment, cache_views):
            assert obj is actor and views is photos and site_moment and cache_views == 3

        def solve(self, n, seed, report):
            assert n == 2 and seed == 9
            return [0.5, 0.2]

    monkeypatch.setattr(detail, "Detail", Solver)
    command = cli.build_parser().parse_args(
        [
            "legacy-surface",
            "neutral-detail",
            "bundle",
            "actor",
            str(source),
            "--epochs",
            "2",
            "--seed",
            "9",
            "--cache-views",
            "3",
            "--site-moment",
            "--targets",
            "dark",
            "--originals",
            "raw",
            "--out",
            str(dst),
        ]
    )
    report = cli.execute(command)
    assert report["prior"] == 8
    assert report["texture_passes"][0]["views"] == 3
    photos.names = [3]
    with pytest.raises(ValueError, match="take"):
        cli.execute(command)
    dst.touch()
    with pytest.raises(ValueError, match="new"):
        cli.execute(command)
    command.epochs = 0
    with pytest.raises(ValueError, match="schedule"):
        cli.execute(command)
    assert source.read_bytes() == old

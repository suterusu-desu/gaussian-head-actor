# SPDX-License-Identifier: MIT
"""Analytic deformation and paired photographic controls, without a real head."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.cli import build_parser
from gaussian_head_actor.raw.exterior import (
    Lattice,
    movable,
    observation_loss,
    view_basis,
    write_evidence,
)
from gaussian_head_actor.volumetric.relight.photographs import Photographs


def source():
    views = 4
    w = np.broadcast_to(np.eye(4), (views, 4, 4)).copy()
    w[:, 2, 0] = np.arange(views) * 0.03
    return SimpleNamespace(
        num_views=views,
        resolution=(64, 64),
        W=w,
        K=np.broadcast_to(np.eye(3), (views, 3, 3)).copy(),
        splits={"train": [2, 0, 3], "reserved": [1]},
        manifest={"metadata": {"take_ids": ["a", "other", "a", "b"]}},
    )


def test_lattice_constant_and_affine_partition():
    v = torch.rand(45, 3, dtype=torch.float64) * 12
    z = Lattice(v, 2.0)
    torch.testing.assert_close(z.weight.sum(1), torch.ones_like(v[:, 0]))
    z.d[:] = torch.tensor([1.0, 3.0, -2.0])
    torch.testing.assert_close(z.field(), z.d[: len(v)])
    assert z.strain() == 0
    axes = torch.cartesian_prod(*[torch.arange(i) for i in z.shape])
    z.d[:] = (axes - 2) * 2.0 + v.amin(0)
    torch.testing.assert_close(z.field(), v)
    z.d.requires_grad_()
    torch.autograd.grad(z.field().sin().sum(), z.d)
    with pytest.raises(ValueError):
        Lattice(v, -2.0)


def test_guard_band_is_union_and_has_one_ring():
    tri = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]])
    rig = SimpleNamespace(
        G={"skin_exterior": np.ones(7, bool), "upper_lip": np.arange(7) == 0}
    )
    result = movable(rig, tri, torch.tensor([[6, 6, 6]]))
    assert result.tolist() == [False, False, False, True, False, False, False]
    assert rig.G["skin_exterior"].all()


def test_pair_uses_only_training_shapes_and_observations(tmp_path):
    bundle = source()
    a, b = tmp_path / "a.npy", tmp_path / "b.npy"
    x = np.full((4, 64, 64, 3), 30, np.uint8)
    x[1] = 240
    x[:, 28:36, 28:36] = 100
    y = np.full_like(x, 212)
    y[1] = 2  # invalid as a plate, reserved
    y[:, 28:36, 28:36] = 100
    np.save(a, x)
    np.save(b, y)
    p = Photographs(bundle, a, b, device="cpu")
    assert p.names == ["a", "b"]
    assert p[0][2] == p[2][2] == 0 and p[3][2] == 1
    assert view_basis(p.w).shape == (3, 9)
    torch.testing.assert_close(p.background, torch.full((3,), 30.0 / 255))
    with pytest.raises(KeyError):
        p[1]
    assert set(p.epoch(np.random.default_rng(5), balance=0)) == {2, 0, 3}
    assert 1 not in p.epoch(np.random.default_rng(5))
    fw, _ = p.backing.matte(3, p[3][-1], p.background)
    assert fw[30, 31] == 1 and fw[0, 0].abs() < 1.0e-4
    bundle.splits["reserved"] = [0]
    with pytest.raises(ValueError, match="overlap"):
        Photographs(bundle, a, b, device="cpu")


def test_registration_discards_nuisance_parameters_and_does_not_overwrite(tmp_path):
    out = tmp_path / "prop.npz"
    record = {
        "source": {"cameras": "W", "splat_npz": "p"},
        "hashes": {"subject": "neutral", "openxr_map": "index"},
    }
    vertices = np.arange(9, dtype=np.float32).reshape(3, 3)
    delta = np.zeros_like(vertices)
    write_evidence(out, record, vertices, delta)
    with np.load(out, allow_pickle=False) as r:
        assert set(r.files) == {
            "schema",
            "units",
            "subject",
            "controls",
            "vertices",
            "delta",
            "cameras",
            "splat_npz",
        }
        assert str(r["controls"]) == "index"
        np.testing.assert_array_equal(r["vertices"], vertices)
    with pytest.raises(FileExistsError):
        write_evidence(out, record, vertices, delta)
    with pytest.raises(ValueError):
        write_evidence(out, record, vertices, delta[:1])


def test_disagreement_gradient_not_masked_by_accident():
    roi = torch.ones(64, 64)
    target = torch.ones(64, 64, 3) * 0.5
    parts = torch.stack([roi * 0, roi], 2)
    alpha = (roi * 0.9).requires_grad_()
    loss = observation_loss(
        target, alpha, parts, target, roi, roi, (torch.zeros(3), torch.full((3,), 0.4))
    )
    assert float(loss.detach()) > 0
    grad = torch.autograd.grad(loss, alpha)[0]
    assert torch.all(grad < 0)


def test_evidence_cli():
    a = build_parser().parse_args(
        [
            "exterior-evidence",
            "bundle",
            "actor.json",
            "--originals",
            "full.npy",
            "--targets",
            "target.npy",
            "--out",
            "view.npz",
            "--epochs",
            "3",
        ]
    )
    assert a.epochs == 3 and a.actor.name == "actor.json"

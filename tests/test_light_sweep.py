# SPDX-License-Identifier: MIT
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gaussian_capture.relight.olat.reflectance import Reflectance

from gaussian_head_actor.volumetric.relight.measurements import Meter


def stage(tmp_path):
    p = np.arange(45, dtype=float).reshape(15, 3)
    n = np.tile([0.12, 0.0, np.sqrt(1.0 - 0.12**2)], (len(p), 1))
    n[10] *= -1
    weights = np.r_[0.8 * np.ones(11), 0.03, 0.8, 0.8, 0.8]
    ref = Reflectance(
        n,
        weights,
        np.tile([0.42, 0.2, 0.18], (len(p), 1)),
        np.full(len(p), 0.03),
        np.full(len(p), 0.46),
        weights,
        np.arange(len(p)),
        p,
    )
    file = tmp_path / "light.npz"
    ref.save(file)
    surface = SimpleNamespace(
        rest=torch.tensor(p).float(),
        thin=torch.arange(len(p)) < 12,
        tri=torch.stack(
            [
                torch.arange(len(p)),
                torch.arange(len(p)).roll(1),
                torch.arange(len(p)).roll(-1),
            ],
            1,
        ),
        bary=torch.tensor([1.0, 0.0, 0.0]).expand(len(p), -1),
    )
    coat = SimpleNamespace(
        reference=torch.eye(3).expand(len(p), 3, 3),
        brow=torch.zeros(len(p)),
        pigment=torch.full((len(p), 3), 0.2),
        color=torch.zeros(len(p), 3),
        normal=torch.zeros(len(p), 2),
    )
    return surface, coat, ref, file


def test_meter_respects_shell_and_pure_geometry(tmp_path):
    s, coat, ref, file = stage(tmp_path)
    before = {k: v.clone() for k, v in vars(s).items()}
    m = Meter.read(file, s, coat)
    m.initialize(coat)
    assert torch.all(coat.normal[:10, 0] > 0.0)
    assert (
        torch.count_nonzero(coat.color[10:])
        == torch.count_nonzero(coat.normal[10:])
        == 0
    )
    assert m.report["material_sites"] == 10
    for k, value in before.items():
        assert torch.equal(getattr(s, k), value)
    shape = (len(s.rest),)
    channels = SimpleNamespace(
        albedo=torch.full((*shape, 3), 0.21, requires_grad=True),
        roughness=torch.full(shape, 0.5, requires_grad=True),
        specular=torch.full(shape, 0.038, requires_grad=True),
        normal=torch.zeros((*shape, 2), requires_grad=True),
    )
    m.error(torch.arange(len(s.rest)), channels).backward()
    for x in vars(channels).values():
        assert torch.count_nonzero(x.grad[:10]) > 0
        assert torch.count_nonzero(x.grad[10:]) == 0
    bad = tmp_path / "bad.npz"
    replace(ref, points=ref.points + 0.3).save(bad)
    with pytest.raises(ValueError, match="locations"):
        Meter.read(bad, s, coat)

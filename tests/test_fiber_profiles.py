# SPDX-License-Identifier: MIT
"""Opt-in profile safety and a complete CPU center/aperture control."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gaussian_capture.aperture_sampling import Aperture
from gaussian_capture.relight.fiber_profile import band_light
from gaussian_capture.surface_sampling import Charts, Sampling

from gaussian_head_actor.volumetric.relight import render
from gaussian_head_actor.volumetric.relight.fiber_profiles import (
    COLUMNS,
    FORMAT,
    FiberProfiles,
    available,
)
from gaussian_head_actor.volumetric.relight.integration import Integration
from gaussian_head_actor.volumetric.relight.physical import LitFrame


def setup():
    hair = torch.tensor([True, True, True, False, True, True])
    surface = SimpleNamespace(
        hair=hair,
        tissue_confidence=torch.tensor([0.09, 0.20, 0.01, 0.0, 0.19, 0.0]),
        inner=torch.tensor([5]),
        binding_id="b" * 64,
        device=torch.device("cpu"),
    )
    charts = Charts.from_labels(torch.tensor([0, 0, 1, 1, 0, 0]))

    def channels(i):
        return SimpleNamespace(
            specular=torch.full((len(i),), 0.04),
            roughness=torch.full((len(i),), 0.26),
            albedo=torch.full((len(i), 3), 0.07),
        )

    material = torch.nn.Module()
    material.channels = channels
    material.fiber_f0 = torch.nn.Parameter(torch.zeros(4))
    material.conserve = True
    actor = SimpleNamespace(
        surface=surface,
        charts=charts,
        material=material,
    )
    matrix = torch.zeros(2, COLUMNS)
    matrix[0, 0], matrix[0, 3] = 1.0, 0.075
    matrix[0, 4:13] = torch.linspace(0.005, 0.095, 9)
    return actor, matrix


def test_immutable_sidecar(tmp_path):
    actor, table = setup()
    assert available(actor).tolist() == [0, 4]
    fit = FiberProfiles(actor, table)
    assert fit.index.tolist() == [0]
    file = tmp_path / "calibrated" / "measured.npz"
    fit.save(file)
    with pytest.raises(FileExistsError):
        fit.save(file)
    reopen = FiberProfiles.load(actor, file)
    table.zero_()
    torch.testing.assert_close(reopen.reflectance, fit.reflectance)
    assert fit.reflectance.min() > 0.0
    actor.material.fiber_f0.detach().add_(0.1)
    with pytest.raises(ValueError, match="coating"):
        FiberProfiles.load(actor, file)
    actor.surface.binding_id = "f" * 64
    with pytest.raises(ValueError, match="binding"):
        FiberProfiles.load(actor, file)
    with pytest.raises(ValueError, match="binding"):
        reopen.draw(actor, None, None, None, None)
    np.savez(
        file,
        schema=FORMAT,
        binding=actor.surface.binding_id,
        coating=fit.signature,
        profiles=table.numpy().astype("f8"),
    )
    with pytest.raises(ValueError, match="table"):
        FiberProfiles.load(actor, file)


def test_camera_extinction_participates_in_signature(tmp_path):
    actor, table = setup()
    file = tmp_path / "original.npz"
    profiles = FiberProfiles(actor, table)
    profiles.save(file)
    actor.extinction = SimpleNamespace(
        binding=actor.surface.binding_id, coefficients=torch.ones(2, 2)
    )
    with pytest.raises(ValueError, match="coating"):
        FiberProfiles.load(actor, file)
    with pytest.raises(ValueError, match="binding"):
        profiles.draw(actor, None, None, None, None)


@pytest.mark.parametrize(
    ("column", "bad"),
    [(0, 1.5), (3, -0.1), (4, 0.0), (4, 0.099), (13, 0.03), (15, float("nan"))],
)
def test_invalid_profiles(column, bad):
    actor, table = setup()
    table[0, column] = bad
    with pytest.raises(ValueError):
        FiberProfiles(actor, table)


def test_empty_or_unavailable():
    actor, table = setup()
    with pytest.raises(ValueError):
        FiberProfiles(actor, table[0])
    with pytest.raises(ValueError, match="backend"):
        FiberProfiles(actor, table, backend="experimental")
    with pytest.raises(ValueError, match="supported"):
        FiberProfiles(actor, 0.0 * table)
    actor.surface.tissue_confidence = None
    with pytest.raises(ValueError, match="confidence"):
        FiberProfiles(actor, table)


def _light(i):
    assert i.tolist() == [0]
    return SimpleNamespace(
        toward=torch.tensor([[[0.0, 0.0, -1.0]]]),
        power=torch.tensor([[[1.0, 0.8, 0.4]]]),
        spread=torch.tensor([0.12]),
        shade=torch.tensor([[0.5]]),
        veil=torch.tensor([[0.9]]),
    )


@pytest.mark.parametrize("aperture", [False, True])
def test_volume_preserves_optics_alpha_and_center_metadata(monkeypatch, aperture):
    actor, table = setup()
    n = len(actor.surface.hair)
    p = render.Pose(
        normal=torch.tensor([[0.0, 0.0, 1.0]]).repeat(n, 1),
        hair=actor.surface.hair,
        center=torch.zeros(3),
        radius=1.0,
        x=torch.tensor([[0.0, 0.0, 1.0]]).repeat(n, 1),
        q=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        s=torch.ones(n, 3),
        o=torch.full((n,), 0.9),
        frame=torch.eye(3).expand(n, 3, 3),
        axis=torch.tensor([[0.0, 1.0, 0.0]]).repeat(n, 1),
    )
    w = torch.eye(4)
    k = torch.tensor([[1.0, 0.0, 1.5], [0.0, 1.0, 1.5], [0.0, 0.0, 1.0]])
    chart = Sampling(
        actor.charts,
        torch.tensor([3]),
        torch.tensor([0]),
        torch.tensor([0.1]),
        torch.ones(3, 3, dtype=torch.long),
        torch.zeros(3, 3),
    )
    adjusted = torch.tensor([0.5, 0.3, 0.7, 0.2, 0.1, 0.1])
    integration = Integration(
        Aperture(chart, 1) if aperture else chart, w, k, 3, torch.arange(n), adjusted
    )
    calls = []

    def draw(x, q, s, o, rgb, view, intrinsic, black, size, *, eps, extra):
        calls.append(intrinsic is k)
        assert torch.equal(o, adjusted)
        # Every site participates. One tissue carrier occludes the active
        # fiber. Offset rays deliberately differ in their principal point.
        ids = torch.tensor([3, 0, 2, 1, 4, 5])
        metadata = {
            "tile_size": 16,
            "flatten_ids": ids.int(),
            "isect_offsets": torch.zeros(1, 1, 1, dtype=torch.int32),
            "means2d": intrinsic[:2, 2].expand(1, n, 2),
            "depths": torch.ones(1, n),
            "opacities": o[None],
            "conics": torch.tensor([1.0, 0.0, 1.0]).expand(1, n, 3),
        }
        y, x = torch.meshgrid(torch.arange(3), torch.arange(3), indexing="ij")
        a = (x + 0.5 - intrinsic[0, 2]).square() + (y + 0.5 - intrinsic[1, 2]).square()
        peak = torch.exp(-0.5 * a)[..., None] * o[ids]
        trail = (1.0 - peak).cumprod(-1)
        weight = peak * torch.cat((torch.ones(3, 3, 1), trail[..., :-1]), dim=-1)
        return weight @ rgb[ids], 1.0 - trail[..., -1:], weight @ extra[ids], metadata

    monkeypatch.setattr(render, "project", draw)
    fit = FiberProfiles(actor, table)
    basis = fit.basis(actor, p, w, _light)
    flat = table.clone()
    flat[0, 4:13] = 0.04
    neutral = FiberProfiles(actor, flat, backend="torch")
    original = torch.linspace(0.0, 1.0, n * 21).reshape(n, 21)
    original[0, :3] = band_light(basis, neutral.reflectance, neutral.polarity)[0, 0]
    saved = original.clone()
    baseline, alpha = integration.draw(p, original)
    same, alpha2 = neutral.draw(actor, integration, p, original, _light)
    new, alpha3 = fit.draw(actor, integration, p, original, _light)
    torch.testing.assert_close(same, baseline)
    torch.testing.assert_close(new[..., 3:], baseline[..., 3:])
    assert torch.equal(original, saved)
    assert torch.equal(alpha, alpha2) and torch.equal(alpha, alpha3)
    assert new[1, 2, 0] > new[1, 0, 0]
    assert calls == ([True, False, False, False, False] if aperture else [True]) * 3
    torch.testing.assert_close(integration.draw(p, original)[0], baseline)

    # Exercise the real opt-in dispatch. The synthetic optical adapter
    # passes all auxiliary channels through the ordinary full-frame draw.
    actor.eyes = SimpleNamespace(film_slope=0.0)
    actor.boundary = None
    actor.material.shade = lambda *_: ({"body": original[:, :3]}, None)
    monkeypatch.setattr(Integration, "camera", lambda *args, **kwargs: integration)

    def optics(snapshot, view, intrinsics, size, core, *, features, draw, **kwargs):
        payload = torch.cat((features, original[:, 3:]), 1)
        return draw(p.x, p.q, p.s, p.o, payload, view, intrinsics, size)

    actor.layer = SimpleNamespace(inner=actor.surface.inner, project=optics)
    frame = LitFrame(actor, SimpleNamespace(pose=p))

    def incoming(i):
        return None if i is actor.surface.inner else _light(i)

    def shot():
        return frame._pass(w, k, 3, incoming, None, samples=1, aperture=aperture)

    torch.testing.assert_close(shot(), (baseline, alpha))
    actor.fiber_profiles = fit
    torch.testing.assert_close(shot(), (new, alpha))
    actor.fiber_profiles = None
    torch.testing.assert_close(shot(), (baseline, alpha))

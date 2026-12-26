# SPDX-License-Identifier: MIT
"""Small deterministic lamps and a synthetic registered field. No CUDA or assets."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gaussian_capture.relight.light import Rays, Visibility

from gaussian_head_actor.raw.intrinsics import _lamp, _pose, camera
from gaussian_head_actor.volumetric.base_rig import (
    PART_EAR,
    PART_HAIR,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_LIP_LOWER,
    PART_LIP_UPPER,
    PART_NECK,
    PART_SKIN,
)
from gaussian_head_actor.volumetric.relight import archive
from gaussian_head_actor.volumetric.relight.coating import Coating
from gaussian_head_actor.volumetric.relight.frames import KIND_OF_PART
from gaussian_head_actor.volumetric.relight.inverse import Inversion, Schedule
from gaussian_head_actor.volumetric.relight.optical import OpticalMaterial
from gaussian_head_actor.volumetric.relight.physical import Photograph
from gaussian_head_actor.volumetric.relight.radiometry import (
    Receivers,
    SoftboxStudio,
    combine,
)
from gaussian_head_actor.volumetric.relight.render import Pose
from gaussian_head_actor.volumetric.relight.surface import Snapshot


def field():
    part = torch.tensor(
        [
            PART_SKIN,
            PART_NECK,
            PART_EAR,
            PART_LID_UPPER,
            PART_LID_LOWER,
            PART_LIP_UPPER,
            PART_LIP_LOWER,
            PART_HAIR,
        ]
    )
    n = len(part)
    g = {
        "left_brow_region": torch.zeros(3, dtype=torch.bool),
        "right_brow_region": torch.zeros(3, dtype=torch.bool),
    }
    x = torch.zeros(n, 3)
    x[:, 2] = 2.0
    hair = part == PART_HAIR
    basis = torch.diag(torch.tensor([1.0, -1.0, -1.0])).expand(n, 3, 3)
    q = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, 4)
    p = Pose(
        x,
        q,
        torch.full_like(x, 0.5),
        torch.full((n,), 0.7),
        basis,
        basis[:, :, 0],
        hair,
        basis[:, :, 2],
        torch.zeros(3),
        8.0,
    )
    snapshot = Snapshot(p, x, torch.arange(3)[None], None, torch.ones(n))
    return SimpleNamespace(
        part=part,
        kind=torch.tensor([KIND_OF_PART[int(u)] for u in part]),
        hair=hair,
        fibers=torch.where(hair)[0],
        local_axis=torch.tensor([[1.0, 0.0, 0.0]]),
        seed=torch.full_like(x, 0.28),
        tri=torch.arange(3)[None].expand(n, 3),
        bary=torch.full_like(x, 1.0 / 3.0),
        wet=torch.ones(n),
        thin=part == PART_SKIN,
        coat=torch.zeros(n, dtype=torch.bool),
        rest=x[:3],
        pose=lambda: snapshot,
        device=x.device,
        rig=SimpleNamespace(G=g, openxr_names=["a", "b"]),
        model=SimpleNamespace(sh0=torch.zeros(n, 1, 3), free_idx=torch.where(hair)[0]),
        binding_id="x" * 64,
    )


def test_binding_identity_ignores_paths_not_hashes(tmp_path):
    target = tmp_path / "id.json"
    obj = {
        "schema": "1",
        "source": {"cameras": "c"},
        "hashes": {"field": "h"},
        "vertex_group_hashes": {"a": "b"},
    }
    target.write_text(json.dumps(obj))
    stable = archive.binding_id(target)
    target.write_text(
        json.dumps(dict(reversed(list(obj.items()))) | {"subject": "copy"})
    )
    assert stable == archive.binding_id(target)
    obj["hashes"]["field"] = "different"
    target.write_text(json.dumps(obj))
    assert stable != archive.binding_id(target)


@pytest.mark.parametrize("detail", [False, True])
def test_archive_keeps_only_parameters_and_checks_the_field(
    tmp_path, monkeypatch, detail
):
    s = field()
    m = Coating(s, s.pose())
    if detail:
        m.enable_detail()[0, 0] = 0.4
    l = SoftboxStudio(2)
    eyes = OpticalMaterial(
        torch.full((2, 3, 4, 4), 0.35),
        torch.full((2, 3), 0.4),
        torch.zeros(2, 2),
        torch.zeros(1),
        torch.tensor([0.15]),
        torch.eye(3),
    )
    a = SimpleNamespace(surface=s, material=m, studio=l, eyes=eyes)
    monkeypatch.setattr(archive, "LitActor", lambda *args: args)
    path = tmp_path / "fit.npz"
    archive.save_fit(path, a)
    with pytest.raises(FileExistsError):
        archive.save_fit(path, a)
    assert not any(
        k.endswith(("xyz", "residual", "corners", "bary")) for k in np.load(path)
    )
    _, coat, studio, pigment = archive.load_fit(path, s)
    assert not coat.normal.requires_grad
    torch.testing.assert_close(coat.color, m.color)
    torch.testing.assert_close(coat.site_moment, m.site_moment)
    torch.testing.assert_close(studio.grid, l.grid)
    torch.testing.assert_close(pigment.iris, eyes.iris)
    original = s.binding_id
    s.binding_id = "changed"
    with pytest.raises(ValueError, match="another binding"):
        archive.load_fit(path, s)
    s.binding_id = original
    with np.load(path) as f:
        values = dict(f)
    key = "surface_site_moment"
    if detail:
        original_detail = values.pop(key)
        np.savez(path, **values)
        with pytest.raises(ValueError, match="site moment"):
            archive.load_fit(path, s)
        for idx, value in [(0, 2.0), (-1, 0.2)]:
            values[key] = original_detail.copy()
            values[key][idx, 0] = value
            np.savez(path, **values)
            with pytest.raises(ValueError, match="site moment"):
                archive.load_fit(path, s)
        values[key] = original_detail
    else:
        assert key not in values
        np.savez(path, **values, surface_site_moment=np.zeros_like(m.color.detach()))
        with pytest.raises(ValueError, match="site moment"):
            archive.load_fit(path, s)
    values["surface_opacity"] = np.array([np.nan], np.float32)
    np.savez(path, **values)
    with pytest.raises(ValueError, match="opacity"):
        archive.load_fit(path, s)


def test_shadow_reverse_only_on_open_pieces():
    mask = torch.tensor([True, False, True])
    q = Receivers.build(mask)
    assert q.back.tolist() == [0, 2]
    n = torch.tensor([[0.0, 0.0, 1.0]]).expand(3, 3)
    view = -n.clone()
    view[0] *= -1
    pick, flip = q.select(torch.arange(3), n, view)
    assert pick.tolist() == [0, 1, 4]
    assert flip.tolist() == [False, False, True]
    with pytest.raises(ValueError):
        Receivers.build(mask.float())


def test_conserve_lights_and_protect_measured_key():
    key = SimpleNamespace(
        frame="head", toward=(-1.0, -0.2, -0.4), radius=0.12, power=(2.0, 3.0, 4.0)
    )
    l = SoftboxStudio(2, cells=21, fixed=3, camera=2)
    l.meter(key)
    p = l.direction.detach().clone()
    w = torch.eye(4)
    mask = torch.ones(5, 21)
    rays = l.rays(Visibility(mask, mask, 1 - mask), 0, w)
    torch.testing.assert_close(rays.shade, torch.ones(5, 5))
    torch.testing.assert_close(rays.power[0, 0], torch.tensor(key.power))
    (rays.toward.sum() + rays.power.sum() + rays.spread.sum()).backward()
    l.protect()
    assert not l.energy.grad[0].any() and l.energy.grad[1].any()
    with torch.no_grad():
        l.direction -= l.direction.grad
    l.project()
    torch.testing.assert_close(l.direction[0], p[0])
    assert l.width[0].exp().item() == pytest.approx(key.radius)
    with pytest.raises(ValueError):
        l.rays(Visibility(mask, mask, mask), -1, w)


def source(n, scale, near=False):
    toward = torch.tensor([[[0.0, 0.0, -1.0]]]).expand(n if near else 1, 1, 3)
    mask = torch.ones(n, 1)
    return Rays(
        toward,
        torch.full_like(toward, scale),
        torch.tensor([0.055]),
        mask,
        mask,
        1 - mask,
    )


@pytest.mark.parametrize("detail", [False, True])
def test_mixed_lamp_shading_black_and_linear(detail):
    s = field()
    m = Coating(s, s.pose())
    assert "residual" not in dict(m.named_parameters())
    assert len(m.charts.unique()) == 8
    orig = s.pose()
    adjusted = m.finish(orig)
    assert adjusted.medium_variance == pytest.approx(0.09)
    assert torch.equal(adjusted.pose.x, orig.pose.x)
    n = len(m.kind) + 1
    a, b, z = source(n, 1.0), source(n, 2.0, True), source(n, 0.0)

    def show(l):
        parts, _ = m.shade(
            adjusted.pose, torch.eye(4), torch.arange(n - 1), l.__getitem__
        )
        return sum(parts.values())

    if detail:
        ref = show(a)
        m.enable_detail()[0, 2] = 0.7
        assert not torch.allclose(ref[0], show(a)[0])
        torch.testing.assert_close(ref[1:], show(a)[1:])
    assert not show(z).any()
    torch.testing.assert_close(show(a) + show(b), show(combine([a, b], n)))
    assert show(a).min() > 0.0
    with pytest.raises(ValueError):
        combine([], n)


def test_polish_cache_freezes_tangents_and_coverage():
    s = field()
    m = Coating(s, s.pose())
    stub = SimpleNamespace(material=m, studio=SoftboxStudio(1))
    Inversion.optimizer(stub, "coverage")
    assert (
        m.turn.requires_grad and m.opacity.requires_grad and m.log_scale.requires_grad
    )
    Inversion.optimizer(stub, "polish")
    assert (
        not m.turn.requires_grad
        and not m.opacity.requires_grad
        and not m.log_scale.requires_grad
    )
    assert m.color.requires_grad and m.normal.requires_grad
    with pytest.raises(ValueError):
        Schedule(polish=0)


def test_background_applied_once_and_camera_scale():
    photo = Photograph(torch.ones(2, 2, 3) * 0.1, torch.full((2, 2), 0.5))
    torch.testing.assert_close(photo.over((0.2, 0.2, 0.2)), torch.full((2, 2, 3), 0.2))
    s = field()
    p = s.pose().pose
    w, k = camera(p, 50, -30, 128)
    x = p.x @ w[:3, :3].T + w[:3, 3]
    assert (x[:, 2] > 0.0).all()
    assert (x[:, :2] * k[0, 0] / x[:, 2:]).abs().max() < 60
    v, m = camera(replace(p, x=2 * p.x, s=2 * p.s), 50, -30, 128)
    torch.testing.assert_close(m, k)
    torch.testing.assert_close(2 * w[:3, 3], v[:3, 3])


def test_pose_and_lamp_options(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text('{"b":0.7}')
    q = _pose(field(), (1.0, -2.0), path)
    torch.testing.assert_close(q["controls"], torch.tensor([0.0, 0.7]))
    path.write_text('{"wrong":0.9}')
    with pytest.raises(ValueError):
        _pose(field(), None, path)
    assert _lamp(None, None, None, None, None) is None
    assert _lamp([0, 0, 1], [1, 1, 1], 12.0, 400.0, 3).samples == 3
    with pytest.raises(ValueError):
        _lamp(None, [1, 1, 1], None, None, None)
    with pytest.raises(ValueError):
        _lamp([0, 0, 0], None, None, None, None)


def test_material_detail_turns_with_the_bound_frame():
    from gaussian_head_actor.volumetric.relight.detail import project_detail

    s = field()
    m = Coating(s, s.pose())
    p = m.enable_detail()
    p.fill_(2)
    project_detail(m)
    m.check_detail()
    assert not p[~m.tissue].any()
    assert p[0].norm().item() == pytest.approx(1.5)
    i = torch.arange(len(p))
    reflectance = torch.full_like(p, 0.36)
    r = s.pose().pose.frame
    turn = torch.tensor([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    b = m.bias(i, r, reflectance)
    assert b[0].norm() > 0
    torch.testing.assert_close(m.bias(i, turn @ r, reflectance), b @ turn.T)
    assert not m.bias(i, r, torch.ones_like(p)).any()

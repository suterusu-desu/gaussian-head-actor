# SPDX-License-Identifier: MIT
"""Rotating, depressed, back-facing and contact receivers."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_head_actor.cli import build_parser, execute
from gaussian_head_actor.volumetric.relight.area_visibility import finite_receivers
from gaussian_head_actor.volumetric.relight.cap_visibility import cap_lamp
from gaussian_head_actor.volumetric.relight.radiometry import Receivers


def _test_scene():
    v = torch.eye(3)
    v[-1, -1] = 0.0
    x = torch.tensor([[0.1, 0.5, -2.0], [0.2, 0.1, 0.3], [0.1, 0.2, -1.0]])
    s = torch.tensor([[0.8, 0.3, 0.12]]).expand(3, -1)
    r = torch.tensor([[1.0, 1.0, 0.0, 0.0]]).expand(3, -1)
    q = {
        "xyz": x,
        "normals": torch.tensor([[0.0, 0.0, 1.0]]).expand(3, -1),
        "lift": torch.ones(3),
        "bias": torch.full((3,), 0.25),
    }
    snap = SimpleNamespace(
        visibility=lambda **kw: {**q, **kw},
        pose=SimpleNamespace(q=r, s=s),
        vertices=v,
    )
    surface = SimpleNamespace(
        thin=torch.tensor([True, True, False]),
        tri=torch.arange(3).expand(3, -1),
    )
    table = Receivers.build(torch.tensor([True, False, False]))
    return snap, surface, table, q


def test_only_query_moves_and_only_on_exposed_tissue():
    snap, surface, table, original = _test_scene()
    result = finite_receivers(snap, surface, table, 8, slices=16)
    assert result["slices"] == 16 and result["solid"].samples == 8
    x = result["xyz"] + result["lift"][:, None] * result["normals"]
    torch.testing.assert_close(x[:, 2], torch.tensor([0.25, 1.3, 0.0, -3.0]))
    assert original["xyz"][0, 2] == -2 and original["lift"][0] == 1
    assert (result["bias"] == 0.25).all()
    # Rotation turns the second axis toward the surface normal.
    ref = torch.zeros(4, 2, 3)
    ref[:2, 0, 0] = 0.8
    torch.testing.assert_close(result["solid"].tangents, ref)


def test_cap_uses_contact_points_without_tissue_offsets():
    token = object()
    call = SimpleNamespace(rays=lambda *args, **kwargs: (args, kwargs))
    snap = SimpleNamespace(shadows=lambda: call)
    fn = cap_lamp(snap, "lamp", solid=token)
    args, opts = fn("contact", "normal")
    assert args == ("lamp", "contact", "normal")
    assert opts["solid"] is token


def test_studio_and_invalid_counts_rejected_before_loading():
    app = build_parser()
    base = ["legacy-surface", "neutral-render", "actor.json", "base.npz", "--out", "scene.png"]
    assert app.parse_args(base).shadow_rays == 0
    with pytest.raises(ValueError, match="toward"):
        execute(app.parse_args([*base, "--shadow-rays", "4"]))
    with pytest.raises(ValueError, match="even"):
        execute(app.parse_args([*base, "--shadow-rays", "3", "--toward", "0", "0", "-1"]))

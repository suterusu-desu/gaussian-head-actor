# SPDX-License-Identifier: MIT
"""Sanity tests for registered physical frames on synthetic geometry."""

import math
from dataclasses import replace

import pytest
import torch
from gaussian_capture.relight.light import Lamp

from gaussian_head_actor.volumetric.relight.ocular import Globe
from gaussian_head_actor.volumetric.relight.render import Pose
from gaussian_head_actor.volumetric.relight.surface import (
    Snapshot,
    eye_coordinates,
    interface_normals,
    material_axis,
    oriented_frames,
)


def eyes():
    markers = torch.tensor(
        [[0.0, -12.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, -13.0], [6.0, 0.0, -11.0]]
    )
    centers = torch.tensor([[-32.0, 0.0, 0.0], [32.0, 0.0, 0.0]])
    return Globe.fit(markers[None] + centers[:, None], torch.full((2, 1), 10.0))


def test_axes_live_in_local_frame_and_are_unsigned():
    b = math.pi / 4
    r = torch.tensor(
        [
            [math.cos(b), 0.0, math.sin(b)],
            [0.0, 1.0, 0.0],
            [-math.sin(b), 0.0, math.cos(b)],
        ]
    )
    scale = torch.tensor([[2.0, 1.0, 0.05]])
    y = torch.tensor([[0.4, 0.6, -0.3]])
    a = material_axis(r[None], scale, y, torch.ones(1))
    torch.testing.assert_close(a, material_axis(r[None], scale, -y, torch.ones(1)))
    torch.testing.assert_close(a @ r.T, y / y.norm())
    # Attaching a fixed axis in world space would fail after a second rotation.
    torch.testing.assert_close(a @ (r @ r).T, (y / y.norm()) @ r.T)
    expected = torch.tensor([[1.0, 0.0, 0.0]])
    for m in [
        material_axis(r[None], scale, y, torch.zeros(1)),
        material_axis(r[None], scale),
    ]:
        torch.testing.assert_close(m, expected)
    with pytest.raises(ValueError):
        material_axis(r[None], scale, y, None)


def test_replacing_normals_at_a_tangent_singularity():
    f = torch.eye(3).expand(5, -1, -1)
    n = torch.cat([torch.eye(3), -torch.eye(3)[:2]])
    out = oriented_frames(f, n)
    torch.testing.assert_close(out.transpose(1, 2) @ out, f)
    torch.testing.assert_close(out[:, :, 2], n)
    torch.testing.assert_close(torch.linalg.det(out), torch.ones(5))


def test_iris_material_coordinates_require_bilateral_anterior_evidence():
    g = eyes()
    x = torch.tensor(
        [[32.0, 0.0, -10.0], [-31.0, 0.0, -9.0], [32.0, 0.0, 12.0], [-32.0, 8.0, -7.0]]
    )
    side, coord, depth = eye_coordinates(g, x)
    assert side.tolist() == [1, 0, 1, 0]
    assert coord[:, 2].tolist() == [10.0, 9.0, -12.0, 7.0]
    assert depth[:, 0].tolist() == [9.0, 10.0]
    with pytest.raises(ValueError, match="no anterior"):
        eye_coordinates(g, x[1:])


def test_tear_interface_faces_out_while_distant_skin_is_unchanged():
    g = eyes()
    x = torch.tensor(
        [
            [-32.0, 0.0, -10.0],
            [32.0, 0.0, -10.0],
            [-32.0, 0.0, -14.0],
            [32.0, 0.0, -14.0],
        ]
    )
    f = torch.eye(3).repeat(4, 1, 1)
    d = torch.tensor([1.0, 1.0, 0.0, 20.0])
    pairs = torch.arange(2)
    m = interface_normals(x, f, g, pairs, pairs, pairs + 2, pairs, d, d)
    assert torch.all(m[:3, 2, 2] < -0.999)
    assert torch.equal(m[3], f[3])


def test_pose_visibility_uses_current_mesh_and_is_independent_of_power():
    xyz = torch.zeros(1, 3)
    p = Pose(
        xyz,
        torch.zeros(1, 4),
        torch.ones(1, 3),
        torch.ones(1),
        torch.eye(3)[None],
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[0.0, 0.0, 1.0]]),
        xyz[0],
        10.0,
    )
    v = torch.tensor([[-4.0, -3.0, 4.0], [4.0, -3.0, 4.0], [0.0, 4.0, 4.0]])
    a = Snapshot(p, v, torch.tensor([[0, 1, 2]]), eyes(), torch.ones(1))
    lamp = Lamp((0.0, 0.0, 1.0), (2.0, 1.0, 1.0))
    q = a.rays(lamp, size=48)
    b = replace(a, vertices=v * torch.tensor([1.0, 1.0, -1.0]))
    assert q.shade.item() == 0 and q.depth.item() > 3.0
    assert b.rays(lamp, size=48).shade.item() == 1.0
    zero = a.rays(replace(lamp, power=(0.0, 0.0, 0.0)), size=48)
    assert zero.power.abs().max() == 0
    assert torch.equal(q.depth, zero.depth)
    assert torch.equal(q.shade, zero.shade)
    grid = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    _, first = a.grid(directions=grid, size=48)
    _, second = b.grid(directions=grid, size=48)
    assert first.shade.tolist() == [[0.0, 1.0]]
    assert second.shade.tolist() == [[1.0, 0.0]]

# SPDX-License-Identifier: MIT
"""Transport a bound quadrature without moving or duplicating its mass."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.base_rig import quat_to_rotmat, rotmat_to_quat
from gaussian_head_actor.volumetric.relight.ocular import Globe, dot, unit
from gaussian_head_actor.volumetric.relight.optical_boundary import (
    WetBoundary,
    _radial_map,
    push_covariance,
)
from gaussian_head_actor.volumetric.relight.render import Pose


def test_exact_radial_intersection_and_rejected_rays():
    vertices = [[-5, -5, 3], [5, -5, 3], [5, 5, 3], [-5, 5, 3]]
    shell = [[0, 1, 2], [2, 3, 0]]
    sites = np.array([[0.0, -0.5, 1.5], [0.0, 0.5, 1.5], [0.0, 0.0, 1.5]])
    tri, bary = _radial_map(sites, vertices, shell)
    actual = (np.asarray(vertices)[tri] * bary[..., None]).sum(1)
    np.testing.assert_allclose(actual, 2 * sites, atol=1e-12)
    np.testing.assert_allclose(bary.sum(1), 1.0)
    assert (bary >= 0.0).all()
    with pytest.raises(ValueError, match="outside"):
        _radial_map(sites * 3, vertices, shell)
    with pytest.raises(ValueError, match="open"):
        _radial_map(sites, vertices, shell[:1])
    with pytest.raises(ValueError, match="center"):
        _radial_map(sites * 0, vertices, shell)
    with pytest.raises(ValueError, match="surface"):
        _radial_map(sites, vertices, [[0, 1, -1]])


def _covariance(q, s):
    axes = quat_to_rotmat(q) * s[:, None]
    return axes @ axes.transpose(1, 2)


def test_covariance_matches_finite_differences():
    q = torch.tensor([[1.0, 0.2, -0.08, 0.05]], dtype=torch.float64)
    s = q.new_tensor([[0.48, 0.16, 0.04]])
    p = q.new_tensor([[1.0, -0.5, 4.0]])
    n = unit(q.new_tensor([[0.35, 0.1, 1.0]]))

    def project(x):
        return 5.2 * x / dot(n, x)

    rot, size = push_covariance(q, s, p, project(p), -n)
    expected = n[:, :, None] * n[:, None, :] * s[:, 2:] ** 2
    for d in (quat_to_rotmat(q) * s[:, None])[:, :, :2].unbind(2):
        dx = (project(p + 1e-5 * d) - project(p - 1e-5 * d)) / 2e-5
        expected += dx[:, :, None] * dx[:, None, :]
    torch.testing.assert_close(
        _covariance(rot, size), expected, atol=1.0e-9, rtol=1.0e-8
    )
    torch.testing.assert_close(size[:, 2], s[:, 2])


def _rig():
    center = torch.tensor([[-6.0, 0.0, 50.0], [6.0, 0.0, 50.0]])
    marks = center[:, None] + center.new_tensor(
        [[-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, -4.5], [2.0, 0.0, -3.5]]
    )
    cap = center[:, None] + center.new_tensor(
        [[-5.0, -5.0, -4.5], [5.0, -5.0, -4.5], [5.0, 5.0, -4.5], [-5.0, 5.0, -4.5]]
    )
    depth = center.new_full((2, 1), 3.0)
    g = Globe.fit(marks, depth)
    vertices = torch.cat([marks, cap], dim=1).flatten(0, 1)
    tags = np.arange(16)
    rig = SimpleNamespace(
        F_np=np.array([[4, 5, 6], [4, 6, 7], [12, 13, 14], [12, 14, 15]]),
        G={"left": tags < 8, "right": tags >= 8, "eye_exteriors": (tags % 8) >= 4},
    )
    side = torch.tensor([0, 0, 1, 1])
    local = center.new_tensor([[0.5, 0.6, 3.0], [-0.5, 0.2, 3.0]]).repeat(2, 1)
    inner = torch.arange(1, 5)
    surf = SimpleNamespace(
        rig=rig,
        rest=vertices,
        iris_depth=depth,
        iris_xy=local,
        side=side,
        inner=inner,
        markers=torch.tensor([[0, 1, 2, 3], [8, 9, 10, 11]]),
    )
    points = torch.cat(
        [
            center[:1],
            g.center[side] + local * center.new_tensor([1.0, 1.0, -1.0]),
            vertices[4:5],
        ]
    )
    frames = torch.eye(3).expand(6, -1, -1)
    p = Pose(
        points,
        rotmat_to_quat(frames),
        center.new_tensor([[0.2, 0.12, 0.02]]).expand(6, -1),
        center.new_tensor([1.0, 0.9, 0.8, 0.7, 0.6, 0.0]),
        frames,
        frames[:, :, 0],
        torch.zeros(6, dtype=torch.bool),
        frames[:, :, 2],
        center.mean(0),
        18.0,
    )
    return surf, SimpleNamespace(globe=g, pose=p, vertices=vertices)


def test_only_pigment_domain_moves_and_joint_rotation_commutes():
    surface, snap = _rig()
    boundary = WetBoundary.bind(surface)
    x0 = snap.pose.x.clone()
    domain = boundary.pose(snap)
    assert domain.o is snap.pose.o and domain.o[-1] == 0
    assert torch.equal(snap.pose.x, x0)
    assert torch.equal(domain.x[[0, -1]], x0[[0, -1]])
    centers = snap.globe.center[surface.side]
    torch.testing.assert_close(domain.x[1:5], centers + 1.5 * (x0[1:5] - centers))
    R = quat_to_rotmat(x0.new_tensor([[1.0, 0.05, 0.3, 0.1]]))[0]
    shift = x0.new_tensor([3.0, -2.0, 1.0])
    rt = lambda x: x @ R.T + shift
    posed = replace(
        snap.pose, x=rt(x0), q=rotmat_to_quat(R @ quat_to_rotmat(snap.pose.q))
    )
    v = rt(snap.vertices)
    rotated = SimpleNamespace(
        vertices=v, pose=posed, globe=Globe.fit(v[surface.markers], surface.iris_depth)
    )
    later = boundary.pose(rotated)
    torch.testing.assert_close(later.x, rt(domain.x))
    torch.testing.assert_close(
        _covariance(later.q, later.s), R @ _covariance(domain.q, domain.s) @ R.T
    )

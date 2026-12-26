# SPDX-License-Identifier: MIT
"""Rigged neutral assets use synthetic geometry in this suite."""

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.from_bundle import (
    PART_EAR,
    PART_HAIR,
    PART_NECK,
    carry_directions,
    collar_limit,
)
from gaussian_head_actor.raw.surface_field import stencil
from gaussian_head_actor.volumetric.registered import (
    LidMotion,
    displacement_skinning,
    joint_positions,
)


def controls():
    names = ["eyes_closed_l", "eyes_closed_r"] + [f"c{i}" for i in range(66)]
    w = torch.eye(68, 383)
    data = {"blink_rows": np.arange(2), "blink_inverse": w[:2].T.numpy()}
    groups = {"skin": np.ones(7, bool)}
    for k, side in enumerate(("left", "right")):
        groups[side] = np.arange(7) // 3 == k
        ids = 3 * k + np.arange(3)
        data.update(
            {
                side + "_ids": ids,
                side + "_upper": ids[:1],
                side + "_lower": ids[1:],
                side + "_centre": np.zeros(3),
                side + "_delta": np.tile([0.0, 1.0, -1.0], (3, 1)),
                side + "_mid": np.zeros((3, 3)),
            }
        )
    return data, names, w, groups, 7


def test_decomposed_controls_and_no_spill():
    args = controls()
    _, _, w, _, _ = args
    motion = LidMotion(*args)
    a = torch.zeros(68)
    a[0] = 0.5
    a[2] = 0.85
    direct, amounts = motion.separate(torch.zeros(383), w, a)
    projected, values = motion.separate(a @ w, w, None)
    assert torch.equal(projected, direct) and torch.equal(amounts, values)
    assert torch.equal(projected, w[2] * 0.85)
    x = torch.tensor([[0.0, 0.0, 1.0]] * 7)
    posed = motion.pose(x, x * 0, amounts)
    torch.testing.assert_close(posed.norm(dim=1), torch.ones(7))
    assert torch.equal(posed[3:], x[3:])
    assert (posed[:3, 1] > 0.5).all()


def test_invalid_mapping_and_cross_side_bindings_fail_closed():
    args = controls()
    args[0]["left_ids"] = np.array([0, 1, 4])
    with pytest.raises(ValueError, match="lid support"):
        LidMotion(*args)
    args = controls()
    args[0]["blink_inverse"] = args[0]["blink_inverse"][:, ::-1].copy()
    with pytest.raises(ValueError, match="isolate"):
        LidMotion(*args)


def test_stationary_carriers_are_bitwise_static_with_moving_eye():
    joints = torch.tensor([[0.0, 78.8, -28.2], [4.1, 20.5, 1.1], [12.2, 6.3, -0.1]])
    rotation = torch.eye(3).repeat(3, 1, 1)
    rotation[2] = torch.tensor([[0.0, 0, 1], [0.0, 1, 0], [-1.0, 0, 0]])
    shift = torch.zeros(3)
    parents = (-1, 0, 1)
    assert torch.equal(joints, joint_positions(joints, parents, rotation, shift))
    weights = torch.tensor([[0.31, 0.0], [0.69, 0.0], [0, 1.0]])
    x = torch.tensor([[-41.1, -73.6, -5.4], [5.0, -2.4, 3.5]])
    pose = displacement_skinning(x, joints, weights, parents, rotation, shift)
    assert torch.equal(pose[0], x[0])
    torch.testing.assert_close(pose[1], rotation[2] @ (x[1] - joints[2]) + joints[2])
    rotation[0] = rotation[2]
    child = joint_positions(joints, parents, rotation, shift)
    torch.testing.assert_close(
        child[1], rotation[0] @ (joints[1] - joints[0]) + joints[0]
    )


def test_bust_cut_uses_an_oblique_coordinate_and_rejects_outliers():
    a = np.linspace(0, 2 * np.pi, 96 * 50, endpoint=False)
    x = np.column_stack((5 * np.sin(a), 15 + np.cos(a), -5 * np.cos(a)))
    noisy = x.copy()
    noisy[::51, 1] += 13
    predicted = collar_limit(x, noisy, np.zeros(3))
    np.testing.assert_allclose(predicted, x[:, 1], atol=0.42)
    with pytest.raises(ValueError, match="Incomplete"):
        collar_limit(x, x[:500], np.zeros(3))


def test_tangents_propagate_by_id_only_to_fibres(tmp_path):
    field = {
        "part": np.array([PART_EAR, PART_HAIR, PART_NECK]),
        "source_id": np.array([2, 0, 1]),
    }
    src = tmp_path / "angles.npz"
    np.savez(src, tangent=np.eye(3), line_confidence=np.array([0.8, 0.5, 0.3]))
    carry_directions(field, src, 3)
    np.testing.assert_array_equal(field["tangent"], [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(field["line_confidence"], [0, 0.8, 0])
    field["source_id"][1] = -1
    with pytest.raises(ValueError, match="filament"):
        carry_directions(field, src, 3)


def test_parent_triangles_share_refined_diagonal_and_second_is_cyclic():
    # Descend the four oriented child quads at each depth independently.
    def subdivide(points, depth):
        if depth == 0:
            return [[x + 5 * y for x, y in points]]
        answer = []
        for i, a in enumerate(points):
            c = points[(i + 2) % 4]
            b = points[(i + 1) % 4]
            e = points[i - 1]
            child = [a, (a + b) // 2, (a + c) // 2, (a + e) // 2]
            answer.extend(subdivide(child, depth - 1))
        return answer

    quads = np.array(subdivide(np.array([[0, 0], [4, 0], [4, 4], [0, 4]]), 2))
    ids, w = stencil(
        quads,
        np.array([0, 1, 1]),
        np.array([[0.2, 0, 0.8], [0.8, 0, 0.2], [0.0, 0.75, 0.25]]),
    )
    np.testing.assert_allclose((ids * w).sum(1), [19.2, 19.2, 15.0])
    with pytest.raises(ValueError, match="outside"):
        stencil(quads, np.array([2]), np.ones((1, 3)) / 3)

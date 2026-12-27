# SPDX-License-Identifier: MIT
"""Posterior lid support stays registered in synthetic closure and gaze."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import socket_field as s


def fixture(monkeypatch):
    v = np.asarray(
        [
            [-2, -2, -3],
            [2, -2, -3],
            [-2, 0, -3],
            [2, 0, -3],
            [-2, 2, -3],
            [2, 2, -3],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        dtype="f4",
    )
    vertices = np.vstack([v, v + [12, 0, 0]]).astype("f4")
    faces = np.asarray([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]])
    f = np.vstack([faces, faces + 12])
    i = np.arange(len(vertices))
    groups = {
        "left": i < 12,
        "right": i >= 12,
        "eye_sockets": i % 12 < 6,
        "eye_exteriors": i % 12 >= 6,
    }
    monkeypatch.setattr(s, "SCLERA_SIDE_INDICES", {"left": (6, 7), "right": (18, 19)})
    rig = SimpleNamespace(
        F_np=f,
        V_rest_np=vertices,
        V_rest=torch.from_numpy(vertices),
        G=groups,
        J_rest_np=vertices[[0, 1, 6, 18]],
        openxr_names=["eyes_closed_l", "eyes_closed_r"],
        closure=SimpleNamespace(pose=lambda v, off, closure: v + off),
        eye_rims=[([0, 1], [4, 5]), ([12, 13], [16, 17])],
    )

    def pose(expr, gaze, openxr_68):
        # An eyelid near the corneal bulge clears at rest, at full closure
        # with centered gaze, and in open gaze. Only the combination fails.
        posed = rig.V_rest.clone()
        for eye in (0, 1):
            posed[12 * eye + 2 : 12 * eye + 4, 2] += (
                2.8 * openxr_68[eye] * torch.abs(gaze[0] / 30.0)
            )
        return posed, None, None

    rig.forward = pose
    ids = np.asarray([0, 3, 4, 7, 6])
    pigment = np.arange(15, dtype="f4").reshape(5, 3) / 20.0
    field = {
        "rest": vertices,
        "count": np.int64(4),
        "face": ids,
        "x": vertices[f[ids]].mean(1),
        "part": np.asarray([2, 3, 2, 3, 1]),
        "bary": np.full((5, 3), 1 / 3, dtype="f4"),
        "kind": np.asarray([1, 1, 1, 1, 10]),
        "s": np.ones((5, 3)),
        "q": np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (5, 1)),
        "c": pigment.copy(),
        "reflectance_seed": pigment,
        "o": np.ones(5),
        "source_id": np.asarray([-1, -1, -1, -1, 99]),
        "tissue_confidence": np.ones(5),
        "H": np.ones((5, 15, 3)),
        "tangent": np.ones((5, 3)),
        "line_confidence": np.ones(5),
        "neck_rows": np.asarray([1, 2]),
        "neck_level": np.zeros(len(vertices)),
    }
    return rig, field


def test_enclosed_socket_is_a_proven_noop(monkeypatch):
    rig, field = fixture(monkeypatch)
    for start in (0, 12):
        center = np.array([start, 0, 0])
        bank = rig.V_rest_np[start : start + 6]
        bank[:] = center + 0.05 * (bank - center)
    result, rows = s.complete_sockets(rig, field)
    assert result is field
    assert len(rows.added) == len(rows.donors) == 0
    np.testing.assert_array_equal(rows.old, np.arange(len(field["x"])))


def test_one_exposed_corner_requires_regular_probe_selection(monkeypatch):
    rig, field = fixture(monkeypatch)
    for start in (0, 12):
        center = np.array([start, 0, 0])
        bank = rig.V_rest_np[start : start + 6]
        bank[:] = center + 0.05 * (bank - center)
    rig.V_rest_np[2, 2] = -1.1
    monkeypatch.setattr(s, "clearance_probes", lambda r, c, b: np.zeros(len(c)))
    with pytest.raises(ValueError, match="no socket support clears"):
        s.complete_sockets(rig, field)


def test_support_clearance_is_exact_projection():
    rng = np.random.default_rng(3)
    p = rng.normal(size=(51, 3))
    globe = rng.normal(size=(43, 3))
    norm = np.linalg.norm(p, axis=1)
    exact = norm - (p @ globe.T).max(1) / norm
    np.testing.assert_allclose(s.support_clearance(p, globe), exact, atol=1.0e-12)
    assert s.support_clearance(np.zeros((1, 3)), globe)[0] < 0
    with pytest.raises(ValueError):
        s.support_clearance(p, np.empty((0, 3)))


def test_globe_separation_is_checked_under_combined_controls(monkeypatch):
    rig, _ = fixture(monkeypatch)
    corners = rig.F_np[[1, 1, 5, 5]]
    bary = np.asarray([[0.0, 0.5, 0.5], [1.0, 0.0, 0.0]] * 2)
    distance = s.clearance_probes(rig, corners, bary)
    assert (distance[::2] < 0).all()
    assert (distance[1::2] > 1).all()


def test_reconstruction_keeps_dynamic_prefix_rigid_suffix_and_anatomy(monkeypatch):
    rig, f = fixture(monkeypatch)
    original = {key: value.copy() for key, value in f.items()}
    result, rows = s.complete_sockets(rig, f)
    j = rows.added
    assert len(j) > 0 and np.array_equal(j, np.arange(4, result["count"]))
    assert result["source_id"][-1] == 99 and np.all(result["source_id"][j] == -1)
    assert result["socket_rows"].tolist() == [4, result["count"]]
    for key, value in original.items():
        np.testing.assert_array_equal(f[key], value)
        if key in {"neck_rows", "neck_level", "rest"}:
            np.testing.assert_array_equal(result[key], value)
        elif key != "count":
            np.testing.assert_array_equal(result[key][rows.old], value)
    assert set(result["face"][j]) == {1, 2, 5, 6}
    corners = rig.F_np[result["face"][j]]
    assert (rig.G["eye_sockets"][corners]).all()
    assert (s.clearance_probes(rig, corners, result["bary"][j]) >= 0.12).all()
    bound = (result["rest"][corners] * result["bary"][j, :, None]).sum(1)
    np.testing.assert_allclose(result["x"][j], bound, atol=1.0e-6)
    donor = rows.donors
    assert (f["part"][donor] == result["part"][j, None]).all()
    assert (f["face"][donor] // 4 == result["face"][j, None] // 4).all()
    np.testing.assert_allclose(
        result["reflectance_seed"][j], f["reflectance_seed"][donor[:, 0]]
    )
    assert (result["H"][j] == 0).all() and (result["s"][j] > 0).all()
    with pytest.raises(ValueError, match="unextended"):
        s.complete_sockets(rig, result)


def test_support_rejects_missing_pigment_and_unknown_layout(monkeypatch):
    rig, f = fixture(monkeypatch)
    f["part"][0] = 3
    with pytest.raises(ValueError, match="pigment"):
        s.complete_sockets(rig, f)
    f["part"][0] = 2
    f["untracked"] = np.zeros(5)
    with pytest.raises(ValueError, match="unknown site"):
        s.complete_sockets(rig, f)

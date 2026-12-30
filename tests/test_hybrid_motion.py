"""Motion and tissue invariants independent of any model download."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from gaussian_head_actor.hybrid.binding import Shafts
from gaussian_head_actor.hybrid.blink import sweep, tarsal_rotation
from gaussian_head_actor.hybrid.cervical import Platysma, articulate
from gaussian_head_actor.hybrid.contact import LipSeal
from gaussian_head_actor.hybrid.motion import Articulation, Motion
from gaussian_head_actor.rig import rodrigues


def sequence():
    n = 3
    camera = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    camera[:, 2, 3] = 100.0
    return dict(
        schema="gnm-motion-v1",
        subject_sha256="a" * 64,
        precision="float32",
        max_transfer_mm=0.00042,
        joint_names=np.array(["neck", "head", "left_eye", "right_eye"]),
        split="training",
        ids=np.array([0, 2, 3]),
        time_s=np.array([0.0, 0.08, 0.12]),
        source_count=4,
        clip="one",
        resolution=np.array([[128, 64]] * n),
        identity_locked=True,
        identity=np.zeros(253),
        e=np.zeros((n, 383)),
        local=np.tile(np.eye(4), (n, 4, 1, 1)),
        W=camera,
        K=np.tile(np.diag([100.0, 100.0, 1.0]), (n, 1, 1)),
        index=np.arange(729),
        observed_xy=np.zeros((n, 729, 2)),
        weight=np.ones((n, 729)),
    )


def test_performance_uses_whole_joint_and_sensor(tmp_path):
    data = sequence()
    data["local"][1, 2, :3, :3] = rodrigues(torch.tensor([0.15, 0.0, 0.08])).numpy()
    data["local"][1, 2, 0, 3] = 1.0
    data["e"][1, 37] = 0.25
    data["W"][1, 0, 3] = 6.0
    data["W"][1, 1, 3] = -3.0
    path = tmp_path / "train.npz"
    np.savez(path, **data)
    motion = Motion(path, np.zeros(253), subject_sha256="a" * 64, training=True)
    pose = motion.pose(1)
    assert pose.frame_id == 2
    assert pose.camera.W[0, 3] == 6 and pose.camera.W[1, 3] == -3
    assert not torch.equal(pose.eyes[0], pose.eyes[1])
    p = torch.tensor([[1.0, 0.0, -2.0], [3.0, 4.0, 0.5]])
    basis = torch.zeros((383, 2, 3))
    basis[37, :, 1] = 2.0
    weight = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    v = pose.skin(p, basis, weight)
    expect = p + torch.tensor([0.0, 0.5, 0.0])
    expect[0] = expect[0] @ pose.eyes[0].T + torch.tensor([1.0, 0.0, 0.0])
    torch.testing.assert_close(v, expect)
    ref = motion.reference(
        [0], np.zeros((729, 3)), np.zeros((4, 3)), np.ones(729, bool)
    )
    other = replace(ref, source=("a" * 64, "two", 4))
    with pytest.raises(ValueError, match="different performance"):
        motion.pose(1, other)


@pytest.mark.parametrize(
    "key,value",
    [
        ("split", "replay"),
        ("identity_locked", "False"),
        ("identity_locked", False),
        ("precision", "tf32"),
        ("max_transfer_mm", 0.83),
        ("ids", [0, 1, 999]),
        ("time_s", [0, 0.1, 0.09]),
        ("weight", np.zeros((3, 729))),
        ("subject_sha256", "b" * 64),
        ("identity", np.ones(253)),
        ("source_count", 0),
        ("joint_names", ["head", "neck", "left_eye", "right_eye"]),
        (
            "K",
            np.tile(
                np.array([[120.0, 0.25, 60.0], [0.0, 120.0, 60.0], [0.0, 0.0, 1.0]]),
                (3, 1, 1),
            ),
        ),
    ],
)
def test_invalid_or_mixed_tracking_rejected(tmp_path, key, value):
    path = tmp_path / "input.npz"
    np.savez(path, **{**sequence(), key: value})
    with pytest.raises(ValueError):
        Motion(path, np.zeros(253), subject_sha256="a" * 64)


def test_complete_replay_is_never_a_training_split(tmp_path):
    path = tmp_path / "replay.npz"
    np.savez(
        path, **{**sequence(), "split": "replay", "source_count": 3, "ids": [0, 1, 2]}
    )
    assert Motion(path, np.zeros(253), subject_sha256="a" * 64).split == "replay"
    with pytest.raises(ValueError):
        Motion(path, np.zeros(253), subject_sha256="a" * 64, training=True)


def test_tarsal_curve_and_measured_lash_import(tmp_path):
    center = torch.zeros(1, 3)
    start = torch.tensor([[0.0, -5.0, -12.0]])
    end = torch.tensor([[0.0, 5.0, -12.0]])
    axis = torch.tensor([0.0, 0.0, -1.0])
    dimensions = torch.tensor([12.0, 6.0, 7.0, 10.0, 4.0])
    for t in (0.0, 0.5, 1.0):
        point = sweep(
            start,
            end,
            torch.lerp(start, end, t),
            torch.tensor(t),
            center,
            axis,
            axis,
            dimensions,
            torch.ones(1, 1),
        )
        if t == 0:
            assert torch.equal(point, start)
        elif t == 1:
            assert torch.equal(point, end)
        else:
            assert point.norm() > 12.95
    rot = rodrigues(torch.tensor([[0.28, 0.02, 0.0]]))
    closed = tarsal_rotation(
        center, start, end, end, torch.eye(3)[None], rot, torch.tensor([0.0, 1.0, 0.0])
    )
    torch.testing.assert_close(closed, rot)
    v = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    f = torch.tensor([[0, 1, 2]])
    path = tmp_path / "pose.npz"
    data = dict(
        schema="gnm-articulation-v1",
        subject_sha256="a" * 64,
        vertices=v.numpy(),
        triangles=f.numpy(),
        eye_rotation=np.tile(np.eye(3), (2, 1, 1)),
        lash_face=[0],
        lash_bary=[[0.6, 0.2, 0.2]],
        lash_points=[[[0.2, 0.2, 0.0], [0.1, -0.3, -0.2], [0.1, -0.59, -0.54]]],
        lash_radius=[[0.05, 0.03, 0.01]],
        lash_color=[[0.16, 0.12, 0.09]],
    )
    np.savez(path, **data)
    pose = Articulation.load(path, v, f, subject_sha256="a" * 64)
    cloud = Shafts(pose).seed()
    assert cloud.x.shape == (2, 3) and (cloud.scale[:, 0] > cloud.scale[:, 1]).all()
    data["lash_points"][0][0][1] = -0.9
    np.savez(path, **data)
    with pytest.raises(ValueError, match="root"):
        Articulation.load(path, v, f, subject_sha256="a" * 64)


def test_press_seals_and_jaw_releases_without_editing_the_arch():
    rest = torch.tensor(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.05, 0.0],
            [0.0, 0.05, 0.0],
            [1.0, 0.05, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    bands = {
        k: torch.zeros(7)
        for k in (
            "upper_lip",
            "lower_lip",
            "skin",
            "tongue",
            "teeth",
            "upper_teeth_and_gums",
            "lower_teeth_and_gums",
        )
    }
    bands["upper_lip"][:3] = 1
    bands["lower_lip"][3:6] = 1
    bands["skin"][:6] = 1
    bands["upper_teeth_and_gums"][6] = 1
    seal = LipSeal(rest, bands)
    assert torch.equal(seal(rest), rest)
    for t in (0.8, 7.0):
        posed = rest.clone()
        posed[3:6, 1] += t
        result = seal(posed)
        assert torch.equal(result[6], rest[6])
        if t < 1:
            torch.testing.assert_close(
                result[3:6, 1] - result[:3, 1],
                torch.full((3,), 0.05),
                atol=0.0001,
                rtol=0.0001,
            )
        else:
            assert torch.equal(result, posed)


def test_neck_field_preserves_bind_and_bounds_deformation():
    rest = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    tri = torch.tensor([[0, 1, 2]])
    field = Platysma(
        rest,
        tri,
        torch.tensor([0.0, 0.8, 0.9]),
        torch.tensor([1, 2]),
        center_x=0.0,
        light=torch.tensor([0.0, 0.0, 1.0]),
    )
    with torch.no_grad():
        field.field.normal_(std=18)
    neutral, gain = field(rest, torch.zeros(2, 12))
    assert torch.equal(neutral, rest) and not gain.any()
    posed, gain = field(rest, torch.ones(2, 12))
    assert torch.equal(posed[0], rest[0]) and (posed - rest).norm(dim=1).max() < 0.81
    moved = articulate(
        rest,
        torch.tensor([0.0, 0.5, 1.0]),
        rest[0],
        torch.eye(3),
        torch.tensor([1.0, 0.0, 0.0]),
    )
    torch.testing.assert_close(
        moved - rest, torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
    )

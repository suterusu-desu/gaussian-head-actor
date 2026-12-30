"""Small synthetic head covering composition, training and playback."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.hybrid.actor import HybridActor
from gaussian_head_actor.hybrid.anatomy import lip_response, oral_surface, oral_topology
from gaussian_head_actor.hybrid.archive import (
    load_actor,
    load_calibration,
    save_actor,
    save_calibration,
)
from gaussian_head_actor.hybrid.binding import exterior
from gaussian_head_actor.hybrid.cervical import Landmarks, Platysma
from gaussian_head_actor.hybrid.controls import OPEN, ControlBank, command
from gaussian_head_actor.hybrid.eye import EyeShape, KeyLight, OpticalEye
from gaussian_head_actor.hybrid.manifold import Camera
from gaussian_head_actor.hybrid.rig import Rig
from gaussian_head_actor.hybrid.supervision import Photograph, Trainer, cycle, objective


def make_actor():
    f = torch.tensor(
        [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
            [12, 13, 14],
            [15, 16, 17],
            [18, 19, 20],
            [21, 22, 23],
            [24, 25, 26],
        ]
    )
    offsets = torch.tensor(
        [
            [12.0, -10.0, -12.0],
            [12.0, -5.0, -12.0],
            [-12.0, -10.0, -12.0],
            [-12.0, -5.0, -12.0],
            [0.0, 8.0, -10.0],
            [0.0, 8.25, -10.0],
            [0.0, 10.0, -6.0],
            [1.0, 15.0, -4.0],
            [0.0, 23.0, 1.0],
        ]
    )
    v = (
        offsets[:, None]
        + torch.tensor([[[-4.0, 0.0, 0.0], [0.0, 3.0, 0.0], [4.0, 0.0, 0.0]]])
    ).reshape(-1, 3)
    n = len(v)
    keys = (
        "upper_lip lower_lip skin tongue teeth upper_teeth_and_gums lower_teeth_and_gums ears "
        "nose_region chin_region mouth_sock left right eyes eyelid_thickness eyelid_keepabove "
        "eyelid_shrinkwrap eye_sockets skin_exterior"
    ).split()
    for side in ("left", "right"):
        keys.extend(
            side + "_" + k + "_region"
            for k in (
                "cheek",
                "infraorbital",
                "zygomatic",
                "brow",
                "parotid",
                "orbital",
            )
        )
    g = {k: torch.zeros(n) for k in keys}
    for k, which in dict(
        upper_lip=[4],
        lower_lip=[5],
        upper_teeth_and_gums=[6],
        tongue=[7],
        teeth=[6],
        left=[0, 1],
        right=[2, 3],
        eyelid_thickness=[0, 1, 2, 3],
        skin=[0, 1, 2, 3, 4, 5, 8],
        skin_exterior=[0, 1, 2, 3, 4, 5, 8],
    ).items():
        g[k][f[which].flatten()] = 1
    xr = torch.zeros(68, n, 3)
    xr[12, :3, 1] = 5.0
    xr[13, 6:9, 1] = 5.0
    joints = torch.tensor(
        [[0.0, 30.0, 0.0], [0.0, 19.0, 0.0], [12.0, -6.0, 0.0], [-12.0, -6.0, 0.0]]
    )
    weights = torch.zeros(4, n)
    weights[1] = 1.0
    weights[1, -3:] = 0.0
    weights[0, -3:] = 1.0
    rim = f[:4].reshape(2, 2, 3)
    rig = Rig(
        v,
        f,
        g,
        torch.zeros(383, n, 3),
        xr,
        weights,
        joints,
        rim,
        subject_sha256="a" * 64,
        identity=np.zeros(253),
    )
    verts = v[f].mean(1)
    bundle = SimpleNamespace(
        manifest=dict(units="millimeters", axes="opencv_xright_ydown_zforward"),
        splats=dict(
            x=verts.numpy(),
            q=np.tile([1.0, 0.0, 0.0, 0.0], (len(f), 1)),
            s=np.tile([2.0, 1.0, 0.65], (len(f), 1)),
            o=np.full(len(f), 0.7),
            c=np.full((len(f), 3), 0.52),
        ),
    )
    volume, row = exterior(bundle, rig)
    assert row.tolist() == [0, 1, 2, 3, 4, 5, 8]
    axis = torch.tensor([0.0, 0.0, -1.0])
    light = KeyLight(axis, torch.tensor([1.0, 1.0, 1.0]), torch.tensor(0.11))
    eyes = []
    for i in (0, 1):
        shape = EyeShape(
            joints[2 + i],
            axis,
            torch.tensor([0.0, 1.0, 0.0]),
            torch.tensor([11.0, 6.0, 6.4, 9.5, 4.5]),
        )
        eyes.append(
            OpticalEye(
                shape,
                torch.full((3, 9, 9), 0.2),
                torch.full((3, 9, 17), 0.69),
                light,
                side=i,
            )
        )
    order = oral_topology(rig)
    assert order.tag.tolist() == [4, 6]
    mouth = oral_surface(
        rig,
        torch.full((len(order.index), 3), 0.64),
        torch.tensor([[0.0, 0.0, -1.0, 1.0, 10.0]]),
        samples=8,
        resolution=32,
    )
    lips = lip_response(rig, volume, axis)
    throat = Platysma(v, f, weights[0], f[-1], center_x=0.0, light=axis)
    landmarks = Landmarks(f[6], f[4:6], f[4:6], f[4:6])
    bank = ControlBank(torch.zeros(OPEN, 383))
    actor = HybridActor(
        rig,
        volume,
        eyes,
        mouth,
        bank=bank,
        lips=lips,
        throat=throat,
        landmarks=landmarks,
    )
    W = torch.eye(4)
    W[2, 3] = 100.0
    cam = Camera(
        W, torch.tensor([[90.0, 0.0, 32.0], [0.0, 90.0, 22.0], [0.0, 0.0, 1.0]]), 64, 48
    )
    return actor, cam


def test_assembled_actor_training_and_numeric_archive(tmp_path):
    actor, cam = make_actor()
    cal = tmp_path / "calibration.npz"
    save_calibration(cal, actor.rig, actor.eyes, actor.mouth)
    eyes, mouth = load_calibration(cal, actor.rig)
    assert len(eyes) == 2 and torch.equal(mouth.albedo, actor.mouth.albedo)
    zero = command()
    reference = actor(zero, cam)
    assert set(reference.surface.tag.unique().tolist()).issuperset({1, 2, 4})
    for t in (0.0, 1.0, 0.0):
        pose = actor.author(command(blink_l=t))
        assert torch.equal(pose.vertices[3:], actor.rig.rest[3:])
    assert torch.equal(actor(zero, cam).rgb, reference.rgb)
    root = torch.eye(4)
    root[0, 3] = 3.0
    posed = actor.materialize(actor.author(zero), root=root)
    start = actor.materialize(actor.author(zero))
    torch.testing.assert_close(posed.x[-1], start.x[-1])
    torch.testing.assert_close(posed.x[:-1, 0], start.x[:-1, 0] + 3.0)
    trainer = Trainer(actor, fit_solids=True)
    photo = Photograph(
        cam, (reference.rgb.detach() * 0.9).clamp_max(1.0), torch.ones(48, 64), True
    )
    dc = actor.volume.dc.detach().clone()
    for _ in range(2):
        value = trainer.step(actor.author(zero), photo)
        assert torch.isfinite(value)
    assert not torch.equal(actor.volume.dc, dc)
    allocation = trainer.allocate(7)
    assert allocation.split >= 2
    assert len(actor.lips.site) == 4
    assert torch.equal(actor.lips.site, torch.where(actor.volume.seam)[0])
    trainer.step(actor.author(zero), photo)
    path = tmp_path / "actor.npz"
    save_actor(path, actor)
    restored = load_actor(path, actor.rig)
    pose = command(blink_l=0.8, gaze_y=7.0)
    torch.testing.assert_close(
        actor(pose, cam).rgb, restored(pose, cam).rgb, atol=1.0e-6, rtol=0.0
    )
    actor.rig.subject_sha256 = "b" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        load_actor(path, actor.rig)


def test_unqualified_patch_never_enters_local_statistics():
    actor, cam = make_actor()
    rng = torch.Generator().manual_seed(143)
    rgb = torch.rand((48, 64, 3), generator=rng)
    support = torch.zeros(48, 64)
    support[10:38, 27:52] = 0.84
    photo = Photograph(cam, rgb, support, True)
    patch = photo.patch(19, rng)
    origin = (cam.K[:2, 2] - patch.camera.K[:2, 2]).long()
    x, y = origin
    assert torch.equal(patch.rgb, rgb[y : y + 19, x : x + 19])
    a = torch.rand((48, 64, 3), generator=rng, requires_grad=True)
    b = a.detach().clone()
    b[support == 0] = 1.0
    loss = objective(a, photo, relative=True)
    torch.testing.assert_close(
        loss, objective(b, photo, relative=True), atol=0.0, rtol=0.0
    )
    loss.backward()
    assert not a.grad[support == 0].any() and a.grad[support > 0].abs().sum() > 0
    rows = cycle([2, 1], [1, 3], rng)
    assert sorted(rows) == [(0, 0), (0, 1), (1, 0), (1, 0), (1, 0)]


def test_cli_preserves_source_extent_and_qualified_ids(tmp_path, monkeypatch):
    import json

    from PIL import Image

    from gaussian_head_actor.cli import build_parser, execute
    from gaussian_head_actor.hybrid.pipeline import Source

    actor, cam = make_actor()
    monkeypatch.setattr(Rig, "load", lambda *args, **kwargs: actor.rig)
    data = tmp_path / "archive.npz"
    save_actor(data, actor)
    seq = tmp_path / "sequence.json"
    seq.write_text(
        json.dumps(
            [
                dict(
                    control=dict(blink_l=1),
                    W=cam.W.tolist(),
                    K=cam.K.tolist(),
                    resolution=[64, 48],
                ),
                dict(
                    xr=[0.0] * 68,
                    W=cam.W.tolist(),
                    K=cam.K.tolist(),
                    resolution=[64, 48],
                ),
            ]
        )
    )
    out = tmp_path / "play"
    common = ["head", str(data), "--model", "head.npz"]
    args = build_parser().parse_args(
        ["hybrid-play", *common, "--out", str(out), "--sequence", str(seq), "--ply"]
    )
    assert execute(args) == {"frames": 2}
    for j in (0, 1):
        assert (out / f"{j:06d}.ply").stat().st_size > 0
        with Image.open(out / f"{j:06d}.png") as im:
            assert im.size == (64, 48)
    with pytest.raises(ValueError, match="new destination"):
        execute(args)
    track = tmp_path / "motion.npz"
    np.savez(
        track,
        schema="gnm-motion-v1",
        split="training",
        identity_locked=True,
        subject_sha256="a" * 64,
        clip="drive",
        source_count=2,
        ids=[1],
        time_s=[0.125],
        precision="float32",
        max_transfer_mm=0.00043,
        identity=np.zeros(253),
        joint_names=["neck", "head", "left_eye", "right_eye"],
        W=cam.W.numpy()[None],
        K=cam.K.numpy()[None],
        resolution=[[64, 48]],
        e=np.zeros((1, 383)),
        local=np.tile(np.eye(4), (1, 4, 1, 1)),
        index=np.arange(729) % len(actor.rig.rest),
        observed_xy=np.zeros((1, 729, 2)),
        weight=np.ones((1, 729)),
    )
    Image.new("L", (64, 48), 255).save(tmp_path / "matte.png")
    spec = dict(
        motion="motion.npz", images={"0": dict(rgb="play/000001.png", mask="matte.png")}
    )
    with pytest.raises(ValueError, match="exactly"):
        Source(tmp_path, spec, actor.rig)
    spec["images"]["1"] = spec["images"].pop("0")
    config = tmp_path / "sources.json"
    config.write_text(json.dumps([spec]))
    new = tmp_path / "trained.npz"
    args = build_parser().parse_args(
        ["hybrid-train", *common, str(config), "--out", str(new)]
    )
    assert execute(args)["steps"] == 1
    assert len(load_actor(new, actor.rig).volume) == len(actor.volume)
    assert not (tmp_path / "0.png").exists()


def test_subdivision_follows_the_crease_on_every_level():
    from gaussian_head_actor.hybrid.rig import _rim_edges
    from gaussian_head_actor.raw.surface_transfer import _subdivide

    quad = np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.int64)
    stencil, children = _subdivide(quad, 6)
    _, level2 = _subdivide(children, stencil.shape[0])
    path = np.array([0, 1, 2])
    refined = _rim_edges(_rim_edges(path, children), level2)
    assert np.array_equal(refined[::4], path)
    edges = set(zip(level2.flatten(), np.roll(level2, -1, axis=1).flatten()))
    assert all(
        (a, b) in edges or (b, a) in edges for a, b in zip(refined[:-1], refined[1:])
    )
    with pytest.raises(ValueError, match="control edges"):
        _rim_edges(np.array([0, 2]), children)


def test_joint_translation_moves_only_the_affected_optics():
    from gaussian_head_actor.hybrid.motion import NativePose

    actor, cam = make_actor()
    joints = torch.eye(4).repeat(4, 1, 1)
    frame = NativePose(torch.zeros(383), joints, cam, 0)
    first = actor.native(frame)
    nominal = actor.render(first, cam)
    joints[2, 0, 3] = 1.5
    second = actor.native(frame)
    changed = actor.render(second, cam)
    assert torch.equal(first.vertices, second.vertices)
    assert not torch.equal(nominal.surface.tag == 1, changed.surface.tag == 1)
    assert torch.equal(nominal.surface.tag == 2, changed.surface.tag == 2)
    assert torch.equal(nominal.means2d, changed.means2d)

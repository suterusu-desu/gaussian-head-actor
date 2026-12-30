"""Data-only inputs to bind, supervise and drive a hybrid actor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from gaussian_capture.bundle import read_bundle
from PIL import Image

from .actor import HybridActor
from .anatomy import cervical_field, lip_response
from .archive import load_calibration
from .binding import Shafts, exterior
from .controls import ControlBank, command
from .manifold import Camera
from .motion import Articulation, Motion
from .supervision import Photograph, Trainer, cycle


def articulation(rig, path):
    return Articulation.load(
        path, rig.surface, rig.faces, subject_sha256=rig.subject_sha256
    )


def motion(rig, path, *, training=False):
    return Motion(
        path, rig.identity, subject_sha256=rig.subject_sha256, training=training
    )


def bind(
    rig,
    bundle,
    calibration,
    *,
    bank=None,
    lash_open=None,
    lash_closed=None,
    neck=False,
    lips=False,
    retain=None,
):
    eyes, mouth = load_calibration(calibration, rig)
    shafts = None
    if (lash_open is None) != (lash_closed is None):
        raise ValueError("supply both measured shaft endpoints")
    if lash_open is not None:
        opened = articulation(rig, lash_open)
        if not torch.allclose(opened.vertices, rig.surface, rtol=0.0, atol=0.001):
            raise ValueError("open shaft measurements need a neutral bind")
        shafts = Shafts(opened, articulation(rig, lash_closed))
    volume, original = exterior(bundle, rig, shafts=shafts, retain=retain)
    response = None
    if bank is not None:
        with np.load(bank, allow_pickle=False) as data:
            response = ControlBank(rig.rest.new_tensor(data["W"]))
    light = eyes[0].direction
    throat, points = cervical_field(rig, light) if neck else (None, None)
    lip = lip_response(rig, volume, light) if lips else None
    return HybridActor(
        rig,
        volume,
        eyes,
        mouth,
        bank=response,
        lips=lip,
        throat=throat,
        landmarks=points,
        shafts=shafts,
    ), original


def photograph(camera, image, mask, *, sharp=False):
    def read(path, mode):
        with Image.open(path) as im:
            if im.size != (camera.width, camera.height):
                raise ValueError("source does not match the calibrated sensor")
            return camera.W.new_tensor(np.array(im.convert(mode))) / 255.0

    return Photograph(camera, read(image, "RGB"), read(mask, "L"), sharp)


class Source:
    """Map exact training IDs to files. No glob order or inferred FPS."""

    def __init__(self, root, spec, rig):
        if (
            not isinstance(spec, dict)
            or len({"bundle", "motion"}.intersection(spec)) != 1
        ):
            raise ValueError("one bundle or motion per source required")
        self.repeat = spec.get("repeat", 1)
        if type(self.repeat) is not int or self.repeat < 1:
            raise ValueError("expected positive repetition count")
        self.base = root
        self.frame = None
        self.device = rig.rest.device
        self.neutral = None
        self.sharp = spec.get("sharp", False)
        self.relative = spec.get("relative", False)
        if type(self.sharp) is not bool or type(self.relative) is not bool:
            raise ValueError("sharp and relative must be boolean")
        self.background = rig.rest.new_tensor(spec.get("background", [0.0, 0.0, 0.0]))
        if (
            self.background.shape != (3,)
            or not torch.isfinite(self.background).all()
            or (self.background < 0).any()
            or (self.background > 1).any()
        ):
            raise ValueError("expected normalized RGB background")
        if "bundle" in spec:
            capture = read_bundle(root / spec["bundle"])
            self.ids = capture.splits["train"]
            if not self.ids or set(self.ids).intersection(
                j
                for name, ids in capture.splits.items()
                if name != "train"
                for j in ids
            ):
                raise ValueError("empty or overlapping neutral split")
            self.cameras = [
                Camera(
                    rig.rest.new_tensor(capture.W[i]),
                    rig.rest.new_tensor(capture.K[i]),
                    *capture.resolution,
                )
                for i in self.ids
            ]
            if "images" not in spec and capture.frame_paths and capture.matte_paths:
                self.images = [
                    (capture.frame_paths[i], capture.matte_paths[i]) for i in self.ids
                ]
                return
        else:
            self.frame = motion(rig, root / spec["motion"], training=True)
            self.ids = self.frame.ids.tolist()
            if "reference" in spec:
                self.neutral = self.frame.reference(
                    spec["reference"],
                    rig.rest.cpu().numpy(),
                    rig.joints.cpu().numpy(),
                    (rig.groups["skin_exterior"] > 0.5).cpu().numpy(),
                )
        entries = spec["images"]
        if set(entries) != {str(i) for i in self.ids}:
            raise ValueError("provide exactly the source IDs in the training split")
        self.images = [
            (root / entries[str(i)]["rgb"], root / entries[str(i)]["mask"])
            for i in self.ids
        ]

    def observe(self, actor, i):
        if self.frame is None:
            pose = actor.raw(actor.rig.rest.new_zeros(68))
            camera = self.cameras[i]
        else:
            native = self.frame.pose(i, self.neutral, device=self.device)
            camera = native.camera
            pose = actor.native(native)
        return pose, photograph(camera, *self.images[i], sharp=self.sharp)


def fit(
    actor,
    config,
    *,
    epochs=1,
    tile=720,
    rate=1.0,
    new_sites=0,
    interval=128,
    seed=0,
    fit_solids=False,
):
    config = Path(config)
    if epochs <= 0 or tile <= 0 or interval <= 0 or new_sites < 0:
        raise ValueError("invalid schedule")
    sources = [
        Source(config.parent, s, actor.rig)
        for s in json.loads(config.read_text(encoding="utf-8"))
    ]
    trainer = Trainer(actor, rate=rate, fit_solids=fit_solids)
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    steps = 0
    for _ in range(epochs):
        plan = cycle([len(s.ids) for s in sources], [s.repeat for s in sources], rng)
        for j, i in plan:
            source = sources[j]
            pose, photo = source.observe(actor, i)
            trainer.step(
                pose,
                photo.patch(tile, rng),
                background=source.background,
                relative=source.relative,
            )
            steps += 1
            if new_sites and steps % interval == 0:
                trainer.allocate(new_sites)
    return steps


def playback(actor, path):
    """Yield original ID, raw fitted pose and calibrated camera in time order."""
    track = motion(actor.rig, path)
    for i, idx in enumerate(track.ids):
        native = track.pose(i, device=actor.rig.rest.device)
        yield idx.item(), actor.native(native), native.camera


def directed(actor, path):
    """Drive explicit pinholes with authoring controls or raw OpenXR."""
    path = Path(path)
    t = actor.rig.rest.new_tensor
    for i, row in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        if len({"control", "xr", "articulation"}.intersection(row)) != 1:
            raise ValueError("specify one drive per pose")
        if "control" in row:
            pose = actor.author(command(**row["control"]).to(actor.rig.rest))
        elif "xr" in row:
            rot = t(row["eye_rotation"]) if "eye_rotation" in row else None
            pose = actor.raw(t(row["xr"]), rot)
        else:
            pose = actor.articulated(
                articulation(actor.rig, path.parent / row["articulation"])
            )
        camera = Camera(t(row["W"]), t(row["K"]), *row["resolution"])
        yield i, pose, camera


@torch.no_grad()
def render(actor, sequence, out, *, background=0.0, ply=False):
    """Write lossless, native-size sensor frames. Never reframe or retime."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    count = 0
    for i, (_, pose, sensor) in enumerate(sequence):
        frame = actor.render(pose, sensor, background=background)
        if not torch.isfinite(frame.rgb).all():
            raise ValueError("non-finite rendered colors")
        pixels = (frame.rgb.clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
        Image.fromarray(pixels).save(out / f"{i:06d}.png")
        if ply:
            actor.materialize(pose).write_ply(out / f"{i:06d}.ply")
        count += 1
    if not count:
        raise ValueError("empty motion sequence")
    return count

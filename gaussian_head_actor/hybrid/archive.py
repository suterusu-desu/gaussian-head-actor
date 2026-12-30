"""Portable numeric archives. Store no Python object, path or executable."""

from __future__ import annotations

import hashlib
from dataclasses import fields
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .actor import HybridActor
from .anatomy import lip_response
from .binding import Shafts
from .cervical import Landmarks, Platysma
from .controls import ControlBank
from .dentition import OralSurface
from .eye import EyeShape, KeyLight, OpticalEye
from .harmonics import Gaussians
from .motion import Articulation, _subject
from .population import Population


def _numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _mesh(rig):
    h = hashlib.sha256()
    for data in (rig.surface, rig.faces):
        h.update(_numpy(data).tobytes())
    return h.hexdigest()


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, **{k: _numpy(v) for k, v in data.items()})
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _data(rig, eyes, mouth):
    if not rig.subject_sha256:
        raise ValueError("registered subject required")
    result = dict(
        schema="hybrid-calibration-v1",
        subject_sha256=rig.subject_sha256,
        mesh_sha256=_mesh(rig),
    )
    if len(eyes) != 2 or [e.side for e in eyes] != [0, 1]:
        raise ValueError("left and right calibrated eyes required")
    for i, e in enumerate(eyes):
        result.update({f"eye{i}.{k}": v for k, v in e.state_dict().items()})
        result[f"eye{i}.ior"] = e.ior
    if not torch.equal(rig.surface[mouth.index], mouth.rest):
        raise ValueError("oral rest differs from registered mesh")
    result.update(
        {
            "oral." + k: getattr(mouth, k)
            for k in (
                "tag",
                "tissue",
                "tooth_id",
                "albedo",
                "lights",
                "front",
                "down",
                "gradient",
                "response",
                "tint",
            )
        }
    )
    result["oral.faces"] = mouth.index[mouth.tri]
    result["oral.blockers"] = mouth.blockers[: -len(mouth.tri)]
    result["oral.samples"] = len(mouth.basis)
    result["oral.resolution"] = mouth.resolution
    return result


def save_calibration(path, rig, eyes, mouth):
    """Write reusable ocular and dental calibration before volumetric fitting."""
    _write(path, _data(rig, eyes, mouth))


def save_actor(path, actor: HybridActor):
    """Save the actual adaptive population, not just its neutral rendering."""
    data = _data(actor.rig, actor.eyes, actor.mouth)
    data["schema"] = "hybrid-actor-v1"
    volume = actor.volume
    for name in volume.fields + volume.site_buffers:
        data["volume." + name] = getattr(volume, name)
    if actor.bank is not None:
        data["control"] = actor.bank.weight
    if actor.lips is not None:
        data["lip.key"] = actor.lips.key
        data["lip.coefficients"] = actor.lips.coefficients
    if actor.shafts is not None:
        data.update({"lash." + k: v for k, v in actor.shafts.state_dict().items()})
    if actor.throat is not None:
        for k in ("knots", "faces", "center_x", "key", "horizon", "field"):
            v = getattr(actor.throat, k)
            if v is not None:
                data["neck." + k] = v
        strength = torch.zeros_like(actor.rig.surface[:, 0])
        strength[actor.throat.index] = actor.throat.weight[:, 0]
        data["neck.strength"] = strength
        for field in fields(Landmarks):
            data["landmark." + field.name] = getattr(actor.landmarks, field.name)
    _write(path, data)


class _Reader:
    def __init__(self, data, rig, schema):
        self.data = data
        self.rig = rig
        _subject(data, rig.subject_sha256)
        if str(data["schema"]) != schema or str(data["mesh_sha256"]) != _mesh(rig):
            raise ValueError("archive type, geometry or surface order differs")

    def get(self, name):
        x = self.data[name]
        if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
            raise ValueError(f"invalid numeric field {name}")
        array = torch.as_tensor(x, device=self.rig.rest.device)
        return array.to(self.rig.rest.dtype) if array.is_floating_point() else array

    def restore(self, key, target):
        value = self.get(key)
        if target.dtype != value.dtype or target.shape != value.shape:
            raise ValueError(f"array mismatch in {key}")
        target.copy_(value)

    def solids(self):
        eyes = []
        for i in range(2):
            prefix = f"eye{i}."

            def get(name):
                return self.get(prefix + name)

            basis = get("basis")
            shape = EyeShape(get("center"), basis[:, 2], basis[:, 1], get("dimensions"))
            source = KeyLight(get("direction"), get("radiance"), get("angle"))
            eye = OpticalEye(
                shape,
                get("iris"),
                get("sclera"),
                source,
                side=i,
                widths=get("widths").tolist(),
                ior=float(get("ior")),
            )
            if not torch.allclose(eye.basis, basis, atol=2.0e-6):
                raise ValueError("inconsistent eye basis")
            for k, target in eye.state_dict().items():
                self.restore(prefix + k, target)
            eyes.append(eye)
        args = [
            self.get("oral." + k)
            for k in (
                "faces",
                "tag",
                "blockers",
                "tissue",
                "tooth_id",
                "albedo",
                "lights",
                "front",
                "down",
            )
        ]
        mouth = OralSurface(
            self.rig.surface,
            *args,
            samples=int(self.get("oral.samples")),
            resolution=int(self.get("oral.resolution")),
            gradient=self.get("oral.gradient"),
        )
        self.restore("oral.response", mouth.response)
        self.restore("oral.tint", mouth.tint)
        return eyes, mouth

    def volume(self):
        def get(k):
            return self.get("volume." + k)

        # Rebuild the carrier and transient differential caches from the rig.
        # The archived means and orientations are already material-local.
        face, bary = get("face"), get("bary")
        sh = torch.cat((get("dc")[:, None], get("higher")), 1)
        seed = Gaussians(
            get("offset"),
            get("q_local"),
            get("log_scale").exp(),
            get("logit").sigmoid(),
            sh,
        )
        v = Population(
            self.rig.surface,
            self.rig.faces,
            face,
            bary,
            seed,
            lash=get("lash"),
            seam=get("seam"),
        )
        for name in v.fields + v.site_buffers:
            self.restore("volume." + name, getattr(v, name))
        if not torch.equal(v.amplitude, (~v.lash)[:, None].to(v.rest)):
            raise ValueError("invalid expression amplitude")
        return v

    def shafts(self, volume):
        if "lash.points" not in self.data:
            return None
        args = [
            self.get("lash." + k) for k in ("face", "bary", "points", "radius", "color")
        ]
        pose = Articulation(self.rig.surface, None, *args)
        closed = None
        if "lash.closed" in self.data:
            from dataclasses import replace

            closed = replace(pose, points=self.get("lash.closed"))
        shafts = Shafts(pose, closed)
        ids = volume.segment[volume.lash]
        if (ids < 0).any() or (ids >= len(shafts.face) * shafts.intervals).any():
            raise ValueError("invalid archive shaft binding")
        line = ids // shafts.intervals
        if not torch.equal(
            shafts.face[line], volume.face[volume.lash]
        ) or not torch.equal(shafts.bary[line], volume.bary[volume.lash]):
            raise ValueError("archived fiber no longer attached")
        return shafts

    def neck(self):
        if "neck.field" not in self.data:
            return None, None

        def get(k):
            return self.get("neck." + k)

        horizon = get("horizon") if "neck.horizon" in self.data else None
        throat = Platysma(
            self.rig.surface,
            get("faces"),
            get("strength"),
            get("knots"),
            center_x=get("center_x"),
            light=get("key"),
            horizon=horizon,
        )
        self.restore("neck.field", throat.field)
        landmarks = Landmarks(
            *(self.get("landmark." + f.name) for f in fields(Landmarks))
        )
        return throat, landmarks


@torch.no_grad()
def load_calibration(path, rig):
    with np.load(path, allow_pickle=False) as data:
        return _Reader(data, rig, "hybrid-calibration-v1").solids()


@torch.no_grad()
def load_actor(path, rig):
    """Reconstruct with an explicitly supplied and fingerprint-checked rig."""
    with np.load(path, allow_pickle=False) as data:
        reader = _Reader(data, rig, "hybrid-actor-v1")
        eyes, mouth = reader.solids()
        volume = reader.volume()
        bank = ControlBank(reader.get("control")) if "control" in data else None
        lips = None
        if "lip.key" in data:
            lips = lip_response(rig, volume, reader.get("lip.key"))
            reader.restore("lip.coefficients", lips.coefficients)
        shafts = reader.shafts(volume)
        throat, landmarks = reader.neck()
        return HybridActor(
            rig,
            volume,
            eyes,
            mouth,
            bank=bank,
            lips=lips,
            shafts=shafts,
            throat=throat,
            landmarks=landmarks,
        )

# SPDX-License-Identifier: MIT
"""Exchange a fitted, neutral volume with a carrier-aware renderer.

The generic degree-zero channel encodes intrinsic reflectance for inspection.
All geometry and per-site material attributes are at rest. The lighting
archive and binding remain authoritative for new light and expression queries.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gaussian_capture.export import C0, FLIP, read_ply

from ..volumetric import base_rig, splat_export
from ..volumetric.relight.frames import bend
from ..volumetric.relight.material import KINDS
from ..volumetric.relight.render import encode
from ..volumetric.relight.scleral_exchange import Meridian
from ..volumetric.relight.surface import BoundSurface
from .archive import FORMAT, load_fit
from .optical import OpticalSamples, scleral_distance


def _host(tensor):
    return tensor.detach().cpu().numpy()


def _globe_color(surface, snapshot, optics):
    """Sample the pupil and sclera at the actual sites, without a key light."""
    side = surface.side
    g = snapshot.globe[side]
    measured = surface.iris_xy
    xy = measured[:, :2] / g.limbus
    front = (measured[:, 2:] > 0).to(xy)
    point = snapshot.pose.x[surface.inner]
    dist = scleral_distance(g, F.normalize(point - g.center, dim=1))
    # Unit, achromatic fluence at all transport scales. This evaluates only
    # the pigment mixture. Fresnel and reflected radiance are both zero.
    count = len(side)
    samples = OpticalSamples(
        side=side,
        coverage=xy.new_zeros(count, 1),
        energy=xy.new_ones(count, 3, 3),
        coordinate=xy[:, None],
        limit=front,
        fresnel=xy.new_zeros(count, 1),
        reflection=xy.new_zeros(count, 3),
        distance=dist.reshape(-1, 1),
        shell_energy=xy.new_ones(count, 3) if optics.shell is not None else None,
        medial=(
            Meridian.from_rest(snapshot.globe, measured, side).weight[:, 0]
            if optics.shell is not None
            else None
        ),
    )
    return samples.radiance(optics).clamp(0.0, 1.0)


def _slopes(normals, table):
    # A consumer that knows just the original carrier frame can recover the
    # outward hemisphere. Supply the exact vector separately for inward folds.
    n = table["NORMAL"]
    t = table["TANGENT"][:, :3]
    b = np.cross(n, t)
    denom = (n * normals).sum(1, keepdims=True)
    slopes = np.stack(((normals * t).sum(1), (normals * b).sum(1)), axis=1)
    return slopes / np.maximum(denom, 0.05)


@torch.no_grad()
def tables(actor, digest):
    s = actor.surface
    m = actor.material
    splats, carrier = splat_export.from_model(s.model, degree=0)
    snapshot = actor.pose().snapshot
    p = snapshot.pose
    channels = m.channels()
    albedo = channels.albedo.index_copy(
        0, s.inner, _globe_color(s, snapshot, actor.eyes)
    )
    splats.update({k: _host(getattr(channels, k)) for k in splat_export.MATERIAL})
    splats.update(
        x=_host(p.x),
        q=_host(p.q),
        s=_host(p.s),
        opacity=_host(p.o),
        sh=_host(encode(albedo)[:, None] / C0),
        albedo=_host(albedo),
        kind=_host(m.kind),
        corners=_host(m.corners),
        bary=_host(m.bary),
    )
    names = {
        v: k[5:].lower()
        for k, v in vars(base_rig).items()
        if k.startswith("PART_") and isinstance(v, int)
    }
    parts = [names[i] for i in range(len(carrier["largest"]))]
    data = splat_export.describe(
        splats, carrier, parts=parts, tissues=KINDS, source=digest
    )
    attr, _, _, info = data
    n = _host(bend(p.frame, channels.normal)) * FLIP
    attr["_SHADING_NORMAL"] = n
    attr["_NORMAL_OFFSET"] = _slopes(n, attr)
    index = torch.arange(len(p.x), device=p.x.device)
    attr["_DIFFUSE_BIAS"] = _host(m.bias(index, p.frame, albedo)) * FLIP
    attr["_FIBER_AXIS"] = _host(p.axis * s.hair[:, None]) * FLIP
    attr["_SUPPORT_FACTOR"] = _host(m.log_scale.exp())
    info["lighting"] = {
        "schema": FORMAT,
        "binding_sha256": s.binding_id,
        "preview": "unlit sRGB reflectance",
        "vectors": "unit directions in glTF rest space, diffuse bias is dimensionless",
        "eye": "pigment sites at rest, wet interface evaluated by the renderer",
    }
    if actor.extinction is not None:
        ext = actor.extinction
        row = np.zeros((len(p.x), 2), dtype=np.float32)
        row[_host(ext.index)] = _host(ext.coefficients[ext.active])
        attr["_CAMERA_EXTINCTION"] = row
        info["lighting"]["extinction"] = "sheet-area/1"
    return data


def _write(data, path, ply):
    """Validate the actual disk representation before publishing any output."""
    wrong = splat_export.check(*data)
    if wrong:
        raise ValueError("Invalid neutral: " + ", ".join(wrong))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "asset.glb"
        splat_export.write_glb(tmp, *data)
        restored = splat_export.read_glb(tmp)
        wrong = splat_export.check(*restored)
        if wrong:
            raise ValueError("Invalid GLB: " + ", ".join(wrong))
        if restored[3].get("source_sha256") != data[3].get("source_sha256"):
            raise ValueError("Material identity lost during export")
        if ply:
            points = tmp.with_suffix(".ply")
            splat_export.write_ply(points, restored[0])
            content = read_ply(points)
            for k, v in content.items():
                if v.shape != restored[0][k].shape or not np.allclose(
                    v, restored[0][k], atol=1.1e-6, rtol=3.0e-6
                ):
                    raise ValueError("PLY mismatch for " + k)
            points.replace(path.with_suffix(".ply"))
        tmp.replace(path)


def export_neutral(actor, material, *, out, ply=False):
    """CPU-only neutral GLB and optional companion PLY in matching axes."""
    path = Path(out)
    if (
        path.suffix.lower() != ".glb"
        or path.exists()
        or (ply and path.with_suffix(".ply").exists())
    ):
        raise ValueError("Specify fresh GLB and PLY outputs")
    s = BoundSurface.open(actor, device="cpu")
    a = load_fit(material, s)
    digest = hashlib.sha256(Path(material).read_bytes()).hexdigest()
    data = tables(a, digest)
    _write(data, path, ply)
    return {
        "splats": data[3]["splats"],
        "material_sha256": digest,
        "binding_sha256": s.binding_id,
        "preview": data[3]["lighting"]["preview"],
        "checked": ["glb", "ply"] if ply else ["glb"],
    }

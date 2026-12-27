# SPDX-License-Identifier: MIT
"""Consume a calibrated splat bundle and its fitted neutral v4 cage.

The triangles, rig, observations and camera sequence must describe the same
reconstruction. This command does not solve identity, read expression clips,
or import the upstream fitter. All supplied assets stay external to the code.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from gaussian_capture.bundle import read_bundle
from gaussian_capture.visibility import fingerprint, observation_ids
from scipy.spatial import cKDTree

from ..volumetric.base_rig import (
    PART_CORNEA,
    PART_EAR,
    PART_EYE_INNER,
    PART_HAIR,
    PART_LID_UPPER,
    PART_MOUTH_SOCK,
    PART_NECK,
    PART_SKIN,
    PART_TEETH_LOWER,
    PART_TEETH_UPPER,
    PART_TONGUE,
    OfficialGNMRig,
)
from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.train.freespace import attach_to_gnm_mesh
from .contour import Contour, TrainingViews
from .surface_field import regions, sample

ACTOR = "gaussian-head-actor.surface/1"


def provenance(bundle):
    files = bundle.manifest["files"]
    return {k: file_sha256(bundle.root / files[k]) for k in ("splat_npz", "cameras")}


def verify(bundle, head, model):
    record = json.loads((head / "head.json").read_text(encoding="utf-8"))
    if (
        record.get("schema") != "gaussian-gnm-fit.head/2"
        or record.get("units") != "millimeters"
        or record.get("axes") != "opencv_xright_ydown_zforward"
        or any(record[k] != bundle.manifest[k] for k in ("units", "axes"))
    ):
        raise ValueError("Expected a fitted v4 head in bundle coordinates")
    if record.get("model") != file_sha256(model):
        raise ValueError("GNM model differs from the fitted model")
    if record.get("source") != provenance(bundle):
        raise ValueError("Fit was made with a different splat or cameras")
    from ..volumetric.native import reviewed

    reviewed(head, record)
    return record


def observations(bundle, path):
    with np.load(path, allow_pickle=False) as a:
        if str(a["geometry"]) != fingerprint(bundle) or not np.array_equal(
            a["train"], observation_ids(bundle)
        ):
            raise ValueError("Visibility observations for another capture or split")
        rgb, mass = a["rgb"], a["mass"]
        if (
            rgb.shape != (bundle.num_splats, 3)
            or mass.shape != (bundle.num_splats,)
            or not np.isfinite(rgb).all()
            or not np.isfinite(mass).all()
            or (mass < 0).any()
            or (rgb < -1e-4).any()
            or (rgb > 1.0001).any()
        ):
            raise ValueError("Malformed visibility observations")
    return rgb.clip(0, 1), mass


def carry_directions(field, path, count):
    """Copy measured unoriented tangents onto matching filament carriers.

    A transfer is indexed by the original primitive ID, with no lookup
    across a material boundary. Unseen samples keep the shape-derived axis.
    """
    with np.load(path, allow_pickle=False) as z:
        if "tangent" not in z and "line_confidence" not in z:
            return
        t, w = z["tangent"], z["line_confidence"]
        if (
            t.shape != (count, 3)
            or w.shape != (count,)
            or not np.isfinite(t).all()
            or not np.isfinite(w).all()
            or (np.abs(np.linalg.norm(t, axis=1) - 1) > 0.001).any()
            or ((w < 0) | (w > 1)).any()
        ):
            raise ValueError("Malformed line evidence")
        source = field["source_id"]
        selected = field["part"] == PART_HAIR
        idx = source[selected]
        if ((idx < 0) | (idx >= count)).any():
            raise ValueError("Missing filament carrier")
        target = np.zeros((len(source), 3), "f4")
        weight = np.zeros(len(source), "f4")
        target[selected] = t[idx]
        weight[selected] = w[idx]
        field.update(tangent=target, line_confidence=weight)


def _context(model, groups, head, out):
    def local(p):
        try:
            return Path(os.path.relpath(p, out)).as_posix()
        except ValueError:  # Windows volumes
            return p.as_posix()

    return {
        "gnm_model": local(model),
        "vertex_groups_dir": local(groups),
        "subject": local(head / "subject.npz"),
        "openxr_map": local(head / "controls.npz"),
        "rest_field": "field.npz",
    }


def _load_rig(context, head):
    rig = OfficialGNMRig(context, "cpu")
    if not rig.registered or not rig.native:
        raise ValueError("A new surface binding requires a reviewed native rig")
    with np.load(head / "neutral.npz", allow_pickle=False) as n:
        # The fitted cage stores (0,2,3) for its second triangle. The v4
        # model and its barycentric coordinates use the cyclic shift (2,3,0).
        q = n["quads"]
        triangles = np.concatenate((q[:, [0, 1, 2]], q[:, [2, 3, 0]]))
        if not np.array_equal(rig.F_np, triangles) or not np.allclose(
            rig.V_rest_np, n["vertices"], atol=1e-4, rtol=0
        ):
            raise ValueError("Subject does not reproduce the fitted neutral cage")
        for name, mask in zip(n["group_names"], n["groups"], strict=True):
            if name not in rig.G or not np.array_equal(rig.G[name], mask > 0.5):
                raise ValueError(f"Inconsistent fitted vertex group: {name}")
    return rig


def _posterior(rgb, skin, hair):
    """Robust two-class discrimination from high-confidence capture samples.

    Use observed chromaticity plus luminance, never the potentially extreme
    learned DC underlayer. Share the pooled scatter of the two classes.
    """
    log = np.log(rgb.clip(0, 1) + 0.035)
    feature = np.column_stack(
        (log[:, 0] - log[:, 1], log[:, 1] - log[:, 2], log.mean(1))
    )
    centers = []
    scatter = np.diag([0.06, 0.06, 0.26]) ** 2
    if min(skin.sum(), hair.sum()) < 32:
        raise ValueError(
            "Too little visible tissue or hair to identify the two materials"
        )
    for group in (skin, hair):
        x = feature[group]
        centers.append(np.median(x, axis=0))
        y = x - centers[-1]
        scale = np.median(abs(y), axis=0) * 3 + 1e-3
        z = y.clip(-scale, scale)
        scatter += z.T @ z / (2 * len(z))
    u, v = centers
    contrast = (feature - 0.5 * (u + v)) @ np.linalg.solve(scatter, u - v)
    return 1 / (1 + np.exp(-np.clip(contrast, -20, 20)))


def separate(rig, xyz, rgb, mass, binding):
    """Assign bone-bound material independently of the motion partition.

    A dark eyebrow or nostril is still part of the deforming face. To retain
    a hair wisp over a mobile triangle require both an anterior offset and a
    hair-like observation, and restrict these to scalp and temple carriers.
    """
    face = binding["face"][:, 0]
    bary = binding["bary"][:, 0]
    tri = rig.F_np[face]
    g = rig.G
    distance = binding["distance"]
    ref = np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3])

    def touches(*names):
        return np.logical_or.reduce([g[n] for n in names])[tri].any(1)

    cheek = touches("left_cheek_region", "right_cheek_region", "nose_region")
    scalp = touches("forehead_region", "left_temple_region", "right_temple_region")
    eyes = touches("eyes", "eye_sockets")
    ear = touches("ears")
    neck = (rig.W_lbs_np[0][tri] * bary).sum(1)
    visible = mass > 1
    skin = visible & cheek & ~eyes & (distance < 0.055 * ref)
    center = rig.J_rest_np[2:].mean(0)
    crown = xyz[:, 1] < center[1] - 0.35 * ref
    anchor = visible & crown & (distance > 0.2 * ref) & ~eyes
    tissue = _posterior(rgb, skin, anchor)
    # Constrain weakly observed underlayers by the measured neighbourhood.
    good = np.flatnonzero(visible)
    dist, ids = cKDTree(xyz[good]).query(xyz, k=9)
    w = 1 / (1 + (dist / (0.025 * ref)) ** 2)
    nearby = (w * tissue[good[ids]]).sum(1) / w.sum(1)
    trust = 0.68 * (mass / (mass + 2))
    tissue = trust * tissue + (1 - trust) * nearby
    _, mobile = regions(rig)
    contact = rig.V_rest_np[tri]
    a, b, c = contact.transpose(1, 0, 2)
    signed = np.einsum("ij,ij->i", xyz - a, np.cross(b - a, c - a))
    hair = (tissue < 0.48) & ((distance > 0.018 * ref) | (tissue < 0.21))
    wisp = (scalp | crown) & hair & (signed > 0) & (distance > 0.014 * ref)
    rigid = (~mobile[face] | wisp) & ~eyes
    # A nearest surface can also be found for a deep backing disc. Do
    # not bind such a primitive to the throat behind an opening jaw.
    rigid &= (signed >= 0) | (distance < 0.08 * ref) | (neck > 0.2)
    cavity = g["tongue"] | g["teeth"] | g["mouth_sock"]
    clearance = cKDTree(rig.V_rest_np[cavity]).query(xyz)[0]
    rigid &= clearance > 0.20 * ref
    rigid &= mass > 1e-4
    part = np.where(ear, PART_EAR, np.where(neck > 0.015, PART_NECK, PART_SKIN))
    part[hair | wisp] = PART_HAIR
    return rigid, part, tissue


def collar_limit(centers, samples, origin, order=8):
    """Estimate a curved crop on the registered skin without moving vertices.

    Neck height is a poor coordinate where the surface turns onto a shoulder.
    Use an oblique coordinate that increases down the neck *and* out along
    the shoulder. Robust periodic regression puts the cut on the outer
    tissue silhouette, even when the bottom is open and curls upward.
    """
    if len(samples) < 256:
        raise ValueError("Insufficient observed neck for a cut")

    def polar(x):
        dx, _, dz = (x - origin).T
        return np.arctan2(dx, -dz), np.hypot(dx, dz)

    def fourier(theta):
        freq = np.arange(1, order + 1)
        angles = theta[:, None] * freq
        return np.column_stack([np.ones(len(theta)), np.sin(angles), np.cos(angles)])

    n = 96
    step = 2 * np.pi / n
    angle, radius = polar(samples)
    idx = np.floor((angle + np.pi) / step).astype(int) % n
    bins = np.arange(n)
    valid = np.bincount(idx, minlength=n) > 5
    if valid.sum() < n * 0.7:
        raise ValueError("Incomplete angular coverage of the neck")
    slope = 0.65
    reach = samples[:, 1] + slope * radius
    y = np.array([np.quantile(reach[idx == i], 0.98) for i in bins[valid]])
    design = fourier((bins[valid] + 0.5) * step - np.pi)
    weight = np.ones(len(y))
    noise = max(np.median(radius) * 0.035, 1e-5)
    for _ in range(6):
        lhs = design * weight[:, None]
        beta = np.linalg.lstsq(lhs, y * weight, rcond=None)[0]
        weight = 1.0 / np.sqrt(1.0 + ((design @ beta - y) / noise) ** 2)
    theta, r = polar(centers)
    return fourier(theta) @ beta - slope * r


def _anchored_above_cut(level, triangles, bary):
    """The open edge clips the carrier, including points inside crossing faces."""
    return (level[triangles] * bary).sum(axis=1) < 0


def ear_overhang(rig, xyz, confidence):
    """Tissue duplicated in the optical layer of an envelope binding.

    The envelope already samples the complete ear at the registered depth.
    A bright free copy can obscure the helix and concha on a turn. Test the
    tissue posterior *before* the overhang is assigned a fibre material.
    The reach is relative to the distance between the ocular pivots.
    """
    ears = rig.V_rest_np[rig.G["ears"]]
    scale = np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3])
    if not len(ears) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Need registered ears and separate ocular pivots")
    distance = cKDTree(ears).query(xyz)[0]
    return (distance < 0.58 * scale) & (confidence >= 0.48)


def bind(
    rig,
    cloud,
    surface,
    rgb,
    mass,
    workers=4,
    *,
    envelope=False,
    contour: Contour | None = None,
    socket_lining=False,
    surface_ears=False,
):
    """Make one fitted field, preserving visible rigid detail and source IDs."""
    x = cloud["x"]
    if not len(x):
        raise ValueError("Empty splat")
    binding = attach_to_gnm_mesh(x, rig.V_rest_np, rig.F_np, rig.G, workers=workers)
    rigid, labels, tissue = separate(rig, x, rgb, mass, binding)
    trim = {}
    if contour is not None and not envelope:
        raise ValueError("An observed cut requires the registered envelope")
    if envelope:
        span = np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3])
        centers = surface["x"]
        origin = rig.J_rest_np[0]
        start = origin[1] - 0.8 * span
        skin = rigid & (labels == PART_NECK) & (mass > 1) & (x[:, 1] > start)
        if contour is not None:
            surface, trim = contour.attach(
                rig, surface, lambda v: collar_limit(v, x[skin], origin)
            )
        else:
            lower = centers[:, 1] > start
            retain = np.ones(len(centers), dtype=bool)
            lim = collar_limit(centers[lower], x[skin], origin)
            retain[lower] = centers[lower, 1] <= lim
            if not np.all(np.isin(surface["part"][~retain], (PART_SKIN, PART_NECK))):
                raise ValueError("The proposed bust trim touches a protected region")
            surface = {k: v[retain] for k, v in surface.items()}
        # Keep the original volume outside the scalp. Off-surface bright
        # flecks around a curl still belong to the filament layer.
        above = x[:, 1] < np.mean(rig.J_rest_np[2:4, 1]) + 0.9 * span
        overhang = above & (binding["distance"] > 0.18 * span)
        rigid &= (labels == PART_HAIR) | overhang
        labels[rigid] = PART_HAIR
    ids = np.flatnonzero(rigid)
    if surface_ears:
        if not envelope:
            raise ValueError("Surface-only ear tissue requires envelope sampling")
        # Discard duplicate observations rather than folding them into the
        # skin initialization below, whose input split stays unchanged.
        ids = ids[~ear_overhang(rig, x[ids], tissue[ids])]
    face = binding["face"][ids, 0]
    bary = binding["bary"][ids, 0]
    if "neck_level" in trim:
        # Background spill from the bust cut can look like a dark strand.
        # Drop samples attached to the discarded side of the open surface
        # without moving the clip or censoring strands by tip position.
        keep = _anchored_above_cut(trim["neck_level"], rig.F_np[face], bary)
        ids, face, bary = ids[keep], face[keep], bary[keep]
    n = len(surface["face"])
    field = dict(trim)
    # Contact surfaces are seeded from the registered texture. Replace
    # exterior colour only where the actual capture supports the sample.
    albedo = surface["c"].copy()
    part = surface["part"]
    mobile = np.flatnonzero((~rigid) & (mass > 0.1))
    if len(mobile) < 8:
        raise ValueError("Missing visible facial surface")
    exterior = np.isin(surface["kind"], (0, 1, 2))
    dist, near = cKDTree(x[mobile]).query(surface["x"][exterior], k=8)
    indices = mobile[near]
    weight = np.sqrt(np.minimum(30, mass[indices])) / (dist**2 + 0.25**2)
    measured = np.einsum("ij,ijk->ik", weight, rgb[indices]) / weight.sum(
        1, keepdims=True
    )
    confidence = 1 / (1 + (dist[:, :1] / 3) ** 4)
    surface["c"][exterior] += confidence * (measured - surface["c"][exterior])
    upper = surface["part"] == PART_LID_UPPER
    skin = surface["part"] == PART_SKIN
    # The upper lid unrolls from a thin, shadowed margin. Transfer its skin
    # prior from adjacent exterior tissue instead of projecting dark pupils
    # and eyelashes onto the entire hood.
    pts = surface["x"]
    tree = cKDTree(pts[skin])
    neighbours = tree.query(pts[upper], k=32)[1]
    shade = np.median(albedo[skin][neighbours], axis=1)
    surface["c"][upper] = 0.25 * albedo[upper] + 0.75 * shade
    # The studio seed is deliberately independent of the unlit atlas.
    surface["c"][part == PART_EYE_INNER] *= 0.93
    surface["c"][part == PART_CORNEA] = 0.05
    surface["c"][np.isin(part, (PART_MOUTH_SOCK, PART_TONGUE))] *= 0.32
    surface["c"][np.isin(part, (PART_TEETH_UPPER, PART_TEETH_LOWER))] *= 0.70

    for key in "xqsoc":
        field[key] = np.concatenate([surface[key], cloud[key][ids]]).astype("f4")
    sh = np.zeros((len(ids), 15, 3), dtype="f4")
    if "H" in cloud:
        coeff = cloud["H"][ids]
        if coeff.shape[1:] not in ((3, 3), (8, 3), (15, 3)):
            raise ValueError("Expected SH degree 1, 2 or 3")
        hair = labels[ids] == PART_HAIR
        sh[hair, : coeff.shape[1]] = coeff[hair]
    field["H"] = np.concatenate([surface["H"], sh])
    field["face"] = np.r_[surface["face"], face].astype("i4")
    field["bary"] = np.concatenate([surface["bary"], bary]).astype("f4")
    field["kind"] = np.r_[surface["kind"], np.full(len(ids), 10)].astype("i4")
    field["part"] = np.r_[part, labels[ids]].astype("i4")
    field["source_id"] = np.r_[np.full(n, -1), ids].astype("i4")
    field["reflectance_seed"] = np.concatenate([albedo, rgb[ids]]).astype("f4")
    field["tissue_confidence"] = np.r_[np.ones(n), tissue[ids]].astype("f4")
    field["count"] = np.int64(n)
    field["rest"] = rig.V_rest_np
    if socket_lining:
        from .socket_field import complete_sockets

        field, _ = complete_sockets(rig, field)
    return field


def from_bundle(
    bundle,
    head,
    *,
    model,
    groups,
    atlas,
    observed,
    out,
    density=4.0,
    seed=31,
    workers=4,
    envelope=False,
    contour_frames: np.ndarray | str | Path | None = None,
    socket_lining=False,
    short_back=False,
    surface_ears=False,
    ear_density=None,
    balance_cut=False,
):
    if balance_cut and not short_back:
        raise ValueError("--balance-cut requires --short-back")
    if surface_ears and not envelope:
        raise ValueError("--surface-ears requires --envelope")
    if short_back and (not envelope or contour_frames is None):
        raise ValueError("--short-back requires --envelope and --contour-frames")
    b = read_bundle(bundle)
    head, model, groups, out = [
        Path(path).resolve() for path in (head, model, groups, out)
    ]
    if contour_frames is not None:
        if not envelope:
            raise ValueError("A measured contour requires envelope sampling")
        if isinstance(contour_frames, (str, Path)):
            frames = np.load(contour_frames, allow_pickle=False, mmap_mode="r")
            if not isinstance(frames, np.ndarray):
                frames.close()
                raise TypeError("Expected a .npy array of calibrated frames")
            contour_frames = frames
    record = verify(b, head, model)
    if (out / "actor.json").exists() or (out / "field.npz").exists():
        raise FileExistsError("Choose an empty destination for the fitted actor")
    rgb, mass = observations(b, observed)
    ctx = AssetContext(
        gnm_model=model,
        vertex_groups_dir=groups,
        subject=head / "subject.npz",
        openxr_map=head / "controls.npz",
    )
    rig = _load_rig(ctx, head)
    surface = sample(
        rig, head, atlas, density, seed, envelope=envelope, ear_density=ear_density
    )
    contour = None
    if contour_frames is not None:
        contour = Contour(
            TrainingViews.from_bundle(b, contour_frames),
            head,
            Path(atlas),
            short_back=short_back,
            balance_cut=balance_cut,
        )
    field = bind(
        rig,
        b.splats,
        surface,
        rgb,
        mass,
        workers,
        envelope=envelope,
        contour=contour,
        socket_lining=socket_lining,
        surface_ears=surface_ears,
    )
    carry_directions(field, observed, b.num_splats)
    if not all(np.isfinite(v).all() for v in field.values()):
        raise ValueError("Nonfinite actor fields")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "field.npz").open("xb") as f:
        np.savez(f, **field)
    names, counts = np.unique(field["part"], return_counts=True)
    report = {
        "schema": ACTOR,
        "native_review": record["reviewed"],
        "source": record["source"],
        "hashes": {
            "subject": record["files"]["subject.npz"],
            "openxr_map": record["files"]["controls.npz"],
            "gnm_model": record["model"],
            "rest_field": file_sha256(out / "field.npz"),
        },
        "vertex_group_hashes": {
            p.name: file_sha256(p) for p in sorted(groups.glob("*.npz"))
        },
        "samples": len(field["part"]),
        "deforming": int(field["count"]),
        "materials": {str(i): int(n) for i, n in zip(names, counts, strict=True)},
    }
    if ear_density is not None:
        report["ear_density_per_mm2"] = float(ear_density)
    if surface_ears:
        report["ear_tissue"] = "envelope"
    if short_back:
        report["presentation"] = "short-back"
    if balance_cut:
        report["balance_cut"] = True
    if "socket_rows" in field:
        start, end = field["socket_rows"]
        report["posterior_lid_samples"] = int(end - start)
    with (out / "actor.json").open("x", encoding="utf-8") as f:
        json.dump(_context(model, groups, head, out) | report, f, indent=2)
    return report


def load_actor(path, bundle=None):
    """Validate the small JSON handoff before opening the dense field."""
    config = Path(path)
    record = json.loads(config.read_text(encoding="utf-8"))
    if record.get("schema") != ACTOR:
        raise ValueError("Expected a surface actor")
    if bundle is not None and provenance(bundle) != record["source"]:
        raise ValueError("Calibrated capture differs from the actor source")
    ctx = AssetContext.from_json(config)
    for key in ("subject", "openxr_map", "gnm_model", "rest_field"):
        if file_sha256(getattr(ctx, key)) != record["hashes"][key]:
            raise ValueError(f"Stale actor asset: {key}")
    if "native_review" in record:
        from ..volumetric.native import reviewed_pair

        if reviewed_pair(ctx.resolve_subject(), ctx.resolve_openxr_map()) != record["native_review"]:
            raise ValueError("Surface actor refers to a different registration")
    groups = ctx.vertex_groups_dir
    if (
        groups is None
        or not groups.is_dir()
        or {p.name: file_sha256(p) for p in groups.glob("*.npz")}
        != record["vertex_group_hashes"]
    ):
        raise ValueError("Fitted vertex group set changed")
    return ctx

# SPDX-License-Identifier: MIT
"""Sample a compact deforming field on a registered v4 surface, in millimetres."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

from ..volumetric.base_rig import (
    PART_CORNEA,
    PART_EAR,
    PART_EYE_INNER,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_LIP_LOWER,
    PART_LIP_UPPER,
    PART_MOUTH_SOCK,
    PART_NECK,
    PART_SKIN,
    PART_TEETH_LOWER,
    PART_TEETH_UPPER,
    PART_TONGUE,
)
from .field_eyes import _area, _sample


def unit(x):
    return x / np.maximum(1.0e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def normals(v, faces):
    a, b, c = v[faces].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    n = np.zeros_like(v, dtype=np.float64)
    for ids in faces.T:
        np.add.at(n, ids, area)
    return unit(n)


def _grid(quads):
    """Per-parent 5x5 vertex indices on the two-level face-varying grid."""
    if len(quads) % 16 or quads.shape[1:] != (4,):
        raise ValueError("Expected a two-level quad surface")
    xy = np.array([[[0, 0], [4, 0], [4, 4], [0, 4]]])
    for _ in range(2):
        edge = (xy + np.roll(xy, -1, axis=1)) // 2
        center = np.broadcast_to(
            np.mean(xy, axis=1, keepdims=True).astype(int), xy.shape
        )
        xy = np.stack([xy, edge, center, np.roll(edge, 1, axis=1)], axis=2).reshape(
            -1, 4, 2
        )
    cols = (xy[..., 0] + 5 * xy[..., 1]).ravel()
    grid = np.zeros((len(quads) // 16, 25), np.int64)
    grid[:, cols] = quads.reshape(-1, 64)
    if not np.array_equal(grid[:, cols], quads.reshape(-1, 64)):
        raise ValueError("Inconsistent refined quad order")
    return grid


def stencil(quads, face, bary):
    """Coordinates on the dense chart, including the rotated second v4 triangle."""
    grid = _grid(quads)
    if (face < 0).any() or (face >= 2 * len(grid)).any():
        raise ValueError("Binding triangle outside the chart")
    a, b, c = bary.T
    upper = face < len(grid)
    u = np.where(upper, b + c, a)
    v = np.where(upper, c, a + b)
    uv = np.stack([u, v], axis=1).clip(0.0, 1.0) * 4
    lo = np.minimum(3, uv.astype(int))
    x, y = (uv - lo).T
    sub = (lo[:, 0] + 5 * lo[:, 1])[:, None] + [0, 1, 5, 6]
    ids = grid[(face % len(grid))[:, None], sub]
    return ids, np.stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y), axis=1)


def _distance(v, faces, upper, lower):
    pairs = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edge = np.unique(np.sort(pairs, axis=1), axis=0)
    length = np.linalg.norm(v[edge[:, 1]] - v[edge[:, 0]], axis=1)
    adj = csr_matrix((length, edge.T), shape=(len(v), len(v)))
    return [
        dijkstra(adj, directed=False, indices=np.unique(ids), min_only=True)
        for ids in (upper, lower)
    ]


def regions(rig):
    """Find upper and lower lids by geodesic distance, independent of head tilt."""
    f, g, v = rig.F_np, rig.G, rig.V_rest_np
    upper, lower = [np.concatenate(m) for m in zip(*rig.eye_rims, strict=True)]
    d0, d1 = (a[f].mean(1) for a in _distance(v, f, upper, lower))
    dist = np.minimum(d0, d1)
    exterior = g["skin_exterior"][f].all(1)
    # A closed upper hood exposes a much wider chart than a neutral
    # margin. Include the fold so that it has continuous surface support.
    span = np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3])
    width = np.where(d0 < d1, 0.14, 0.08) * span
    lid = (exterior & (dist < width)) | (g["eye_sockets"][f].any(1) & (dist < 2.6))
    part = rig.tri_part_np.copy()
    part[lid] = np.where(d0[lid] <= d1[lid], PART_LID_UPPER, PART_LID_LOWER)
    # The expression mask ends part way through visible skin. Extend the
    # continuous chart along the mesh past the temples, brow and mandible,
    # never across a short air gap to the pinna or to the mouth interior.
    boundary = np.flatnonzero(g["hockey_mask"])
    chart = _distance(v, f, boundary, boundary)[0]
    scale = np.linalg.norm(rig.J_rest_np[2] - rig.J_rest_np[3])
    mobile = exterior & (chart[f].min(1) < 0.29 * scale) & ~g["ears"][f].any(1)
    mobile |= lid | np.isin(
        part,
        [
            PART_LIP_UPPER,
            PART_LIP_LOWER,
            PART_EYE_INNER,
            PART_CORNEA,
            PART_TEETH_UPPER,
            PART_TEETH_LOWER,
            PART_TONGUE,
            PART_MOUTH_SOCK,
        ],
    )
    # The deep socket is not a second skin layer.
    mobile &= ~(g["eye_sockets"][f].all(1) & ~lid)
    return part, mobile


def coverage_area(rest, faces, lid, poses):
    """Allocate by the greatest area the membrane must cover in motion.

    Keep the rest chart's area for every non-lid triangle. Where a lid
    unfolds, reduce the rest radius in inverse proportion to the linear
    sample density. This keeps optical depth continuous along the fold.
    """
    area = _area(rest[faces])
    envelope = area.copy()
    for pose in poses:
        envelope[lid] = np.maximum(envelope[lid], _area(pose[faces[lid]]))
    return envelope, np.sqrt(area / np.maximum(envelope, 1e-12))


def recessed_skin(faces, groups):
    """Skin can also line an opening, e.g. the inside of the nose.

    The exterior group stops at the anterior rim. Omitting the adjacent
    interior triangles can expose the opposite cheek to cameras and lights,
    even on rays with full accumulated opacity. Treat oral and orbital
    junctions separately, including any face that touches their boundaries.
    """
    lining = groups["skin"][faces].all(1) & ~groups["skin_exterior"][faces].all(1)
    for name in ("eye_sockets", "eyes", "mouth_sock", "upper_lip", "lower_lip"):
        lining &= ~groups[name][faces].any(1)
    return lining


def _sample_regions(
    rig, part, mobile, density, rng, envelope=False, *, ear_density=None
):
    if ear_density is not None:
        if not envelope:
            raise ValueError("Ear sampling needs a registered envelope")
        if not np.isfinite(ear_density) or ear_density <= 0:
            raise ValueError("Expected positive finite ear density")
    f = rig.F_np
    poses = []
    if getattr(rig, "native", False) or rig.closure is not None:
        from ..volumetric.native import blink_sample

        for phase in (0.5, 1.0):
            posed = blink_sample(rig, phase)
            poses.append(posed.detach().cpu().numpy())
    area, scale = coverage_area(
        rig.V_rest_np, f, np.isin(part, (PART_LID_UPPER, PART_LID_LOWER)), poses
    )
    crown = rig.G["teeth"][f].sum(1) >= 2

    def equal(*ids):
        return mobile & np.isin(part, ids)

    # Density in samples/mm², minimum per triangle, kind, radius and alpha.
    # Keep the two sides of the lip and the thickness behind each lid on
    # their original triangles. No sample crosses a semantic boundary.
    arch = equal(PART_TEETH_UPPER, PART_TEETH_LOWER)
    layers = [
        (equal(PART_SKIN), density, 1, 0, 1.14 / np.sqrt(density), 0.88),
        (equal(PART_LID_UPPER, PART_LID_LOWER), max(21.0, density), 3, 1, 0.278, 0.94),
        (equal(PART_LIP_UPPER, PART_LIP_LOWER), max(14.0, density), 2, 2, 0.26, 0.87),
        (equal(PART_EYE_INNER), 8.0, 2, 3, 0.31, 0.92),
        (equal(PART_MOUTH_SOCK), 1.6, 1, 5, 0.69, 0.88),
        (arch & crown, 4.0, 2, 6, 0.41, 0.89),
        (arch & ~crown, 1.5, 1, 7, 0.63, 0.82),
        (equal(PART_TONGUE), 1.5, 1, 8, 0.61, 0.86),
        (equal(PART_CORNEA), 3.0, 1, 9, 0.39, 0.015),
    ]
    if envelope:
        # The back of the head receives a coarser support layer. Build ear
        # and cervical tissue directly on the corresponding rig surfaces.
        extra = rig.G["skin_exterior"][f].all(1) & ~mobile
        neck = extra & (rig.W_lbs_np[0][f].mean(axis=1) > 0.015)
        ear = extra & rig.G["ears"][f].any(1)
        part[extra] = PART_SKIN
        part[neck] = PART_NECK
        part[ear] = PART_EAR
        for region, den in (
            # A separate area budget resolves the two sides of a tight fold
            # without making the whole scalp or the neck more expensive.
            (ear, 4.8 if ear_density is None else ear_density),
            (neck & ~ear, 2.5),
            (extra & ~ear & ~neck, 1.4),
        ):
            if region.any():
                layers.append((region, den, 1, 0, 1.11 / np.sqrt(den), 0.9))
    # A narrow inward-facing fold needs the same coverage as lip tissue.
    # Draw last, preserving the original sampling sequence on the rest.
    lining = recessed_skin(f, rig.G) & ~mobile
    if lining.any():
        part[lining] = PART_SKIN
        den = max(18.0, density)
        layers.append((lining, den, 2, 0, 1.16 / np.sqrt(den), 0.91))
    draws = [
        _sample(area, select, den, floor, rng, kind, radius, op)
        for select, den, floor, kind, radius, op in layers
    ]
    face, bary, kind, radius, alpha = [
        np.concatenate(items) for items in zip(*draws, strict=True)
    ]
    radius *= scale[face]
    return face, bary, kind, radius, alpha


def albedo(atlas, uv, tiles):
    """Sample a registered sRGB UDIM atlas in the source mesh's UV convention."""
    out = np.empty((len(tiles), 3), np.float32)
    for tile in np.unique(tiles):
        ids = tiles == tile
        with Image.open(Path(atlas) / f"albedo.{tile}.png") as image:
            pixels = np.asarray(image.convert("RGB"))
            w, h = image.size
            u, v = uv[ids].T
            x, y = u * w - 0.5, (1 - v) * h - 0.5
            i, j = np.floor(x).astype(int), np.floor(y).astype(int)
            a, b = (x - i)[:, None], (y - j)[:, None]

            def at(dx, dy, pixels=pixels, j=j, h=h, i=i, w=w):
                return pixels[(j + dy).clip(0, h - 1), (i + dx).clip(0, w - 1)]

            out[ids] = (
                ((1 - a) * at(0, 0) + a * at(1, 0)) * (1 - b)
                + ((1 - a) * at(0, 1) + a * at(1, 1)) * b
            ) / 255.0
            del pixels, at
    return out


def sample(rig, head, atlas, density, seed, *, envelope=False, ear_density=None):
    """Sample the registered limit surface without doing a second rest fit."""
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Density must be positive")
    parts, mobile = regions(rig)
    face, bary, kind, radius, opacity = _sample_regions(
        rig, parts, mobile, density, np.random.default_rng(seed), envelope,
        ear_density=ear_density,
    )
    size = np.stack((radius, radius, 0.36 * radius), axis=1)
    return project(rig, head, atlas, face, bary, kind, size, opacity, parts[face])


def project(rig, head, atlas, face, bary, kind, size, opacity, part, *, tangent=None):
    """Lift only along the carrier normal, then sample the registered atlas."""
    v, f = rig.V_rest_np, rig.F_np
    corners = f[face]
    interp = lambda a: (a[corners] * bary[..., None]).sum(1)
    pos = interp(v)
    n = unit(interp(normals(v, f)))
    with np.load(Path(head) / "surface.npz", allow_pickle=False) as surface:
        high = surface["vertices"]
        dense, coeff = stencil(surface["quads"], face, bary)

        def at(a):
            return np.einsum("nj,njk->nk", coeff, a[dense])

        offset = at(high) - pos
        normal = unit(at(normals(high, surface["triangles"])))
    # Relief rides on this triangle. Do not change optical or wet-contact
    # geometry a second time, or carry tangential offsets onto another lip.
    skin = np.isin(part, (PART_SKIN, PART_EAR, PART_NECK))
    lift = np.clip(np.sum(n * offset, axis=1), -0.65, 0.65)
    pos[skin] += n[skin] * lift[skin, None]
    n[skin] = normal[skin]
    if tangent is None:
        tangent = v[corners[:, 1]] - v[corners[:, 0]]
    across = unit(np.cross(n, tangent))
    rot = np.stack([np.cross(across, n), across, n], axis=2)
    quat = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    uv = (rig.tri_uvs_np[face] * bary[..., None]).sum(1)
    with np.load(Path(head) / "neutral.npz", allow_pickle=False) as surface:
        tiles = surface["triangle_udim_tiles"][face]
    rgb = albedo(atlas, uv, tiles)
    return {
        "x": pos.astype("f4"),
        "q": quat.astype("f4"),
        "s": size.astype("f4"),
        "o": opacity,
        "c": rgb,
        "H": np.zeros((len(pos), 15, 3), "f4"),
        "part": part,
        "face": face,
        "bary": bary,
        "kind": kind,
    }

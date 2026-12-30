# SPDX-License-Identifier: MIT
"""Geometry, region labels and projection for a registered v4 surface in millimetres."""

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
from .field_eyes import _area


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

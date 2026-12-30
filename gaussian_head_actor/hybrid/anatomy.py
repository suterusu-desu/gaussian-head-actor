"""Build photographic solids and cervical attachments in registered space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch import Tensor

from .cervical import Landmarks, Platysma
from .contact import Vermilion
from .dentition import OralSurface
from .manifold import NormalField
from .wetting import smooth, unit


@dataclass(frozen=True)
class OralTopology:
    faces: Tensor
    index: Tensor
    tag: Tensor
    tissue: Tensor
    tooth_id: Tensor
    blockers: Tensor


def oral_topology(rig):
    """Identify oral chart order, crown boundaries and neighboring blockers.

    Render tags are 1/2 eyes, 3 lining, 4/5 arches and 6 tongue.
    Per-vertex tissue order is upper/lower enamel, gum, tongue, lining.
    """
    g = rig.surface_groups
    faces = rig.faces
    arch = g["upper_teeth_and_gums"] + g["lower_teeth_and_gums"]
    enamel = g["teeth"].clamp(0, 1)
    layers = torch.stack(
        (
            g["mouth_sock"],
            g["upper_teeth_and_gums"],
            g["lower_teeth_and_gums"],
            g["tongue"],
        ),
        1,
    )
    membership, kind = layers[faces].mean(1).max(1)
    oral = membership > 0.5
    if not oral.any():
        raise ValueError("missing oral groups")
    tri = faces[oral]
    index, inv = torch.unique(tri, return_inverse=True)
    tag = kind[oral] + 3
    tissue = torch.stack(
        (
            enamel * layers[:, 1],
            enamel * layers[:, 2],
            (arch - enamel).clamp_min(0),
            layers[:, 3],
            layers[:, 0],
        ),
        1,
    )[index]
    # A shared boundary vertex can belong to external skin. Give it the
    # lining material only when no other oral assignment is present.
    tissue[tissue.sum(1) == 0, 4] = 1.0
    labels = tissue.argmax(1)
    edge = inv.reshape(-1, 3)
    a, b = edge.flatten(), edge.roll(-1, 1).flatten()
    connected = (labels[a] < 2) & (labels[b] == labels[a])
    pair = torch.stack((a[connected], b[connected])).cpu().numpy()
    adj = coo_matrix(
        (np.ones(pair.shape[1], np.uint8), tuple(pair)), shape=(len(index),) * 2
    )
    _, tooth = connected_components(adj, directed=False)
    tooth = torch.as_tensor(tooth, device=tri.device, dtype=torch.long)
    tooth[labels >= 2] = -1
    # Include the entire lip, nose and perioral skin around the oral bounds.
    # Do not include the duplicate oral surface a second time.
    v = rig.surface
    low, high = v[index].amin(0) - 25.0, v[index].amax(0) + 25.0
    near = ((v >= low) & (v <= high)).all(1)
    skin = (g["skin"][faces].mean(1) > 0.5) & ~oral
    blockers = faces[skin & near[faces].any(1)]
    return OralTopology(tri, index, tag, tissue, tooth, blockers)


def oral_surface(rig, albedo, lights, *, gradient=None, samples=88, resolution=352):
    """Load measured linear RGB in oral_topology(rig).index order."""
    topo = oral_topology(rig)
    t = rig.rest.new_tensor
    return OralSurface(
        rig.surface,
        topo.faces,
        topo.tag,
        topo.blockers,
        topo.tissue,
        topo.tooth_id,
        albedo,
        lights,
        t([0.0, 0.0, -1.0]),
        t([0.0, 1.0, 0.0]),
        samples=samples,
        resolution=resolution,
        gradient=gradient,
    )


def lip_response(rig, volume, light):
    g = rig.surface_groups
    normals = NormalField(rig.faces, len(rig.surface))(rig.surface)
    return Vermilion(
        rig.surface,
        rig.faces,
        volume.face,
        volume.bary,
        g["upper_lip"],
        g["lower_lip"],
        normals,
        light,
    )


def attachments(rig, count=8):
    """Select symmetric contraction sites from the registered anatomical groups."""
    v, g = rig.rest, rig.groups
    x = v[:, 0] - rig.joints[1, 0]

    def choose(group, score):
        i = torch.where(group > 0.5)[0]
        if len(i) < count or count < 1:
            raise ValueError("insufficient landmarks for cervical recruitment")
        return i[torch.argsort(score[i], stable=True)[:count]]

    lip = g["upper_lip"] + g["lower_lip"]
    centers = torch.stack([choose(g[k], x.abs()) for k in ("upper_lip", "lower_lip")])
    corners = torch.stack([choose(lip, sign * x) for sign in (-1.0, 1.0)])
    alae = torch.stack(
        [choose(g["nose_region"], sign * x - 0.4 * v[:, 1]) for sign in (-1.0, 1.0)]
    )
    jaw = choose(g["lower_teeth_and_gums"], v[:, 2])
    return Landmarks(jaw, centers, corners, alae)


def horizon(rest, normals, external, ids, *, angles=10):
    """Return a rest-anchored tangent stencil on exterior skin only."""
    n = normals[ids]
    small = torch.eye(3, device=rest.device, dtype=rest.dtype)[n.abs().argmin(1)]
    u = unit(torch.linalg.cross(n, small))
    v = unit(torch.linalg.cross(n, u))
    t = torch.arange(angles, device=n.device, dtype=n.dtype) * torch.pi * 2 / angles
    basis = u[:, None] * t.cos()[None, :, None] + v[:, None] * t.sin()[None, :, None]
    lengths = rest.new_tensor([1.25, 2.5, 4.8, 8.6, 14.0, 22.0])
    probes = rest[ids, None, None] + basis[:, :, None] * lengths[None, None, :, None]
    candidates = torch.where(external)[0]
    tree = cKDTree(rest[candidates].cpu().numpy())
    _, index = tree.query(probes.cpu().numpy(), workers=2)
    return candidates[torch.as_tensor(index, device=rest.device)]


def cervical_field(rig, light, *, spacing=3.0):
    """Initialize zero response on the anterior flexible part of the neck."""
    if spacing <= 0:
        raise ValueError("knot spacing must be positive")
    v, g = rig.surface, rig.surface_groups
    x, y, z = (v - rig.joints[1]).T
    upper = smooth((y + 6.0 - 13.0 * smooth((z + 65.0) / 34.0)) / 12.0)
    support = (
        upper
        * smooth((96.0 - y) / 24.0)
        * smooth((65.0 - x.abs()) / 11.0)
        * smooth((26.0 - z) / 27.0)
        * g["skin_exterior"]
    )
    rim = rig.rest[torch.unique(rig.contact.pairs)]
    dist = cKDTree(rim.cpu().numpy()).query(v.cpu().numpy(), workers=2)[0]
    support = support * smooth((v.new_tensor(dist) - 4.5) / 9.0)
    excluded = (
        "upper_lip",
        "lower_lip",
        "tongue",
        "mouth_sock",
        "eyes",
        "ears",
        "teeth",
        "nose_region",
        "upper_teeth_and_gums",
        "lower_teeth_and_gums",
    )
    support = support * (torch.stack([g[n] for n in excluded]).amax(0) < 0.01)
    support = support * (support > 1.0e-4)
    ids = torch.where(support > 0)[0]
    if not len(ids):
        raise ValueError("neck support is empty")
    spacing_grid = (v[ids].cpu().numpy() / spacing).round().astype(np.int32)
    _, first = np.unique(spacing_grid, return_index=True, axis=0)
    knots = ids[torch.as_tensor(first, device=v.device)]
    skin = rig.faces[g["skin"][rig.faces].mean(1) > 0.5]
    reach = horizon(v, NormalField(skin, len(v))(v), g["skin_exterior"] > 0.24, ids)
    return Platysma(
        v, skin, support, knots, center_x=rig.joints[1, 0], light=light, horizon=reach
    ), attachments(rig)

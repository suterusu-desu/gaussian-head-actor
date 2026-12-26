# SPDX-License-Identifier: MIT
"""Visibility for a physical lamp at the support of a bound Gaussian."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from gaussian_capture.relight.emitter import DiskVisibility

from ..base_rig import quat_to_rotmat


def finite_receivers(snapshot, surface, table, count, **options):
    """Build a ray query shared by all lamps at this pose.

    Outward tissue uses the two principal in-plane deviations projected
    onto the host triangle. Do not change the actual position, optical
    depth or light direction. Reverse faces, lids, tear lines and hair
    retain point receivers, so a shadow query never spans both sides of
    a closed contact. All receivers integrate over the emitter.
    """
    q = table.queries(snapshot, **options)
    p = snapshot.pose
    site = torch.where(surface.thin)[0]
    anchors = surface.tri[site]
    a, b, c = snapshot.vertices[anchors].unbind(1)
    face = F.normalize(torch.linalg.cross(b - a, c - a), dim=1)
    x, n, lift = q["xyz"], q["normals"], q["lift"]
    # A depressed site can still be behind its own host after the nominal
    # lift. Retain at least a quarter of that clearance along the geometric
    # normal, leaving the horizontal component and the reverse bank alone.
    delta = n[site] * lift[site, None]
    depth = ((x[site] - a + delta) * face).sum(1)
    offset = delta + (0.25 * lift[site] - depth).clamp_min(0.0)[:, None] * face
    n[site] = F.normalize(offset, dim=1)
    lift[site] = offset.norm(dim=1)

    axes = quat_to_rotmat(p.q[site])[:, :, :2] * p.s[site, None, :2]
    axes = axes - (face[:, None, :] @ axes) * face[:, :, None]
    tangent = x.new_zeros(len(x), 2, 3)
    tangent[site] = axes.mT
    q["solid"] = DiskVisibility(count, tangent)
    return q

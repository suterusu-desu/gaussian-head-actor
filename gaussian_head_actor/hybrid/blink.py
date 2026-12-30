"""Curved blink and tarsal transport using the two calibrated ocular shells."""

from __future__ import annotations

import torch
from torch import Tensor

from ..rig import quat_to_rotmat, rotmat_to_quat
from .wetting import dot, smooth, unit


def shell(direction, axis, dimensions):
    radius, offset, dome = (
        dimensions[..., 0:1],
        dimensions[..., 1:2],
        dimensions[..., 2:3],
    )
    t = offset * dot(direction, axis)
    return torch.maximum(
        radius, t + (dome.square() + t.square() - offset.square()).clamp_min(0).sqrt()
    )


def sweep(
    opened: Tensor,
    closed: Tensor,
    linear: Tensor,
    phase: Tensor,
    center: Tensor,
    axis: Tensor,
    posed_axis: Tensor,
    dimensions: Tensor,
    contact: Tensor,
    *,
    clearance=0.135,
):
    """Sweep one anatomical side, preserving supplied endpoints at neutral gaze.

    The sagitta restores the radius lost on a chord. Gaze pushes tissue
    only where a projecting cornea reaches the measured contact arc.
    """
    t = phase.clamp(0.0, 1.0)
    u = t * (0.84 + 0.16 * t)
    first, last = opened - center, closed - center
    point = torch.lerp(first, last, u)
    active = smooth(t / 0.15)
    relative = torch.lerp(linear - center, point, active)
    direction = unit(relative)
    radius = torch.lerp(
        first.norm(dim=-1, keepdim=True), last.norm(dim=-1, keepdim=True), u
    )
    sagitta = (radius - point.norm(dim=-1, keepdim=True)).clamp_min(0.0)
    z = shell(direction, posed_axis, dimensions)
    residual = (z + clearance - relative.norm(dim=-1, keepdim=True) - sagitta).clamp(
        0.0, 1.2
    )
    mid = 4 * u * (1 - u) * 0.92
    reach = (z - shell(direction, axis, dimensions)).clamp(0.0, 0.95)
    force = mid * residual + 0.93 * (1 - mid) * torch.minimum(reach, residual)
    # Corner weight moderates pressure only. The chord is corrected on the
    # full moving band. Preserve exact supplied endpoints at rest gaze.
    result = center + relative + (sagitta + contact * force) * direction
    endpoint = ((t == 0) | (t == 1)) & (reach == 0)
    return torch.where(endpoint, torch.where(t == 0, linear, closed), result)


def _carry(a, b):
    a, b = unit(a), unit(b)
    q = torch.cat((1.0 + dot(a, b), torch.linalg.cross(a, b)), -1)
    if (q.norm(dim=-1) < 1.0e-6).any():
        raise ValueError("antipodal lash path")
    return quat_to_rotmat(unit(q))


def tarsal_rotation(
    center, root, closed, current, open_rotation, closed_rotation, down
):
    """Separate radial travel from residual roll about a measured follicle.

    Inputs are per-root 3D locations and orientations in the same frame as
    the optical sphere. Sideways gaze shear never triggers a full roll.
    """
    initial = root - center
    radial = _carry(initial, current - center)
    end = _carry(initial, closed - center)
    twist = end.transpose(-1, -2) @ closed_rotation
    q0, q1 = rotmat_to_quat(open_rotation), rotmat_to_quat(twist)
    q1 = torch.where(dot(q0, q1) < 0, -q1, q1)
    full = dot(closed - root, down)
    phase = torch.where(
        full.abs() > 0.01,
        dot(current - root, down) / torch.where(full == 0, 1, full),
        0.0,
    )
    roll = unit(torch.lerp(q0, q1, phase.clamp(-0.22, 1.09)))
    return radial @ quat_to_rotmat(roll)


def pose_lashes(points, root, orientation):
    """Rotate all attached centerline sites around their live roots."""
    return root[:, None] + (points - points[:, :1]) @ orientation.transpose(1, 2)

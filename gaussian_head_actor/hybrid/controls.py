"""A conditional response in native GNM expression coordinates.

One response bank is shared by all frames. Both positive and negative
smiles pass continuously through neutral. Eye efforts are split before
evaluating pose correctives, including on a held grin or snarl.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..rig import rodrigues

CHANNELS = (
    "jaw",
    "smile",
    "pucker",
    "blink_l",
    "blink_r",
    "squint_l",
    "squint_r",
    "brow_l",
    "brow_r",
    "wide_l",
    "wide_r",
    "nose",
    "snarl",
    "gaze_x",
    "gaze_y",
    "mouth_x",
    "jaw_x",
    "tongue",
    "lips",
    "puff",
    "suck",
    "press",
    "funnel",
    "grit",
)


def command(**controls) -> Tensor:
    """Actor left/right. Signed X/Y gaze in degrees, right and down positive."""
    unexpected = set(controls) - set(CHANNELS) - {"blink", "brow", "squint", "wide"}
    if unexpected:
        raise ValueError(f"unknown controls {sorted(unexpected)}")
    values = [
        controls.get(k, controls.get(k[:-2], 0.0) if k.endswith(("_l", "_r")) else 0.0)
        for k in CHANNELS
    ]
    result = torch.tensor(values, dtype=torch.float32)
    if result.shape != (len(CHANNELS),) or not torch.isfinite(result).all():
        raise ValueError("control values must be finite scalars")
    return result


def gaze_rotation(angles: Tensor) -> Tensor:
    """Rotation relative to the calibrated optical frame (+z away from camera)."""
    x, y = angles.unbind(-1)
    return rodrigues(torch.deg2rad(torch.stack((y, -x, torch.zeros_like(y)), -1)))


MOUTH = (
    "jaw_mid",
    "jaw",
    "smile_closed",
    "smile_teeth",
    "smile_grin",
    "smile_laugh",
    "depress",
    "pucker",
    "pucker_mid",
    "pucker_jaw",
    "curl",
    "grit",
    "nose",
    "mouth_l",
    "mouth_r",
    "jaw_l",
    "jaw_r",
    "tongue",
    "lips",
    "puff",
    "suck",
    "press",
    "funnel",
    "jaw_press",
    "jaw_funnel",
    "smile_bend",
    "jaw_bend",
)
UPPER = (
    "smile_closed",
    "smile_teeth",
    "smile_grin",
    "smile_laugh",
    "snarl",
    "nose",
    "squint",
    "squeeze",
    "raise",
    "lower",
    "wide",
    "lift_wide",
    "raised_squint",
    "blink",
    "blink_mid",
    "squint_blink",
    "brow_blink",
    "low_blink",
    "right",
    "left",
    "high",
    "low",
    "down_right",
    "down_left",
)
N = len(MOUTH) + 2 * len(UPPER)
OPEN = N + 3


def ramp(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def spline(x, knots):
    # Cardinal C1 basis. Use finite-difference tangents with shared derivatives
    # on the interval boundaries and no discontinuity at an interior sample.
    parts = [x * 0.0 for k in knots]
    for i, (a, b) in enumerate(zip(knots, knots[1:])):
        t = ((x - a) / (b - a)).clamp(0.0, 1.0)
        h = ramp(t)
        parts[i] = parts[i] - h
        parts[i + 1] = parts[i + 1] + h
        lo = max(i - 1, 0)
        hi = min(i + 2, len(knots) - 1)
        u = 0.82 * (b - a) * t * (1.0 - t)
        l = u * (1.0 - t) / (b - knots[lo])
        r = -u * t / (knots[hi] - a)
        parts[lo] = parts[lo] - l
        parts[i + 1] = parts[i + 1] + l
        parts[i] = parts[i] - r
        parts[hi] = parts[hi] + r
    parts[0] = parts[0] + 1.0
    return parts


def features(c: Tensor, opened: bool = True) -> Tensor:
    """Cardinal jaw families and asymmetric gestures, batched on leading axes."""
    if c.shape[-1] != len(CHANNELS):
        raise ValueError("expected 24 authoring controls")
    u = c.clamp(0.0, 1.0)
    s = u[..., 1]
    j = torch.maximum(u[..., 0], 0.51 * u[..., 17])
    f = (-c[..., 1]).clamp(0.0, 1.0)
    if opened:
        # Match the signed slopes through a tiny neutral zone so no
        # velocity step occurs when crossing between pulls and depressors.
        def smooth_zero(a):
            b = a / 0.065
            return torch.where(b < 1.0, a * b * (2.0 - b), a)

        s = smooth_zero(s)
        f = smooth_zero(f)
    p = u[..., 2]
    sn = u[..., 12]
    grit = u[..., 23]
    free = (1.0 - grit) * (1.0 - sn)
    wide = free * (1.0 - p)
    hinge = wide * (1.0 - s)
    _, a, b = spline(j, (0.0, 0.42, 1.0))
    kiss = spline(j, (0.0, 0.48, 1.0))
    extra = []
    if opened:
        hinge_open = torch.maximum(j, c[..., 0].clamp(0.0, 1.3))
        smile = spline(hinge_open, (0.0, 0.45, 0.79, 1.0, 1.3))
        peak = smile.pop(3)
        extra.append(wide * s * peak)
    else:
        smile = spline(j, (0.0, 0.45, 0.79, 1.0))
    nose = u[..., 11] * (1.0 - sn)
    mx = c[..., 15].clamp(-1.0, 1.0)
    jx = c[..., 16].clamp(-1.0, 1.0)
    lower = [
        hinge * a,
        hinge * b,
        *[wide * s * w for w in smile],
        wide * f * (1.0 - (j if opened else ramp(j))),
        *[free * p * w for w in kiss],
        sn,
        grit * (1.0 - sn),
        nose,
        mx.relu(),
        (-mx).relu(),
        jx.relu(),
        (-jx).relu(),
        *u[..., 17:23].unbind(-1),
        u[..., 21] * j,
        u[..., 22] * j,
        wide * 4.0 * s * (1.0 - s) * (1.0 - j),
        wide * 4.0 * s * (1.0 - s) * j,
    ]
    assert len(lower) == len(MOUTH)
    x, y = c[..., 13], c[..., 14]
    up = ramp(-y / 29.0)
    down = ramp(y / 24.0)
    left = ramp(-x / 40.0)
    right = ramp(x / 35.0)
    for side in (0, 1):
        sq = u[..., 5 + side]
        upb = u[..., 7 + side]
        low = (-c[..., 7 + side]).clamp(0.0, 1.0)
        eye = u[..., 9 + side] * (1.0 - sq)
        bl = u[..., 3 + side]
        v = 1.0 - bl
        hold = (1.0 - sq) * (1.0 - sn) * v
        upper = [
            *[hold * s * (1.0 - p) * w for w in smile],
            sn * v * (1.0 - sq),
            nose * v,
            sq * v,
            4.0 * sq * (1.0 - sq) * v,
            upb,
            low,
            eye * v,
            eye * upb * v,
            upb * sq * v,
            bl,
            4.0 * bl * v,
            sq * bl,
            upb * bl,
            low * bl,
            hold * right * (1.0 - down),
            hold * left * (1.0 - down),
            hold * up,
            hold * down,
            hold * down * right,
            hold * down * left,
        ]
        if opened:
            extra.append(hold * s * (1.0 - p) * peak)
        assert len(upper) == len(UPPER)
        lower.extend(upper)
    return torch.stack(lower + extra, -1)


def authorization(weight):
    """Allowed feature rows per v4 coefficient. Last identity slot stays fixed."""
    if weight.shape not in ((N, 383), (OPEN, 383)):
        raise ValueError("expected a regional 75 or 78 by 383 action bank")
    permit = torch.zeros_like(weight)
    permit[: len(MOUTH), 200:382] = 1.0
    for side in (0, 1):
        i = len(MOUTH) + side * len(UPPER)
        permit[i : i + len(UPPER), side * 100 : side * 100 + 100] = 1.0
    if len(weight) >= OPEN:
        permit[N, 200:382] = 1.0
        permit[N + 1, :100] = 1.0
        permit[N + 2, 100:200] = 1.0
    return permit


class ControlBank(nn.Module):
    def __init__(self, weight: Tensor):
        super().__init__()
        permit = authorization(weight)
        if (
            not torch.isfinite(weight).all()
            or not weight.is_floating_point()
            or not torch.equal(weight, permit * weight)
        ):
            raise ValueError("non-finite or non-local action bank")
        self.register_buffer("permit", permit)
        self.weight = nn.Parameter(weight.clone())

    def forward(self, c: Tensor) -> Tensor:
        expr = features(c, len(self.weight) == OPEN) @ (self.weight * self.permit)
        return torch.cat(
            (
                expr[..., :350].clamp(-3.5, 3.5),
                expr[..., 350:382].clamp(-14.0, 14.0),
                expr[..., 382:],
            ),
            -1,
        )

    def branches(self, c: Tensor, *, independent_gaze=None):
        """Nonocular, left and right controls for three independent passes."""
        drive = c.unsqueeze(-2).expand(*c.shape[:-1], 3, len(CHANNELS)).clone()
        drive[..., 0, 3:5] = 0
        drive[..., 0, 13:15] = 0
        drive[..., 1, 4] = 0
        drive[..., 2, 3] = 0
        if independent_gaze is not None:
            if independent_gaze.shape != (*c.shape[:-1], 2, 2):
                raise ValueError("need one yaw and pitch per eye")
            drive[..., 1:, 13:15] = independent_gaze
        # Even a dense corrector receives one eye only, including the gaze
        # terms of the opposite side's 100-dimensional expression block.
        values = self(drive)
        base, left, right = values.unbind(-2)
        left = torch.cat((left[..., :100], base[..., 100:]), -1)
        right = torch.cat((base[..., :100], right[..., 100:200], base[..., 200:]), -1)
        return base, left, right

    @classmethod
    def fit(
        cls,
        commands: Tensor,
        expression: Tensor,
        *,
        weight: Tensor | None = None,
        ridge=0.004,
        opened=True,
    ):
        """Weighted region-wise calibration to measured coefficient examples.

        A row corresponds to a command, not a playback frame. Preserve a
        separately measured jaw family for open smiles and wide laughter.
        """
        if (
            commands.ndim != 2
            or expression.shape != (len(commands), 383)
            or not len(commands)
            or ridge <= 0
            or not torch.isfinite(commands).all()
            or not torch.isfinite(expression).all()
        ):
            raise ValueError("invalid expression examples or regularization")
        A = features(commands.double(), opened)
        bank = A.new_zeros(A.shape[1], 383)
        permit = authorization(bank).bool()
        if weight is None:
            weight = 1 + 12 * ((A != 0).sum(1) <= 1).double()
        if (
            weight.shape != (len(A),)
            or (weight < 0).any()
            or not torch.isfinite(weight).all()
            or not weight.any()
        ):
            raise ValueError("invalid observation weights")
        for start, end in ((0, 100), (100, 200), (200, 382)):
            select = permit[:, start]
            x = A[:, select]
            y = expression[:, start:end].double()
            gram = x.T @ (weight[:, None] * x)
            gram.diagonal().add_(ridge)
            bank[select, start:end] = torch.linalg.solve(
                gram, x.T @ (weight[:, None] * y)
            )
        return cls(bank.to(expression))

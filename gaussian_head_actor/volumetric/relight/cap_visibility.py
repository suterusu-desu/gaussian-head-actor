# SPDX-License-Identifier: MIT
"""Shadow receivers at the air/tear interface of a posed eye.

The camera sees the pigment through a transparent layer. A reflection there
can still see its source while the recessed tissue lies under the lid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from gaussian_capture.relight.light import Rays, Visibility

from .ocular import dot, sample_chart, unit
from .render import rasterize

if TYPE_CHECKING:
    from .surface import Snapshot


def _options(size, samples, draw, slices):
    if (
        not isinstance(size, int)
        or size < 2
        or not isinstance(samples, int)
        or samples < 1
    ):
        raise ValueError("invalid shadow resolution or sample count")
    return {
        "draw": draw,
        "size": size,
        "samples": samples,
        "medium_size": min(size, 896),
        "medium_lift": 0.95,
        "slices": slices,
    }


def _cast(snapshot, point, normal, directions, spreads, options):
    scene = snapshot.shadows()
    rows = [
        scene.cast(axis, point, normal, spread=spread, **options)
        for axis, spread in zip(directions, spreads, strict=True)
    ]
    return Visibility(*(torch.stack(column, 1) for column in zip(*rows, strict=True)))


def cap_lamp(
    snapshot: Snapshot, lamp, *, size=1024, samples=12, draw=rasterize, slices=32, solid=None
):
    """Construct a contact sampler for a near or distant Lamp.

    A finite source must recompute incident direction and inverse-square power
    at the actual contact as well as visibility. OpticalLayer.project accepts
    any callable with the same (contact, normal) -> Rays convention.
    """
    scene = snapshot.shadows()
    options = _options(size, samples, draw, slices)
    if solid is not None:
        options["solid"] = solid

    def evaluate(contact, normal):
        return scene.rays(lamp, contact, normal, **options)

    evaluate.snapshot = snapshot
    return evaluate


def directional(
    snapshot: Snapshot,
    point,
    normal,
    rays: Rays,
    *,
    size=1024,
    samples=12,
    draw=rasterize,
    slices=32,
):
    """Exact posed source queries for a bank of shared directional lights."""
    if len(rays.toward) != 1 or len(rays.power) != 1:
        raise ValueError("per-site light directions or power require a cap callback")
    if len(rays.spread) == 0:
        raise ValueError("expected at least one light sample")
    fields = _cast(
        snapshot,
        point,
        normal,
        rays.toward[0],
        rays.spread.detach().tolist(),
        _options(size, samples, draw, slices),
    )
    return Rays(
        rays.toward, rays.power, rays.spread, fields.shade, fields.veil, fields.depth
    )


@dataclass
class CapGrid:
    """Power-independent shadow cache for one snapshot and a lighting grid.

    The chart is a set of shadow queries only. Its extent, resolution and
    existence cannot alter camera coverage, the optical hit or eyelid geometry.
    Regenerate when the actor or its casters move.
    """

    snapshot: Snapshot
    directions: torch.Tensor
    extent: torch.Tensor
    table: torch.Tensor
    options: dict

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        snapshot: Snapshot,
        directions,
        *,
        resolution=48,
        spread=0.035,
        size=1024,
        samples=3,
        draw=rasterize,
        slices=32,
    ):
        if (
            not isinstance(resolution, int)
            or resolution < 2
            or not math.isfinite(spread)
            or spread < 0
        ):
            raise ValueError("invalid interface grid resolution or spread")
        globe = snapshot.globe
        directions = torch.as_tensor(
            directions, device=globe.center.device, dtype=globe.center.dtype
        )
        if directions.ndim != 2 or directions.shape[1] != 3 or not len(directions):
            raise ValueError("expected K by 3 light directions")
        if (
            not torch.isfinite(directions).all()
            or (directions.norm(dim=1) < 1.0e-6).any()
        ):
            raise ValueError("invalid light direction")
        directions = unit(directions)
        # The contact fade reaches slightly beyond the nominal limbus.
        axis = (
            torch.arange(resolution, device=directions.device, dtype=directions.dtype)
            + 0.5
        ) * (2.0 / resolution) - 1.0
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        extent = globe.limbus * 1.12
        tangent = (
            globe.right[:, None] * x.reshape(1, -1, 1)
            + globe.down[:, None] * y.reshape(1, -1, 1)
        ) * extent[:, None]
        radius = globe.bulge[:, None]
        tangent = tangent * (
            0.9999 * radius / tangent.norm(dim=2, keepdim=True).clamp_min(1.0e-8)
        ).clamp_max(1.0)
        height = (radius.square() - dot(tangent, tangent)).clamp_min(0.0).sqrt()
        delta = tangent + globe.axis[:, None] * height
        point = globe.apex[:, None] + delta
        options = _options(size, samples, draw, slices)
        fields = _cast(
            snapshot,
            point.reshape(-1, 3),
            unit(delta.reshape(-1, 3)),
            directions,
            [spread] * len(directions),
            options,
        )
        samples = torch.cat((fields.shade, fields.veil, fields.depth), 1)
        table = (
            samples.view(2, resolution, resolution, -1).permute(0, 3, 1, 2).contiguous()
        )
        return cls(snapshot, directions, extent, table, options)

    def lookup(self, contact):
        """Sample the same registered cap orientation used by refraction."""
        g = self.snapshot.globe
        side = (contact[:, None] - g.apex[None]).square().sum(-1).argmin(1)
        rel = contact - g.apex[side]
        uv = (
            torch.cat((dot(rel, g.right[side]), dot(rel, g.down[side])), 1)
            / self.extent[side]
        )
        fields = sample_chart(self.table, side, uv)
        return Visibility(*fields.chunk(3, dim=1))

    def lights(self, illuminate, *, exact=(), samples=12):
        """Map cached Visibility to calibrated Rays and optionally recast keys.

        For example, pass lambda seen: studio.rays(seen, clip, view) and
        exact=(-1,) to recast its final directional emitter at every contact.
        A callback for point lights should use cap_lamp instead.
        """
        if not isinstance(samples, int) or samples < 1:
            raise ValueError("invalid interface shadow samples")
        selected = tuple(exact)
        options = {**self.options, "samples": samples}

        def evaluate(contact, normal):
            rays = illuminate(self.lookup(contact))
            if not selected:
                return rays
            count = len(rays.spread)
            if len(rays.toward) != 1 or not all(
                isinstance(j, int) and -count <= j < count for j in selected
            ):
                raise ValueError("expected directional emitter indices")
            indices = [j % count for j in selected]
            if len(set(indices)) != len(indices):
                raise ValueError("repeated emitter index")
            ids = torch.tensor(indices, device=rays.toward.device)
            vis = _cast(
                self.snapshot,
                contact,
                normal,
                rays.toward[0, ids],
                rays.spread[ids].detach().tolist(),
                options,
            )

            def override(before, after):
                return before.expand(len(contact), -1).index_copy(1, ids, after)

            return Rays(
                rays.toward,
                rays.power,
                rays.spread,
                override(rays.shade, vis.shade),
                override(rays.veil, vis.veil),
                override(rays.depth, vis.depth),
            )

        evaluate.snapshot = self.snapshot
        return evaluate

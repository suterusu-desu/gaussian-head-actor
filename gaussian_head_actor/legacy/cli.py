# SPDX-License-Identifier: MIT
"""Reproduce archived surface/1 bindings and lighting experiments."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_commands(parser: argparse.ArgumentParser) -> None:
    from .fiber_profiles import add_arguments as fiber_arguments

    sub = parser.add_subparsers(dest="legacy_op", required=True)

    bind = sub.add_parser("from-bundle", help="Bind a capture bundle to its fitted neutral v4 head")
    bind.add_argument("bundle", type=Path)
    bind.add_argument("head", type=Path)
    for arg in ("model", "groups", "atlas", "observed", "out"):
        bind.add_argument("--" + arg, required=True, type=Path)
    bind.add_argument("--density", type=float, default=4.0, help="Exterior samples per square millimetre")
    bind.add_argument("--envelope", action="store_true", help="Sample the entire fitted skin and trim at the observed bust edge")
    bind.add_argument(
        "--contour-frames",
        type=Path,
        help="Use raw calibrated RGB frames (uint8 .npy) for one continuous open bust cut with --envelope",
    )
    bind.add_argument(
        "--short-back",
        action="store_true",
        help="Fit a shorter posterior presentation cut from below-front cameras with --envelope and --contour-frames",
    )
    bind.add_argument(
        "--balance-cut", action="store_true",
        help="Fit side edges to the training silhouettes after --short-back",
    )
    bind.add_argument(
        "--socket-lining",
        action="store_true",
        help="Add registered posterior eyelid tissue for oblique eye coverage",
    )
    bind.add_argument(
        "--surface-ears", action="store_true",
        help="Remove duplicate free tissue over the registered ear envelope",
    )
    bind.add_argument(
        "--ear-density", type=float,
        help="Independent samples per square millimetre on the registered pinna (requires --envelope)",
    )
    bind.add_argument("--workers", type=int, default=4)
    bind.add_argument("--seed", type=int, default=31)

    inv = sub.add_parser(
        "neutral-fit", help="Fit a light-linear material to an existing surface binding"
    )
    inv.add_argument("bundle", type=Path)
    inv.add_argument("actor", type=Path, help="Bound actor.json")
    inv.add_argument("--targets", required=True, type=Path, help="Matted RGB views in bundle order")
    inv.add_argument("--originals", required=True, type=Path, help="Native RGB views in bundle order")
    inv.add_argument("--out", required=True, type=Path, help="New lighting NPZ file")
    inv.add_argument("--seed", type=int, default=0)
    inv.add_argument("--coverage", type=int, default=8, help="Whole training epochs")
    inv.add_argument("--polish", type=int, default=5, help="Fixed-geometry training epochs")
    inv.add_argument("--cache-views", type=int, default=0, help="Projection cache capacity in views")
    inv.add_argument("--olat", type=Path, help="Registered light sweep or transferred reflectance")
    inv.add_argument("--eye-views", type=int, default=156)
    inv.add_argument("--measure-key", action=argparse.BooleanOptionalAction, default=True)
    inv.add_argument(
        "--refine-optics", action="store_true", help="Fit the folded upper lids and wet interface"
    )

    optics = sub.add_parser(
        "neutral-optics", help="Refine lids, tear film or sclera in a new copy of a fitted material"
    )
    optics.add_argument("bundle", type=Path)
    optics.add_argument("actor", type=Path, help="Bound actor.json")
    optics.add_argument("material", type=Path, help="Existing lighting NPZ")
    optics.add_argument("--targets", type=Path, required=True, help="Matted RGB in bundle order")
    optics.add_argument("--originals", type=Path, required=True, help="Native RGB in bundle order")
    optics.add_argument("--out", type=Path, required=True, help="New lighting NPZ")
    optics.add_argument("--lid-views", type=int, default=104, help="Use 0 to skip the lid solve")
    optics.add_argument("--lid-epochs", type=int, default=4)
    optics.add_argument("--film-views", type=int, default=66, help="Use 0 to skip film calibration")

    for command in (inv, optics):
        command.add_argument(
            "--sclera-views",
            type=int,
            default=0,
            help="Fit paired scleral transport and iris pigment on N training views (0 to skip)",
        )

    detail = sub.add_parser(
        "neutral-detail", help="Resolve native skin detail with a fixed binding and light visibility"
    )
    detail.add_argument("bundle", type=Path)
    detail.add_argument("actor", type=Path, help="Bound actor.json")
    detail.add_argument("material", type=Path, help="Existing lighting NPZ")
    detail.add_argument("--targets", type=Path, required=True, help="Matted RGB in bundle order")
    detail.add_argument("--originals", type=Path, required=True, help="Native RGB in bundle order")
    detail.add_argument("--out", type=Path, required=True, help="New lighting NPZ")
    detail.add_argument("--olat", type=Path, help="Registered light sweep or transferred reflectance")
    detail.add_argument("--epochs", type=int, default=5)
    detail.add_argument("--cache-views", type=int, default=0)
    detail.add_argument("--seed", type=int, default=0)
    detail.add_argument("--site-moment", action="store_true",
                        help="Fit a bounded incident and outgoing response per tissue splat")

    finish = sub.add_parser(
        "neutral-finish", help="Measure upper lids and ears or separate fibre reflectance after fitting"
    )
    finish.add_argument("bundle", type=Path)
    finish.add_argument("actor", type=Path, help="Bound actor.json")
    finish.add_argument("material", type=Path, help="Existing lighting NPZ")
    finish.add_argument("--targets", type=Path, required=True, help="Matted RGB in bundle order")
    finish.add_argument("--originals", type=Path, required=True, help="Native RGB in bundle order")
    finish.add_argument("--out", type=Path, required=True, help="New lighting NPZ")
    finish.add_argument(
        "--lid-fold", action="store_true",
        help="Spread same-side dry tissue over newly exposed upper-lid area",
    )

    finish.add_argument(
        "--measure-fold", action="store_true",
        help="Estimate the dry upper lids from visible tissue in registered training cameras",
    )
    finish.add_argument(
        "--measure-ears", action="store_true",
        help="Re-estimate ear reflectance using visible rays from the calibrated training cameras",
    )
    finish.add_argument(
        "--isolate-fibers", action="store_true",
        help="Limit tissue contamination of dark fibres near ears and neck on paired training views",
    )

    extinction = sub.add_parser(
        "neutral-extinction", help="Calibrate camera coverage on a fitted hair volume"
    )
    extinction.add_argument("bundle", type=Path)
    extinction.add_argument("actor", type=Path, help="Bound actor.json")
    extinction.add_argument("material", type=Path, help="Existing lighting NPZ")
    extinction.add_argument("--targets", type=Path, required=True, help="Matted RGB in bundle order")
    extinction.add_argument("--originals", type=Path, required=True, help="Native RGB in bundle order")
    extinction.add_argument("--out", type=Path, required=True, help="New lighting NPZ")

    fiber_arguments(
        sub.add_parser("neutral-fibers", help="Fit hair reflectance profiles on a dense neutral sweep")
    )

    deliver = sub.add_parser(
        "neutral-export", help="Check and export a bound neutral with intrinsic material"
    )
    deliver.add_argument("actor", type=Path)
    deliver.add_argument("material", type=Path)
    deliver.add_argument("--out", type=Path, required=True, help="New GLB file")
    deliver.add_argument("--ply", action="store_true", help="Also write unlit 3DGS PLY")

    photo = sub.add_parser(
        "neutral-render", help="Render the fitted studio or a new physical lamp"
    )
    photo.add_argument("actor", type=Path)
    photo.add_argument("material", type=Path)
    photo.add_argument("--out", type=Path, required=True, help="New PNG or linear NPZ")
    photo.add_argument("--fiber-profiles", type=Path, help="Optional fitted hair reflectance NPZ")
    photo.add_argument("--yaw", type=float, default=0.0)
    photo.add_argument("--pitch", type=float, default=0.0)
    photo.add_argument("--size", type=int, default=800)
    photo.add_argument("--gaze", type=float, nargs=2, metavar=("YAW", "PITCH"))
    photo.add_argument("--controls", type=Path, help="Named OpenXR weights as JSON")
    lights = photo.add_mutually_exclusive_group()
    lights.add_argument("--take", type=int, help="Studio index, default 0")
    lights.add_argument("--toward", type=float, nargs=3, help="One lamp, in capture axes")
    photo.add_argument("--power", type=float, nargs=3, help="Irradiance on a facing surface")
    photo.add_argument("--radius", type=float, help="Lamp radius in radians, or mm if near")
    photo.add_argument("--distance", type=float, help="Distance in mm for a near lamp")
    photo.add_argument("--samples", type=int, help="Points on the lamp disk")
    photo.add_argument(
        "--shadow-rays", type=int, default=0, help="Solid rays per lamp sample, 0 uses a shadow map"
    )
    photo.add_argument("--backing", type=float, nargs=3, help="Linear RGB backdrop for PNG")


def execute(args: argparse.Namespace):
    """Only the explicit legacy-surface command can dispatch these operations."""
    if args.op != "legacy-surface":
        raise ValueError("Legacy surface reproduction requires legacy-surface")
    op = args.legacy_op
    options = {k: v for k, v in vars(args).items() if k not in ("op", "legacy_op")}
    if op == "neutral-optics":
        from .intrinsics import fit_neutral_optics

        return fit_neutral_optics(**options)
    if op == "neutral-fit":
        from .intrinsics import fit_neutral

        return fit_neutral(**options)
    if op == "neutral-detail":
        from .intrinsics import fit_neutral_detail

        return fit_neutral_detail(**options)
    if op == "neutral-finish":
        from .intrinsics import finish_neutral

        return finish_neutral(**options)
    if op == "neutral-fibers":
        from .fiber_profiles import fit_neutral_fibers

        return fit_neutral_fibers(**options)
    if op == "neutral-extinction":
        from .extinction import fit_neutral_extinction

        return fit_neutral_extinction(**options)
    if op == "neutral-export":
        from .delivery import export_neutral

        return export_neutral(args.actor, args.material, out=args.out, ply=args.ply)
    if op == "neutral-render":
        from .intrinsics import render_neutral

        return render_neutral(**options)
    if op == "from-bundle":
        from .from_bundle import from_bundle

        return from_bundle(**options)
    raise ValueError(f"Unknown legacy surface command: {op!r}")

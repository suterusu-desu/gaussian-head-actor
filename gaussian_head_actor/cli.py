"""Standalone end-to-end command-line interface for gaussian-head."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import manifest


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `gaussian-head` CLI argument parser."""
    from .raw.fiber_profiles import add_arguments as fiber_arguments

    app = argparse.ArgumentParser(
        prog="gaussian-head-actor",
        description="End-to-end volumetric 3D Gaussian head pipeline built on anatomical google/GNM v4.",
    )
    sub = app.add_subparsers(dest="op", required=True)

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

    reg = sub.add_parser(
        "exterior-evidence", help="Estimate a neutral registration proposal for the fitter"
    )
    reg.add_argument("bundle", type=Path)
    reg.add_argument("actor", type=Path, help="Bound actor.json")
    reg.add_argument("--targets", required=True, type=Path, help="Matted RGB views in bundle order")
    reg.add_argument("--originals", required=True, type=Path, help="Native views on a neutral plate")
    reg.add_argument("--out", required=True, type=Path, help="New NPZ evidence file")
    reg.add_argument("--epochs", type=int, default=8)
    reg.add_argument("--seed", type=int, default=0)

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

    p_doc = sub.add_parser(
        "doctor",
        help="Check Python, PyTorch/CUDA, gsplat, google/GNM v4 cache, PySide6, and ffmpeg",
    )
    p_doc.add_argument("--project", type=Path, help="Optional private project directory or manifest")

    p_init = sub.add_parser(
        "init", help="Create a private gaussian_head.json project directory outside Git"
    )
    p_init.add_argument("project", type=Path, help="Private project folder")
    p_init.add_argument("--name", help="Human-readable project title (stored only in private manifest)")
    p_init.add_argument("--gnm-model", help="Optional local path to google/GNM v4 gnm_head.npz")
    p_init.add_argument(
        "--mode",
        choices=("native", "external-stage"),
        default="native",
        help="native (default) or external-stage adapter for existing private bundles",
    )

    p_syn = sub.add_parser(
        "init-synthetic",
        help="Create a tiny runnable synthetic project + capture dataset to test the full pipeline",
    )
    p_syn.add_argument("project", type=Path, help="Output folder outside Git")
    p_syn.add_argument("--resolution", type=int, default=32, help="Synthetic frame resolution (default 32)")

    p_fit = sub.add_parser(
        "fit",
        help="Fit google/GNM v4 expressions & eye gaze tracks to a capture dataset",
    )
    p_fit.add_argument("project", type=Path, help="Private project folder or gaussian_head.json")
    p_fit.add_argument("--capture", type=Path, required=True, help="Capture dataset directory")
    p_fit.add_argument(
        "--backend", choices=("auto", "torch", "gnm-v4"), default="auto",
        help="Auto uses GNM Prediction on real captures and Torch on synthetic fixtures",
    )
    p_fit.add_argument("--steps", type=int, help="Optimizer steps (GNM Prediction 650, Torch 120)")
    p_fit.add_argument("--landmark-workers", type=int, default=1, help="CPU processes for dense GLR inference")
    p_fit.add_argument(
        "--landmark-preset",
        choices=("VIT_LARGE", "EDGE_XXS"),
        default="VIT_LARGE",
        help="Official GLR-v4 landmark model preset (for --backend gnm-v4)",
    )
    p_fit.add_argument(
        "--refinement-steps",
        type=int,
        default=1,
        help="Iterative ROI refinement passes for GLR-v4 DenseLandmarksProcessor",
    )
    p_fit.add_argument(
        "--accelerator",
        choices=("cpu", "gpu"),
        default=None,
        help="Optional LiteRT accelerator for official GLR-v4/GMR-v4 inference (cpu or gpu)",
    )
    p_fit.add_argument(
        "--calibrated-cameras",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use calibrated capture cameras (disable for uncalibrated monocular video + PnP)",
    )
    p_fit.add_argument(
        "--temporal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable temporal velocity/acceleration losses & ChunkSampler for sequences",
    )
    p_fit.add_argument("--subject-basis", type=Path, help="Optional existing capture-mm subject_basis.npz")
    p_fit.add_argument("--device", default="cpu")

    p_tc = sub.add_parser(
        "train-canonical",
        help="Stage 1: train canonical volumetric 3DGS head with adjoint-visibility subdivision",
    )
    p_tc.add_argument("project", type=Path, help="Private project folder or gaussian_head.json")
    p_tc.add_argument("--capture", type=Path, required=True, help="Capture dataset directory")
    p_tc.add_argument("--subject-basis", type=Path, help="Optional fitted subject_basis.npz")
    p_tc.add_argument("--name", default="canonical", help="Checkpoint key registered in gaussian_head.json")
    p_tc.add_argument("--epochs", type=int, default=8)
    p_tc.add_argument("--splats-per-tri", type=int, default=2)
    p_tc.add_argument("--subdivide-at", type=int, default=None)
    p_tc.add_argument("--max-splits", type=int, default=50000)
    p_tc.add_argument("--device", default="auto")

    p_tr = sub.add_parser(
        "train-response",
        help="Stage 2: train articulated 4-region expression response + corneal lens + strain/finish",
    )
    p_tr.add_argument("project", type=Path, help="Private project folder or gaussian_head.json")
    p_tr.add_argument("--capture", type=Path, required=True, help="Capture dataset directory")
    p_tr.add_argument("--canonical", type=Path, required=True, help="Stage 1 canonical .pt checkpoint")
    p_tr.add_argument("--name", default="response", help="Checkpoint key registered in gaussian_head.json")
    p_tr.add_argument("--steps", type=int, default=200)
    p_tr.add_argument("--with-cornea", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--with-finish", action="store_true")
    p_tr.add_argument("--with-strain", action="store_true")
    p_tr.add_argument("--device", default="auto")

    p_cal = sub.add_parser(
        "calibrate-controls",
        help="Build calibrated frame-independent semantic controls (actions.npz) with subspace shielding",
    )
    p_cal.add_argument("project", type=Path, help="Private project folder or gaussian_head.json")
    p_cal.add_argument("--fits", type=Path, required=True, help="Fitted gnm_v4_fits.npz archive")
    p_cal.add_argument("--capture", type=Path, help="Optional capture directory (for rig/OpenXR metadata)")

    p_insp = sub.add_parser(
        "inspect", help="Validate gaussian_head.json and verify declared checkpoints"
    )
    p_insp.add_argument("project", type=Path, help="Private project folder or gaussian_head.json")

    p_ver = sub.add_parser(
        "verify",
        help="Check the whole head for unwanted motion and optionally render it from several angles",
    )
    p_ver.add_argument("project", type=Path, help="Private project folder or gaussian_head.json")
    p_ver.add_argument("--checkpoint", help="Declared checkpoint name to verify")
    p_ver.add_argument("--out", type=Path, help="Optional directory for verify_receipt.json")
    p_ver.add_argument("--render", action="store_true", help="Render uncropped 0/-30/+30 deg 6x diff plates")
    p_ver.add_argument("--resolution", type=int, default=256)
    p_ver.add_argument("--device", default="auto")

    p_stu = sub.add_parser(
        "studio",
        help="Launch the live Qt6 studio viewer (native GPU/CPU or external-stage)",
    )
    p_stu.add_argument("project", type=Path, help="Private project folder or gaussian_head.json")
    p_stu.add_argument("--checkpoint", help="Checkpoint name or relative path to load")
    p_stu.add_argument("--controls", help="Optional relative path or name of calibrated controls")
    p_stu.add_argument("--size", type=int, default=512, help="Native studio render resolution")
    p_stu.add_argument("--test", action="store_true", help="Run non-interactive headless smoke test")
    p_stu.add_argument(
        "--no-lease",
        action="store_true",
        help="Skip configured leased_runner wrapper for external-stage mode",
    )
    p_stu.add_argument(
        "--extra",
        nargs="*",
        default=[],
        help="Additional arguments forwarded to external-stage studio",
    )

    replay = sub.add_parser("volumetric-replay", help="Reconstruct every registered capture frame at native resolution")
    replay.add_argument("config", type=Path)
    replay.add_argument("capture", type=Path)
    replay.add_argument("--out", required=True, type=Path)
    replay.add_argument("--intermediate", type=Path, help="Evaluate a raw response or refined checkpoint on this rest field")
    replay.add_argument("--reference", type=Path, help="Lossless RGB .npy in the same capture order")
    replay.add_argument("--tolerance", type=int, default=0, help="Maximum permitted RGB code difference")
    replay.add_argument("--eager", action="store_true", help="Disable CUDA Graph and accelerated deformation")

    ui = sub.add_parser("volumetric-studio", help="Open the full volumetric viewer")
    ui.add_argument("config", type=Path)
    ui.add_argument("--tracks", type=Path)
    ui.add_argument("--out", type=Path)
    ui.add_argument("--size", type=int, default=960)
    ui.add_argument("--test", action="store_true")
    ui.add_argument("--whole-head", action="store_true", help="Inspect all splats at one wide lens without portrait falloff")
    ui.add_argument("--live", action=argparse.BooleanOptionalAction, default=True)
    ui.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True)

    p_vr = sub.add_parser(
        "volumetric-render",
        help="Render a pose or preset directly with the native VolumetricStage runtime",
    )
    p_vr.add_argument("config", type=Path, help="External runtime configuration JSON (outside Git)")
    p_vr.add_argument("--out", type=Path, required=True, help="Output PNG path")
    p_vr.add_argument("--preset", default="rest", help="Named pose case (e.g. rest, blink, grin, open, pucker)")
    p_vr.add_argument("--yaw", type=float, default=0.0)
    p_vr.add_argument("--pitch", type=float, default=0.0)
    p_vr.add_argument("--zoom", type=float, default=1.0)
    p_vr.add_argument("--resolution", type=int, default=800)
    p_vr.add_argument("--base", type=int, default=3, help="Portrait presentation base (0..3)")
    p_vr.add_argument("--accelerate", action=argparse.BooleanOptionalAction, default=True)
    p_vr.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True)
    p_vr.add_argument("--device", default="cuda")

    p_vv = sub.add_parser(
        "volumetric-verify",
        help="Run unmasked all-visible-Gaussian blink & hairline band verification on VolumetricStage",
    )
    p_vv.add_argument("config", type=Path, help="External runtime configuration JSON (outside Git)")
    p_vv.add_argument("--out", type=Path, help="Optional output directory for JSON report and PNG plates")
    p_vv.add_argument("--resolution", type=int, default=1152, help="Full-head audit canvas (default 1152)")
    p_vv.add_argument("--device", default="cuda")

    sub.add_parser(
        "volumetric-stages",
        help="Print the 10-stage volumetric training pipeline registry",
    )

    p_eb = sub.add_parser(
        "export-bundle",
        help="Export neutral cameras, free-space splats, and optional frames as a gaussian-capture splat-bundle",
    )
    p_eb.add_argument("run", type=Path, help="Raw reconstruction run directory")
    p_eb.add_argument("--out", type=Path, required=True, help="Output splat-bundle directory")
    p_eb.add_argument("--scene", type=Path, help="Override capture/scene.npz path")
    p_eb.add_argument("--cloud", type=Path, help="Override field/cloud.npz path")
    p_eb.add_argument("--neutral", type=Path, help="Override capture/neutral.npy path")
    p_eb.add_argument("--resolution", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    p_eb.add_argument("--save-frames", action="store_true", help="Write calibrated PNG frames into the bundle")
    p_eb.add_argument("--no-ply", action="store_true", help="Skip writing splat.ply alongside splat.npz")
    return app


def _register_checkpoint(mpath: Path, key: str, ckpt_path: Path, *, set_default: bool = True) -> None:
    root = mpath.parent.resolve()
    data = json.loads(mpath.read_text(encoding="utf-8-sig"))
    rel = ckpt_path.resolve().relative_to(root).as_posix()
    data.setdefault("checkpoints", {})[key] = {
        "path": rel,
        "sha256": manifest.sha256_file(ckpt_path),
    }
    if set_default:
        data["default_checkpoint"] = key
    mpath.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def execute(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a parsed `gaussian-head` command and return a JSON-serializable report."""
    op = args.op
    if op == "neutral-optics":
        from .raw.intrinsics import fit_neutral_optics

        return fit_neutral_optics(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "neutral-fit":
        from .raw.intrinsics import fit_neutral

        return fit_neutral(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "neutral-detail":
        from .raw.intrinsics import fit_neutral_detail

        return fit_neutral_detail(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "neutral-finish":
        from .raw.intrinsics import finish_neutral

        return finish_neutral(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "neutral-fibers":
        from .raw.fiber_profiles import fit_neutral_fibers

        return fit_neutral_fibers(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "neutral-extinction":
        from .raw.extinction import fit_neutral_extinction

        return fit_neutral_extinction(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "neutral-export":
        from .volumetric.relight.delivery import export_neutral

        return export_neutral(args.actor, args.material, out=args.out, ply=args.ply)
    if op == "neutral-render":
        from .raw.intrinsics import render_neutral

        return render_neutral(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "exterior-evidence":
        from .raw.exterior import exterior_evidence

        return exterior_evidence(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "from-bundle":
        from .raw.from_bundle import from_bundle

        return from_bundle(**{k: v for k, v in vars(args).items() if k != "op"})
    if op == "doctor":
        return manifest.doctor(project=args.project)
    if op == "init":
        return manifest.init_project(
            args.project,
            name=args.name,
            gnm_model=args.gnm_model,
            mode=args.mode,
        )
    if op == "init-synthetic":
        from . import dataset

        info = manifest.init_project(args.project, name="Synthetic Head Study")
        cap = dataset.create_synthetic_capture(
            Path(info["root"]) / "data" / "capture", resolution=args.resolution
        )
        return {**info, "capture": cap}
    if op == "fit":
        from . import fit

        root, _, data = manifest.load_manifest(args.project)
        gnm_model = Path(data["rig"]["gnm_model"]) if data.get("rig", {}).get("gnm_model") else None
        return fit.fit_capture(
            args.capture,
            gnm_model=gnm_model,
            subject_basis=args.subject_basis,
            backend=args.backend,
            steps=args.steps,
            landmark_preset=args.landmark_preset,
            landmark_workers=args.landmark_workers,
            refinement_steps=args.refinement_steps,
            accelerator=args.accelerator,
            calibrated_cameras=args.calibrated_cameras,
            temporal=args.temporal,
            device=args.device,
        )
    if op == "train-canonical":
        from . import train

        root, mpath, data = manifest.load_manifest(args.project)
        gnm_model = Path(data["rig"]["gnm_model"]) if data.get("rig", {}).get("gnm_model") else None
        out_ckpt = root / "checkpoints" / f"{args.name}.pt"
        res = train.train_canonical(
            args.capture,
            out_ckpt,
            gnm_model=gnm_model,
            subject_basis=args.subject_basis,
            epochs=args.epochs,
            splats_per_tri=args.splats_per_tri,
            subdivide_at_epoch=args.subdivide_at,
            max_splits=args.max_splits,
            device=args.device,
        )
        _register_checkpoint(mpath, args.name, out_ckpt, set_default=True)
        return res
    if op == "train-response":
        from . import train

        root, mpath, _ = manifest.load_manifest(args.project)
        out_ckpt = root / "checkpoints" / f"{args.name}.pt"
        res = train.train_response(
            args.capture,
            args.canonical,
            out_ckpt,
            steps=args.steps,
            with_cornea=args.with_cornea,
            with_finish=args.with_finish,
            with_strain=args.with_strain,
            device=args.device,
        )
        _register_checkpoint(mpath, args.name, out_ckpt, set_default=True)
        return res
    if op == "calibrate-controls":
        from . import train

        root, mpath, data = manifest.load_manifest(args.project)
        out_ctrl = root / "controls" / "actions.npz"
        gnm_model = Path(data["rig"]["gnm_model"]) if data.get("rig", {}).get("gnm_model") else None
        res = train.calibrate_controls(
            args.fits, out_ctrl, gnm_model=gnm_model, capture_dir=args.capture
        )
        doc = json.loads(mpath.read_text(encoding="utf-8-sig"))
        doc["controls"] = out_ctrl.relative_to(root).as_posix()
        mpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return res
    if op == "inspect":
        return manifest.inspect_project(args.project)
    if op == "verify":
        from . import verify

        return verify.verify_project(
            args.project,
            checkpoint=args.checkpoint,
            out_dir=args.out,
            render=args.render,
            resolution=args.resolution,
            device=args.device,
        )
    if op == "studio":
        from . import studio

        extra = list(args.extra or [])
        if extra and extra[0] == "--":
            extra = extra[1:]
        return studio.launch_studio(
            args.project,
            checkpoint=args.checkpoint,
            controls=args.controls,
            size=args.size,
            test=args.test,
            no_lease=args.no_lease,
            extra_args=extra or None,
        )
    if op == "volumetric-replay":
        from .volumetric.replay import replay

        return replay(args.config, args.capture, args.out, reference=args.reference,
                      tolerance=args.tolerance, eager=args.eager, intermediate=args.intermediate)
    if op == "volumetric-studio":
        from .volumetric.studio import launch

        code = launch(args.config, tracks=args.tracks, size=args.size, out=args.out, test=args.test,
                      accelerate=args.live, reuse=args.live and args.reuse, whole_head=args.whole_head)
        if code:
            raise RuntimeError(f"Studio exited with status {code}")
        return {"status": "closed", "test": args.test}
    if op == "volumetric-render":
        from .volumetric import VolumetricStage, cases, save_png

        pose_map = cases()
        if args.preset not in pose_map:
            raise KeyError(f"Unknown preset {args.preset!r}; choose from {sorted(pose_map)}")
        stage = VolumetricStage(
            args.config,
            graph=True,
            fade=(args.base > 0),
            integrate=True,
            base=args.base,
            torso="unified",
            accelerate=args.accelerate,
            reuse=(args.accelerate and args.reuse),
            device=args.device,
            verbose=False,
        )
        q = dict(pose_map[args.preset], yaw=args.yaw, pitch=args.pitch, zoom=args.zoom)
        img = stage.picture(q, n=args.resolution)
        save_png(args.out, img)
        return {
            "output": str(args.out.resolve()),
            "preset": args.preset,
            "resolution": args.resolution,
            "gaussians": len(stage.A.x),
        }
    if op == "volumetric-verify":
        from .volumetric import VolumetricStage
        from .volumetric.parity import fixed_blink_audit

        stage = VolumetricStage(args.config, device=args.device, verbose=False)
        return fixed_blink_audit(stage, args.out, res=args.resolution)
    if op == "volumetric-stages":
        from .volumetric.train import PIPELINE_STAGES

        return {"stages": [{"id": k, "description": desc} for k, desc in PIPELINE_STAGES]}
    if op == "export-bundle":
        from .bundle_export import export_splat_bundle

        return export_splat_bundle(
            args.run,
            args.out,
            scene=args.scene,
            cloud=args.cloud,
            neutral=args.neutral,
            resolution=tuple(args.resolution) if args.resolution is not None else None,
            save_frames=args.save_frames,
            export_ply=not args.no_ply,
        )
    raise ValueError(f"Unknown gaussian-head operation: {op!r}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point returning exit code 2 when fail-closed verification fails."""
    args = build_parser().parse_args(argv)
    try:
        result = execute(args)
        if result is not None:
            print(json.dumps(result, indent=2, ensure_ascii=True))
        if args.op in ("verify", "volumetric-verify") and not result.get("passed", False):
            sys.exit(2)
        if args.op == "volumetric-replay" and result.get("passed") is False:
            sys.exit(2)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
"""Photometric fitting and replay on an existing registered volume."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from gaussian_capture.bundle import read_bundle

from ..volumetric.relight.archive import save_fit
from ..volumetric.relight.inverse import Inversion, Schedule
from ..volumetric.relight.photographs import Photographs
from ..volumetric.relight.physical import LitActor
from ..volumetric.relight.surface import BoundSurface


def fit_neutral(
    bundle,
    actor,
    *,
    targets,
    originals,
    out,
    eye_views=156,
    refine_optics=False,
    sclera_views=0,
    olat=None,
    **options,
):
    if Path(out).suffix.lower() != ".npz" or Path(out).exists():
        raise ValueError("Specify a new .npz output file")
    if eye_views < 1:
        raise ValueError("Need positive eye view count")
    if type(sclera_views) is not int or sclera_views < 0:
        raise ValueError("Need nonnegative scleral view count")
    schedule = Schedule(**options)
    capture = read_bundle(bundle)
    surface = BoundSurface.open(actor, capture)
    photos = Photographs(capture, targets, originals, device=surface.device)
    light = {} if olat is None else {"olat": olat}
    fit = Inversion(surface, photos, schedule, **light)

    def step(_, stats):
        print(json.dumps(stats), file=sys.stderr, flush=True)

    material, studio = fit.solve(step)
    report = {
        "schedule": asdict(schedule),
        "views": len(photos.ids),
        "takes": photos.names,
        "source": asdict(fit.key) if fit.key is not None else None,
        "training": fit.stats,
    }
    if olat is not None:
        report["moving_light"] = fit.meter.report
    del fit
    result = LitActor(surface, material, studio)
    report["eyes"] = result.calibrate_eyes(
        photos, views=eye_views, size=schedule.shadow_size, slices=schedule.slices
    )
    if refine_optics or sclera_views:
        from ..volumetric.relight.refine_optics import refine_optics as refine

        options = {} if refine_optics else {"lid_views": 0, "film_views": 0}
        report["optics"] = refine(
            result,
            photos,
            shadow_size=schedule.shadow_size,
            slices=schedule.slices,
            sclera_views=sclera_views,
            **options,
        )
    return save_fit(out, result, metadata=report)


def _resume(bundle, actor, material, targets, originals, out):
    import numpy as np

    from ..volumetric.relight.archive import load_fit

    if Path(out).suffix.lower() != ".npz" or Path(out).exists():
        raise ValueError("Specify a new .npz output file")
    capture = read_bundle(bundle)
    surface = BoundSurface.open(actor, capture)
    result = load_fit(material, surface)
    with np.load(material, allow_pickle=False) as source:
        report = json.loads(str(source["manifest"].item())).get("fit", {})
    if not isinstance(report, dict):
        raise TypeError("Invalid training record")
    photos = Photographs(capture, targets, originals, device=surface.device)
    if "takes" in report and report["takes"] != photos.names:
        raise ValueError("Expected the original training take order")
    return result, photos, report


def _refresh_fold(result, photos, report, *, measure=False):
    """Recompute an active estimate whenever fitted pigments or coverage change."""
    installed = getattr(getattr(result, "lid_fold", None), "strip", None)
    if measure or installed is not None:
        from ..volumetric.relight.dry_lid import calibrate

        strip, report["dry_lid"] = calibrate(result, photos)
        result.enable_lid_fold(strip=strip)


def finish_neutral(
    bundle,
    actor,
    material,
    *,
    targets,
    originals,
    out,
    lid_fold=False,
    measure_fold=False,
    measure_ears=False,
    isolate_fibers=False,
):
    """Make a new archive using the existing train split and unchanged binding."""
    if not (lid_fold or isolate_fibers or measure_fold or measure_ears):
        raise ValueError("Choose --lid-fold, --measure-fold, --measure-ears or --isolate-fibers")
    if lid_fold and measure_fold:
        raise ValueError("Choose one upper lid estimate")
    result, photos, report = _resume(bundle, actor, material, targets, originals, out)
    if result.studio.takes != len(photos.names):
        raise ValueError("Expected the original training take count")
    if lid_fold and getattr(result, "lid_fold", None) is not None:
        raise ValueError("Lid fold already enabled")
    if isolate_fibers:
        from ..volumetric.relight.isolation import isolate

        if "fiber_isolation" in report:
            raise ValueError("Fibre isolation already applied")
        report["fiber_isolation"] = isolate(result, photos)
    if measure_ears:
        from ..volumetric.relight.auricle import measure

        if "ear_measurement" in report:
            raise ValueError("Ear measurement already applied")
        report["ear_measurement"] = measure(result, photos)
    if measure_fold:
        _refresh_fold(result, photos, report, measure=True)
    elif lid_fold:
        result.enable_lid_fold()
    return save_fit(out, result, metadata=report)


def fit_neutral_detail(
    bundle,
    actor,
    material,
    *,
    targets,
    originals,
    out,
    epochs=5,
    seed=0,
    cache_views=0,
    site_moment=False,
    olat=None,
):
    """Refine registered texture while keeping the geometry and light directions fixed."""
    from ..volumetric.relight.detail import Detail

    if epochs < 1 or seed < 0 or cache_views < 0:
        raise ValueError("Invalid detail schedule")
    result, photos, report = _resume(bundle, actor, material, targets, originals, out)
    if len(photos.names) != result.studio.takes:
        raise ValueError("Expected the original training take count")
    history = report.setdefault("texture_passes", [])
    if not isinstance(history, list):
        raise TypeError("Invalid texture training record")
    light = {} if olat is None else {"olat": olat}
    fit = Detail(result, photos, cache_views=cache_views, site_moment=site_moment, **light)

    def progress(epoch, loss):
        print(
            f"Detail epoch {epoch}, objective {loss:.6g}", file=sys.stderr, flush=True
        )

    losses = fit.solve(epochs, seed, progress)
    history.append(
        {
            "views": len(photos.ids),
            "epochs": epochs,
            "seed": seed,
            "site_moment": site_moment,
            "objective": losses,
            **({"moving_light": fit.meter.report} if olat is not None else {}),
        }
    )
    _refresh_fold(result, photos, report)
    return save_fit(out, result, metadata=report)


def fit_neutral_optics(
    bundle,
    actor,
    material,
    *,
    targets,
    originals,
    out,
    lid_views=104,
    lid_epochs=4,
    film_views=66,
    sclera_views=0,
):
    """Reuse a fitted archive, its binding and its calibrated training set."""
    from ..volumetric.relight.refine_optics import refine_optics

    result, photos, report = _resume(bundle, actor, material, targets, originals, out)
    prior = report.get("optics", {})
    if not isinstance(prior, dict):
        raise TypeError("Invalid optical training record")
    updated = refine_optics(
        result,
        photos,
        lid_views=lid_views,
        lid_epochs=lid_epochs,
        film_views=film_views,
        sclera_views=sclera_views,
    )
    report["optics"] = {**prior, **updated}
    _refresh_fold(result, photos, report)
    return save_fit(out, result, metadata=report)


def camera(pose, yaw, pitch, size):
    """Stable orbit of a sphere enclosing the rest field at all orientations."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    if not np.isfinite([yaw, pitch]).all() or size < 32:
        raise ValueError("Invalid camera")
    x = pose.x
    radius = float(((x - pose.center).norm(dim=1) + 3.0 * pose.s.amax(1)).amax())
    reach = 9.0 * radius
    a = Rotation.from_euler("yx", [-yaw, pitch], degrees=True).as_matrix()
    w = x.new_zeros((4, 4))
    w[3, 3] = 1.0
    w[:3, :3] = x.new_tensor(a)
    w[:3, 3] = x.new_tensor([0.0, 0.0, reach]) - w[:3, :3] @ pose.center
    f = 0.47 * size * (reach**2 / radius**2 - 1.0) ** 0.5
    k = x.new_tensor([[f, 0.0, size / 2], [0.0, f, size / 2], [0.0, 0.0, 1.0]])
    return w, k


def _pose(surface, gaze, controls):
    import math

    options = {}
    if gaze is not None:
        if not all(math.isfinite(x) for x in gaze):
            raise ValueError("Invalid gaze direction")
        options["gaze"] = surface.rest.new_tensor(gaze)
    if controls is not None:
        command = json.loads(Path(controls).read_text(encoding="utf-8"))
        names = list(surface.rig.openxr_names)
        if not isinstance(command, dict) or not command.keys() <= set(names):
            raise ValueError("Expected registered control names")
        if any(
            type(x) not in (int, float) or not 0 <= x <= 1 for x in command.values()
        ):
            raise ValueError("Expected control weights in [0,1]")
        options["controls"] = surface.rest.new_tensor(
            [command.get(name, 0.0) for name in names]
        )
    return options


def _lamp(toward, power, radius, distance, samples):
    import math

    from gaussian_capture.relight.light import Lamp

    if toward is None:
        if any(v is not None for v in (power, radius, distance, samples)):
            raise ValueError("Specify --toward when setting lamp options")
        return None
    energy = (3.0, 3.0, 3.0) if power is None else tuple(power)
    spread = 0.0 if radius is None else radius
    count = 1 if samples is None else samples
    if (
        not all(math.isfinite(x) for x in [*toward, *energy, spread])
        or min(energy) < 0
        or spread < 0
        or not any(toward)
        or count < 1
        or distance is not None
        and (not math.isfinite(distance) or distance <= 0)
    ):
        raise ValueError("Invalid lamp")
    return Lamp(tuple(toward), energy, radius=spread, distance=distance, samples=count)


def render_neutral(
    actor,
    material,
    *,
    out,
    yaw,
    pitch,
    size,
    gaze,
    controls,
    take,
    toward,
    power,
    radius,
    distance,
    samples,
    backing,
    fiber_profiles=None,
    shadow_rays=0,
):
    import numpy as np
    import torch
    from PIL import Image

    from ..volumetric.relight.archive import load_fit

    path = Path(out)
    kind = path.suffix.lower()
    if path.exists() or kind not in (".png", ".npz"):
        raise ValueError("Specify a new .png or .npz output")
    if backing is not None and (
        kind != ".png" or not np.isfinite(backing).all() or min(backing) < 0
    ):
        raise ValueError("Use a finite linear backdrop with PNG output")
    lamp = _lamp(toward, power, radius, distance, samples)
    if shadow_rays != 0:
        from gaussian_capture.relight.emitter import DiskVisibility

        if lamp is None:
            raise ValueError("Use --toward with --shadow-rays")
        DiskVisibility(shadow_rays)
    s = BoundSurface.open(actor)
    a = load_fit(material, s)
    if fiber_profiles is not None:
        from ..volumetric.relight.fiber_profiles import FiberProfiles

        a.fiber_profiles = FiberProfiles.load(a, fiber_profiles)
    w, k = camera(a.pose().snapshot.pose, yaw, pitch, size)
    frame = a.pose(**_pose(s, gaze, controls))
    if lamp is None:
        picture = frame.studio(w, k, size, take=0 if take is None else take)
    else:
        picture = frame.light([lamp], shadow_rays=shadow_rays).render(w, k, size)
    if (
        not torch.isfinite(picture.color).all()
        or not torch.isfinite(picture.alpha).all()
    ):
        raise ValueError("Nonfinite image")
    alpha = picture.alpha.cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fp:
        if kind == ".png":
            rgb = picture.bytes() if backing is None else picture.bytes(backing)
            Image.fromarray(rgb).save(fp, format="PNG")
        else:
            np.savez_compressed(
                fp,
                linear=picture.color.cpu().numpy(),
                alpha=alpha,
                W=w.cpu().numpy(),
                K=k.cpu().numpy(),
            )
    return {
        "size": size,
        "binding": s.binding_id,
        "outer_alpha": max(
            float(edge.max())
            for edge in (alpha[:4], alpha[-4:], alpha[:, :4], alpha[:, -4:])
        ),
    }

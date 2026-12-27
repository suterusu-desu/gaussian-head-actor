# SPDX-License-Identifier: MIT
"""Reopen an articulated material against the exact same binding.

Only fitted quantities cross this boundary. No vertices, index arrays, visibility
cache, background, photographic targets or executable objects come from the fit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .coating import Coating
from .optical import OpticalMaterial
from .physical import LitActor
from .radiometry import SoftboxStudio

FORMAT = "gaussian-head-actor.lighting/1"


def binding_id(manifest):
    """Digest the content identities, independent of a move between machines.

    BoundSurface.open checks the assets themselves. This comparison also
    includes vertex groups and the calibrated input behind the binding.
    """
    record = json.loads(Path(manifest).read_text(encoding="utf8"))
    keys = ("schema", "source", "hashes", "vertex_group_hashes")
    canonical = json.dumps(
        {k: record[k] for k in keys}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _header(archive, identity):
    try:
        header = json.loads(str(archive["manifest"].item()))
        if header.get("schema") != FORMAT:
            raise ValueError("Expected a neutral lighting archive")
        if header.get("binding") != identity:
            raise ValueError("Material belongs to another binding")
        if (header.get("fold") == "lid-dorsal/1") != ("lid_strip" in archive):
            raise ValueError("Missing or unexpected dry lid strip")
        if "fold" in header and header["fold"] not in ("lid-area/1", "lid-dorsal/1"):
            raise ValueError("Unsupported lid fold transport")
        count = header["studio"]
        for k, lo, hi in [
            ("takes", 1, 65536),
            ("fixed", 1, 128),
            ("camera", 1, 128),
            ("cells", 16, 8192),
        ]:
            v = count[k]
            if type(v) is not int or not lo <= v <= hi:
                raise ValueError(f"Invalid studio {k}")
        if type(header["conserve"]) is not bool:
            raise ValueError("Missing medium filtering policy")
        i = header["key_index"]
        if i is not None and (
            type(i) is not int or not 0 <= i < count["camera"] + count["fixed"]
        ):
            raise ValueError("Invalid primary light")
        return header
    except (TypeError, KeyError, AttributeError) as error:
        raise ValueError("Invalid lighting manifest") from error


def _arrays(module, prefix):
    result = {}
    for k, p in module.named_parameters():
        if p.dtype != torch.float32 or not torch.isfinite(p).all():
            raise ValueError(f"Invalid physical parameter {k}")
        result[prefix + k] = p.detach().cpu().numpy()
    return result


@torch.no_grad()
def _copy(module, archive, prefix):
    for k, p in module.named_parameters():
        name = prefix + k
        if name not in archive:
            raise ValueError(f"Missing field {name}")
        a = archive[name]
        if a.shape != p.shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid field {name}")
        p.copy_(torch.from_numpy(a))
    module.requires_grad_(False)


def save_fit(path, actor, *, metadata=None):
    """Write an immutable NPZ in the caller's private workspace."""
    l = actor.studio
    header = {
        "schema": FORMAT,
        "binding": actor.surface.binding_id,
        "studio": {
            "takes": l.takes,
            "cells": len(l.grid),
            "fixed": l.fixed,
            "camera": l.camera,
        },
        "key_index": l.key_index,
        "conserve": actor.material.conserve,
        "fit": metadata or {},
    }
    if getattr(actor.material, "site_moment", None) is not None:
        actor.material.check_detail()
        header["detail"] = "rest-moment/1"
    fold = getattr(actor, "lid_fold", None)
    strip = getattr(fold, "strip", None)
    if fold is not None:
        header["fold"] = "lid-area/1" if strip is None else "lid-dorsal/1"
    extinction = getattr(actor, "extinction", None)
    if extinction is not None:
        if extinction.binding != actor.surface.binding_id:
            raise ValueError("Camera extinction belongs to another binding")
        header["extinction"] = "sheet-area/1"
    arrays = {"manifest": np.asarray(json.dumps(header, allow_nan=False))}
    if extinction is not None:
        arrays["camera_extinction"] = extinction.coefficients.cpu().numpy()
    if strip is not None:
        from .dry_lid import checked

        arrays["lid_strip"] = checked(strip).detach().cpu().numpy()
    _header(arrays, actor.surface.binding_id)
    arrays.update(_arrays(actor.material, "surface_"))
    arrays.update(_arrays(l, "light_"))
    # Preserve the exact directions used by the visibility integrator.
    arrays["directions"] = l.grid.detach().cpu().numpy()
    arrays.update(actor.eyes.arrays())
    dst = Path(path)
    if dst.suffix.lower() != ".npz":
        raise ValueError("Expected an .npz output")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as f:
        np.savez_compressed(f, **arrays)
    return header


@torch.no_grad()
def load_fit(path, surface):
    with np.load(path, allow_pickle=False) as archive:
        header = _header(archive, surface.binding_id)
        m = Coating(surface, surface.pose(), conserve=header["conserve"])
        l = SoftboxStudio(**header["studio"], device=surface.device)
        l.key_index = header["key_index"]
        detail = "surface_site_moment" in archive
        if detail or "detail" in header:
            if not detail or header.get("detail") != "rest-moment/1":
                raise ValueError("Missing or unsupported site moment")
            m.enable_detail()
        _copy(m, archive, "surface_")
        if detail:
            m.check_detail()
        _copy(l, archive, "light_")
        grid = torch.as_tensor(archive["directions"], device=surface.device)
        if (
            grid.dtype != l.grid.dtype
            or grid.shape != l.grid.shape
            or not torch.allclose(grid, l.grid, atol=0.0002, rtol=0.0)
        ):
            raise ValueError("Unexpected light integrator")
        l.grid.copy_(grid)
        if (m.log_scale.abs() > 1.0).any() or (m.opacity.abs() > 10.0).any():
            raise ValueError("Unsafe geometry change")
        if (
            ((l.direction.norm(dim=1) - 1).abs() > 0.001).any()
            or (l.energy.abs() > 30.0).any()
            or (l.width.abs() > 30.0).any()
        ):
            raise ValueError("Invalid light configuration")
        eyes = OpticalMaterial.from_arrays(archive, device=surface.device)
        actor = LitActor(surface, m, l, eyes)
        if "lid_strip" in archive:
            from .dry_lid import SHAPE, checked

            values = archive["lid_strip"]
            if values.shape != SHAPE or values.dtype != np.float32:
                raise ValueError("Invalid dry lid strip encoding")
            strip = checked(torch.as_tensor(values, device=surface.device))
            actor.enable_lid_fold(strip=strip)
        elif "fold" in header:
            actor.enable_lid_fold()
        if "extinction" in header or "camera_extinction" in archive:
            from .extinction import CameraExtinction

            if (
                header.get("extinction") != "sheet-area/1"
                or "camera_extinction" not in archive
            ):
                raise ValueError("Missing or unsupported camera extinction")
            raw = archive["camera_extinction"]
            if (
                raw.dtype != np.float32
                or raw.ndim != 2
                or raw.shape[1] != 2
                or len(raw) > len(surface.hair)
            ):
                raise ValueError("Invalid camera extinction table")
            table = torch.as_tensor(raw, device=surface.device)
            actor.extinction = CameraExtinction(surface, table)
        return actor

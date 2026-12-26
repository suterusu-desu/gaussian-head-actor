# SPDX-License-Identifier: MIT
"""Calibrate a separate optical profile for a finished hair volume.

Use a dense registered sweep after freezing the base lighting archive,
including any camera-extinction calibration. Only training views are used.
Compare held-out views and lamp motion before enabling the sidecar.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def add_arguments(parser):
    """Register the same options for standalone and package commands."""
    parser.add_argument("bundle", type=Path)
    parser.add_argument("actor", type=Path, help="Bound actor.json")
    parser.add_argument("material", type=Path, help="Final lighting NPZ")
    parser.add_argument(
        "--targets", required=True, type=Path, help="Matted RGB in bundle order"
    )
    parser.add_argument(
        "--originals", required=True, type=Path, help="Native RGB in bundle order"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="New fiber profile NPZ sidecar"
    )
    parser.add_argument(
        "--width-mm", type=float, default=0.084, help="Intrinsic profile blur in mm"
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=3,
        help="View stride for initial axis estimation only",
    )
    parser.add_argument(
        "--groups",
        type=int,
        default=10,
        help="Interlaced subsets after both full sweeps, 0 to skip",
    )


def fit_neutral_fibers(
    bundle,
    actor,
    material,
    *,
    targets,
    originals,
    out,
    width_mm=0.084,
    stride=3,
    groups=10,
):
    """Keep the binding and coating unchanged and save an opt-in sidecar."""
    from ..volumetric.relight.fiber_fit import calibrate
    from .intrinsics import _resume

    fitted, photos, _ = _resume(bundle, actor, material, targets, originals, out)
    profiles = calibrate(
        fitted, photos, width_mm=width_mm, stride=stride, groups=groups
    )
    profiles.save(out)
    return {
        "profiles": str(out),
        "views": len(photos.ids),
        "active": len(profiles.index),
        "binding": profiles.binding,
        "coating": profiles.signature,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    result = fit_neutral_fibers(**vars(parser.parse_args(argv)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

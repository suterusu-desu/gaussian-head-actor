# SPDX-License-Identifier: MIT
"""Direct motion on the reviewed v4 surface actor.

The registration producer owns the fit and anatomical review. This reader
checks that the arrays, report and plates all describe the admitted bind.
The runtime needs only the subject and the associated native dictionary.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .context import file_sha256

HEAD = "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44"
XR = "92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229"
NAMES = "a25644ac9bc0ef0c6af0119c0ea0e252fa84240a004c3d06079a1370a53c23ca"
TRANSFER = "surface-frame-derivative/1"
BIND = ("subject.npz", "controls.npz", "neutral.npz", "surface.npz")


def _receipt(path, sha):
    if not path.is_file() or file_sha256(path) != sha:
        raise ValueError(f"Missing or stale review record: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_files(folder, hashes, names):
    if set(hashes) != set(names):
        raise ValueError("Incomplete registration or plate set")
    for name in names:
        path = folder / name
        if not path.is_file() or file_sha256(path) != hashes[name]:
            raise ValueError(f"Changed registration or plate: {name}")


CORE = (
    "Neutral",
    "100% Blink",
    "Big Smile",
    "Wide Jaw + Surprise",
    "Angry Scowl",
    "Lip Pucker",
)
CAMERAS = {"0", "32", "-35", "35", "-55", "55"}
PROTECTED = {
    "mouth_sock",
    "upper_teeth_and_gums",
    "lower_teeth_and_gums",
    "tongue",
    "left_eye",
    "right_eye",
    "upper_lip",
    "lower_lip",
    "eye_sockets",
}


def _coverage(report):
    """Reject stale or incomplete receipts even when marked as passed.

    The producer recomputes detailed topology and motion checks. Independently
    require the two drives, two resolutions, protected contact, and closed lids
    through the entire off-axis sweep before consuming the reviewed pair.
    """
    cases = set(report["poses"])
    gaze = report["closed_gaze"]
    bind = report["bind"]
    protected = bind["protected_mm"]
    if (
        not set(CORE) <= cases
        or report["poses"]["100% Blink"] != {"eyes_closed_l": 1.0, "eyes_closed_r": 1.0}
        or set(report["motion"]) != cases
        or not PROTECTED <= set(protected)
        or any(value != 0 for value in protected.values())
        or (bind["pca_rows"], bind["openxr_rows"]) != (383, 68)
        or set(gaze["levels"]) != {"0", "2"}
        or gaze["samples_per_mm"] != 6
        or gaze["grid"]
        != [[a, b] for a in range(-30, 31, 5) for b in (-22, *range(-20, 21, 5), 22)]
    ):
        return False
    for level in ("0", "2"):
        section = gaze["levels"][level]
        if set(report["levels"][level]) != cases or set(section) != {"raw", "runtime"}:
            return False
        for eyes in section.values():
            if set(eyes) != {"left", "right"}:
                return False
            for views in eyes.values():
                if set(views) != CAMERAS or any(
                    len(hits) != len(gaze["grid"])
                    or any(type(hit) is not int or hit != 0 for hit in hits)
                    for hits in views.values()
                ):
                    return False
    return True


def reviewed(head, record):
    """Only a reviewed HEAD/2 can be used for a new surface binding."""
    if (
        record.get("schema") != "gaussian-gnm-fit.head/2"
        or record.get("model") != HEAD
        or record.get("openxr") != XR
        or record.get("units") != "millimeters"
        or record.get("axes") != "opencv_xright_ydown_zforward"
        or record.get("joint_bind") != "gnm"
        or not record.get("reviewed")
    ):
        raise ValueError("Require a reviewed native v4 neutral for a new binding")
    src = _receipt(head / "candidate.json", record["reviewed"])
    if src.get("schema") != "gaussian-gnm-fit.candidate/2" or record != {
        **src,
        "schema": "gaussian-gnm-fit.head/2",
        "reviewed": record["reviewed"],
    }:
        raise ValueError("Registration changed since review")
    _verify_files(head, record["files"], (*BIND, "evidence.npz"))
    folder = head / "qa-rig"
    report = _receipt(folder / "rig.json", record["rig_qa"])
    if (
        report.get("schema") != "gaussian-gnm-fit.rig-review/2"
        or report.get("passed") is not True
        or report.get("failures") != []
        or set(report.get("levels", {})) != {"0", "2"}
        or report.get("files") != {name: record["files"][name] for name in BIND}
    ):
        raise ValueError("Failed or inconsistent native rig review")
    try:
        if not _coverage(report):
            raise ValueError("Incomplete or failed native rig coverage")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Missing native rig coverage") from exc
    sheets = {
        "cage-front": 6,
        "surface-front": 6,
        "surface-left": 6,
        "surface-right": 6,
        "surface-oblique": 2,
    }
    names = [
        f"{stem}-{i}.png"
        for stem, count in sheets.items()
        for i in ("all", *range(count))
    ]
    _verify_files(folder, report["plates"], names)
    skin = record["skin_qa"]
    report = _receipt(head / "qa-skin" / "laplacian.json", skin["report"])
    if (
        skin["passed"] is not True
        or report["passed"] is not True
        or report["plates"] != skin["plates"]
        or file_sha256(head / "skin-reference.npz") != skin["reference"]
    ):
        raise ValueError("Failed or inconsistent skin review")
    _verify_files(
        head / "qa-skin", skin["plates"], ("neutral-clay.png", "surface-clay.png")
    )


def reviewed_pair(subject, controls):
    """A loose subject cannot establish which controls passed its review."""
    subject = Path(subject).resolve()
    folder = subject.parent
    manifest = folder / "head.json"
    if (
        not manifest.is_file()
        or subject.name != "subject.npz"
        or Path(controls).resolve() != folder / "controls.npz"
    ):
        raise ValueError(
            "Use the paired subject and controls in a reviewed head directory"
        )
    record = json.loads(manifest.read_text(encoding="utf-8"))
    reviewed(folder, record)
    return record["reviewed"]


def validate_pair(subject, controls, model_path, rest):
    """Reject mixed or legacy bind files, supplemental motion and rest edits."""
    if (
        file_sha256(model_path) != HEAD
        or set(subject)
        != {
            "v",
            "joints",
            "R",
            "t",
            "identity",
            "transfer",
            "basis",
            "residual",
            "joint_bind",
        }
        or str(subject["transfer"]) != TRANSFER
        or str(subject["joint_bind"]) != "gnm"
        or rest.shape != (17821, 3)
        or not np.array_equal(rest, subject["v"])
        or subject["t"].shape != (3,)
        or subject["residual"].shape != rest.shape
        or subject["R"].shape != (3, 3)
        or subject["identity"].shape != (253,)
        or subject["joints"].shape != (4, 3)
        or subject["basis"].shape != (383, len(rest), 3)
    ):
        raise ValueError("Expected the unchanged registered v4 bind")
    if (
        set(controls) != {"source", "schema", "names", "transfer", "basis_cap"}
        or str(controls["source"]) != XR
        or str(controls["schema"]) != "gaussian-gnm-fit.native-openxr/1"
        or str(controls["transfer"]) != TRANSFER
        or controls["names"].shape != (68,)
        or hashlib.sha256("\n".join(controls["names"]).encode()).hexdigest() != NAMES
        or controls["basis_cap"].shape != (68, len(rest), 3)
    ):
        raise ValueError(
            "Native registered bind requires its original OpenXR dictionary"
        )
    for record, keys in (
        (subject, ("v", "joints", "identity", "R", "t", "basis", "residual")),
        (controls, ("basis_cap",)),
    ):
        for key in keys:
            if not np.isfinite(record[key]).all():
                raise ValueError(f"Nonfinite registered asset: {key}")
    axes = subject["R"]
    scale = np.linalg.norm(axes[0])
    if (
        axes.shape != (3, 3)
        or scale <= 0
        or np.linalg.det(axes) <= 0
        or not np.allclose(axes @ axes.T / scale**2, np.eye(3), atol=1.0e-6, rtol=0)
    ):
        raise ValueError("Expected proper registered similarity")
    return axes / scale


def motion(rest, pca_basis, xr_basis, pca, controls):
    """Exactly one native domain. A zero PCA placeholder is allowed for fields."""
    if pca is not None and (pca.shape != (383,) or not torch.isfinite(pca).all()):
        raise ValueError("Expected 383 finite PCA coefficients")
    if controls is not None:
        if pca is not None and torch.any(pca != 0):
            raise ValueError("Specify native OpenXR or PCA, never both")
        if (
            controls.shape != (68,)
            or not torch.isfinite(controls).all()
            or not torch.all((controls >= 0) & (controls <= 1))
        ):
            raise ValueError("Expected 68 OpenXR values in [0, 1]")
        return rest + (controls @ xr_basis).view_as(rest)
    if pca is None:
        raise ValueError("Missing motion")
    return rest + (pca @ pca_basis).view_as(rest)


def blink_sample(rig, phase, *, rest=None):
    """Use the actual loaded rig to measure changing lid area."""
    if getattr(rig, "native", False):
        if rest is not None and not torch.equal(rest, rig.V_rest):
            raise ValueError("Lid sampling requires the registered neutral")
        return rig.forward(None, openxr_68=rig.openxr_eye_close_mask * phase)[0]
    x = rig.V_rest if rest is None else rest
    return rig.closure.pose(x, x.new_zeros(x.shape), x.new_full((2,), phase))

# SPDX-License-Identifier: MIT
"""The actor takes two independent native dictionaries, with one local FK pass."""

import json

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric import native
from gaussian_head_actor.volumetric.base_rig import OfficialGNMRig, upper_basis
from gaussian_head_actor.volumetric.context import file_sha256


def toy():
    class Toy:
        forward = OfficialGNMRig.forward
        openxr_to_expr = OfficialGNMRig.openxr_to_expr

    r = Toy()
    r.native = True
    r.closure = r.contact = r.openxr_W = None
    r.device = torch.device("cpu")
    r.V_rest = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )
    r.J_rest = torch.zeros((4, 3))
    r.parents = (-1, 0, 1, 1)
    r.W_lbs = torch.eye(4)
    r.B_exp = torch.zeros((383, 12))
    r.B_exp[-1, 2] = 1.0
    r.openxr_basis_cap = torch.zeros((68, 12))
    r.openxr_basis_cap[0, 1] = 1.0
    r.openxr_basis_cap[1, 4] = 1.0
    r.openxr_basis_cap[12, 11] = 2.0
    r.openxr_eye_close_mask = torch.zeros(68)
    r.openxr_eye_close_mask[:2] = 1
    return r


def test_native_openxr_precedes_lbs_and_never_projects_to_pca():
    rig = toy()
    controls = rig.openxr_eye_close_mask.clone()
    controls[12] = 0.85
    expected = rig.V_rest.clone()
    expected[:2, 1] = 1.0
    expected[3, 2] = 1.7
    for slide in [True, False]:
        actual, *_ = rig.forward(torch.zeros(383), openxr_68=controls, slide_lids=slide)
        assert torch.equal(actual, expected)
    assert torch.equal(native.blink_sample(rig, 0.5)[:2, 1], torch.full((2,), 0.5))
    with pytest.raises(ValueError, match="registered neutral"):
        native.blink_sample(rig, 0.5, rest=rig.V_rest + 1)
    local = torch.zeros(4, 3)
    local[3, 0] = np.pi * 0.5
    posed, *_ = rig.forward(None, joint_rot=local, openxr_68=controls)
    assert torch.equal(posed[:3], expected[:3])
    torch.testing.assert_close(posed[3], torch.tensor([4.0, -1.7, 0.0]))
    with pytest.raises(ValueError, match="directly"):
        rig.openxr_to_expr(controls)
    with pytest.raises(ValueError, match="legacy cage"):
        upper_basis(rig, None)


def test_native_pca_keeps_direct_coefficients_no_expression_clamps():
    rig = toy()
    pca = torch.zeros(383)
    pca[382] = 5.25
    v, *_ = rig.forward(pca)
    assert v[0, 2] == 5.25
    for wrong in [pca[:-1], pca * float("nan")]:
        with pytest.raises(ValueError, match="383"):
            rig.forward(wrong)
    with pytest.raises(ValueError, match="never both"):
        rig.forward(pca, openxr_68=torch.ones(68))
    for x in [
        torch.zeros(67),
        torch.full((68,), 1.01),
        torch.full((68,), float("nan")),
    ]:
        with pytest.raises(ValueError, match="68 OpenXR"):
            rig.forward(None, openxr_68=x)
    with pytest.raises(ValueError, match="Missing"):
        rig.forward(None)


def test_review_must_precede_new_binding(tmp_path):
    with pytest.raises(ValueError, match="reviewed"):
        native.reviewed(tmp_path, {"schema": "gaussian-gnm-fit.head/1"})

    def put(name, data=None):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data) if data else str(name))
        return file_sha256(path)

    hashes = {k: put(k) for k in native.BIND}
    frames = {
        "cage-front": 6,
        "surface-front": 6,
        "surface-left": 6,
        "surface-right": 6,
        "surface-oblique": 2,
    }
    rig_plates = {
        f"{view}-{key}.png": put(f"qa-rig/{view}-{key}.png")
        for view, n in frames.items()
        for key in ("all", *range(n))
    }
    poses = {k: {} for k in native.CORE}
    poses["100% Blink"] = {"eyes_closed_l": 1.0, "eyes_closed_r": 1.0}
    grid = [[a, b] for a in range(-30, 31, 5) for b in (-22, *range(-20, 21, 5), 22)]
    eyes = {
        key: {angle: [0] * len(grid) for angle in native.CAMERAS}
        for key in ("left", "right")
    }
    gaze = {
        "samples_per_mm": 6,
        "grid": grid,
        "levels": {k: {"raw": eyes, "runtime": eyes} for k in ("0", "2")},
    }
    proof = put(
        "qa-rig/rig.json",
        {
            "files": hashes,
            "schema": "gaussian-gnm-fit.rig-review/2",
            "passed": True,
            "failures": [],
            "levels": {"0": poses, "2": poses},
            "poses": poses,
            "motion": poses,
            "closed_gaze": gaze,
            "bind": {
                "pca_rows": 383,
                "openxr_rows": 68,
                "protected_mm": dict.fromkeys(native.PROTECTED, 0.0),
            },
            "plates": rig_plates,
        },
    )
    skin = {
        f"{x}-clay.png": put(f"qa-skin/{x}-clay.png") for x in ("neutral", "surface")
    }
    candidate = {
        "schema": "gaussian-gnm-fit.candidate/2",
        "joint_bind": "gnm",
        "units": "millimeters",
        "axes": "opencv_xright_ydown_zforward",
        "model": native.HEAD,
        "openxr": native.XR,
        "rig_qa": proof,
        "files": {**hashes, "evidence.npz": put("evidence.npz")},
        "skin_qa": {
            "passed": True,
            "plates": skin,
            "reference": put("skin-reference.npz"),
            "report": put("qa-skin/laplacian.json", {"plates": skin, "passed": True}),
        },
    }
    head = {
        **candidate,
        "schema": "gaussian-gnm-fit.head/2",
        "reviewed": put("candidate.json", candidate),
    }
    native.reviewed(tmp_path, head)
    subject = tmp_path / "subject.npz"
    controls = tmp_path / "controls.npz"
    with pytest.raises(ValueError, match="paired"):
        native.reviewed_pair(subject, controls)
    put("head.json", head)
    assert native.reviewed_pair(subject, controls) == head["reviewed"]
    with pytest.raises(ValueError, match="paired"):
        native.reviewed_pair(subject, tmp_path / "other" / "controls.npz")

    payload = json.loads((tmp_path / "qa-rig/rig.json").read_text())
    assert native._coverage(payload)
    for key in ("raw", "runtime"):
        row = payload["closed_gaze"]["levels"]["2"][key]["left"]["-55"]
        row[-1] = 1
        assert not native._coverage(payload)
        row[-1] = 0
    del payload["levels"]["0"]["Angry Scowl"]
    assert not native._coverage(payload)
    with pytest.raises(ValueError, match="changed since review"):
        native.reviewed(tmp_path, {**head, "files": {}})
    put("qa-rig/surface-front-1.png", {"moved": True})
    with pytest.raises(ValueError, match="Changed registration"):
        native.reviewed(tmp_path, head)

# SPDX-License-Identifier: MIT
"""Exercise opt-in fiber calibration independently of the top-level parser."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gaussian_head_actor.legacy import fiber_profiles, intrinsics
from gaussian_head_actor.volumetric.relight import fiber_fit


def _args(out):
    return [
        "capture",
        "actor.json",
        "coating.npz",
        "--targets",
        "matte.npy",
        "--originals",
        "native.npy",
        "--out",
        str(out),
    ]


def test_add_arguments_and_required_sources():
    parser = argparse.ArgumentParser()
    fiber_profiles.add_arguments(parser)
    args = parser.parse_args(_args("profiles.npz"))
    assert args.targets == Path("matte.npy")
    assert args.width_mm == 0.084 and args.stride == 3 and args.groups == 10
    with pytest.raises(SystemExit):
        parser.parse_args(_args("profiles.npz")[:5])


def test_standalone_calibration_uses_the_loaded_material(monkeypatch, capsys, tmp_path):
    output = tmp_path / "profiles.npz"
    actor = SimpleNamespace()
    photos = SimpleNamespace(ids=[0, 3, 8])

    def resume(*args):
        assert args == (
            Path("capture"),
            Path("actor.json"),
            Path("coating.npz"),
            Path("matte.npy"),
            Path("native.npy"),
            output,
        )
        return actor, photos, {}

    def calibrate(material, observations, **kwargs):
        assert material is actor and observations is photos
        assert kwargs == {"width_mm": 0.06, "stride": 1, "groups": 0}
        return SimpleNamespace(
            index=[0, 1],
            binding="b",
            signature="c",
            save=lambda path: path.touch(exist_ok=False),
        )

    monkeypatch.setattr(intrinsics, "_resume", resume)
    monkeypatch.setattr(fiber_fit, "calibrate", calibrate)
    fiber_profiles.main(
        _args(output) + ["--width-mm", "0.06", "--stride", "1", "--groups", "0"]
    )
    assert output.exists() and not hasattr(actor, "fiber_profiles")
    assert json.loads(capsys.readouterr().out) == {
        "profiles": str(output),
        "views": 3,
        "active": 2,
        "binding": "b",
        "coating": "c",
    }


def test_command_refuses_to_overwrite_an_archive(tmp_path):
    archive = tmp_path / "original.npz"
    archive.write_bytes(b"original")
    with pytest.raises(ValueError, match="new"):
        fiber_profiles.main(_args(archive))
    assert archive.read_bytes() == b"original"


def test_package_command_and_render_option(monkeypatch):
    from gaussian_head_actor import cli

    parser = cli.build_parser()
    path = Path("profiles.npz")
    monkeypatch.setattr(fiber_profiles, "fit_neutral_fibers", lambda **kw: kw)
    fit = parser.parse_args(["legacy-surface", "neutral-fibers", *_args(path), "--groups", "3"])
    opts = cli.execute(fit)
    assert opts["groups"] == 3 and opts["out"] == path and "op" not in opts
    monkeypatch.setattr(intrinsics, "render_neutral", lambda **kw: kw)
    base = ["legacy-surface", "neutral-render", "actor.json", "coating.npz", "--out", "picture.png"]
    assert cli.execute(parser.parse_args(base))["fiber_profiles"] is None
    with_fibers = parser.parse_args([*base, "--fiber-profiles", str(path)])
    assert cli.execute(with_fibers)["fiber_profiles"] == path

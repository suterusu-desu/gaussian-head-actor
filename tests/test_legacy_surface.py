# SPDX-License-Identifier: MIT
"""Historical surface/1 reproduction requires an explicit opt-in."""

import argparse
import importlib.util
import subprocess
import sys

import pytest

from gaussian_head_actor import cli
from gaussian_head_actor.legacy import cli as legacy_cli
from gaussian_head_actor.raw import from_bundle, surface_field


@pytest.mark.parametrize(
    "command",
    [
        "from-bundle",
        "neutral-fit",
        "neutral-optics",
        "neutral-detail",
        "neutral-finish",
        "neutral-fibers",
        "neutral-extinction",
        "neutral-export",
        "neutral-render",
    ],
)
def test_historical_commands_require_legacy_surface(command):
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as rejected:
        parser.parse_args([command, "--help"])
    assert rejected.value.code == 2
    with pytest.raises(SystemExit) as accepted:
        parser.parse_args(["legacy-surface", command, "--help"])
    assert accepted.value.code == 0
    with pytest.raises(ValueError, match="legacy-surface"):
        legacy_cli.execute(argparse.Namespace(op=command, legacy_op=command))


def test_raw_binding_keeps_geometry_without_the_historical_seed():
    assert callable(from_bundle.bind)
    assert callable(from_bundle.load_actor)
    assert callable(surface_field.regions)
    assert callable(surface_field.project)
    assert not hasattr(from_bundle, "from_bundle")
    assert not hasattr(surface_field, "sample")
    assert not hasattr(surface_field, "_sample_regions")
    for name in ("optical", "physical", "dry_lid", "lid_fold"):
        assert importlib.util.find_spec(f"gaussian_head_actor.volumetric.relight.{name}") is None
        assert importlib.util.find_spec(f"gaussian_head_actor.legacy.{name}") is not None


def test_registration_and_help_do_not_load_retired_models():
    # Use a fresh interpreter. The reproduction tests import the old models
    # during collection, so inspecting this process would give a false alarm.
    probe = """
import sys
from gaussian_head_actor import cli
from gaussian_head_actor.raw import exterior, from_bundle, surface_field
from gaussian_head_actor.volumetric.relight import auricle, surface

cli.build_parser()
for module in ("surface_field", "from_bundle", "optical", "physical", "dry_lid", "lid_fold"):
    assert "gaussian_head_actor.legacy." + module not in sys.modules, module
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr

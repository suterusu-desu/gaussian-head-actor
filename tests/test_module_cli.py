"""Legacy entry points must support runpy and preserve canonical imports."""

import importlib.util
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "name", ["gaussian_head", "gaussian_head.cli", "gaussian_head.raw"]
)
def test_legacy_module_cli(name):
    result = subprocess.run(
        [sys.executable, "-Werror::RuntimeWarning", "-m", name, "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
    main = name if name.endswith(".cli") else name + ".__main__"
    alias = importlib.util.find_spec(main)
    actual = importlib.util.find_spec("gaussian_head_actor." + main.split(".", 1)[1])
    assert alias.origin == actual.origin
    assert alias.loader.get_source(main) == actual.loader.get_source(actual.name)
    assert alias.loader.get_code(main).co_filename == actual.origin

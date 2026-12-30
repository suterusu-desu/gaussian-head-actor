# SPDX-License-Identifier: MIT
"""The posterior tissue stage must be requested explicitly."""

import pytest

from gaussian_head_actor import cli
from gaussian_head_actor.legacy import from_bundle


@pytest.mark.parametrize("enabled", [False, True])
def test_socket_cli(monkeypatch, enabled):
    parser = cli.build_parser()
    args = ["legacy-surface", "from-bundle", "capture", "head"]
    for option in ("model", "groups", "atlas", "observed", "out"):
        args.extend(["--" + option, "asset"])
    if enabled:
        args.append("--socket-lining")
    monkeypatch.setattr(from_bundle, "from_bundle", lambda **kwargs: kwargs)
    assert cli.execute(parser.parse_args(args))["socket_lining"] is enabled

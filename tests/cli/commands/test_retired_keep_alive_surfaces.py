# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An unknown top-level config key refuses at load time."""

from __future__ import annotations

from pathlib import Path

import pytest
from outcomes import assert_usage_error

from dataprune.cli.app import cli


@pytest.mark.parametrize(
    "argv",
    [
        ["hold", "list"],
        ["hold", "rekey"],
        ["config", "show"],
    ],
)
def test_unknown_top_level_key_refuses_at_load(cli_runner, tmp_path: Path, argv: list[str]) -> None:
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("bogus_section:\n  path: holds.json\n", encoding="utf-8")
    result = cli_runner.invoke(cli, [*argv, "--config", str(cfg)])
    assert_usage_error(result, message="could not be parsed")

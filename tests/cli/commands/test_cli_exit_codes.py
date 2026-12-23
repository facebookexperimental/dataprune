# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exit codes for a missing store, per command.

A missing required store exits 2 for every command that needs the
store to act.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dataprune.cli.app import cli


@pytest.mark.parametrize(
    "args",
    [
        ["checklist", "--store", "missing.db"],
        [
            "reopen",
            "--adapter",
            "duckdb",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "hold over",
            "--store",
            "missing.db",
        ],
        [
            "hold",
            "add",
            "--adapter",
            "duckdb",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "hold",
            "--store",
            "missing.db",
        ],
        [
            "hold",
            "remove",
            "--adapter",
            "duckdb",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "hold over",
            "--store",
            "missing.db",
        ],
        [
            "hold",
            "rekey",
            "--adapter",
            "duckdb",
            "--store",
            "missing.db",
        ],
    ],
)
def test_missing_store_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, args: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 2, result.stdout
    assert "Store not found" in result.stderr

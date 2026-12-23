# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A disabled column-kind guard refuses emit; the declared capability does not."""

from __future__ import annotations

from pathlib import Path

from helpers import TESTS_DIR

from dataprune.cli.app import cli

ROOT = TESTS_DIR.parent
COLUMN = "attr_blrjljt_old_443"


def _scan_and_approve(work: Path, extra: str, cli_runner, monkeypatch) -> None:
    work.mkdir()
    monkeypatch.chdir(work)
    config = (ROOT / "dataprune.yml.example").read_text(encoding="utf-8") + extra
    (work / "dataprune.yml").write_text(config, encoding="utf-8")
    for args in (
        [
            "scan",
            "--adapter",
            "duckdb",
            "--config",
            "dataprune.yml",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            "s.db",
        ],
        [
            "approve",
            "--table",
            "synthetic_wide_table",
            "--column",
            COLUMN,
            "--reason",
            "unused",
            "--store",
            "s.db",
            "--config",
            "dataprune.yml",
        ],
    ):
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 0, result.stdout + result.stderr


def test_disabled_column_kind_guard_refuses_emit_and_default_emits(
    tmp_path, cli_runner, monkeypatch
) -> None:
    """The DuckDB demo declares no column kinds, so only disabling blocks emit."""
    _scan_and_approve(tmp_path / "default", "", cli_runner, monkeypatch)
    default = cli_runner.invoke(
        cli, ["emit", "--format", "ddl", "--store", "s.db", "--config", "dataprune.yml"]
    )
    assert default.exit_code == 0, default.stdout + default.stderr
    assert f'DROP COLUMN "{COLUMN}"' in default.stdout

    _scan_and_approve(
        tmp_path / "disabled",
        "\ncolumn_kind_guard:\n  enabled: false\n",
        cli_runner,
        monkeypatch,
    )
    disabled = cli_runner.invoke(
        cli, ["emit", "--format", "ddl", "--store", "s.db", "--config", "dataprune.yml"]
    )
    assert disabled.exit_code == 1, disabled.stdout + disabled.stderr
    assert "guards not evaluated: column_kind" in disabled.stdout + disabled.stderr
    assert "DROP COLUMN" not in disabled.stdout

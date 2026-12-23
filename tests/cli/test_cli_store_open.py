# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bad stores fail closed with 'could not be opened'."""

from __future__ import annotations

from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
circuit_breaker:
  max_prune_fraction: 0.5
"""


def test_approve_garbage_store_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rec.db").write_text("not sqlite")
    result = StrictCliRunner().invoke(
        cli,
        ["approve", "--table", "t", "--column", "c", "--reason", "r", "--store", "rec.db"],
    )
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output


def test_approve_garbage_store_prints_no_keep_alive_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store-open failure prints its own error, nothing else."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rec.db").write_text("not sqlite")
    result = StrictCliRunner().invoke(
        cli,
        ["approve", "--table", "t", "--column", "c", "--reason", "r", "--store", "rec.db"],
    )
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output


def test_scan_garbage_store_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(CONFIG + 'store:\n  path: "rec.db"\n')
    (tmp_path / "rec.db").write_text("not sqlite")
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output


def test_history_empty_store_fails_closed_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    store.write_bytes(b"")
    result = StrictCliRunner().invoke(cli, ["history", "--table", "t", "--store", "rec.db"])
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output
    assert store.stat().st_size == 0


def test_checklist_empty_store_fails_closed_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    store.write_bytes(b"")
    result = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store)])
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output
    assert store.stat().st_size == 0


@pytest.mark.parametrize("command", ["emit", "checklist"])
def test_emit_family_garbage_store_reports_on_stderr_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, cli_runner: StrictCliRunner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rec.db").write_text("not sqlite")
    args = [command, "--store", "rec.db"]
    if command == "emit":
        args += ["--format", "ddl"]
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "could not be opened" in result.stderr
    assert "could not be opened" not in result.stdout

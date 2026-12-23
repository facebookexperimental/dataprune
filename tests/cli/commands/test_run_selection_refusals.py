# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run-selection refusals print their own line, never the corrupt-record frame.

A selection the caller must fix (an empty store, several tables, an
unknown or older run id, a table with no run) is not a stored record
that failed to load: emit and checklist print its message, which
names the remedy, exactly as the line below.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from outcomes import assert_refused
from store_harness import SqliteStore

from dataprune.cli.app import cli


def _seed(store_path: Path, table: str, run_id: str) -> None:
    seed_run(store_path, make_run_record(["col_a"], table=table, adapter="duckdb", run_id=run_id))


def _empty_store(tmp_path: Path) -> tuple[Path, list[str], str]:
    store_path = tmp_path / "store.db"
    SqliteStore(store_path).close()
    line = f"no recorded runs in {store_path}: run `dataprune scan --store {store_path}` first"
    return store_path, [], line


def _several_tables(tmp_path: Path) -> tuple[Path, list[str], str]:
    store_path = tmp_path / "store.db"
    _seed(store_path, "table_a", "run1")
    _seed(store_path, "table_b", "run2")
    line = (
        "the store holds runs for several tables: table_a, table_b; "
        "pass --table <name> to select one"
    )
    return store_path, [], line


def _unknown_run_id(tmp_path: Path) -> tuple[Path, list[str], str]:
    store_path = tmp_path / "store.db"
    _seed(store_path, "t", "run1")
    line = (
        f"no stored run for run 'nope' for table 't' in {store_path}; "
        "see `dataprune runs list --table t`. Check --run-id and --table."
    )
    return store_path, ["--run-id", "nope"], line


def _table_without_runs(tmp_path: Path) -> tuple[Path, list[str], str]:
    store_path = tmp_path / "store.db"
    _seed(store_path, "t", "run1")
    line = (
        f"no recorded run for table 'missing' in {store_path}: "
        f"run `dataprune scan --store {store_path}` first"
    )
    return store_path, ["--table", "missing"], line


_SELECTIONS = {
    "empty-store": _empty_store,
    "several-tables": _several_tables,
    "unknown-run-id": _unknown_run_id,
    "table-without-runs": _table_without_runs,
}


def _assert_selection_line(result, line: str) -> None:
    assert_refused(result, code=1, message=line)
    assert result.stderr == f"{line}\n"
    assert "could not be loaded" not in result.stderr


@pytest.mark.parametrize("case", sorted(_SELECTIONS))
def test_emit_selection_refusal_prints_its_own_line(tmp_path, monkeypatch, cli_runner, case):
    """Emit prints each selection refusal as its own line."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    store_path, extra, line = _SELECTIONS[case](tmp_path)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path), *extra])
    _assert_selection_line(result, line)


def test_emit_older_run_refusal_prints_its_own_line(tmp_path, monkeypatch, cli_runner):
    """Emit refuses an older --run-id with its remedy, not a re-scan frame."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    store_path = tmp_path / "store.db"
    _seed(store_path, "t", "run1")
    _seed(store_path, "t", "run2")
    result = cli_runner.invoke(
        cli, ["emit", "--format", "ddl", "--store", str(store_path), "--run-id", "run1"]
    )
    _assert_selection_line(
        result,
        "run 'run1' is not the latest run for table 't'; latest run is 'run2'. "
        "Emitting an older run can re-print instructions for columns a later scan kept. "
        "Emit without --run-id to use the latest run.",
    )


@pytest.mark.parametrize("case", sorted(_SELECTIONS))
def test_checklist_selection_refusal_prints_its_own_line(tmp_path, monkeypatch, cli_runner, case):
    """Checklist prints each selection refusal as its own line."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    store_path, extra, line = _SELECTIONS[case](tmp_path)
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path), *extra])
    _assert_selection_line(result, line)

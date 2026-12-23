# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit and checklist select a record from a store holding several runs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.cli.commands._emit_context import RunSelectionError, select_store_run


def _record(table: str, run_id: str, prunable: list[str], kept: list[str] | None = None):
    # A later run with an empty prunable list still sees the table's
    # columns: pass kept=... so the column is not marked absent.
    # Return the object, not to_dict(): the dict drops payload-only
    # fields (kept), and the seeder needs them.
    return make_run_record(prunable, table=table, run_id=run_id, discovered=3, kept=kept or [])


def _seeded_store(tmp_path: Path, records: list) -> Path:
    store_path = tmp_path / "rec.db"
    for rec in records:
        seed_run(store_path, rec)
    return store_path


def _select(store_path: Path, **kwargs):
    store = SqliteStore(store_path)
    try:
        return select_store_run(store, store_path=str(store_path), **kwargs)
    finally:
        store.close()


def test_select_latest_run_for_table(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [
            _record("table_a", "run1", ["col_a1"]),
            _record("table_b", "run1", ["col_b1"]),
            _record("table_a", "run2", ["col_a2"]),
        ],
    )
    rec, _raw, _seq = _select(store_path, table="table_a", run_id=None, require_latest=False)
    assert rec.run_id == "run2"
    assert rec.prunable == ["col_a2"]
    rec, _raw, _seq = _select(store_path, table="table_b", run_id=None, require_latest=False)
    assert rec.run_id == "run1"
    rec, _raw, _seq = _select(store_path, table="table_a", run_id="run1", require_latest=False)
    assert rec.prunable == ["col_a1"]


def test_select_run_id_without_table_selects_its_only_table(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", "run1", ["col_a1"]), _record("table_a", "run2", ["col_a2"])],
    )
    rec, _raw, _seq = _select(store_path, table=None, run_id="run1", require_latest=False)
    assert rec.table == "table_a"
    assert rec.prunable == ["col_a1"]


def test_select_without_table_refuses_multi_table_and_lists_tables(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", "run1", ["col_a1"]), _record("table_b", "run1", ["col_b1"])],
    )
    with pytest.raises(RunSelectionError, match="table_a"):
        _select(store_path, table=None, run_id=None, require_latest=False)
    with pytest.raises(RunSelectionError, match="table_b"):
        _select(store_path, table=None, run_id=None, require_latest=False)


@pytest.mark.parametrize(
    "table, shown",
    [
        (r"x\ny", r"x\ny"),
        ("x\ny", "<TABLE>"),
    ],
)
def test_record_lookup_runs_list_command_distinguishes_backslash_and_newline(
    tmp_path: Path, table: str, shown: str
):
    """The missing-run command prints a backslash and a newline differently.

    A table named with a literal backslash prints once, never
    doubled; one named with a real newline becomes a placeholder.
    The two names never print the same command.
    """
    store_path = _seeded_store(tmp_path, [_record("table_a", "run1", ["col_a1"])])
    with pytest.raises(RunSelectionError) as excinfo:
        _select(store_path, table=table, run_id="bogus1", require_latest=False)
    assert f"dataprune runs list --table '{shown}'" in str(excinfo.value)


@pytest.mark.parametrize(
    "filename",
    [
        r"x\ny.db",
        "x\ny.db",
    ],
)
def test_record_lookup_scan_command_distinguishes_backslash_and_newline_store(
    tmp_path: Path, filename: str
):
    """The no-record scan command prints a backslash and a newline differently.

    A literal backslash prints once, never doubled; a real newline
    stays inside the quoted argument. Splitting recovers the exact
    store path either way.
    """
    import shlex

    store_path = tmp_path / filename
    for rec in [_record("table_a", "run1", ["col_a1"])]:
        seed_run(store_path, rec)
    with pytest.raises(RunSelectionError) as excinfo:
        _select(store_path, table="missing", run_id=None, require_latest=False)
    command = str(excinfo.value).split("`")[1]
    assert "\\\\" not in command
    assert shlex.split(command) == ["dataprune", "scan", "--store", str(store_path)]


def test_select_unknown_table_or_run_names_available(tmp_path: Path):
    store_path = _seeded_store(tmp_path, [_record("table_a", "run1", ["col_a1"])])
    with pytest.raises(RunSelectionError, match="no recorded run for table 'missing'"):
        _select(store_path, table="missing", run_id=None, require_latest=False)
    with pytest.raises(RunSelectionError, match="no stored run for run 'missing'"):
        _select(store_path, table=None, run_id="missing", require_latest=False)


def _approved_store(tmp_path: Path, records: list) -> Path:
    store_path = _seeded_store(tmp_path, records)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "table_a", "col_a1", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "table_a", "col_a1", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def test_emit_table_uses_first_table_record(tmp_path: Path):
    store_path = _approved_store(
        tmp_path,
        [_record("table_a", "run1", ["col_a1"]), _record("table_b", "run1", ["col_b1"])],
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "table_a",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'DROP COLUMN "col_a1"' in result.output
    assert "col_b1" not in result.output


def test_emit_refuses_run_that_is_not_latest_for_its_table(tmp_path: Path, cli_runner):
    store_path = _approved_store(
        tmp_path,
        [_record("table_a", "run1", ["x"]), _record("table_a", "run2", [], kept=["x"])],
    )
    stale = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--run-id", "run1", "--store", str(store_path)],
    )
    assert stale.exit_code != 0
    assert "DROP COLUMN" not in stale.stdout.upper()
    assert "DROP COLUMN" not in stale.stderr.upper()
    assert "run2" in stale.stderr
    latest = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--run-id", "run2", "--store", str(store_path)],
    )
    assert latest.exit_code == 0, latest.stdout + latest.stderr
    assert "DROP COLUMN" not in latest.stdout.upper()
    assert "DROP COLUMN" not in latest.stderr.upper()
    with pytest.raises(RunSelectionError, match="run2"):
        _select(store_path, table="table_a", run_id="run1", require_latest=True)
    rec, _raw, _seq = _select(store_path, table="table_a", run_id="run2", require_latest=True)
    assert rec.run_id == "run2"


def test_emit_stale_run_records_no_emission(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", "run1", ["x"]), _record("table_a", "run2", [], kept=["x"])],
    )
    approving = SqliteStore(store_path)
    try:
        approving.propose("duckdb", "table_a", "x", schema_fingerprint="fp", run_id="run1")
        approving.decide("duckdb", "table_a", "x", actor="u", action="approve", reason="ok")
    finally:
        approving.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--run-id",
            "run1",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    assert "DROP COLUMN" not in result.output.upper()
    from dataprune.core.recommendations import DecisionAction, RecommendationState

    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "table_a", "x")
        assert rec is not None
        assert rec.state == RecommendationState.APPROVED
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_checklist_keeps_run_id_for_older_run(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", "run1", ["x"]), _record("table_a", "run2", [], kept=["x"])],
    )
    shown = StrictCliRunner().invoke(
        cli, ["checklist", "--store", str(store_path), "--run-id", "run1"]
    )
    assert shown.exit_code == 0, shown.output
    assert "x" in shown.output


def test_selection_error_goes_to_stderr_not_stdout(tmp_path: Path, cli_runner):
    store_path = _approved_store(
        tmp_path,
        [_record("table_a", "run1", ["col_a1"]), _record("table_b", "run1", ["col_b1"])],
    )
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    assert "table_a" in result.stderr and "table_b" in result.stderr
    assert "table_a" not in result.stdout and "table_b" not in result.stdout
    assert "DROP COLUMN" not in result.stdout.upper()


def test_checklist_older_run_shows_superseded_banner(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", "run1", ["x"]), _record("table_a", "run2", [], kept=["x"])],
    )
    older = StrictCliRunner().invoke(
        cli, ["checklist", "--store", str(store_path), "--run-id", "run1"]
    )
    assert older.exit_code == 0, older.output
    assert "superseded" in older.output.lower()
    assert "run2" in older.output
    latest = StrictCliRunner().invoke(
        cli, ["checklist", "--store", str(store_path), "--run-id", "run2"]
    )
    assert latest.exit_code == 0, latest.output
    assert "superseded" not in latest.output.lower()
    newest = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert "superseded" not in newest.output.lower()


@pytest.mark.parametrize(
    "sep", ["\n", "\r", "\u2028", "\u2029", "\u0085", "\u0080", "\x1b", "\x0b", "<br>"]
)
def test_checklist_banner_escapes_run_id_separators(tmp_path: Path, sep: str):
    evil = f"run1{sep}DROP TABLE users; --"
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", evil, ["x"]), _record("table_a", "run2", [], kept=["x"])],
    )
    result = StrictCliRunner().invoke(
        cli, ["checklist", "--store", str(store_path), "--run-id", evil]
    )
    assert result.exit_code == 0, result.output
    assert "superseded" in result.output.lower()
    assert evil not in result.output
    assert not any(line.startswith("DROP TABLE") for line in result.output.splitlines()), (
        result.output
    )


def test_checklist_escapes_inline_html(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", "run1", ["x<br>- Decision: PRUNE"])],
    )
    result = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    # Store-backed: prunable without approval renders as withheld bullets.
    assert "- `x<br>- Decision: PRUNE`" in result.output.splitlines()
    prose = re.sub(r"`+[^`\n]*`+", "", result.output)
    assert "<br>" not in prose, result.output


@pytest.mark.parametrize(
    "sep", ["\n", "\r", "\u2028", "\u2029", "\u0085", "\u0080", "\x1b", "\x0b", "<br>"]
)
@pytest.mark.parametrize("field", ["table", "latest"])
def test_checklist_banner_escapes_table_and_latest(tmp_path: Path, sep: str, field: str):
    evil = f"evil{sep}DROP TABLE users; --"
    table, latest = ("table_a", "run2")
    if field == "table":
        table = evil
    else:
        latest = evil
    store_path = _seeded_store(
        tmp_path,
        [_record(table, "run1", ["x"]), _record(table, latest, [], kept=["x"])],
    )
    args = ["checklist", "--store", str(store_path), "--run-id", "run1"]
    if field == "table":
        args += ["--table", evil]
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert "superseded" in result.output.lower()
    assert evil not in result.output
    assert not any(line.startswith("DROP TABLE") for line in result.output.splitlines()), (
        result.output
    )


def test_checklist_code_spans_show_raw_brackets(tmp_path: Path):
    store_path = _seeded_store(
        tmp_path,
        [_record("d<x", "run1", ["a<b", "c`d"])],
    )
    result = StrictCliRunner().invoke(
        cli, ["checklist", "--store", str(store_path), "--table", "d<x"]
    )
    assert result.exit_code == 0, result.output
    # Store-backed: prunable without approval renders as withheld bullets.
    assert "- `a<b`" in result.output.splitlines()
    assert "- ``c`d``" in result.output.splitlines()
    assert "**Table:** d&lt;x" in result.output


def test_checklist_table_selection(tmp_path: Path, cli_runner):
    store_path = _seeded_store(
        tmp_path,
        [_record("table_a", "run1", ["col_a1"]), _record("table_b", "run1", ["col_b1"])],
    )
    shown = cli_runner.invoke(cli, ["checklist", "--store", str(store_path), "--table", "table_b"])
    assert shown.exit_code == 0, shown.stdout + shown.stderr
    assert "col_b1" in shown.stdout
    assert "col_a1" not in shown.stdout
    refused = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert refused.exit_code != 0
    assert "table_a" in refused.stderr and "table_b" in refused.stderr


def test_selection_refusal_is_a_typed_internal_error(tmp_path: Path):
    """A selection miss raises RunSelectionError, an internal error, never ValueError."""
    from dataprune.errors import DataPruneError

    assert issubclass(RunSelectionError, DataPruneError)
    assert not issubclass(RunSelectionError, ValueError)
    store_path = _seeded_store(tmp_path, [_record("table_a", "run1", ["col_a1"])])
    with pytest.raises(RunSelectionError, match="no stored run for run 'bogus'") as excinfo:
        _select(store_path, table="table_a", run_id="bogus", require_latest=False)
    assert type(excinfo.value) is RunSelectionError
    assert "see `dataprune runs list" in str(excinfo.value)

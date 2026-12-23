# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Checklist renders before approval, blockquotes sit below the title,
kept_on_request comments sit before the cleanup-list JSON, and schema-change
approval resets are named everywhere."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

import yaml
from helpers import make_run_record
from store_harness import SqliteStore

from dataprune.adapters import ADAPTER_API_VERSION
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, SourceValue, Unknown
from dataprune.cli import app as cli_mod
from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction


def _seed_run(store_path: Path, *, prunable: list[str], run_id: str = "run1") -> None:
    from helpers import seed_run

    record = make_run_record(
        prunable,
        table="t",
        run_id=run_id,
        needs_review=["d"],
        funnel={"discovered": 3, "final_prunable": 2},
    )
    seed_run(store_path, record)


def _seed_nothing_approved(store_path: Path) -> None:
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "INT", "b": "INT", "d": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={"a": "prune", "b": "prune", "d": "review"},
        )
    finally:
        store.close()


def test_checklist_renders_when_nothing_approved(tmp_path, monkeypatch, cli_runner):
    """Nothing approved yet: the review checklist renders, exit 0."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_nothing_approved(store_path)
    _seed_run(store_path, prunable=["a", "b"])
    out = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert out.stdout.startswith("# Removal Review Checklist")
    assert "Removal Blocked" not in out.stdout
    assert "## Withheld Pending Approval" in out.stdout
    assert "`a`" in out.stdout and "`b`" in out.stdout
    assert "Guard Evidence" in out.stdout


def test_checklist_with_nothing_approved_refuses_newer_observation_run(
    tmp_path, monkeypatch, cli_runner
):
    """No approvals, observations from a run with no run row: checklist refuses.

    The currency check must run over the record's own candidates when
    nothing is approved — otherwise a superseded record would render
    as a normal checklist.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_run(store_path, prunable=["a", "b"], run_id="run_a")
    # Observations from run_b, which has no run row: a newer scan saw
    # the columns after run_a.
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run_b")
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "run_b" in out.stdout + out.stderr


def test_checklist_still_refuses_not_evaluated(tmp_path, monkeypatch, cli_runner):
    """A not-evaluated guard is a real refusal: checklist stays blocked, exit 1."""
    monkeypatch.chdir(tmp_path)
    from helpers import seed_run

    record = make_run_record(
        ["a"], table="t", run_id="run1", not_evaluated=["lineage"], funnel={"discovered": 1}
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    out = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Removal Blocked" in out.stdout


def test_checklist_blockquotes_below_title(tmp_path, monkeypatch, cli_runner):
    """Kept on request blockquotes print below the checklist title, not above it."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    _seed_nothing_approved(store_path)
    _seed_run(store_path, prunable=["a", "b"])
    store = SqliteStore(store_path)
    try:
        store.decide("duckdb", "t", "a", actor="u", action=DecisionAction.KEEP_ALIVE, reason="hold")
    finally:
        store.close()
    out = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert out.stdout.startswith("# Removal Review Checklist")
    held_at = out.stdout.index("> Withheld a:")
    assert held_at > out.stdout.index("# Removal Review Checklist")


def test_cleanup_list_held_comment_before_json(tmp_path, monkeypatch, cli_runner):
    """A cleanup-list kept_on_request comment prints before the JSON, after the fixed lines."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    # Rewrite the record without the review column for this emit.
    record = make_run_record(["a", "h"], table="t", run_id="run1", funnel={"discovered": 2})
    from helpers import seed_run

    # Seed first: seeding re-proposes, so the approval must come after.
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT", "h": "INT"}, schema_fingerprint="fp", run_id="run1"
        )
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "h", actor="u", action=DecisionAction.KEEP_ALIVE, reason="hold")
    finally:
        store.close()
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    lines = out.stdout.splitlines()
    assert lines[0] == "# -*- coding: utf-8 -*-"
    assert lines[1] == "# DataPrune cleanup-list snippet: comment lines, then one JSON document"
    held_at = out.stdout.index("Withheld h:")
    assert held_at < out.stdout.index('"index"')
    assert out.stdout.count("Withheld h:") == 1


class _MiniAdapter:
    """Two-column adapter whose schema grows between scans (fingerprint change)."""

    adapter_api_version = ADAPTER_API_VERSION
    COLUMNS = ["old_unused", "hot_col"]

    def __init__(self, table_name: str = ""):
        self.table_name = table_name

    @classmethod
    def from_options(cls, options: Mapping[str, str], table_name: str = "") -> _MiniAdapter:
        return cls(table_name=table_name)

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=c, kind=Known("native")) for c in _MiniAdapter.COLUMNS]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        counts = {"old_unused": 0, "hot_col": 50, "new_col": 50}
        return [
            ColumnReport(
                name=col.name,
                table=table,
                query_count=Known(counts[col.name]),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("VARCHAR"),
            )
            for col in self.get_all_columns(table)
        ]

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        return Known("team-mini")

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("cleanup-list version not reported")

    def describe(self) -> dict:
        return {"source": "mini", "manifest_path": None, "has_catalog": True}

    def get_schema_warnings(self) -> dict[str, str]:
        return {}


def _mini_config(tmp_path: Path) -> Path:
    path = tmp_path / "dataprune.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "mini"},
                "tables": [{"name": "t"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        )
    )
    return path


def _assert_on_stderr(result, text: str) -> None:
    """Stream reads stay here: the guard only allows them on direct fixture results."""
    assert text in result.stderr, text


def _mini_scan(tmp_path: Path, monkeypatch, cli_runner, config: Path, store_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "mini", _MiniAdapter)
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(config),
            "--no-notify",
            "--store",
            str(store_path),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    exported = cli_runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(tmp_path / "runs.jsonl"),
        ],
    )
    assert exported.exit_code == 0, exported.output
    return scanned


def test_schema_change_reset_named_by_scan_emit_and_checklist(tmp_path, monkeypatch, cli_runner):
    """A schema change that resets an approval is named by scan, emit, and checklist."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    config = _mini_config(tmp_path)
    store_path = tmp_path / "rec.db"
    _MiniAdapter.COLUMNS = ["old_unused", "hot_col"]
    scan1 = _mini_scan(tmp_path, monkeypatch, cli_runner, config, store_path)
    assert scan1.exit_code == 0, scan1.output
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            "old_unused",
            "--reason",
            "ok",
            "--store",
            str(store_path),
        ],
    )
    assert approved.exit_code == 0, approved.output
    _MiniAdapter.COLUMNS = ["old_unused", "hot_col", "new_col"]
    scan2 = _mini_scan(tmp_path, monkeypatch, cli_runner, config, store_path)
    assert scan2.exit_code == 0, scan2.output
    _assert_on_stderr(scan2, "1 approvals were reset by a schema change — re-approve")
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert emitted.exit_code == 1, emitted.output
    assert "1 approvals were reset by a schema change — re-approve" in emitted.stderr
    # The scan record itself has not-evaluated guards (the mini adapter
    # has no lineage/cleanup_list providers), so checklist rightly
    # refuses it. A clean record from a newer run shows the reset
    # banner on the rendered checklist instead. The seeded run needs
    # a fresh id: a second attempt with the scan's run id would not
    # re-apply (the refresh ledger is per key).
    from helpers import seed_run

    seed_run(
        store_path,
        make_run_record(
            ["old_unused"],
            table="t",
            adapter="mini",
            run_id="run_seeded",
            funnel={"discovered": 1},
        ),
    )
    checked = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert checked.exit_code == 0, checked.output
    assert "1 approvals were reset by a schema change — re-approve" in checked.stdout


def _seed_two_runs(store_path: Path) -> None:
    """Store observations for run_a then run_b over the same columns."""
    store = SqliteStore(store_path)
    try:
        for run_id in ("run_a", "run_b"):
            store.record_observation(
                "duckdb",
                "t",
                {"a": "INT", "b": "INT", "d": "INT"},
                schema_fingerprint="fp",
                run_id=run_id,
                verdicts={"a": "prune", "b": "prune", "d": "review"},
            )
    finally:
        store.close()


def test_checklist_explicit_older_run_id_shows_superseded_banner_without_approvals(
    tmp_path, monkeypatch, cli_runner
):
    """Explicit older --run-id: superseded banner shows with nothing approved.

    An explicitly requested older run renders (exit 0) instead of
    refusing, but the superseded banner must still be computed — over
    the record's own candidates when the approval list is empty, or
    the checklist renders with no banner at all.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_two_runs(store_path)
    _seed_run(store_path, prunable=["a", "b"], run_id="run_a")
    _seed_run(store_path, prunable=["a", "b"], run_id="run_b")
    out = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--run-id",
            "run_a",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "superseded by run run_b" in out.stdout

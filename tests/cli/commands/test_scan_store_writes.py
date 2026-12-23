# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan saves to the single SQLite store via the per-step API."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

import dataprune.cli.commands.scan as scan_mod
from dataprune.cli.app import cli
from dataprune.core.models import (
    ColumnMetadata,
    DataSourceFailure,
    EvidenceCard,
    FunnelStage,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import StoredRun


def _scan(args: list[str], *, chdir: Path) -> object:
    import os

    os.chdir(chdir)
    return StrictCliRunner().invoke(cli, ["scan", *args])


def _duckdb_scan(store: Path, *extra: str):
    return _scan(
        [
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(store),
            *extra,
        ],
        chdir=store.parent,
    )


def test_scan_writes_run_evidence_and_recommendations_to_store(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    result = _duckdb_scan(path)
    assert result.exit_code == 0, result.output
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert (stored.evidence_status, stored.proposals_status) == (
            "saved",
            "saved",
        )
        assert stored.record.prunable
        assert store.evidence_for_run(stored) is not None
        assert store.list()
    finally:
        store.close()


def test_scan_recorded_run_carries_candidate_commit(tmp_path: Path, monkeypatch):
    """The scan threads the working-tree commit into the stored run record."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scan_mod, "resolve_candidate_commit", lambda: "deadbeef")
    path = tmp_path / "rec.db"
    result = _duckdb_scan(path)
    assert result.exit_code == 0, result.output
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert stored.record.candidate_commit == "deadbeef"
    finally:
        store.close()


def test_scan_without_any_store_persists_nothing(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli, ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"]
    )
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "dataprune.db").exists()
    assert not list(tmp_path.glob("*.jsonl"))


def test_halted_scan_records_run_and_recommendations(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 4, result.output
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert stored.record.halted is True
        assert (stored.evidence_status, stored.proposals_status) == (
            "saved",
            "saved",
        )
        assert store.list()
    finally:
        store.close()


def test_notify_failure_exits_3_with_notify_error_on_run(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scan_mod, "notify_all", _boom_notify)
    path = tmp_path / "rec.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 3, result.output
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert stored.notify_error is not None
        assert (stored.evidence_status, stored.proposals_status) == (
            "saved",
            "saved",
        )
    finally:
        store.close()


def _boom_notify(*args, **kwargs):
    raise RuntimeError("webhook down")


def _fake_ok(table: str) -> PipelineResult:
    return PipelineResult(
        table=table,
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
        evidence_cards=[
            EvidenceCard(
                column=ColumnMetadata(
                    name="a",
                    table=table,
                    query_count=0,
                    created_date="2020-01-01",
                    data_type="VARCHAR",
                ),
                verdict=Verdict.PRUNE,
                checks=[],
            )
        ],
        prunable=["a"],
        kept=[],
        needs_review=[],
        halted=False,
    )


def _config(tmp_path: Path, tables: list[str]) -> str:
    p = tmp_path / "dataprune.yml"
    p.write_text(
        yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": t} for t in tables]})
    )
    return str(p)


def _patch_run(monkeypatch, behaviour):
    def fake_run(self, table, clock=None):
        out = behaviour(table)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(DataPrunePipeline, "run", fake_run)


def _proposal_columns(path: Path, table: str) -> set[str]:
    store = SqliteStore(path, read_only=True)
    try:
        return {r.column for r in store.list(table=table)}
    finally:
        store.close()


@pytest.mark.parametrize(
    "step",
    ["run", "evidence", "recommendations"],
)
def test_step_failure_exits_1_naming_table_and_step(tmp_path: Path, monkeypatch, step):
    """A failed step means later steps are not attempted; other tables continue."""
    monkeypatch.chdir(tmp_path)
    _patch_run(monkeypatch, lambda t: _fake_ok(t))
    path = tmp_path / "rec.db"

    def _boom(self, rec, *args, **kwargs):
        # record_run takes the record; the later steps take its StoredRun.
        table = rec.record.table if isinstance(rec, StoredRun) else rec.table
        if table == "t2":
            raise RuntimeError("injected step failure")
        return _orig(self, rec, *args, **kwargs)

    from dataprune.services.recommendations import RecommendationService
    from dataprune.services.runs import RunService

    target_cls, target = {
        "run": (RunService, "record_run"),
        "evidence": (RunService, "save_evidence"),
        "recommendations": (RecommendationService, "apply_proposals"),
    }[step]
    _orig = getattr(target_cls, target)
    monkeypatch.setattr(target_cls, target, _boom)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path, ["t1", "t2", "t3"]),
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "t2" in result.output
    assert "scan again" in result.output.lower()
    # Exactly one persistence entry: later steps were not attempted.
    assert result.output.count("not written") == 1
    # The summary names the failed step exactly: recording an
    # evidence failure as "recommendations" must fail this test.
    summary_label = {"run": "run", "evidence": "evidence", "recommendations": "recommendations"}[
        step
    ]
    assert f"t2: {summary_label} not written" in result.output
    # The scan's run id is shared by its tables: find runs by table.
    store = SqliteStore(path, read_only=True)
    try:
        runs = store.list_runs()
        by_table = {r.record.table: r for r in runs}
        t1 = by_table["t1"]
        t3 = by_table["t3"]
        assert (t1.evidence_status, t1.proposals_status) == (
            "saved",
            "saved",
        )
        assert (t3.evidence_status, t3.proposals_status) == (
            "saved",
            "saved",
        )
        assert _proposal_columns(path, "t1") == {"a"}
        assert _proposal_columns(path, "t3") == {"a"}
        assert _proposal_columns(path, "t2") == set()
        if step == "run":
            # Step 1 failed: no run row for t2 at all.
            assert "t2" not in by_table
        elif step == "evidence":
            t2 = by_table["t2"]
            assert t2.proposals_status == "pending"
        else:
            t2 = by_table["t2"]
            assert t2.evidence_status == "saved"
    finally:
        store.close()


def test_evidence_failure_prints_evidence_line(tmp_path: Path, monkeypatch):
    """An evidence-step failure prints the evidence line, not the proposals line."""
    monkeypatch.chdir(tmp_path)
    _patch_run(monkeypatch, lambda t: _fake_ok(t))
    path = tmp_path / "rec.db"

    def _boom(self, rec, *args, **kwargs):
        table = rec.record.table if isinstance(rec, StoredRun) else rec.table
        if table == "t2":
            raise RuntimeError("injected evidence failure")
        return _orig(self, rec, *args, **kwargs)

    from dataprune.services.runs import RunService

    _orig = RunService.save_evidence
    monkeypatch.setattr(RunService, "save_evidence", _boom)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path, ["t1", "t2", "t3"]),
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 1, result.output
    # The per-step line names the failed step: printing the proposals
    # wording for an evidence failure must fail this test.
    assert "Failed to save evidence for 't2'" in result.output
    assert "Failed to propose recommendations" not in result.output


def test_scan_preflight_busy_prints_busy_line(tmp_path: Path, monkeypatch):
    """A busy store at the scan preflight prints the busy line, not the raw lock."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"

    def _busy(self):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy preflight.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    from dataprune.storage.contracts import StoreBusyError
    from dataprune.storage.sqlite_backend import SqliteBackend

    monkeypatch.setattr(SqliteBackend, "check_writable", _busy)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path, ["t1"]),
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 1, result.output
    # Dropping the busy branch would print the raw lock message here.
    assert "could not be opened: store is busy" in result.output
    assert "database is locked" not in result.output


def test_superseded_recommendations_print_note_not_failure(tmp_path: Path, monkeypatch):
    """A recommendations step superseded by a newer run is a note, not a failure."""
    monkeypatch.chdir(tmp_path)
    _patch_run(monkeypatch, lambda t: _fake_ok(t))
    path = tmp_path / "rec.db"

    def _superseded(self, run, cards, **kwargs):
        # A newer run already refreshed the table: the step records
        # superseded and the scan prints the note, not a failure.
        return "superseded", None

    from dataprune.services.recommendations import RecommendationService

    monkeypatch.setattr(RecommendationService, "apply_proposals", _superseded)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path, ["t1"]),
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "superseded by a newer run" in result.output


def test_busy_step_fails_scan_but_keeps_earlier_tables(tmp_path: Path, monkeypatch):
    """A busy store at one table's step fails the scan; earlier tables stay saved."""
    monkeypatch.chdir(tmp_path)
    _patch_run(monkeypatch, lambda t: _fake_ok(t))
    path = tmp_path / "rec.db"

    def _busy(self, rec, *args, **kwargs):
        if rec.table == "t2":
            # The backend translates a locked database into StoreBusyError.
            raise StoreBusyError(sqlite3.OperationalError("database is locked"))
        return _orig(self, rec, *args, **kwargs)

    from dataprune.services.runs import RunService
    from dataprune.storage.contracts import StoreBusyError

    _orig = RunService.record_run
    monkeypatch.setattr(RunService, "record_run", _busy)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path, ["t1", "t2"]),
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "t2" in result.output
    assert "scan again" in result.output.lower()
    store = SqliteStore(path, read_only=True)
    try:
        runs = store.list_runs()
        assert {r.record.table for r in runs} == {"t1"}
        assert store.list(table="t1")
    finally:
        store.close()


def test_crash_run_recorded_in_store(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"

    def _boom_discover(self, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(DataPrunePipeline, "discover", _boom_discover)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 1, result.output
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert stored.record.error is not None and "boom" in stored.record.error
        assert stored.record.failed_stage == "discover"
        assert (stored.evidence_status, stored.proposals_status) == (
            "skipped",
            "skipped",
        )
        assert store.evidence_for_run(stored) is None
        assert store.list() == []
    finally:
        store.close()


def test_usage_failure_records_run_without_recommendations(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real_run = DataPrunePipeline.run

    def _with_usage_failure(self, table, clock=None):
        result = real_run(self, table, clock=clock)
        result.data_source_failures = [
            DataSourceFailure(check="usage", table=table, columns=["col_a"])
        ]
        return result

    monkeypatch.setattr(DataPrunePipeline, "run", _with_usage_failure)
    path = tmp_path / "rec.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(path),
        ],
    )
    # A data-source failure exits 1 (automation must see the check
    # that could not run), but the run is recorded and approvals stand.
    assert result.exit_code == 1, result.output
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert (stored.evidence_status, stored.proposals_status) == (
            "saved",
            "skipped",
        )
        assert store.list() == []
    finally:
        store.close()


def test_read_only_scan_leaves_store_unchanged(tmp_path: Path, monkeypatch):
    """A read-only scan writes nothing to the store."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  enabled: true\n  max_prune_fraction: 0.5\n"
        "notification:\n  type: stdout\n"
    )
    first = StrictCliRunner().invoke(cli, ["scan", "--no-notify", "--store", str(path)])
    assert first.exit_code == 0, first.output

    def _export(name: str) -> str:
        out = tmp_path / name
        exported = StrictCliRunner().invoke(
            cli, ["runs", "export", "--store", str(path), "--output", str(out)]
        )
        assert exported.exit_code == 0, exported.output
        return out.read_text()

    before = _export("before.jsonl")
    assert before.strip(), "the writable scan should record a run"
    fresh = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--store",
            str(path),
            "--fresh",
        ],
    )
    assert fresh.exit_code == 0, fresh.output
    assert _export("after.jsonl") == before

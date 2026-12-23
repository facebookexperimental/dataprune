# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Stale approvals must not emit, and repeat emits must not duplicate events.

Scan the DuckDB demo, approve a column, then rescan after the column
is listed as already cleaned. The newer scan verdict is ALREADY_SCHEDULED,
so the older approval must not emit from the older run record.
"""

from __future__ import annotations

import json
from pathlib import Path

from helpers import deny_notify
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    schema_fingerprint_for_table,
)
from dataprune.core.runs import RunRecord

TABLE = "synthetic_wide_table"
COLUMN = "deleted_at"

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
keep_alive_guard:
  enabled: true
cleanup_list_guard:
  enabled: true
  columns: []
usage_guard:
  max_queries: 2
  window_days: 30
recency_guard:
  min_age_days: 90
lineage_guard:
  enabled: true
critical_guard:
  protected_columns: [user_id, account_id, id]
  protected_patterns: [".*_id$", ".*pii.*", ".*password.*", ".*secret.*"]
pii_guard:
  enabled: true
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
notification:
  type: stdout
"""


def _scan(tmp_path: Path, monkeypatch, track_name: str, cleaned: list[str]) -> Path:
    cfg = tmp_path / "demo.yml"
    cfg.write_text(CONFIG.replace("columns: []", f"columns: {cleaned}"))
    track = tmp_path / track_name
    store = tmp_path / "rec.db"

    deny_notify(monkeypatch)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    return track


def _decide(runner: StrictCliRunner, args: list[str]) -> None:
    out = runner.invoke(cli, args)
    assert out.exit_code == 0, f"{args[0]} failed: {out.output}\n{out.exception}"


def _setup(tmp_path: Path, monkeypatch) -> tuple[Path, Path, str]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "stale_tester")
    old_track = _scan(tmp_path, monkeypatch, "old.jsonl", [])
    lines = [ln for ln in old_track.read_text().splitlines() if ln.strip()]
    rec = json.loads(lines[-1])
    assert COLUMN in rec["prunable"], "demo run must prune the cleaned column first"
    others = [c for c in rec["prunable"] if c != COLUMN]
    assert others, "demo run must prune another column for the repeat-emit check"
    _decide(
        StrictCliRunner(),
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(tmp_path / "rec.db"),
        ],
    )
    _scan(tmp_path, monkeypatch, "runs.jsonl", [COLUMN])
    return old_track, tmp_path / "rec.db", others[0]


def _emit_events(store_path: Path, column: str) -> list:
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", TABLE, column)
        assert rec is not None
        return [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_stale_approval_withheld_after_scheduled_verdict(tmp_path: Path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    store_path = tmp_path / "rec.db"
    # Emit reads the latest run: the newer scan verdict for COLUMN is
    # already_scheduled, so the stale approval from the first scan
    # does not emit.
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert f'DROP COLUMN "{COLUMN}"' not in emitted.output
    assert COLUMN in emitted.output
    assert _emit_events(store_path, COLUMN) == []
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", TABLE, COLUMN)
        assert rec is not None
        assert rec.scan_verdict == "already_scheduled"
        assert rec.state != RecommendationState.EMITTED
        assert any(
            e.action == DecisionAction.PROPOSE and "already_scheduled" in (e.reason or "")
            for e in rec.events
        ), "invalidation must leave an audit event naming the scheduled verdict"
    finally:
        store.close()


def test_repeat_emit_records_emit_once_for_same_run(tmp_path: Path, monkeypatch):
    old_track, store_path, other = _setup(tmp_path, monkeypatch)
    _decide(
        StrictCliRunner(),
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            other,
            "--reason",
            "ok",
            "--store",
            str(store_path),
        ],
    )
    # Emit from the current record (the second scan), not the old one:
    # the other column was re-observed by the second scan, so the old
    # record is superseded for it. The scheduled column stays out.
    args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store_path),
    ]
    runner = StrictCliRunner()
    outputs = [runner.invoke(cli, args) for _ in range(4)]
    assert outputs[0].exit_code == 0, outputs[0].output
    assert f'DROP COLUMN "{other}"' in outputs[0].output
    for out in outputs[1:]:
        assert out.exit_code == 0, out.output
        assert f'DROP COLUMN "{other}"' not in out.output
        assert "Already emitted (" in out.output
    for out in outputs:
        assert f'DROP COLUMN "{COLUMN}"' not in out.output
    assert len({out.output for out in outputs[1:]}) == 1
    assert len(_emit_events(store_path, other)) == 1


def test_forced_approval_still_emits(tmp_path: Path):
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the approval must come after.
    seed_run(
        store_path,
        RunRecord(
            run_id="run_forced",
            recorded_at="2026-09-10T00:00:00+00:00",
            table="t",
            adapter="duckdb",
            funnel={"discovered": 1, "final_prunable": 1},
            prunable=["b"],
            halted=False,
            halt_reason=None,
            warnings={},
            not_evaluated=[],
        ),
    )
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", "t", "b", schema_fingerprint="fp", run_id="run_forced", verdict="keep"
        )
        store.decide("duckdb", "t", "b", actor="u", action="approve", reason="override", force=True)
    finally:
        store.close()
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "b"' in emitted.output


def test_checklist_records_nothing(tmp_path: Path):
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the approval must come after.
    seed_run(
        store_path,
        RunRecord(
            run_id="run_md",
            recorded_at="2026-09-10T00:00:00+00:00",
            table="t",
            adapter="duckdb",
            funnel={"discovered": 1, "final_prunable": 1},
            prunable=["b"],
            halted=False,
            halt_reason=None,
            warnings={},
            not_evaluated=[],
        ),
    )
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "b", schema_fingerprint="fp", run_id="run_md", verdict="prune")
        store.decide("duckdb", "t", "b", actor="u", action="approve", reason="ok")
        before = store.get("duckdb", "t", "b")
        assert before is not None
        before_events = [(e.action, e.actor, e.reason) for e in before.events]
    finally:
        store.close()
    runner = StrictCliRunner()
    args = [
        "checklist",
        "--store",
        str(store_path),
    ]
    for _ in range(2):
        emitted = runner.invoke(cli, args)
        assert emitted.exit_code == 0, emitted.output
        assert "`b`" in emitted.output
    store = SqliteStore(store_path)
    try:
        after = store.get("duckdb", "t", "b")
        assert after is not None
        assert after.state == RecommendationState.APPROVED
        assert [(e.action, e.actor, e.reason) for e in after.events] == before_events
    finally:
        store.close()


def test_verdict_change_to_keep_invalidates_approval(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        schema = {"a": "INT", "b": "VARCHAR"}
        fingerprint = schema_fingerprint_for_table(schema)
        store.record_observation(
            "duckdb",
            "t",
            schema,
            schema_fingerprint=fingerprint,
            run_id="run1",
            verdicts={"a": "prune", "b": "keep"},
        )
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        assert store.approved_columns("duckdb", "t") == ["a"]
        store.record_observation(
            "duckdb",
            "t",
            schema,
            schema_fingerprint=fingerprint,
            run_id="run2",
            verdicts={"a": "keep", "b": "keep"},
        )
        rec = store.get("duckdb", "t", "a")
        assert rec is not None and rec.scan_verdict == "keep"
        assert rec.state == RecommendationState.PROPOSED
        assert store.approved_columns("duckdb", "t") == []
    finally:
        store.close()


def test_approved_columns_withholds_keep_verdict_unless_forced(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1", verdict="keep")
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        assert store.approved_columns("duckdb", "t") == []
        store.propose("duckdb", "t", "b", schema_fingerprint="fp", run_id="run1", verdict="keep")
        store.decide(
            "duckdb",
            "t",
            "b",
            actor="u",
            action="approve",
            reason="override",
            force=True,
        )
        assert store.approved_columns("duckdb", "t") == ["b"]
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="review")
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        store.propose("duckdb", "t", "d", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "d", actor="u", action="approve", reason="ok")
        assert store.approved_columns("duckdb", "t") == ["b", "c", "d"]
    finally:
        store.close()

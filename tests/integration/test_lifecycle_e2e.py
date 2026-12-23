# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hermetic human-review lifecycle E2E: scan, decide, rescan, emit.

DuckDB synthetic adapter only — no network, no production scan, no real
notify: --no-notify skips notifications and notify_all is patched to raise, so
a call would fail the test instead of paging anyone.

Flow: scan (track + stores) -> approve A / reject B /
audited keep-alive C (future expiry) and D (past expiry) -> rescan (C
protected, D back to review) -> emit SQL only A -> A EMITTED with
propose/approve/emit events -> re-emit lists A as already emitted -> halted emits nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

from helpers import deny_notify
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.runs import RUN_RECORD_VERSION

TABLE = "e2e_lifecycle_table"

CONFIG = """\
adapter: {type: duckdb}
table: e2e_lifecycle_table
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
  protected_columns: []
  protected_patterns: []
pii_guard:
  enabled: true
circuit_breaker:
  enabled: true
  max_prune_fraction: 1.0
"""


def _scan(tmp_path: Path, monkeypatch, track_name: str) -> tuple[Path, Path, dict]:
    cfg = tmp_path / "dataprune-e2e.yml"
    cfg.write_text(CONFIG)
    track = tmp_path / track_name
    store = tmp_path / "dataprune.db"

    deny_notify(monkeypatch)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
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
    lines = [ln for ln in track.read_text().splitlines() if ln.strip()]
    assert lines, "track store recorded nothing"
    return track, store, json.loads(lines[-1])


def _decide(runner: StrictCliRunner, args: list[str]) -> None:
    out = runner.invoke(cli, args)
    assert out.exit_code == 0, f"{args[0]} failed: {out.output}\n{out.exception}"


def test_full_lifecycle_assertions(tmp_path: Path, monkeypatch):
    # Isolate CWD: keep the run's files inside tmp_path.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "e2e_reviewer")
    track, store, rec = _scan(tmp_path, monkeypatch, "track1.jsonl")
    assert rec["prunable"], "seeded run must yield prunable columns"
    assert rec["not_evaluated"] == [], f"all runnable guards must evaluate: {rec['not_evaluated']}"
    assert "column_kind" in rec["not_applicable"]
    assert rec.get("notify_error") is None

    a, b, c, d = rec["prunable"][:4]
    runner = StrictCliRunner()
    _decide(
        runner,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            a,
            "--reason",
            "owner confirmed",
            "--store",
            str(store),
        ],
    )
    _decide(
        runner,
        [
            "reject",
            "--table",
            TABLE,
            "--column",
            b,
            "--reason",
            "offline export reads it",
            "--store",
            str(store),
        ],
    )
    _decide(
        runner,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            c,
            "--reason",
            "contract hold",
            "--expires-at",
            "2999-01-01",
            "--store",
            str(store),
        ],
    )
    # D carries a hold recorded with a future expiry that has since
    # lapsed. decide() refuses an already-past expiry, so the lapsed
    # hold is inserted the way it would have looked after lapsing.
    from helpers import insert_lapsed_keep_alive_hold

    _db = SqliteStore(store)
    try:
        insert_lapsed_keep_alive_hold(_db, "duckdb", TABLE, d)
    finally:
        _db.close()

    # Rescan: C protected by the live decision, D expired back to review.
    track2, _, rec2 = _scan(tmp_path, monkeypatch, "track2.jsonl")
    assert c not in rec2["prunable"], "live keep-alive must hold the column out"
    assert d in rec2["prunable"], "expired keep-alive must re-enter the pipeline"

    db = SqliteStore(store)
    try:
        states = {r.column: r.state.value for r in db.list(table=TABLE) if r.column in (a, b, c, d)}
        assert states[a] == "approved"
        assert states[b] == "rejected"
        assert states[c] == "rejected"
        assert states[d] == "proposed", f"expired keep-alive must return to review: {states}"
        d_events = db.events("duckdb", TABLE, d)
        assert any(
            e.action.value == "propose" and "keep-alive expired" in (e.reason or "")
            for e in d_events
        ), "expiry note must be an idempotent PROPOSED event"
        before = len(d_events)
        db.note_keep_alive_expired("duckdb", TABLE, d)
        assert len(db.events("duckdb", TABLE, d)) == before
    finally:
        db.close()

    # Emit: SQL names only A; everything else withheld; N/A warned.
    # The scans already stored the runs; emit reads them from the store.
    emit_args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store),
    ]
    first = runner.invoke(cli, emit_args)
    assert first.exit_code == 0, f"emit failed: {first.output}\n{first.exception}"
    assert f'"{a}"' in first.output or a in first.output
    assert "DROP COLUMN" in first.output.upper()
    assert "WARNING" in first.output and "column_kind" in first.output
    for other in (b, c, d):
        assert f'DROP COLUMN "{other}"' not in first.output, f"unapproved {other} in DROP"
    assert "Withheld pending approval" in first.output

    # A EMITTED with the full event trail; B/C stay rejected.
    db = SqliteStore(store)
    try:
        a_rec = db.get("duckdb", TABLE, a)
        assert a_rec is not None and a_rec.state.value == "emitted"
        assert [e.action.value for e in a_rec.events] == ["propose", "approve", "emit"]
        assert db.get("duckdb", TABLE, b).state.value == "rejected"
        assert db.get("duckdb", TABLE, c).state.value == "rejected"
    finally:
        db.close()

    # Re-emit skips A with a comment; unapproved never leaks into DROP.
    second = runner.invoke(cli, emit_args)
    assert second.exit_code == 0
    assert "DROP COLUMN" not in second.output.upper()
    assert "Already emitted (" in second.output
    assert "Withheld pending approval" in second.output


def test_halted_record_emits_nothing(tmp_path: Path):
    halted = {
        "run_id": "run_halted",
        "recorded_at": "2026-10-21T00:00:00+00:00",
        "table": TABLE,
        "adapter": "duckdb",
        "record_version": RUN_RECORD_VERSION,
        "funnel": {"discovered": 10},
        "prunable": ["col_a"],
        "halted": True,
        "halt_reason": "circuit breaker tripped",
        "warnings": {},
        "not_evaluated": [],
        "not_applicable": [],
        "evaluated_per_column": {},
        "error": None,
        "failed_stage": None,
        "notify_error": None,
    }
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, halted)
    out = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code != 0
    assert "DROP COLUMN" not in out.output.upper()

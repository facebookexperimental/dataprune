# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approving out of a reject snooze needs no --force; real guard evidence still does."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import deny_notify
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState

TABLE = "synthetic_wide_table"
COLUMN = "tags"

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
  max_prune_fraction: 1.0
notification:
  type: stdout
"""


def _scan(tmp_path: Path, monkeypatch, track_name: str):
    cfg = tmp_path / "demo.yml"
    cfg.write_text(CONFIG)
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
    return track, store


def _decide(runner: StrictCliRunner, args: list[str]):
    return runner.invoke(cli, args)


def _state(store: Path):
    db = SqliteStore(store)
    try:
        rec = db.get("duckdb", TABLE, COLUMN)
        assert rec is not None
        return rec
    finally:
        db.close()


def test_approve_from_reject_snooze_without_force(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "snooze_tester")
    track, store = _scan(tmp_path, monkeypatch, "track1.jsonl")
    rec = json.loads([ln for ln in track.read_text().splitlines() if ln.strip()][-1])
    assert COLUMN in rec["prunable"], "tags must start prunable for the repro"
    runner = StrictCliRunner()
    rejected = _decide(
        runner,
        ["reject", "--table", TABLE, "--column", COLUMN, "--reason", "used", "--store", str(store)],
    )
    assert rejected.exit_code == 0, rejected.output
    _scan(tmp_path, monkeypatch, "track2.jsonl")
    assert _state(store).scan_verdict == "keep"
    approved = _decide(
        runner,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "retired",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    rec = _state(store)
    assert rec.state == RecommendationState.APPROVED
    assert rec.events[-1].prev_state == RecommendationState.REJECTED


def test_approve_with_store_hold_still_requires_force(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "snooze_tester")
    _, store = _scan(tmp_path, monkeypatch, "track1.jsonl")
    runner = StrictCliRunner()
    kept = _decide(
        runner,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "needed",
            "--store",
            str(store),
        ],
    )
    assert kept.exit_code == 0, kept.output
    rejected = _decide(
        runner,
        ["reject", "--table", TABLE, "--column", COLUMN, "--reason", "used", "--store", str(store)],
    )
    assert rejected.exit_code == 0, rejected.output
    _scan(tmp_path, monkeypatch, "track2.jsonl")
    assert _state(store).scan_verdict == "keep"
    refused = _decide(
        runner,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "retired",
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0
    assert "keep_alive" in refused.output
    assert "--force" in refused.output
    forced = _decide(
        runner,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "retired",
            "--force",
            "--store",
            str(store),
        ],
    )
    assert forced.exit_code == 0, forced.output
    assert _state(store).state == RecommendationState.APPROVED


def test_approve_gate_names_blocking_guard(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb",
            "t",
            "a",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="keep",
            verdict_blockers=["keep_alive"],
        )
        store.propose(
            "duckdb",
            "t",
            "b",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="keep",
            verdict_blockers=["human_decision"],
        )
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="keep")
    finally:
        store.close()
    runner = StrictCliRunner()
    blocked = runner.invoke(
        cli,
        ["approve", "--table", "t", "--column", "a", "--reason", "ok", "--store", str(store_path)],
    )
    assert blocked.exit_code != 0
    assert "keep_alive" in blocked.output
    assert "--force" in blocked.output
    allowed = runner.invoke(
        cli,
        ["approve", "--table", "t", "--column", "b", "--reason", "ok", "--store", str(store_path)],
    )
    assert allowed.exit_code == 0, allowed.output
    unknown = runner.invoke(
        cli,
        ["approve", "--table", "t", "--column", "c", "--reason", "ok", "--store", str(store_path)],
    )
    assert unknown.exit_code != 0
    assert "--force" in unknown.output

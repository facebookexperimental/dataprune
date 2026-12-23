# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rekey moves every generation of a column together.

A column dropped and re-added opens a new generation while
the old one keeps its decision. Rekey plans the whole
(table, column) group: generations and the absence marker
move together, so the canonical latest is the newest
generation, never a resurrected older decision. A target
subsumes the old row when it protects the column at least
as long: its live hold lasts at least as long as the old
row's live hold, and its rejection, including one that
resumes when a hold lapses, at least as long as the old
row's rejection (no expiry counts as longest). An old row with neither is subsumed by any
target. The old rows then retire to proposed with their
history kept, never deleted.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    live_keep_alive_hold,
)

UID = "model.demo.orders"
ALIAS = "orders"
COLUMN = "cold"


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    UID: {
                        "unique_id": UID,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg, tmp_path / "store.db"


def _observe(store: Path, table: str, columns: dict[str, str], run_id: str) -> None:
    with SqliteStore(store) as db:
        db.record_observation("dbt", table, columns, schema_fingerprint="fp", run_id=run_id)


def _decide(
    store: Path,
    table: str,
    action: str,
    *,
    actor: str = "reviewer",
    expires_at: str | None = None,
) -> None:
    with SqliteStore(store) as db:
        db.decide(
            "dbt",
            table,
            COLUMN,
            actor=actor,
            action=action,
            reason="legacy",
            expires_at=expires_at,
        )


def _rows(store: Path, table: str):
    with SqliteStore(store, read_only=True) as db:
        return [row for row in db.list(adapter="dbt", table=table) if row.column == COLUMN]


def _latest(store: Path, table: str):
    with SqliteStore(store, read_only=True) as db:
        return db.get("dbt", table, COLUMN)


def _rekey_args(cfg: Path, store: Path) -> list[str]:
    return [
        "hold",
        "rekey",
        "--config",
        str(cfg),
        "--adapter",
        "dbt",
        "--store",
        str(store),
    ]


def _drop_and_readd(store: Path) -> None:
    _observe(store, ALIAS, {"other": "INT"}, "run2")
    _observe(store, ALIAS, {COLUMN: "INT"}, "run3")


def test_readded_column_generations_move_together(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Gen0 rejected, gen1 proposed after re-add: both move, latest stays gen1."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "reject", expires_at="2099-12-31")
    _drop_and_readd(store)
    assert [row.generation for row in _rows(store, ALIAS)] == [0, 1]
    assert _latest(store, ALIAS).state == RecommendationState.PROPOSED
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    assert f"Recommendation {ALIAS}.{COLUMN} -> {UID}.{COLUMN} (moved)" in moved.stdout
    assert _rows(store, ALIAS) == []
    assert [row.generation for row in _rows(store, UID)] == [0, 1]
    latest = _latest(store, UID)
    assert latest.generation == 1
    assert latest.state == RecommendationState.PROPOSED


def test_lifted_carried_hold_does_not_resurrect_on_rekey(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A hold carried to gen1 then lifted there stays lifted after both move."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "keep_alive", expires_at="2099-12-31")
    _drop_and_readd(store)
    assert live_keep_alive_hold(_latest(store, ALIAS)) is not None
    _decide(store, ALIAS, "lift")
    assert live_keep_alive_hold(_latest(store, ALIAS)) is None
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    assert _rows(store, ALIAS) == []
    latest = _latest(store, UID)
    assert latest.generation == 1
    assert live_keep_alive_hold(latest) is None


def test_absent_column_marker_moves_with_its_rows(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Rekey moves the absence marker: approve refuses, re-adding opens a generation."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "reject", expires_at="2099-12-31")
    _observe(store, ALIAS, {"other": "INT"}, "run2")
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    refused = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0, refused.stdout + refused.stderr
    assert "absent" in (refused.stdout + refused.stderr).lower()
    assert "DROP" not in refused.stdout
    _observe(store, UID, {COLUMN: "INT"}, "run3")
    latest = _latest(store, UID)
    assert latest.generation == 1
    assert latest.absent_since_run_id is None
    assert latest.state == RecommendationState.PROPOSED


def test_shorter_target_rejection_conflicts_and_keeps_source_history(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A target rejection ending sooner does not subsume a longer source one."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "reject", actor="alice", expires_at="2099-12-31")
    _observe(store, UID, {COLUMN: "INT"}, "run1")
    _decide(store, UID, "reject", actor="bob", expires_at="2098-01-31")
    source_actions = [event.action for event in _latest(store, ALIAS).events]
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 1, moved.stdout + moved.stderr
    assert "conflict" in moved.stdout.lower()
    source = _latest(store, ALIAS)
    assert source.state == RecommendationState.REJECTED
    assert [event.action for event in source.events] == source_actions
    assert source.events[-1].actor == "alice"
    assert _latest(store, UID).state == RecommendationState.REJECTED


def test_longer_target_rejection_subsumes_and_retires_source(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A longer target rejection retires the source row, keeping its history."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "reject", actor="alice", expires_at="2098-01-31")
    _observe(store, UID, {COLUMN: "INT"}, "run1")
    _decide(store, UID, "reject", actor="bob", expires_at="2099-12-31")
    target_actions = [event.action for event in _latest(store, UID).events]
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    assert "old row retired, its history kept" in moved.stdout
    source = _latest(store, ALIAS)
    assert source is not None
    assert source.state == RecommendationState.PROPOSED
    assert [event.action for event in source.events] == [
        DecisionAction.PROPOSE,
        DecisionAction.REJECT,
        DecisionAction.REOPEN,
    ]
    assert source.events[-1].reason == f"rekey: subsumed by {UID}.{COLUMN}"
    target = _latest(store, UID)
    assert target.state == RecommendationState.REJECTED
    assert [event.action for event in target.events] == target_actions
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr


def test_subsumed_retire_lifts_hold_standing_under_rejection(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Retiring appends LIFT when the hold still stands under a rejection."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "keep_alive", expires_at="2098-01-31")
    _decide(store, ALIAS, "reject", expires_at="2098-06-30")
    _observe(store, UID, {COLUMN: "INT"}, "run1")
    _decide(store, UID, "keep_alive")
    _decide(store, UID, "reject")
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    assert "old row retired, its history kept" in moved.stdout
    source = _latest(store, ALIAS)
    assert source is not None
    assert source.state == RecommendationState.PROPOSED
    assert live_keep_alive_hold(source) is None
    assert [event.action for event in source.events[-2:]] == [
        DecisionAction.REOPEN,
        DecisionAction.LIFT,
    ]
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr


def test_subsumed_row_stays_out_of_removal_report(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A retired alias row is not pending work; only the canonical row reports."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "reject", actor="alice", expires_at="2098-01-31")
    _observe(store, UID, {COLUMN: "INT"}, "run1")
    _decide(store, UID, "reject", actor="bob", expires_at="2099-12-31")
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    reported = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--json"])
    assert reported.exit_code == 0, reported.stdout + reported.stderr
    data = json.loads(reported.stdout)
    assert [row["table"] for row in data["rows"]] == [UID]
    assert data["rows"][0]["bucket"] == "kept"
    assert data["counts"]["undecided"] == 0


def test_dormant_rejection_beneath_hold_conflicts_with_hold_only_target(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A rejection resuming after its hold lapses is not covered by a hold."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "reject", actor="alice", expires_at="2099-12-31")
    _decide(store, ALIAS, "keep_alive", actor="carol", expires_at="2098-01-31")
    _observe(store, UID, {COLUMN: "INT"}, "run1")
    _decide(store, UID, "keep_alive", actor="bob", expires_at="2098-06-30")
    source_actions = [event.action for event in _latest(store, ALIAS).events]
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 1, moved.stdout + moved.stderr
    assert "conflict" in moved.stdout.lower()
    source = _latest(store, ALIAS)
    assert [event.action for event in source.events] == source_actions
    assert DecisionAction.REOPEN not in source_actions


def test_permanent_source_hold_conflicts_with_dated_target_hold(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """No expiry beats any date: a dated target hold cannot subsume a permanent one."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _observe(store, ALIAS, {COLUMN: "INT"}, "run1")
    _decide(store, ALIAS, "keep_alive")
    _observe(store, UID, {COLUMN: "INT"}, "run1")
    _decide(store, UID, "keep_alive", expires_at="2099-12-31")
    moved = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert moved.exit_code == 1, moved.stdout + moved.stderr
    assert "conflict" in moved.stdout.lower()
    assert live_keep_alive_hold(_latest(store, ALIAS)) is not None

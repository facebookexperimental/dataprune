# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit records EMIT to EMITTED; the checklist is a separate read-only command."""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import (
    make_approved_store,
    make_run_record,
    rebuild_decision_events_without_constraints,
)
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.core.runs import RunRecord

TABLE = "t"


def _clean_record(**kwargs) -> RunRecord:
    kwargs.setdefault("run_id", "emit_removal_instructions")
    kwargs.setdefault("table", TABLE)
    kwargs.setdefault("funnel", {"discovered": 1, "final_prunable": 1})
    kwargs.setdefault("prunable", ["b"])
    return make_run_record(**kwargs)


def _approved_store(tmp_path: Path) -> Path:
    return make_approved_store(
        tmp_path, table=TABLE, column="b", verdict="prune", run_id="emit_removal_instructions"
    )


def _seed_record(tmp_path: Path) -> None:
    from helpers import seed_run

    # Seed first: seeding re-proposes, so the approvals must come after.
    seed_run(tmp_path / "rec.db", _clean_record())


def _get(store_path: Path):
    db = SqliteStore(store_path)
    try:
        rec = db.get("duckdb", TABLE, "b")
        assert rec is not None
        return rec
    finally:
        db.close()


def test_emit_ddl_records_emit_to_emitted(tmp_path: Path):
    _seed_record(tmp_path)
    store_path = _approved_store(tmp_path)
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
    rec = _get(store_path)
    assert rec.state == RecommendationState.EMITTED
    emit_events = [e for e in rec.events if e.action == DecisionAction.EMIT]
    assert len(emit_events) == 1
    assert emit_events[0].prev_state == RecommendationState.APPROVED
    assert emit_events[0].new_state == RecommendationState.EMITTED


def test_emitted_can_be_reopened(tmp_path: Path):
    _seed_record(tmp_path)
    store_path = _approved_store(tmp_path)
    StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    reopened = StrictCliRunner().invoke(
        cli,
        [
            "reopen",
            "--table",
            TABLE,
            "--column",
            "b",
            "--reason",
            "undo",
            "--store",
            str(store_path),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    rec = _get(store_path)
    assert rec.state == RecommendationState.PROPOSED
    assert rec.events[-1].action == DecisionAction.REOPEN
    assert rec.events[-1].prev_state == RecommendationState.EMITTED


def test_unknown_decision_action_is_rejected(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose("duckdb", TABLE, "b", schema_fingerprint="fp", run_id="run1")
        with pytest.raises(ValueError, match="unknown decision action"):
            store.decide("duckdb", TABLE, "b", actor="u", action="execute", reason="no")
    finally:
        store.close()


def test_stored_execute_action_refuses_with_clean_line(tmp_path: Path):
    """A hand-edited `execute` row refuses with one clean line, no traceback.

    The decode fails closed with a store error naming the store and
    the bad value; history, emit, checklist and approve each print
    that one line and exit 1.
    """
    import sqlite3

    store_path = _approved_store(tmp_path)
    _seed_record(tmp_path)
    rebuild_decision_events_without_constraints(store_path)
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("UPDATE decision_events SET action = 'execute'")
        conn.commit()
    finally:
        conn.close()
    runner = StrictCliRunner()
    for args in (
        ["history", "--table", TABLE, "--column", "b", "--store", str(store_path)],
        ["emit", "--format", "ddl", "--store", str(store_path)],
        ["checklist", "--store", str(store_path)],
        ["approve", "--table", TABLE, "--column", "b", "--reason", "x", "--store", str(store_path)],
    ):
        out = runner.invoke(cli, args)
        assert out.exit_code == 1, (args, out.output)
        assert "Traceback" not in out.output, args
        assert "unknown stored action 'execute'" in out.output, args
        assert str(store_path) in out.output, args
        assert "DROP COLUMN" not in out.output, args


def test_checklist_is_read_only_and_prints_the_checklist(tmp_path: Path):
    _seed_record(tmp_path)
    store_path = _approved_store(tmp_path)
    rec = _get(store_path)
    before = [(e.action, e.actor, e.reason) for e in rec.events]
    shown = StrictCliRunner().invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert shown.exit_code == 0, shown.output
    assert "# Removal Review Checklist" in shown.output
    assert "`b`" in shown.output
    rec = _get(store_path)
    assert rec.state == RecommendationState.APPROVED
    assert [(e.action, e.actor, e.reason) for e in rec.events] == before


def test_emit_markdown_rejected_before_running(tmp_path: Path):
    _seed_record(tmp_path)
    store_path = _approved_store(tmp_path)
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "markdown",
            "--store",
            str(store_path),
        ],
    )
    assert emitted.exit_code == 2
    assert "Invalid value" in emitted.output
    rec = _get(store_path)
    assert rec.state == RecommendationState.APPROVED
    assert len(rec.events) == 2

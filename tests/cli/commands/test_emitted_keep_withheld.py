# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A keep verdict withholds an EMITTED column, not only an APPROVED one."""

from __future__ import annotations

from pathlib import Path

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.core.runs import RunRecord


def _store_with_emitted(tmp_path: Path) -> Path:
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
    finally:
        store.close()
    return store_path


def test_emitted_column_with_keep_verdict_is_withheld(tmp_path: Path):
    store_path = _store_with_emitted(tmp_path)
    store = SqliteStore(store_path)
    try:
        assert store.approved_columns("duckdb", "t", include_emitted=True) == ["x"]
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
        assert store.approved_columns("duckdb", "t", include_emitted=True) == []
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.EMITTED
    finally:
        store.close()


def test_force_approval_on_stale_record_does_not_emit(tmp_path: Path):
    from helpers import seed_run

    rec = RunRecord(
        run_id="run1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="t",
        adapter="duckdb",
        funnel={"discovered": 1, "final_prunable": 1},
        prunable=["x"],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )
    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="override", force=True)
    finally:
        store.close()
    args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store_path),
    ]
    first = StrictCliRunner().invoke(cli, args)
    # The force approval overrides a KEEP verdict from a newer scan than
    # the record, so the record is superseded: nothing emits, and the
    # forced approval does not turn into a DROP from the stale record.
    assert first.exit_code != 0, first.output
    assert "run2" in first.output
    assert "DROP COLUMN" not in first.output.upper()
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert len([e for e in rec.events if e.action == DecisionAction.EMIT]) == 0
    finally:
        store.close()


def test_emit_run_withholds_emitted_keep_column(tmp_path: Path):
    from helpers import seed_run

    rec = RunRecord(
        run_id="run1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="t",
        adapter="duckdb",
        funnel={"discovered": 1, "final_prunable": 1},
        prunable=["x"],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )
    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store_path),
    ]
    first = StrictCliRunner().invoke(cli, args)
    assert first.exit_code == 0, first.output
    assert 'DROP COLUMN "x"' in first.output
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()
    second = StrictCliRunner().invoke(cli, args)
    assert second.exit_code != 0
    assert "DROP COLUMN" not in second.output.upper()
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.EMITTED
        assert len([e for e in rec.events if e.action == DecisionAction.EMIT]) == 1
    finally:
        store.close()

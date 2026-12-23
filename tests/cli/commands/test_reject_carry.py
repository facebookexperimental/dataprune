# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A live rejection survives a schema change: the next scan carries it
into the new generation, with a carried event in history. Approvals
never carry, and nothing carries for a re-added column.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from helpers import _future_expiry, insert_lapsed_rejection
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    RecommendationState,
    live_keep_alive_hold,
    operative_reject,
    reject_to_carry,
)

TABLE = "orders"
UID = "model.test.orders"
LONG_EXPIRY = _future_expiry()
PAST_EXPIRY = "2020-01-01"


def _open(tmp_path: Path) -> SqliteStore:
    return SqliteStore(tmp_path / "rec.db")


def _reject(store, **kwargs):
    store.decide("duckdb", "t", "a", actor="u", action="reject", reason="hold off", **kwargs)


def _new_generation(store, fingerprint: str = "fp2", run_id: str = "run2"):
    return store.record_observation(
        "duckdb", "t", {"a": "INT"}, schema_fingerprint=fingerprint, run_id=run_id
    )[0]


def test_live_rejection_carries_into_new_generation(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        _reject(store, expires_at=LONG_EXPIRY)
        first_ts = store.get("duckdb", "t", "a").events[-1].recorded_at
        carried = _new_generation(store)
        assert carried.generation == 1
        assert carried.state == RecommendationState.REJECTED
        event = carried.events[-1]
        assert event.action == DecisionAction.REJECT
        assert event.actor == "system"
        assert event.reason == f"carried from gen 0: u 'hold off' ({first_ts})"
        assert event.expires_at == LONG_EXPIRY
        assert operative_reject(carried.events) is not None
        # A later scan on the same schema keeps the rejection: no reset.
        again = store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp2", run_id="run3"
        )[0]
        assert again.generation == 1
        assert again.state == RecommendationState.REJECTED
    finally:
        store.close()


def test_permanent_rejection_carries(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        _reject(store)
        carried = _new_generation(store)
        assert carried.state == RecommendationState.REJECTED
        assert carried.events[-1].action == DecisionAction.REJECT
        assert carried.events[-1].expires_at is None
    finally:
        store.close()


def test_expired_rejection_does_not_carry(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        insert_lapsed_rejection(
            store, "duckdb", "t", "a", PAST_EXPIRY, actor="u", reason="hold off"
        )
        carried = _new_generation(store)
        assert carried.generation == 1
        assert carried.state == RecommendationState.PROPOSED
        assert all(e.action != DecisionAction.REJECT for e in carried.events)
    finally:
        store.close()


def test_rejection_beneath_live_hold_carries_both(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        _reject(store, expires_at=LONG_EXPIRY)
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="amy",
            action="keep_alive",
            reason="amy hold",
            expires_at=LONG_EXPIRY,
        )
        carried = _new_generation(store)
        assert carried.state == RecommendationState.REJECTED
        actions = [e.action for e in carried.events]
        # Rejection first, hold on top: it resumes when the hold lapses.
        assert actions == [DecisionAction.PROPOSE, DecisionAction.REJECT, DecisionAction.KEEP_ALIVE]
        assert live_keep_alive_hold(carried) is not None
        assert operative_reject(carried.events) is None
        assert reject_to_carry(carried.events) is not None
    finally:
        store.close()


def test_rejection_does_not_carry_for_readded_column(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        _reject(store, expires_at=LONG_EXPIRY)
        # The column drops out of the next scan, then reappears.
        store.record_observation("duckdb", "t", {}, schema_fingerprint="fp1", run_id="run2")
        readded = store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run3"
        )[0]
        assert readded.generation == 1
        assert readded.state == RecommendationState.PROPOSED
        assert all(e.action != DecisionAction.REJECT for e in readded.events)
    finally:
        store.close()


def test_approval_does_not_carry(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        carried = _new_generation(store)
        assert carried.generation == 1
        assert carried.state == RecommendationState.PROPOSED
    finally:
        store.close()


def test_second_carry_keeps_original_reject_marker(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        _reject(store, expires_at=LONG_EXPIRY)
        first_ts = store.get("duckdb", "t", "a").events[-1].recorded_at
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp2", run_id="run2"
        )
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp3", run_id="run3"
        )
        rec = store.get("duckdb", "t", "a")
        assert rec is not None and rec.generation == 2
        event = rec.events[-1]
        assert event.action == DecisionAction.REJECT
        assert event.actor == "system"
        assert event.reason == f"carried from gen 1: u 'hold off' ({first_ts})"
    finally:
        store.close()


def test_carry_is_atomic_when_reject_event_write_fails(tmp_path: Path):
    store = _open(tmp_path)
    try:
        store.record_observation(
            "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        _reject(store, expires_at=LONG_EXPIRY)
        real_conn = store._conn

        class _FlakyConnection:
            def __init__(self, conn):
                self._c = conn

            def execute(self, sql, params=()):
                if (
                    isinstance(sql, str)
                    and sql.startswith("INSERT INTO decision_events")
                    and params
                    and params[3] == "reject"
                    and params[5] == "proposed"
                ):
                    raise sqlite3.OperationalError("simulated lock between carry writes")
                return self._c.execute(sql, params)

            def __getattr__(self, name):
                return getattr(self._c, name)

        store._conn = _FlakyConnection(real_conn)
        try:
            with pytest.raises(sqlite3.OperationalError):
                store.record_observation(
                    "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp2", run_id="run2"
                )
        finally:
            store._conn = real_conn
        # The failed carry left no new generation behind.
        rec = store.get("duckdb", "t", "a")
        assert rec is not None and rec.generation == 0
        assert rec.state == RecommendationState.REJECTED
    finally:
        store.close()


def _event(action, *, new_state="rejected", prev_state=None, expires_at=None, reason=None):
    return DecisionEvent(
        recommendation_id="r",
        actor="u",
        recorded_at="2026-01-01T00:00:00+00:00",
        action=action,
        new_state=RecommendationState(new_state),
        prev_state=RecommendationState(prev_state) if prev_state else None,
        expires_at=expires_at,
        reason=reason,
    )


def test_reject_to_carry_looks_beneath_expired_hold():
    events = [
        _event(DecisionAction.PROPOSE, new_state="proposed"),
        _event(DecisionAction.REJECT, expires_at=LONG_EXPIRY),
        _event(DecisionAction.KEEP_ALIVE, expires_at=PAST_EXPIRY),
    ]
    assert reject_to_carry(events) is not None
    assert reject_to_carry(events).action == DecisionAction.REJECT


def test_reject_to_carry_stops_at_reopen_and_lift_out():
    reopened = [
        _event(DecisionAction.PROPOSE, new_state="proposed"),
        _event(DecisionAction.REJECT, expires_at=LONG_EXPIRY),
        _event(DecisionAction.REOPEN, new_state="proposed", prev_state="rejected"),
    ]
    assert reject_to_carry(reopened) is None
    lifted = [
        _event(DecisionAction.PROPOSE, new_state="proposed"),
        _event(DecisionAction.REJECT, expires_at=LONG_EXPIRY),
        _event(DecisionAction.LIFT, new_state="proposed", prev_state="rejected"),
    ]
    assert reject_to_carry(lifted) is None


# --- end-to-end: rejection survives a schema change across scans ---


def _write_manifest(tmp_path: Path, columns: dict[str, str] | None = None) -> Path:
    cols = (
        columns
        if columns is not None
        else {
            "amount": "DECIMAL",
            "status": "VARCHAR",
            "customer_id": "BIGINT",
        }
    )
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {n: {"name": n, "data_type": d} for n, d in cols.items()},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(tmp_path: Path, manifest: Path, store: Path):
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    return result


def test_rejection_survives_schema_change_across_scans(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    _scan(tmp_path, _write_manifest(tmp_path), store)
    expiry = _future_expiry()
    rejected = StrictCliRunner().invoke(
        cli,
        [
            "reject",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "backfill until Feb",
            "--expires-at",
            expiry,
            "--store",
            str(store),
        ],
    )
    assert rejected.exit_code == 0, rejected.output

    _write_manifest(
        tmp_path,
        {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT", "extra": "VARCHAR"},
    )
    changed = _scan(tmp_path, tmp_path / "manifest.json", store)
    assert "human_decision_rejected" in changed.output
    again = _scan(tmp_path, tmp_path / "manifest.json", store)
    assert "human_decision_rejected" in again.output

    with SqliteStore(store) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        assert rec.generation == 1
        assert rec.state == RecommendationState.REJECTED
        assert rec.events[-1].action == DecisionAction.REJECT
        assert rec.events[-1].reason.startswith("carried from gen 0: ")
        assert rec.events[-1].expires_at == expiry
    shown = StrictCliRunner().invoke(
        cli, ["history", "--table", UID, "--column", "amount", "--store", str(store)]
    )
    assert shown.exit_code == 0, shown.output
    assert "carried from gen 0" in shown.output
    assert "generation=1" in shown.output

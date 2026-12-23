# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Conflicting reject expiry flags are a usage error, not a silent default."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest
from helpers import _future_expiry, insert_lapsed_rejection
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.cli.commands.decide import validated_expiry
from dataprune.core.recommendations import DecisionAction, RecommendationState

TABLE = "orders"
UID = "model.test.orders"
COLUMNS = {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT"}


def _write_manifest(tmp_path: Path) -> Path:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {
                    name: {"name": name, "data_type": dtype} for name, dtype in COLUMNS.items()
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(tmp_path: Path) -> Path:
    store = tmp_path / "dataprune.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--adapter-option",
            f"manifest={str(_write_manifest(tmp_path))}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    return store


def _reject_args(store: Path, expiry_flag: str) -> list[str]:
    return [
        "reject",
        "--table",
        UID,
        "--column",
        "amount",
        "--reason",
        "still used",
        "--store",
        str(store),
        "--no-expiry",
        expiry_flag,
        _future_expiry(),
    ]


def _state(store: Path):
    db = SqliteStore(store)
    try:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        return rec.state, rec.events
    finally:
        db.close()


def test_reject_no_expiry_with_expires_at_is_usage_error(tmp_path: Path):
    store = _scan(tmp_path)
    result = StrictCliRunner().invoke(cli, _reject_args(store, "--expires-at"))
    assert result.exit_code != 0
    assert "--no-expiry" in result.output
    assert "--expires-at" in result.output
    state, events = _state(store)
    assert state == RecommendationState.PROPOSED
    assert [e.action for e in events] == [DecisionAction.PROPOSE]


def test_reject_no_expiry_with_expiry_alias_is_usage_error(tmp_path: Path):
    store = _scan(tmp_path)
    result = StrictCliRunner().invoke(cli, _reject_args(store, "--expires-at"))
    assert result.exit_code != 0
    assert "--no-expiry" in result.output
    assert "--expires-at" in result.output
    state, _ = _state(store)
    assert state == RecommendationState.PROPOSED


@pytest.mark.parametrize("blank", ["", "   "])
def test_reject_blank_expires_at_is_usage_error(tmp_path: Path, blank: str):
    """A blank --expires-at names the flag and records nothing."""
    store = _scan(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "reject",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "still used",
            "--store",
            str(store),
            "--expires-at",
            blank,
        ],
    )
    assert result.exit_code == 2, result.output
    assert "--expires-at" in result.output
    assert "permanent rejection" in result.output
    state, events = _state(store)
    assert state == RecommendationState.PROPOSED
    assert [e.action for e in events] == [DecisionAction.PROPOSE]


def test_validated_expiry_blank_stays_permanent_for_keep():
    """The shared expiry helper still reads blank as permanent for keep."""
    assert validated_expiry("") is None
    assert validated_expiry("   ") is None
    assert validated_expiry(None) is None


def test_reject_no_expiry_alone_still_works(tmp_path: Path):
    store = _scan(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "reject",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "still used",
            "--store",
            str(store),
            "--no-expiry",
        ],
    )
    assert result.exit_code == 0, result.output
    state, events = _state(store)
    assert state == RecommendationState.REJECTED
    assert events[-1].expires_at is None


def test_expiry_note_rereads_inside_write_lock(tmp_path: Path, monkeypatch):
    """A concurrent note landing after the unlocked read is seen, not doubled.

    The first note pauses after its unlocked read; a second writer
    notes the expiry in the meantime. On resume, the first re-reads
    inside its write transaction, sees the marker, and writes no
    second one: exactly one marker lands.
    """
    import threading

    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
        insert_lapsed_rejection(store, "duckdb", "t", "c", "2020-01-01", actor="u", reason="wait")
    finally:
        store.close()
    paused = threading.Event()
    resume = threading.Event()
    calls = []
    real_latest = SqliteDecisionTx.latest_recommendation

    def _pausing_latest(self, adapter, table, column):
        result = real_latest(self, adapter, table, column)
        calls.append(1)
        if len(calls) == 1:
            paused.set()
            assert resume.wait(timeout=30)
        return result

    monkeypatch.setattr(SqliteDecisionTx, "latest_recommendation", _pausing_latest)
    outcome: dict = {}

    def _note():
        worker = SqliteStore(store_path)
        try:
            outcome["rec"] = worker.note_reject_expired("duckdb", "t", "c")
        finally:
            worker.close()

    worker = threading.Thread(target=_note)
    worker.start()
    try:
        assert paused.wait(timeout=30)
        other = SqliteStore(store_path)
        try:
            other.note_reject_expired("duckdb", "t", "c")
        finally:
            other.close()
        resume.set()
        worker.join(timeout=30)
        assert not worker.is_alive()
    finally:
        if worker.is_alive():
            resume.set()
            worker.join(timeout=30)
    assert outcome["rec"] is not None
    assert outcome["rec"].state == RecommendationState.PROPOSED
    assert len(calls) >= 2
    store = SqliteStore(store_path, read_only=True)
    try:
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        markers = [
            e
            for e in rec.events
            if e.action == DecisionAction.PROPOSE
            and e.reason is not None
            and e.reason.startswith("reject expired")
        ]
        assert len(markers) == 1
    finally:
        store.close()


def test_expiry_note_in_lock_recheck_returns_at_once_under_shared_reader(
    tmp_path: Path, monkeypatch
):
    """An expiry note whose in-lock re-check finds nothing rolls back: no busy wait.

    A COMMIT with nothing written still waits for readers to release
    SHARED, so the empty write transaction must roll back.
    """
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
        insert_lapsed_rejection(store, "duckdb", "t", "c", "2020-01-01", actor="u", reason="wait")
    finally:
        store.close()
    store = SqliteStore(store_path)
    try:
        real_needed = store._service._expiry_engine._expiry_note_needed
        calls = 0

        def _none_on_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                return None
            return real_needed(*args, **kwargs)

        monkeypatch.setattr(store._service._expiry_engine, "_expiry_note_needed", _none_on_second)
        reader = sqlite3.connect(store_path)
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM recommendations LIMIT 1")
            seen: list[str] = []
            store._conn.set_trace_callback(seen.append)
            try:
                started = time.monotonic()
                result = store.note_reject_expired("duckdb", "t", "c")
                elapsed = time.monotonic() - started
            finally:
                store._conn.set_trace_callback(None)
            assert result is not None and result.state == RecommendationState.REJECTED
            assert calls == 2
            assert elapsed < 1.5, f"expiry note took {elapsed:.2f}s"
            kinds = [
                s.upper().split()[0]
                for s in seen
                if s.upper().startswith(("BEGIN", "COMMIT", "ROLLBACK"))
            ]
            assert "ROLLBACK" in kinds
            assert "COMMIT" not in kinds
            assert store.get("duckdb", "t", "c").events[-1].action == DecisionAction.REJECT
        finally:
            reader.execute("ROLLBACK")
            reader.close()
    finally:
        store.close()

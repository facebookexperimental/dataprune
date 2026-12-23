# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Write transactions roll back on BaseException; the lock never sticks."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from helpers import make_run_record
from sync import interrupt_main_when

from dataprune.core.recommendations import DecisionAction, DecisionOrigin, RecommendationState
from dataprune.core.runs import EvidencePayload
from dataprune.storage.contracts import NewDecisionEvent, NewRecommendation, RunKey
from dataprune.storage.sqlite_backend import SqliteBackend, _write_txn
from dataprune.storage.sqlite_decisions import SqliteDecisionTx


def _boom(*args, **kwargs):
    raise KeyboardInterrupt("injected interrupt")


class _InterruptibleConnection:
    """A sqlite3 connection that injects an interrupt at one seam.

    Delegates everything to the wrapped connection; the seam fires
    after the delegate ran, so the transaction is genuinely open.
    Seams: ``begin`` raises after BEGIN succeeds, ``changes``
    raises on the second ``total_changes`` read, ``signal`` sets
    ``begun`` after BEGIN succeeds and parks in slices until the
    helper's interrupt lands.
    """

    def __init__(
        self, conn: sqlite3.Connection, seam: str, *, begun: threading.Event | None = None
    ) -> None:
        self._conn = conn
        self._seam = seam
        self._begun = begun
        self._total_changes_reads = 0

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        result = self._conn.execute(*args, **kwargs)
        if args and args[0] == "BEGIN IMMEDIATE":
            if self._seam == "begin":
                raise KeyboardInterrupt("injected interrupt")
            if self._seam == "signal":
                assert self._begun is not None
                self._begun.set()
                while True:
                    time.sleep(0.001)
        return result

    @property
    def total_changes(self) -> int:
        self._total_changes_reads += 1
        if self._seam == "changes" and self._total_changes_reads == 2:
            raise KeyboardInterrupt("injected interrupt")
        return self._conn.total_changes

    @property
    def in_transaction(self) -> bool:
        return self._conn.in_transaction

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()


def _write_lock_is_free(path: Path) -> None:
    """A zero-timeout probe takes and releases the write lock at once."""
    probe = sqlite3.connect(str(path), timeout=0)
    try:
        probe.execute("BEGIN IMMEDIATE")
        probe.execute("ROLLBACK")
    finally:
        probe.close()


def _new_recommendation() -> NewRecommendation:
    return NewRecommendation(
        adapter="duckdb",
        table="t",
        column="c",
        schema_fingerprint="fp",
        generation=0,
        run_id="run1",
        candidate_commit=None,
        created_at="2025-01-01T00:00:00+00:00",
        last_seen_run_id="run1",
        scan_verdict=None,
        scan_verdict_blockers=None,
        scan_scheduled_source=None,
    )


def _new_event() -> NewDecisionEvent:
    return NewDecisionEvent(
        actor="u",
        recorded_at="2025-01-01T00:00:00+00:00",
        action=DecisionAction.APPROVE,
        reason="ok",
        prev_state=RecommendationState.PROPOSED,
        new_state=RecommendationState.APPROVED,
        expires_at=None,
        origin=DecisionOrigin.HUMAN,
    )


def test_append_run_rolls_back_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rec.db"
    backend = SqliteBackend(path)
    try:
        monkeypatch.setattr(SqliteBackend, "append_step", _boom)
        with pytest.raises(KeyboardInterrupt):
            backend.append_run(make_run_record(), notify_status="saved", notify_owed=["a"])
        assert backend._conn.in_transaction is False
        _write_lock_is_free(path)
        assert backend.latest_run("duckdb", "t") is None
    finally:
        backend.close()


def test_append_step_standalone_rolls_back_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rec.db"
    backend = SqliteBackend(path)
    try:
        stored = backend.append_run(make_run_record())
        monkeypatch.setattr(SqliteBackend, "append_step", _boom)
        with pytest.raises(KeyboardInterrupt):
            backend.append_step_standalone(stored, "evidence", "saved")
        assert backend._conn.in_transaction is False
        _write_lock_is_free(path)
        back = backend.latest_run("duckdb", "t")
        assert back is not None
        assert back.evidence_status == "pending"
    finally:
        backend.close()


def test_append_evidence_rolls_back_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rec.db"
    backend = SqliteBackend(path)
    try:
        stored = backend.append_run(make_run_record())
        payload = EvidencePayload(
            run_id=stored.record.run_id,
            table=stored.record.table,
            adapter=stored.record.adapter,
            kept=["a"],
        )
        monkeypatch.setattr(SqliteBackend, "append_step", _boom)
        with pytest.raises(KeyboardInterrupt):
            backend.append_evidence(stored, payload)
        assert backend._conn.in_transaction is False
        _write_lock_is_free(path)
        assert backend.evidence_for_run(stored) is None
    finally:
        backend.close()


def test_decision_write_rolls_back_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rec.db"
    backend = SqliteBackend(path)
    try:
        with backend.transaction(write=True) as tx:
            rec = tx.insert_recommendation(_new_recommendation())
            tx.append_event(rec.id, _new_event())
        monkeypatch.setattr(SqliteDecisionTx, "append_event", _boom)
        with (
            pytest.raises(KeyboardInterrupt),
            backend.transaction(write=True) as tx,
        ):
            tx.append_event(rec.id, _new_event())
        assert backend._conn.in_transaction is False
        _write_lock_is_free(path)
        with backend.transaction(write=False) as tx:
            assert len(tx.events_for_column("duckdb", "t", "c")) == 1
    finally:
        backend.close()


def test_ledger_write_rolls_back_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rec.db"
    backend = SqliteBackend(path)
    try:
        stored = backend.append_run(make_run_record())
        key = RunKey("run1", "duckdb", "t")
        monkeypatch.setattr(SqliteDecisionTx, "record_recommendations_refreshed", _boom)
        with (
            pytest.raises(KeyboardInterrupt),
            backend.transaction(write=True) as tx,
        ):
            tx.record_recommendations_refreshed(key, stored.seq)
        assert backend._conn.in_transaction is False
        _write_lock_is_free(path)
        with backend.transaction(write=False) as tx:
            assert tx.refreshed_run_seq(key) is None
    finally:
        backend.close()


def test_write_txn_rolls_back_interrupt_after_begin(tmp_path: Path) -> None:
    """An interrupt right after BEGIN succeeds still rolls back."""
    path = tmp_path / "rec.db"
    conn = sqlite3.connect(str(path))
    try:
        proxy = _InterruptibleConnection(conn, "begin")
        with pytest.raises(KeyboardInterrupt), _write_txn(proxy):
            pass
        assert proxy.in_transaction is False
        _write_lock_is_free(path)
    finally:
        conn.close()


def test_write_txn_rolls_back_interrupt_before_commit(tmp_path: Path) -> None:
    """An interrupt after the body, before commit, still rolls back."""
    path = tmp_path / "rec.db"
    conn = sqlite3.connect(str(path))
    try:
        proxy = _InterruptibleConnection(conn, "changes")
        with pytest.raises(KeyboardInterrupt), _write_txn(proxy, rollback_if_unchanged=True):
            pass
        assert proxy.in_transaction is False
        _write_lock_is_free(path)
    finally:
        conn.close()


def test_write_txn_rolls_back_real_sigint_after_begin(tmp_path: Path) -> None:
    """A real SIGINT delivered after BEGIN still rolls back.

    Deterministic: the proxy reports BEGIN returned, the helper
    interrupts the main thread, and the proxy parks in slices
    until it lands — no sleeps, no timing.
    """
    path = tmp_path / "rec.db"
    conn = sqlite3.connect(str(path))
    try:
        begun = threading.Event()
        proxy = _InterruptibleConnection(conn, "signal", begun=begun)
        with (
            interrupt_main_when(begun, what="BEGIN IMMEDIATE returned"),
            pytest.raises(KeyboardInterrupt),
            _write_txn(proxy),
        ):
            pass
        assert proxy.in_transaction is False
        _write_lock_is_free(path)
    finally:
        conn.close()


def test_writable_open_rolls_back_create_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rec.db"
    monkeypatch.setattr(SqliteBackend, "_create_schema", _boom)
    with pytest.raises(KeyboardInterrupt):
        SqliteBackend(path)
    monkeypatch.undo()
    backend = SqliteBackend(path)
    try:
        _write_lock_is_free(path)
        tables = {
            row[0]
            for row in backend._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"scan_runs", "decision_events", "store_meta"} <= tables
    finally:
        backend.close()

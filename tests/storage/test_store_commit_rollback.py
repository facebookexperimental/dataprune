# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A failed COMMIT rolls back on the decide and expiry-note paths.

Same bug class as the batch path: a COMMIT outside a try leaves the
connection in a transaction holding PENDING, so other connections
cannot read and the next commit on that connection lands the write
this call reported as failed. These tests inject a COMMIT failure
and assert the connection is usable afterwards.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from store_harness import SqliteStore


class _FailCommitConnection:
    """Connection wrapper whose Nth commit fails with a busy error."""

    def __init__(self, conn: sqlite3.Connection, fail_on: int) -> None:
        self._conn = conn
        self._fail_on = fail_on
        self._commits = 0

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def commit(self) -> None:
        self._commits += 1
        if self._commits == self._fail_on:
            raise sqlite3.OperationalError("database is locked")
        self._conn.commit()


def _other_can_read(path: Path) -> int:
    other = sqlite3.connect(str(path), timeout=1)
    try:
        return int(other.execute("SELECT COUNT(*) FROM decision_events").fetchone()[0])
    finally:
        other.close()


def test_decide_commit_failure_rolls_back(tmp_path):
    """decide() with a failing COMMIT: not in a transaction, no resurrection."""
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store._conn = _FailCommitConnection(store._conn, fail_on=1)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        assert store._conn.in_transaction is False
        # Another connection can read: no dangling PENDING lock.
        assert _other_can_read(path) == 1
        # A later write on the same connection must not land the failed decision.
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        assert _other_can_read(path) == 2
    finally:
        store.close()


def test_note_commit_failure_rolls_back(tmp_path):
    """An expiry note with a failing COMMIT: not in a transaction, no resurrection."""
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        # A lapsed rejection: decide() refuses an already-past expiry,
        # so it is inserted as recorded-then-lapsed; the note fires on it.
        from helpers import insert_lapsed_rejection

        insert_lapsed_rejection(store, "duckdb", "t", "c", "2020-01-01", actor="u", reason="no")
        store._conn = _FailCommitConnection(store._conn, fail_on=1)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.note_reject_expired("duckdb", "t", "c")
        assert store._conn.in_transaction is False
        # Another connection can read: the note did not land.
        assert _other_can_read(path) == 2
        # A later write on the same connection must not land the failed note.
        store.propose("duckdb", "t", "d", schema_fingerprint="fp", run_id="run2", verdict="prune")
        assert _other_can_read(path) == 3
        rec = store.get("duckdb", "t", "c")
        assert rec is not None and rec.state.value == "rejected"
    finally:
        store.close()

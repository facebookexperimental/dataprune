# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""carried_from_seq points at the root event, whatever the action."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from store_harness import SqliteStore

ADAPTER = "duckdb"
TABLE = "t1"
NOW = "2026-12-14T00:00:00+00:00"


@pytest.mark.parametrize("action", ["keep_alive", "reject"])
def test_carry_points_to_root_across_two_generations(tmp_path: Path, action: str) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose(ADAPTER, TABLE, "a", schema_fingerprint="fp1", run_id="run1")
        store.record_decision(ADAPTER, TABLE, "a", actor="u", action=action, reason="hold it")
        root_seq = store.events(ADAPTER, TABLE, "a")[-1].seq
        store.propose(ADAPTER, TABLE, "a", schema_fingerprint="fp2", run_id="run2")
        store.propose(ADAPTER, TABLE, "a", schema_fingerprint="fp3", run_id="run3")
        events = store.events(ADAPTER, TABLE, "a")
        carries = [e for e in events if e.carried_from_seq is not None]
        assert len(carries) == 2
        assert [c.carried_from_seq for c in carries] == [root_seq, root_seq]
        assert [c.origin for c in carries] == ["scan", "scan"]
        assert root_seq in {e.seq for e in events}
    finally:
        store.close()


def _insert_event(
    conn: sqlite3.Connection,
    rec_id: str,
    action: str,
    carried: int | None,
) -> None:
    conn.execute(
        "INSERT INTO decision_events"
        " (recommendation_id, actor, recorded_at, action, reason,"
        " prev_state, new_state, expires_at, force, origin, carried_from_seq)"
        " VALUES (?, 'u', ?, ?, 'wide', 'proposed', 'proposed',"
        " NULL, 0, 'human', ?)",
        (rec_id, NOW, action, carried),
    )


def _seeded_rec_id(store: SqliteStore) -> tuple[str, int]:
    rec = store.propose(ADAPTER, TABLE, "a", schema_fingerprint="fp", run_id="run1")
    seq = store.events(ADAPTER, TABLE, "a")[-1].seq
    return rec.id, seq


def test_dangling_carried_from_seq_refused_at_commit(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        rec_id, _seq = _seeded_rec_id(store)
        conn = store._conn
        before = conn.execute("SELECT COUNT(*) FROM decision_events").fetchone()
        conn.execute("BEGIN IMMEDIATE")
        _insert_event(conn, rec_id, "reject", 999999)
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.commit()
        conn.rollback()
        after = conn.execute("SELECT COUNT(*) FROM decision_events").fetchone()
        assert after == before
    finally:
        store.close()


@pytest.mark.parametrize("action", ["reject", "keep_alive", "approve", "emit"])
def test_carried_check_accepts_carry_actions(tmp_path: Path, action: str) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        rec_id, seq = _seeded_rec_id(store)
        _insert_event(store._conn, rec_id, action, seq)
        store._conn.commit()
        rows = store._conn.execute(
            "SELECT carried_from_seq FROM decision_events"
            " WHERE recommendation_id = ? AND action = ?",
            (rec_id, action),
        ).fetchall()
        assert [row[0] for row in rows] == [seq]
    finally:
        store.close()


@pytest.mark.parametrize("action", ["propose", "reopen", "lift"])
def test_carried_check_refuses_non_carry_actions(tmp_path: Path, action: str) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        rec_id, seq = _seeded_rec_id(store)
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            _insert_event(store._conn, rec_id, action, seq)
    finally:
        store.close()

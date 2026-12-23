# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Store schema stamps: application_id, user_version, heal, and refusal.

A fresh store is created with the one schema, stamped with the
release application_id and user_version 6. A stamped store missing
a table heals it; a store from a newer DataPrune is refused rather
than misread; a store without the stamp is refused as pre-release.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.storage.sqlite_backend import CURRENT_SCHEMA_VERSION

_RACE_READY = None
_RACE_GO = None


def _init_open_race(ready, go) -> None:
    """Share the start gate with pool workers via the pool initializer."""
    global _RACE_READY, _RACE_GO
    _RACE_READY = ready
    _RACE_GO = go


def _open_store_worker(path_str: str) -> str:
    """Open a store the instant all racers are ready; report the open."""
    import os

    from store_harness import SqliteStore

    assert _RACE_READY is not None and _RACE_GO is not None
    _RACE_READY.put(os.getpid())
    assert _RACE_GO.wait(timeout=60)
    store = SqliteStore(path_str)
    try:
        return "opened"
    finally:
        store.close()


def _application_id(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA application_id").fetchone()[0])
    finally:
        conn.close()


def _table_names(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _columns(path: Path, table: str) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    finally:
        conn.close()


def _change_counter(path: Path) -> int:
    """SQLite header change counter: +1 per committed write transaction."""
    import struct

    data = path.read_bytes()
    # An empty file has no header yet: counter 0.
    return struct.unpack(">I", data[24:28])[0] if len(data) >= 28 else 0


def _schema_snapshot(path: Path) -> dict[str, tuple[list[tuple], list[tuple]]]:
    """Tables with their columns (with types/defaults) and indexes.

    Compares PRAGMA output, not sqlite_master SQL text: columns added by
    ALTER are not in the original CREATE TABLE statement.
    """
    conn = sqlite3.connect(path)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
                " AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        snapshot = {}
        for table in tables:
            columns = [tuple(row) for row in conn.execute(f"PRAGMA table_info({table})")]
            indexes = []
            for index in conn.execute(f"PRAGMA index_list({table})"):
                info = [tuple(row) for row in conn.execute(f"PRAGMA index_info({index[1]})")]
                indexes.append((index[1], index[2], index[3], info))
            snapshot[table] = (columns, sorted(indexes))
        return snapshot
    finally:
        conn.close()


def test_fresh_store_is_stamped_at_current_version(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        assert store.get("duckdb", "t", "c") is None
    finally:
        store.close()
    assert _user_version(path) == CURRENT_SCHEMA_VERSION
    assert _columns(path, "recommendations") == {
        "id",
        "adapter",
        "table_name",
        "column_name",
        "schema_fingerprint",
        "generation",
        "run_id",
        "candidate_commit",
        "created_at",
        "last_seen_run_id",
        "scan_verdict",
        "scan_verdict_blockers",
        "scan_scheduled_source",
        "relation_name",
        "source_digest",
        "version",
    }
    assert _columns(path, "decision_events") == {
        "seq",
        "recommendation_id",
        "actor",
        "recorded_at",
        "action",
        "reason",
        "prev_state",
        "new_state",
        "expires_at",
        "force",
        "request_id",
        "request_hash",
        "origin",
        "carried_from_seq",
        "owner",
    }
    assert _columns(path, "scan_runs") == {
        "seq",
        "run_id",
        "adapter",
        "table_name",
        "attempt",
        "recorded_at",
        "record_version",
        "dataprune_version",
        "evidence_fingerprint",
        "outcome",
        "error",
        "failed_stage",
        "data_source_failure_count",
        "total_columns",
        "prunable_count",
        "needs_review_count",
        "record_gzip",
    }
    assert _columns(path, "run_steps") == {
        "id",
        "run_seq",
        "step",
        "status",
        "recorded_at",
        "error",
        "columns_json",
    }
    assert _columns(path, "recommendations_refreshed") == {
        "run_id",
        "adapter",
        "table_name",
        "run_seq",
        "recorded_at",
    }
    assert _columns(path, "unevaluated_acknowledgements") == {
        "id",
        "guard",
        "reason",
        "actor",
        "recorded_at",
        "run_id",
        "adapter",
        "table_name",
        "columns_json",
        "max_decision_seq",
    }
    conn = sqlite3.connect(path)
    try:
        indexes = {
            row[1]
            for row in conn.execute("SELECT type, name FROM sqlite_master WHERE type = 'index'")
        }
    finally:
        conn.close()
    assert {"idx_rec_lookup", "idx_events_rec", "idx_events_request"} <= indexes


def test_fresh_store_schema_snapshot_matches_documented_ddl(tmp_path: Path):
    """A fresh store carries the documented tables, partial index, and journal."""
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        assert {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        } == {
            "recommendations",
            "decision_events",
            "column_presence",
            "store_meta",
            "unevaluated_acknowledgements",
            "scan_runs",
            "run_steps",
            "recommendations_refreshed",
            "scan_evidence",
        }
        request_index = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'idx_events_request'"
        ).fetchone()[0]
        assert "UNIQUE" in request_index
        assert "WHERE request_id IS NOT NULL" in request_index
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        conn.close()


def test_reopen_of_current_store_writes_nothing(tmp_path: Path):
    import os

    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns

    store = SqliteStore(path)
    try:
        assert store.get("duckdb", "t", "c") is not None
    finally:
        store.close()
    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime


def test_current_store_with_dropped_table_refuses_not_fast_path(tmp_path: Path):
    """A current store missing a table refuses instead of opening."""
    from dataprune.storage.sqlite_backend import NotAStoreError

    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE unevaluated_acknowledgements")
    conn.commit()
    conn.close()

    before = path.read_bytes()
    with pytest.raises(NotAStoreError, match="table unevaluated_acknowledgements"):
        SqliteStore(path)
    with pytest.raises(NotAStoreError, match="table unevaluated_acknowledgements"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before
    assert _user_version(path) == CURRENT_SCHEMA_VERSION


@pytest.mark.parametrize(
    "table",
    [
        "recommendations",
        "decision_events",
        "column_presence",
        "store_meta",
        "unevaluated_acknowledgements",
        "scan_runs",
        "run_steps",
        "recommendations_refreshed",
        "scan_evidence",
    ],
)
def test_dropped_table_refuses_damaged(tmp_path: Path, table: str):
    """Dropping any one table refuses the open; only store_meta is exempt.

    A store missing a required table is damaged and refused with the
    file untouched. The transient write-probe table store_meta alone
    is re-created, with every other table's rows intact.
    """
    from dataprune.storage.sqlite_backend import NotAStoreError

    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    conn = sqlite3.connect(path)
    conn.execute(f"DROP TABLE {table}")
    conn.commit()
    conn.close()

    if table == "store_meta":
        store = SqliteStore(path)
        try:
            assert "store_meta" in _schema_snapshot(path)
            probe = sqlite3.connect(path)
            try:
                assert probe.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0] == 1
                assert probe.execute("SELECT COUNT(*) FROM decision_events").fetchone()[0] == 2
            finally:
                probe.close()
        finally:
            store.close()
        assert _user_version(path) == CURRENT_SCHEMA_VERSION
        return
    before = path.read_bytes()
    with pytest.raises(NotAStoreError, match=f"table {table}"):
        SqliteStore(path)
    with pytest.raises(NotAStoreError, match=f"table {table}"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before
    assert _user_version(path) == CURRENT_SCHEMA_VERSION


def test_read_only_open_of_incomplete_store_refuses(tmp_path: Path):
    """A stamped store missing a table is not opened read-only.

    Both opens refuse a damaged store; the operator restores a
    backup or moves the file aside.
    """
    from dataprune.storage.sqlite_backend import NotAStoreError

    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE scan_runs")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    with pytest.raises(NotAStoreError):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before


def test_up_to_date_open_issues_no_write_statements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import re

    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    seen: list[str] = []
    real_connect = sqlite3.connect

    class _TracingConnection:
        """A connection recording every statement it executes."""

        def __init__(self, real: sqlite3.Connection) -> None:
            self._real = real
            real.set_trace_callback(seen.append)

        def __getattr__(self, name: str) -> object:
            return getattr(self._real, name)

        def __setattr__(self, name: str, value: object) -> None:
            if name == "_real":
                super().__setattr__(name, value)
            else:
                setattr(self._real, name, value)

    def _fake_connect(*args: object, **kwargs: object) -> _TracingConnection:
        return _TracingConnection(real_connect(*args, **kwargs))

    monkeypatch.setattr(sqlite3, "connect", _fake_connect)
    store = SqliteStore(path)
    try:
        assert store.get("duckdb", "t", "c") is not None
    finally:
        store.close()
    opened = list(seen)
    assert opened, "expected the fast path to issue read statements"
    writes = [
        statement
        for statement in opened
        if re.search(
            r"\b(BEGIN|COMMIT|ROLLBACK|INSERT|UPDATE|DELETE|ALTER|CREATE|DROP)\b"
            r"|PRAGMA\s+user_version\s*=",
            statement,
            re.IGNORECASE,
        )
    ]
    assert writes == []


def test_concurrent_first_opens_create_exactly_once(tmp_path: Path):
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    for trial in range(20):
        path = tmp_path / f"race-{trial}.db"
        # No file: every racer takes the fresh-create path at once.
        ready = ctx.Queue()
        go = ctx.Event()
        with ctx.Pool(4, initializer=_init_open_race, initargs=(ready, go)) as pool:
            pending = pool.map_async(_open_store_worker, [str(path)] * 4)
            for _ in range(4):
                assert ready.get(timeout=60)
            go.set()
            seen = pending.get(timeout=120)
        assert seen == ["opened"] * 4, seen
        assert _user_version(path) == CURRENT_SCHEMA_VERSION
        conn = sqlite3.connect(path)
        try:
            # store_meta holds only the write-probe row when used;
            # fresh creation leaves it empty.
            rows = conn.execute("SELECT COUNT(*) FROM store_meta").fetchone()[0]
            assert rows == 0, f"expected no rows, got {rows}"
            recs = conn.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
            assert recs == 0
            events = conn.execute("SELECT COUNT(*) FROM decision_events").fetchone()[0]
            assert events == 0
        finally:
            conn.close()


def test_concurrent_first_open_losers_write_nothing(tmp_path: Path):
    import multiprocessing
    import time

    path = tmp_path / "race.db"
    # An empty file: the holder takes the lock before any racing
    # opener creates the schema.
    sqlite3.connect(path).close()
    before = _change_counter(path)
    holder = sqlite3.connect(path)
    holder.execute("BEGIN IMMEDIATE")
    try:
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Queue()
        go = ctx.Event()
        with ctx.Pool(4, initializer=_init_open_race, initargs=(ready, go)) as pool:
            pending = pool.map_async(_open_store_worker, [str(path)] * 4)
            for _ in range(4):
                assert ready.get(timeout=60)
            go.set()
            # Pile the racers onto the held lock so they all enter the
            # slow path and block on BEGIN IMMEDIATE, inside the 5 s
            # busy timeout.
            time.sleep(2.0)
            holder.execute("ROLLBACK")
            seen = pending.get(timeout=120)
    finally:
        holder.close()
    assert seen == ["opened"] * 4, seen
    # Exactly one write transaction in total: the winner's creation.
    # Losers roll back; re-stamping the version would have bumped the
    # change counter once per loser.
    assert _change_counter(path) == before + 1
    assert _user_version(path) == CURRENT_SCHEMA_VERSION


def test_failed_commit_rolls_back_stamps_and_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failure between the stamps and COMMIT leaves nothing behind.

    The stamps run inside the open transaction, so rolling back must
    undo them together with the schema creation.
    """
    path = tmp_path / "rec.db"
    # No file: the open takes the fresh-create path.

    class _FailingCommitConnection:
        """A connection that fails at COMMIT; everything else delegates."""

        def __init__(self, real: sqlite3.Connection) -> None:
            self._real = real

        def __getattr__(self, name: str) -> object:
            return getattr(self._real, name)

        def __setattr__(self, name: str, value: object) -> None:
            if name == "_real":
                super().__setattr__(name, value)
            else:
                setattr(self._real, name, value)

        def commit(self) -> None:
            raise RuntimeError("injected commit failure")

    real_connect = sqlite3.connect

    def _fake_connect(*args: object, **kwargs: object) -> _FailingCommitConnection:
        return _FailingCommitConnection(real_connect(*args, **kwargs))

    monkeypatch.setattr(sqlite3, "connect", _fake_connect)
    with pytest.raises(RuntimeError, match="injected commit failure"):
        SqliteStore(path)
    assert _user_version(path) == 0
    assert _application_id(path) == 0
    assert _table_names(path) == set()


def test_newer_store_is_refused_for_writing_without_writes(tmp_path: Path):
    import os

    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns

    with pytest.raises(sqlite3.DatabaseError) as excinfo:
        SqliteStore(path)
    assert "newer DataPrune" in str(excinfo.value)
    assert f"schema v{CURRENT_SCHEMA_VERSION + 1}" in str(excinfo.value)
    assert "upgrade DataPrune" in str(excinfo.value)
    assert _user_version(path) == CURRENT_SCHEMA_VERSION + 1
    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime


def test_newer_store_is_refused_for_reading(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    store.close()
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()
    before_bytes = path.read_bytes()

    with pytest.raises(sqlite3.DatabaseError) as excinfo:
        SqliteStore(path, read_only=True)
    assert "newer DataPrune" in str(excinfo.value)
    assert path.read_bytes() == before_bytes

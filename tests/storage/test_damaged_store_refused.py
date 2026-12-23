# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A store that lost a table or place column is refused, never rebuilt.

Rebuilding would restart AUTOINCREMENT event numbers while old
acknowledgements keep their sequence numbers, and would read every
recorded keep and rejection as never recorded. The open refuses with
the missing parts named, and the file stays byte-identical. Only the
transient write-probe table ``store_meta`` is re-created.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.storage.contracts import StoreUnreadableError
from dataprune.storage.sqlite_backend import SqliteBackend


def _seeded_store(path: Path) -> None:
    """A store with a keep hold, an approval, and an acknowledgement."""
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "held", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "held", actor="u", action="keep_alive", reason="needed")
        store.propose("duckdb", "t", "ok", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "ok", actor="u", action="approve", reason="ok")
        store.record_unevaluated_acknowledgement(
            UnevaluatedAcknowledgement(
                guard="lineage",
                reason="ok",
                actor="u",
                run_id="run1",
                adapter="duckdb",
                table="t",
                columns=["ok"],
            )
        )
    finally:
        store.close()


def _drop(path: Path, *tables: str) -> None:
    conn = sqlite3.connect(path)
    try:
        for table in tables:
            conn.execute(f"DROP TABLE {table}")
        conn.commit()
    finally:
        conn.close()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_writable_open_of_store_missing_decision_events_refuses(tmp_path: Path) -> None:
    """Losing the event log refuses the open and leaves the file untouched."""
    path = tmp_path / "rec.db"
    _seeded_store(path)
    _drop(path, "decision_events")
    before = _sha256(path)
    with pytest.raises(StoreUnreadableError) as exc_info:
        SqliteBackend(path)
    assert type(exc_info.value).__name__ == "StoreDamagedError"
    assert exc_info.value.missing == ("table decision_events",)
    assert _sha256(path) == before


def test_damaged_open_through_harness_unwraps_to_damaged_error(tmp_path: Path) -> None:
    """The harness surfaces the backend's damage error with its missing parts."""
    path = tmp_path / "rec.db"
    _seeded_store(path)
    _drop(path, "decision_events")
    with pytest.raises(sqlite3.DatabaseError) as exc_info:
        SqliteStore(path)
    assert type(exc_info.value).__name__ == "DamagedStoreError"
    assert exc_info.value.missing == ("table decision_events",)


def test_read_only_open_of_store_missing_decision_events_refuses(tmp_path: Path) -> None:
    """The read-only open refuses a damaged store the same way."""
    path = tmp_path / "rec.db"
    _seeded_store(path)
    _drop(path, "decision_events")
    before = _sha256(path)
    with pytest.raises(StoreUnreadableError) as exc_info:
        SqliteBackend(path, read_only=True)
    assert type(exc_info.value).__name__ == "StoreDamagedError"
    assert exc_info.value.missing == ("table decision_events",)
    assert _sha256(path) == before


def test_store_with_both_place_columns_dropped_refuses(tmp_path: Path) -> None:
    """Missing place columns are damage: refused, naming both columns."""
    path = tmp_path / "rec.db"
    _seeded_store(path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("ALTER TABLE recommendations DROP COLUMN relation_name")
        conn.execute("ALTER TABLE recommendations DROP COLUMN source_digest")
        conn.commit()
    finally:
        conn.close()
    before = _sha256(path)
    with pytest.raises(StoreUnreadableError) as exc_info:
        SqliteBackend(path)
    assert type(exc_info.value).__name__ == "StoreDamagedError"
    assert exc_info.value.missing == (
        "column recommendations.relation_name",
        "column recommendations.source_digest",
    )
    with pytest.raises(StoreUnreadableError):
        SqliteBackend(path, read_only=True)
    assert _sha256(path) == before


def _race_events() -> tuple[object, object, object]:
    import threading

    return threading.Event(), threading.Event(), threading.Event()


def _start_creator(path: Path, ready, first_read, committed):
    """Create and stamp the schema, committing only after the first read."""
    import threading

    from dataprune.storage import sqlite_schema

    def creator() -> None:
        conn = sqlite3.connect(path, timeout=30, isolation_level=None)
        conn.execute("BEGIN IMMEDIATE")
        sqlite_schema.apply_schema(conn)
        conn.execute(f"PRAGMA application_id = {sqlite_schema.APPLICATION_ID}")
        conn.execute(f"PRAGMA user_version = {sqlite_schema.CURRENT_SCHEMA_VERSION}")
        ready.set()
        assert first_read.wait(30)
        conn.execute("COMMIT")
        committed.set()
        conn.close()

    thread = threading.Thread(target=creator)
    thread.start()
    assert ready.wait(30)
    return thread


def _patch_first_table_names(monkeypatch, first_read, committed):
    """Signal the first table listing, then wait for the racing commit."""
    from dataprune.storage import sqlite_schema

    real_table_names = sqlite_schema.table_names
    calls = 0

    def table_names(conn):
        nonlocal calls
        out = real_table_names(conn)
        calls += 1
        if calls == 1:
            first_read.set()
            committed.wait(2.0)
        return out

    monkeypatch.setattr(sqlite_schema, "table_names", table_names)


def test_writable_open_during_concurrent_first_create_opens(tmp_path: Path, monkeypatch) -> None:
    """A first create committing mid-classification opens; damage never mixes.

    Classification reads one committed state: no tables with our stamp
    from two different states can never refuse as damage with nothing
    missing.
    """
    from dataprune.storage import sqlite_schema

    path = tmp_path / "race.db"
    ready, first_read, committed = _race_events()
    thread = _start_creator(path, ready, first_read, committed)
    _patch_first_table_names(monkeypatch, first_read, committed)
    try:
        store = SqliteBackend(path)
    finally:
        thread.join(timeout=60)
        assert not thread.is_alive()
    assert committed.is_set()
    try:
        assert sqlite_schema.user_version(store._conn) == sqlite_schema.CURRENT_SCHEMA_VERSION
        assert sqlite_schema.table_names(store._conn) >= sqlite_schema.REQUIRED_TABLES
    finally:
        store.close()


def test_read_only_open_during_concurrent_first_create_refuses_clean(
    tmp_path: Path, monkeypatch
) -> None:
    """Read-only during a first create sees one state, never mixed damage.

    The snapshot predates the racing commit, so the file reads as not
    yet a store: a clean foreign refusal, never damage with nothing
    missing.
    """
    from dataprune.storage.contracts import StoreUnreadableError

    path = tmp_path / "race.db"
    ready, first_read, committed = _race_events()
    thread = _start_creator(path, ready, first_read, committed)
    _patch_first_table_names(monkeypatch, first_read, committed)
    try:
        with pytest.raises(StoreUnreadableError) as exc_info:
            SqliteBackend(path, read_only=True)
    finally:
        thread.join(timeout=60)
        assert not thread.is_alive()
    assert committed.is_set()
    assert "damaged" not in str(exc_info.value)
    assert "not a DataPrune store" in str(exc_info.value)


def test_damaged_store_error_needs_missing_parts() -> None:
    """The damage refusal cannot be built naming nothing."""
    from dataprune.storage.sqlite_schema import damaged_store_error

    with pytest.raises(AssertionError, match="missing"):
        damaged_store_error("x.db", ())


def test_store_missing_only_store_meta_opens_and_recreates_it(tmp_path: Path) -> None:
    """The transient probe table alone is re-created; decisions are untouched."""
    path = tmp_path / "rec.db"
    _seeded_store(path)
    conn = sqlite3.connect(path)
    try:
        events_before = [tuple(row) for row in conn.execute("SELECT * FROM decision_events")]
    finally:
        conn.close()
    _drop(path, "store_meta")
    store = SqliteStore(path)
    try:
        tables = {row[0] for row in store._conn.execute("SELECT name FROM sqlite_master")}
        assert "store_meta" in tables
        events_after = [tuple(row) for row in store._conn.execute("SELECT * FROM decision_events")]
        assert events_after == events_before
    finally:
        store.close()

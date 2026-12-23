# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A writable open never initializes a store inside a foreign SQLite database.

A file that already has tables but none of them are DataPrune tables
is refused cleanly (exit 1, the not-a-store message) without writing
anything. An empty SQLite file or a new path still initializes.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from helpers import TESTS_DIR
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.storage.sqlite_backend import CURRENT_SCHEMA_VERSION, NotAStoreError


def _foreign_file(
    tmp_path, name="foreign.db", *, user_version=0, application_id=0, wal=False, autoincrement=False
):
    path = tmp_path / name
    conn = sqlite3.connect(path)
    try:
        if autoincrement:
            conn.execute("CREATE TABLE other(id INTEGER PRIMARY KEY AUTOINCREMENT, x)")
        else:
            conn.execute("CREATE TABLE other(x)")
        conn.commit()
        conn.execute(f"PRAGMA user_version = {user_version}")
        conn.execute(f"PRAGMA application_id = {application_id}")
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()
    finally:
        conn.close()
    # WAL mode leaves -wal/-shm payloads behind; start the refusal
    # from a clean state so "no side files left" is meaningful.
    for suffix in ("-wal", "-shm"):
        payload = Path(str(path) + suffix)
        if payload.exists():
            payload.unlink()
    return path


def _snapshot(path):
    st = path.stat()
    return path.read_bytes(), st.st_mtime_ns


def _assert_unchanged(path, snapshot):
    assert path.read_bytes() == snapshot[0]
    assert path.stat().st_mtime_ns == snapshot[1]
    assert not Path(str(path) + "-wal").exists()
    assert not Path(str(path) + "-shm").exists()


def _tables(path):
    conn = sqlite3.connect(path)
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()
    return tables, version


@pytest.mark.parametrize("user_version", [0, 1, 7])
@pytest.mark.parametrize("application_id", [0, 12345])
def test_writable_open_of_foreign_file_refuses_without_writing(
    tmp_path, user_version, application_id
):
    """Foreign files are refused at any user_version or application_id, byte-identical.

    user_version is SQLite's generic schema field, not a DataPrune
    claim: a foreign file stamped 1 must not heal, and one stamped
    7 must not be misreported as a newer DataPrune schema. A foreign
    application_id is another application's database, not a
    pre-release store, so it stays foreign too.
    """
    path = _foreign_file(tmp_path, user_version=user_version, application_id=application_id)
    before = _snapshot(path)
    with pytest.raises(NotAStoreError, match="not a DataPrune store"):
        SqliteStore(path)
    _assert_unchanged(path, before)
    tables, version = _tables(path)
    assert tables == {"other"}
    assert version == user_version


def test_writable_open_of_foreign_wal_file_refuses_without_payloads(tmp_path):
    """A refused foreign WAL database leaves no -wal or -shm files."""
    path = _foreign_file(tmp_path, wal=True)
    before = _snapshot(path)
    with pytest.raises(NotAStoreError, match="not a DataPrune store"):
        SqliteStore(path)
    _assert_unchanged(path, before)
    tables, _version = _tables(path)
    assert tables == {"other"}


def test_writable_open_of_foreign_autoincrement_file_refuses(tmp_path):
    """An AUTOINCREMENT table (with sqlite_sequence) is still foreign."""
    path = _foreign_file(tmp_path, autoincrement=True)
    before = _snapshot(path)
    with pytest.raises(NotAStoreError, match="not a DataPrune store"):
        SqliteStore(path)
    _assert_unchanged(path, before)


def test_scan_with_foreign_store_refuses_without_writing(tmp_path, monkeypatch, cli_runner):
    """Scan with a foreign --store exits 1, file unchanged."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "foreign_tester")
    path = _foreign_file(tmp_path)
    config = TESTS_DIR.parent / "dataprune.yml.example"
    out = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--config",
            str(config),
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "is not a DataPrune store" in out.stdout + out.stderr
    tables, version = _tables(path)
    assert tables == {"other"}
    assert version == 0


def test_empty_file_still_initializes(tmp_path):
    """An empty SQLite file (no tables) still becomes a store."""
    path = tmp_path / "empty.db"
    path.touch()
    store = SqliteStore(path)
    try:
        tables, version = _tables(path)
        assert {
            "recommendations",
            "decision_events",
            "column_presence",
            "store_meta",
            "unevaluated_acknowledgements",
            "scan_runs",
            "run_steps",
            "recommendations_refreshed",
            "scan_evidence",
        } <= tables
        assert version == CURRENT_SCHEMA_VERSION
    finally:
        store.close()


def test_new_path_still_initializes(tmp_path):
    """A nonexistent path still creates and initializes a store."""
    path = tmp_path / "new.db"
    store = SqliteStore(path)
    try:
        tables, version = _tables(path)
        assert "recommendations" in tables
        assert version == CURRENT_SCHEMA_VERSION
    finally:
        store.close()


def test_damaged_store_with_some_tables_refuses_without_writing(tmp_path):
    """A store missing a table is damaged and refused, never healed.

    Only a file with NO DataPrune tables at all is foreign. A store
    missing one table (here decision_events dropped) refuses the
    open and leaves the file untouched.
    """
    path = tmp_path / "damaged.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
    finally:
        store.close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TABLE decision_events")
        conn.commit()
    finally:
        conn.close()
    snapshot = _snapshot(path)
    with pytest.raises(NotAStoreError, match="decision_events"):
        SqliteStore(path)
    with pytest.raises(NotAStoreError, match="decision_events"):
        SqliteStore(path, read_only=True)
    _assert_unchanged(path, snapshot)


def test_store_with_every_table_dropped_refuses_without_writing(tmp_path):
    """A stamped store that lost every table is damaged, never fresh.

    Only sqlite_sequence is left, which is SQLite-internal, not a
    user table, but the stamp claims a store: the open refuses and
    leaves the file untouched.
    """
    path = tmp_path / "stripped.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
    finally:
        store.close()
    conn = sqlite3.connect(path)
    try:
        for table in (
            "recommendations",
            "decision_events",
            "column_presence",
            "store_meta",
            "unevaluated_acknowledgements",
            "scan_runs",
            "run_steps",
            "recommendations_refreshed",
            "scan_evidence",
        ):
            conn.execute(f"DROP TABLE {table}")
        conn.commit()
    finally:
        conn.close()
    snapshot = _snapshot(path)
    with pytest.raises(NotAStoreError, match="damaged DataPrune store"):
        SqliteStore(path)
    with pytest.raises(NotAStoreError, match="damaged DataPrune store"):
        SqliteStore(path, read_only=True)
    _assert_unchanged(path, snapshot)

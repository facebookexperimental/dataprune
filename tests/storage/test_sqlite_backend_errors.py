# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Backend error translation: sqlite3 errors become storage errors at the boundary."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest
from helpers import fixture_path, make_run_record
from store_harness import SqliteStore

from dataprune.core.runs import StoredRun
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)
from dataprune.storage.sqlite_backend import (
    CURRENT_SCHEMA_VERSION,
    NotAStoreError,
    SqliteBackend,
    _translate_errors,
)
from dataprune.storage.sqlite_schema import newer_store_error, unsupported_store_error


def _busy_error() -> sqlite3.OperationalError:
    """A lock error carrying its SQLite code, as a real lock would."""
    error = sqlite3.OperationalError("database is locked")
    error.sqlite_errorcode = 5
    return error


@pytest.mark.parametrize(
    ("exc", "cls", "message"),
    [
        (_busy_error(), StoreBusyError, "database is locked"),
        (
            sqlite3.OperationalError("attempt to write a readonly database"),
            StoreReadOnlyError,
            "attempt to write a readonly database",
        ),
        (sqlite3.OperationalError("disk I/O error"), StoreUnavailableError, "disk I/O error"),
        (
            sqlite3.DatabaseError("file is not a database"),
            StoreUnreadableError,
            "file is not a database",
        ),
        (NotAStoreError("not a store"), StoreUnreadableError, "not a store"),
        (unsupported_store_error(), StoreUnreadableError, "older DataPrune version"),
        (newer_store_error(99), StoreTooNewError, "schema v99"),
    ],
)
def test_translate_errors_maps_each_shape(exc, cls, message):
    with (
        pytest.raises(cls, match=message) as excinfo,
        _translate_errors(Path("x.db")),
    ):
        raise exc
    assert str(excinfo.value) == str(exc)
    assert excinfo.value.wrapped is exc


def test_translate_errors_definitive_read_only(tmp_path: Path):
    with (
        pytest.raises(StoreReadOnlyError) as excinfo,
        _translate_errors(tmp_path / "x.db"),
    ):
        raise sqlite3.OperationalError("attempt to write a readonly database")
    assert excinfo.value.definitive is True


@pytest.mark.requires_nonroot
def test_translate_errors_unable_to_open_is_read_only_only_when_unwritable(tmp_path: Path):
    locked_dir = tmp_path / "locked"
    locked_dir.mkdir()
    os.chmod(locked_dir, 0o555)
    try:
        with (
            pytest.raises(StoreReadOnlyError) as excinfo,
            _translate_errors(locked_dir / "x.db"),
        ):
            raise sqlite3.OperationalError("unable to open database file")
        assert excinfo.value.definitive is False
    finally:
        os.chmod(locked_dir, 0o755)
    with (
        pytest.raises(StoreUnavailableError) as excinfo,
        _translate_errors(tmp_path / "x.db"),
    ):
        raise sqlite3.OperationalError("unable to open database file")
    assert type(excinfo.value) is StoreUnavailableError


def test_translate_errors_passes_non_sqlite_through():
    original = RuntimeError("boom")
    with (
        pytest.raises(RuntimeError) as excinfo,
        _translate_errors(Path("x.db")),
    ):
        raise original
    assert excinfo.value is original


def _v1_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "v1.db"
    dest.write_bytes(fixture_path("v1-store.db").read_bytes())
    return dest


def _v2_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "v2.db"
    dest.write_bytes(fixture_path("v2-store.db").read_bytes())
    return dest


@pytest.mark.parametrize("copy", [_v1_copy, _v2_copy])
def test_backend_refuses_old_store_as_unreadable(tmp_path: Path, copy):
    path = copy(tmp_path)
    with pytest.raises(StoreUnreadableError, match="older DataPrune version"):
        SqliteBackend(path)


def test_backend_refuses_garbage_and_foreign_as_unreadable(tmp_path: Path):
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"not a database")
    with pytest.raises(StoreUnreadableError, match="file is not a database"):
        SqliteBackend(garbage)
    foreign = tmp_path / "foreign.db"
    conn = sqlite3.connect(foreign)
    try:
        conn.execute("CREATE TABLE other (x TEXT)")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(StoreUnreadableError, match="not a DataPrune store"):
        SqliteBackend(foreign)


def test_backend_refuses_newer_store_as_too_new(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(StoreTooNewError, match=f"schema v{CURRENT_SCHEMA_VERSION + 1}"):
        SqliteBackend(path)


@pytest.mark.requires_nonroot
def test_backend_check_writable_read_only_is_definitive(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    os.chmod(path, 0o444)
    try:
        backend = SqliteBackend(path)
        try:
            with pytest.raises(StoreReadOnlyError) as excinfo:
                backend.check_writable()
            assert excinfo.value.definitive is True
            assert str(excinfo.value) == "attempt to write a readonly database"
        finally:
            backend.close()
    finally:
        os.chmod(path, 0o644)


@pytest.mark.requires_nonroot
def test_backend_open_unwritable_directory_is_read_only_not_definitive(tmp_path: Path):
    locked_dir = tmp_path / "locked"
    locked_dir.mkdir()
    os.chmod(locked_dir, 0o555)
    try:
        with pytest.raises(StoreReadOnlyError) as excinfo:
            SqliteBackend(locked_dir / "new.db")
        assert excinfo.value.definitive is False
        assert str(excinfo.value) == "unable to open database file"
    finally:
        os.chmod(locked_dir, 0o755)


def test_backend_open_busy_is_busy_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.1")
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    holder = sqlite3.connect(path)
    try:
        holder.execute("BEGIN EXCLUSIVE")
        with pytest.raises(StoreBusyError, match="database is locked") as excinfo:
            SqliteBackend(path)
        assert str(excinfo.value) == "database is locked"
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_backend_open_unsupported_store_raises_typed_error(tmp_path: Path):
    """Opening an unsupported store raises the typed error, not the sqlite3 one."""
    path = _v1_copy(tmp_path)
    with pytest.raises(StoreUnreadableError) as excinfo:
        SqliteBackend(path)
    assert not isinstance(excinfo.value, sqlite3.DatabaseError)
    assert "older DataPrune version" in str(excinfo.value)
    assert isinstance(excinfo.value.wrapped, sqlite3.DatabaseError)


def test_services_reraise_the_identical_storage_error():
    """The services propagate storage errors as-is: the identical object."""
    from fakes_storage import FakeDecisionRepo, FakeRunRepo

    from dataprune.core.recommendations import UnevaluatedAcknowledgement
    from dataprune.services.recommendations import RecommendationService
    from dataprune.services.runs import RunService

    original = sqlite3.OperationalError("disk I/O error")
    error = StoreUnavailableError(original)
    recs = RecommendationService(FakeDecisionRepo(fail_with=error))
    run_repo = FakeRunRepo(fail_with=error)
    runs = RunService(run_repo, run_repo)
    ack = UnevaluatedAcknowledgement(
        guard="usage",
        reason="accepted",
        actor="u",
        run_id="run1",
        adapter="duckdb",
        table="t",
        columns=["c"],
    )
    dummy = StoredRun(
        seq=1,
        record=make_run_record(run_id="run1"),
        attempt=1,
        evidence_status="pending",
        proposals_status="pending",
    )
    for service_obj, method, args in (
        (recs, "get", ("duckdb", "t", "c")),
        (recs, "list", ()),
        (recs, "events", ("duckdb", "t", "c")),
        (recs, "approved_columns", ("duckdb", "t")),
        (recs, "note_keep_alive_expired", ("duckdb", "t", "c")),
        (recs, "note_reject_expired", ("duckdb", "t", "c")),
        (recs, "record_unevaluated_acknowledgement", (ack,)),
        (recs, "unevaluated_acknowledgements", ()),
        (runs, "latest_run", ("duckdb", "t")),
        (runs, "run_by_id", ("run1",)),
        (runs, "runs_for_id", ("run1",)),
        (runs, "list_runs", ()),
        (runs, "run_tables", ()),
        (runs, "evidence_for_run", (dummy,)),
    ):
        with pytest.raises(StoreUnavailableError) as excinfo:
            getattr(service_obj, method)(*args)
        assert excinfo.value is error


def test_save_table_scan_record_run_reraises_the_identical_storage_error():
    """save_table_scan propagates a run-row failure: the identical object.

    (The evidence/proposals carried cases are covered by the
    scan_save outcome tests.)
    """
    from fakes_storage import FakeDecisionRepo, FakeRunRepo

    from dataprune.services.recommendations import RecommendationService
    from dataprune.services.runs import RunService
    from dataprune.services.scan_save import save_table_scan

    original = sqlite3.OperationalError("disk I/O error")
    error = StoreUnavailableError(original)
    run_repo = FakeRunRepo(fail_with=error)
    runs = RunService(run_repo, run_repo)
    recs = RecommendationService(FakeDecisionRepo())
    with pytest.raises(StoreUnavailableError) as excinfo:
        save_table_scan(runs, recs, make_run_record(run_id="run1"))
    assert excinfo.value is error


def test_conn_setter_reaches_backend(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        orig = store._conn
        other = sqlite3.connect(tmp_path / "other.db")
        try:
            store._conn = other
            assert store._repo._conn is other
            assert store._conn is other
        finally:
            store._conn = orig
            other.close()
    finally:
        store.close()

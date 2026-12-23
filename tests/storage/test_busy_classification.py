# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Busy classification: by contract in core, by SQLite code at the backend boundary.

``is_busy_error`` recognizes the storage contract type: the backend
marks a lock failure by raising ``StoreBusyError``, and that type is
the whole signal. A path such as unlocked/ or busybox/ inside a "not
a store" message must not read as a busy failure (retrying it never
helps). "Not a store" is its own exception type, so classification
cannot mistake it for a lock.

The SQLite code classification lives in the backend, next to the
translation that raises ``StoreBusyError``: by error code only, never
by substring, and an error without a code reads as not busy.
"""

from __future__ import annotations

import sqlite3

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.busy import busy_timeout_seconds, is_busy_error
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreUnavailableError,
    StoreUnreadableError,
)
from dataprune.storage.sqlite_backend import (
    NotAStoreError,
    _is_busy_error,
    _is_definitive_read_only_error,
    _is_read_only_error,
    _translate_errors,
)


class _CodedError(sqlite3.OperationalError):
    """OperationalError with a fixed sqlite_errorcode."""


def _with_code(code: int | None, message: str) -> sqlite3.OperationalError:
    error = _CodedError(message)
    if code is not None:
        error.sqlite_errorcode = code
    return error


@pytest.mark.parametrize(
    "code, expected",
    [
        (5, True),  # SQLITE_BUSY
        (6, True),  # SQLITE_LOCKED
        (517, True),  # SQLITE_BUSY_SNAPSHOT folds to BUSY
        (262, True),  # SQLITE_LOCKED_SHAREDCACHE folds to LOCKED
        (261, True),  # SQLITE_BUSY_RECOVERY folds to BUSY
        (14, False),  # SQLITE_CANTOPEN is not a lock
        (1, False),  # SQLITE_ERROR is not a lock
    ],
)
def test_backend_busy_error_classifies_by_code(code, expected):
    assert _is_busy_error(_with_code(code, "database is locked")) is expected


@pytest.mark.parametrize(
    "message",
    [
        "database is locked",
        "database table is locked",
        "cannot start a transaction within a transaction",
        "unable to open database file",
        "unlocked/notastore.db is not a DataPrune store",
        "busybox/notastore.db is not a DataPrune store",
    ],
)
def test_backend_busy_error_without_code_is_not_busy(message):
    # No sqlite_errorcode attribute (a Python-raised error): an error
    # without a code reads as not busy, however lock-like the message.
    assert _is_busy_error(sqlite3.OperationalError(message)) is False


def test_backend_codeless_lock_message_is_unavailable():
    """A code-less "database is locked" translates to unavailable, not busy."""
    with (
        pytest.raises(StoreUnavailableError, match="database is locked"),
        _translate_errors(None),
    ):
        raise sqlite3.OperationalError("database is locked")


def test_backend_read_only_classification():
    assert (
        _is_definitive_read_only_error(
            sqlite3.OperationalError("attempt to write a readonly database")
        )
        is True
    )
    assert (
        _is_definitive_read_only_error(sqlite3.OperationalError("unable to open database file"))
        is False
    )
    assert _is_read_only_error(sqlite3.OperationalError("unable to open database file")) is True
    assert _is_read_only_error(sqlite3.OperationalError("disk I/O error")) is False


def test_busy_error_is_the_contract_type():
    """The type is the mark, however the busy error was built."""
    assert is_busy_error(StoreBusyError(sqlite3.OperationalError("database is locked"))) is True
    assert is_busy_error(StoreBusyError("database is locked")) is True
    assert is_busy_error(StoreBusyError("store is busy")) is True


def test_busy_error_rejects_other_failures():
    assert is_busy_error(StoreUnavailableError(sqlite3.OperationalError("disk I/O error"))) is False
    assert (
        is_busy_error(StoreUnreadableError(sqlite3.DatabaseError("file is not a database")))
        is False
    )
    # A raw backend error that escapes translation reads as not busy.
    assert is_busy_error(sqlite3.OperationalError("database is locked")) is False
    assert is_busy_error(ValueError("database is locked")) is False


def test_not_a_store_is_its_own_type(tmp_path):
    """Opening a non-store file read-only raises NotAStoreError, not busy."""
    path = tmp_path / "unlocked" / "notastore.db"
    path.parent.mkdir()
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE other(x)")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(NotAStoreError, match="not a DataPrune store"):
        SqliteStore(path, read_only=True)
    assert not is_busy_error(NotAStoreError("unlocked/notastore.db is not a store"))


@pytest.mark.parametrize("dirname", ["unlocked", "busybox", "blocked_cols"])
def test_cli_path_in_not_a_store_message_is_not_busy(tmp_path, monkeypatch, cli_runner, dirname):
    """A path containing locked/busy words must not print the busy line."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / dirname / "notastore.db"
    path.parent.mkdir()
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE other(x)")
        conn.commit()
    finally:
        conn.close()
    out = cli_runner.invoke(cli, ["history", "--table", "t", "--store", str(path)])
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "is not a DataPrune store" in out.stdout + out.stderr
    assert "store is busy" not in out.stdout + out.stderr


@pytest.fixture(autouse=True)
def _clean_timeout_env(monkeypatch):
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)


def test_busy_timeout_default_is_30(monkeypatch) -> None:
    assert busy_timeout_seconds() == 30.0
    assert busy_timeout_seconds(None) == 30.0


def test_busy_timeout_explicit_wins_over_default(monkeypatch) -> None:
    assert busy_timeout_seconds(7.5) == 7.5


def test_busy_timeout_env_wins_over_explicit(monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "5")
    assert busy_timeout_seconds(7.5) == 5.0


def test_busy_timeout_blank_env_means_unset(monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "   ")
    assert busy_timeout_seconds(7.5) == 7.5
    assert busy_timeout_seconds() == 30.0


@pytest.mark.parametrize("bad", ["abc", "10000", "0.05", "nan", "inf", "-inf"])
def test_busy_timeout_bad_env_refused(bad: str, monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", bad)
    with pytest.raises(ValueError, match="DATAPRUNE_STORE_BUSY_TIMEOUT"):
        busy_timeout_seconds()


@pytest.mark.parametrize("bad", [0.05, 10000, float("nan"), float("inf")])
def test_busy_timeout_bad_explicit_refused(bad: float, monkeypatch) -> None:
    with pytest.raises(ValueError, match="busy_timeout_seconds"):
        busy_timeout_seconds(bad)


@pytest.mark.parametrize("good", [0.1, 3600.0, 30.0])
def test_busy_timeout_bounds_accepted(good: float, monkeypatch) -> None:
    assert busy_timeout_seconds(good) == good

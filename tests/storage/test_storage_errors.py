# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Storage errors keep the wrapped message and cause."""

from __future__ import annotations

import sqlite3

import pytest

from dataprune.storage.contracts import (
    StorageError,
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


@pytest.mark.parametrize(
    ("cls", "original"),
    [
        (StorageError, sqlite3.DatabaseError("boom")),
        (StoreUnavailableError, sqlite3.OperationalError("disk I/O error")),
        (StoreBusyError, sqlite3.OperationalError("database is locked")),
        (StoreUnreadableError, sqlite3.DatabaseError("file is not a database")),
        (StoreTooNewError, sqlite3.DatabaseError("newer schema")),
    ],
)
def test_storage_error_keeps_message_and_cause(cls, original):
    err = cls(original)
    assert str(err) == str(original)
    assert err.__cause__ is original
    assert err.wrapped is original


def test_storage_error_from_plain_message():
    err = StoreBusyError("database is locked")
    assert str(err) == "database is locked"
    assert err.__cause__ is None
    assert err.wrapped is None


def test_wrapped_survives_from_none():
    original = sqlite3.OperationalError("database is locked")
    try:
        raise StoreBusyError(original) from None
    except StoreBusyError as err:
        assert err.wrapped is original


def test_store_read_only_carries_definitive():
    err = StoreReadOnlyError(
        sqlite3.OperationalError("attempt to write a readonly database"), definitive=True
    )
    assert err.definitive is True
    assert str(err) == "attempt to write a readonly database"
    assert isinstance(err.__cause__, sqlite3.OperationalError)
    assert (
        StoreReadOnlyError(
            sqlite3.OperationalError("unable to open database file"), definitive=False
        ).definitive
        is False
    )


def test_storage_error_hierarchy():
    assert issubclass(StoreUnavailableError, StorageError)
    assert issubclass(StoreBusyError, StoreUnavailableError)
    assert issubclass(StoreReadOnlyError, StoreUnavailableError)
    assert issubclass(StoreUnreadableError, StorageError)
    assert issubclass(StoreTooNewError, StorageError)

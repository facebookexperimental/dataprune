# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DATAPRUNE_STORE_BUSY_TIMEOUT: default 30 s, validated, honored."""

from __future__ import annotations

import pytest
from store_harness import SqliteStore

from dataprune.storage.sqlite_backend import _busy_timeout_seconds


@pytest.mark.parametrize("raw, expected", [("", 30.0), ("2.5", 2.5), (" 10 ", 10.0)])
def test_busy_timeout_parses(monkeypatch, raw, expected):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raw)
    assert _busy_timeout_seconds() == expected


def test_busy_timeout_defaults_without_env(monkeypatch):
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    assert _busy_timeout_seconds() == 30.0


@pytest.mark.parametrize(
    "raw",
    ["0", "-1", "abc", "nan", "inf", "-inf", "1.2.3", "0.099", "0.0004", "1e-9"],
)
def test_busy_timeout_rejects_invalid(monkeypatch, tmp_path, raw):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raw)
    with pytest.raises(ValueError, match="between 0.1 and 3600"):
        SqliteStore(tmp_path / "rec.db")
    with pytest.raises(ValueError, match="between 0.1 and 3600"):
        SqliteStore(tmp_path / "rec.db", read_only=True)


@pytest.mark.parametrize("raw", ["3600.001", "2147484", "1e10", "30_000"])
def test_busy_timeout_rejects_overflow_range(monkeypatch, tmp_path, raw):
    """Out-of-range values used to truncate/overflow to a zero timeout."""
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raw)
    with pytest.raises(ValueError, match="between 0.1 and 3600"):
        SqliteStore(tmp_path / "rec.db")


@pytest.mark.parametrize("raw, expected", [("0.1", 0.1), ("3600", 3600.0), ("+5", 5.0)])
def test_busy_timeout_accepts_boundaries(monkeypatch, raw, expected):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raw)
    assert _busy_timeout_seconds() == expected


@pytest.mark.parametrize("raw, millis", [("0.1", 100), ("3600", 3600000)])
def test_busy_timeout_bounds_reach_sqlite(monkeypatch, tmp_path, raw, millis):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raw)
    store = SqliteStore(tmp_path / "rec.db")
    try:
        assert store._conn.execute("PRAGMA busy_timeout").fetchone()[0] == millis
    finally:
        store.close()


def test_busy_timeout_reaches_sqlite(monkeypatch, tmp_path):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "2")
    store = SqliteStore(tmp_path / "rec.db")
    try:
        assert store._conn.execute("PRAGMA busy_timeout").fetchone()[0] == 2000
    finally:
        store.close()


def test_busy_timeout_default_reaches_sqlite(monkeypatch, tmp_path):
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    store = SqliteStore(tmp_path / "rec.db")
    try:
        assert store._conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    finally:
        store.close()

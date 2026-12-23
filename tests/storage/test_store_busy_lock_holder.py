# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A lock holder stalled past the old 5 s budget must not fail openers.

A holder stalled longer than 5 s but less than the 30 s busy timeout:
openers and approve wait it out and succeed. A holder stalled past the
configured timeout: approve fails with one clean busy line, exit 1,
and the store is unchanged.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _seed(store_path: Path) -> None:
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
    finally:
        store.close()


def _hold(store_path: Path, seconds: float, acquired: threading.Event) -> None:
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("BEGIN EXCLUSIVE")
        acquired.set()
        time.sleep(seconds)
        conn.execute("ROLLBACK")
    finally:
        conn.close()


def test_holder_within_timeout_openers_and_approve_succeed(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "holder_tester")
    # Isolate CWD: run from tmp_path so the run touches nothing outside it.
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    acquired = threading.Event()
    holder = threading.Thread(target=_hold, args=(store_path, 6, acquired))
    holder.start()
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        # Both the opener and the CLI wait out the 6 s hold (< 30 s timeout).
        store = SqliteStore(store_path)
        try:
            assert store.get("duckdb", "t", "c") is not None
        finally:
            store.close()
    finally:
        holder.join(timeout=20)
    acquired = threading.Event()
    holder = threading.Thread(target=_hold, args=(store_path, 6, acquired))
    holder.start()
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        out = StrictCliRunner().invoke(
            cli,
            [
                "approve",
                "--table",
                "t",
                "--column",
                "c",
                "--reason",
                "ok",
                "--store",
                str(store_path),
            ],
        )
        assert out.exit_code == 0, out.output
    finally:
        holder.join(timeout=20)
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
        assert rec is not None and rec.state.value == "approved"
    finally:
        store.close()


def test_holder_past_timeout_approve_fails_clean_and_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "2")
    monkeypatch.setenv("DATAPRUNE_ACTOR", "holder_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    acquired = threading.Event()
    holder = threading.Thread(target=_hold, args=(store_path, 5, acquired))
    holder.start()
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        started = time.time()
        out = StrictCliRunner().invoke(
            cli,
            [
                "approve",
                "--table",
                "t",
                "--column",
                "c",
                "--reason",
                "ok",
                "--store",
                str(store_path),
            ],
        )
        elapsed = time.time() - started
        assert out.exit_code == 1, out.output
        assert "busy" in out.output
        assert "Traceback" not in out.output
        # Fails at the 2 s timeout, long before the 5 s hold releases.
        assert elapsed < 4, elapsed
    finally:
        holder.join(timeout=20)
    # Nothing was recorded: the store still holds only the seed proposal.
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
        assert rec is not None and rec.state.value == "proposed"
        assert [e.action.value for e in rec.events] == ["propose"]
    finally:
        store.close()


def test_opener_past_timeout_raises_locked(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "1")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    acquired = threading.Event()
    holder = threading.Thread(target=_hold, args=(store_path, 4, acquired))
    holder.start()
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            SqliteStore(store_path)
    finally:
        holder.join(timeout=20)
    # After the holder releases, the store opens and is unchanged.
    assert os.path.exists(store_path)
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
        assert rec is not None and rec.state.value == "proposed"
    finally:
        store.close()

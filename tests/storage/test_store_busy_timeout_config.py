# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""store.busy_timeout_seconds: the config value reaches the connection.

Covers the config value reaching the connection, the env var beating
the config value, an invalid config value refused at load naming the
key, an invalid env value refused naming the variable, and a
lock-holder run with a 1 s timeout from config.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig


def _pragma(store: SqliteStore) -> int:
    return store._conn.execute("PRAGMA busy_timeout").fetchone()[0]


def test_config_value_reaches_connection(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    store = SqliteStore(tmp_path / "a.db", busy_timeout_seconds=5.0)
    try:
        assert _pragma(store) == 5000
    finally:
        store.close()


def test_env_beats_config(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "7")
    store = SqliteStore(tmp_path / "a.db", busy_timeout_seconds=5.0)
    try:
        assert _pragma(store) == 7000
    finally:
        store.close()


def test_default_is_30s(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    store = SqliteStore(tmp_path / "a.db")
    try:
        assert _pragma(store) == 30000
    finally:
        store.close()


def test_invalid_config_value_refused_at_load(tmp_path) -> None:
    (tmp_path / "bad.yml").write_text("store:\n  busy_timeout_seconds: 0.01\n", encoding="utf-8")
    with pytest.raises(Exception, match="store.busy_timeout_seconds"):
        DataPruneConfig.from_yaml(tmp_path / "bad.yml")
    (tmp_path / "bad.yml").write_text("store:\n  busy_timeout_seconds: hello\n", encoding="utf-8")
    with pytest.raises(Exception, match="store.busy_timeout_seconds"):
        DataPruneConfig.from_yaml(tmp_path / "bad.yml")
    (tmp_path / "bad.yml").write_text("store:\n  busy_timeout_seconds: true\n", encoding="utf-8")
    with pytest.raises(Exception, match="store.busy_timeout_seconds"):
        DataPruneConfig.from_yaml(tmp_path / "bad.yml")


def test_invalid_env_value_refused_naming_variable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "banana")
    with pytest.raises(Exception, match="DATAPRUNE_STORE_BUSY_TIMEOUT"):
        SqliteStore(tmp_path / "a.db")
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.01")
    with pytest.raises(Exception, match="DATAPRUNE_STORE_BUSY_TIMEOUT"):
        SqliteStore(tmp_path / "a.db")


def test_config_timeout_governs_lock_wait(tmp_path, monkeypatch, cli_runner) -> None:
    """A 1 s timeout from config fails a lock wait that the default would ride out."""
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "timeout_tester")
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
    finally:
        store.close()
    (tmp_path / "dataprune.yml").write_text("store:\n  busy_timeout_seconds: 1\n", encoding="utf-8")
    holder, acquired, released = _hold_lock(store_path, 8)
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        started = time.time()
        result = cli_runner.invoke(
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
                "--config",
                str(tmp_path / "dataprune.yml"),
            ],
        )
        elapsed = time.time() - started
        assert result.exit_code == 1, result.stdout + result.stderr
        assert "busy" in result.stderr
        assert "Traceback" not in result.stdout
        assert "Traceback" not in result.stderr
        # The command gave up at the 1 s config timeout, before the lock
        # was released: it had already returned while `released` was unset.
        assert not released.is_set(), "command returned only after the lock released"
        assert elapsed < 5, elapsed
    finally:
        holder.join(timeout=20)
    assert released.is_set(), "holder never released the lock"
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
        assert rec is not None and rec.state.value == "proposed"
    finally:
        store.close()


def _hold_lock(
    store_path: Path, seconds: float
) -> tuple[threading.Thread, threading.Event, threading.Event]:
    acquired = threading.Event()
    released = threading.Event()

    def _hold() -> None:
        conn = sqlite3.connect(store_path)
        try:
            conn.execute("BEGIN EXCLUSIVE")
            acquired.set()
            time.sleep(seconds)
            released.set()
            conn.execute("ROLLBACK")
        finally:
            conn.close()

    holder = threading.Thread(target=_hold)
    holder.start()
    return holder, acquired, released


def test_history_honors_config_timeout_when_path_from_config(
    tmp_path, monkeypatch, cli_runner
) -> None:
    """History with a config-resolved store uses the config's busy timeout."""
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
    finally:
        store.close()
    (tmp_path / "dataprune.yml").write_text(
        f"store:\n  path: {store_path}\n  busy_timeout_seconds: 1\n", encoding="utf-8"
    )
    holder, acquired, released = _hold_lock(store_path, 8)
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        started = time.time()
        result = cli_runner.invoke(
            cli, ["history", "--table", "t", "--config", str(tmp_path / "dataprune.yml")]
        )
        elapsed = time.time() - started
        assert result.exit_code == 1, result.stdout + result.stderr
        assert "busy" in result.stderr
        assert "Traceback" not in result.stdout
        assert "Traceback" not in result.stderr
        # The command gave up at the 1 s config timeout, before the lock
        # was released: it had already returned while `released` was unset.
        assert not released.is_set(), "command returned only after the lock released"
        assert elapsed < 5, elapsed
    finally:
        holder.join(timeout=20)
    assert released.is_set(), "holder never released the lock"


def test_history_ignores_config_timeout_when_path_from_flag(
    tmp_path, monkeypatch, cli_runner
) -> None:
    """History with --store ignores the config's busy timeout (env/default apply)."""
    monkeypatch.delenv("DATAPRUNE_STORE_BUSY_TIMEOUT", raising=False)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
    finally:
        store.close()
    (tmp_path / "dataprune.yml").write_text(
        f"store:\n  path: {store_path}\n  busy_timeout_seconds: 1\n", encoding="utf-8"
    )
    holder, acquired, _released = _hold_lock(store_path, 3)
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        result = cli_runner.invoke(
            cli,
            [
                "history",
                "--table",
                "t",
                "--store",
                str(store_path),
                "--config",
                str(tmp_path / "dataprune.yml"),
            ],
        )
        # The 30 s default waits out the 3 s hold: the config value is ignored.
        assert result.exit_code == 0, result.stdout + result.stderr
    finally:
        holder.join(timeout=20)

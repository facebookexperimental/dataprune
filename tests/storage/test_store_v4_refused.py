# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A v4 store is refused at open; its holds re-add cleanly on v6.

The fixture holds three proposals, two keeps (one expiring
2099-12-31) and one rejection. The open refuses it, history exits
1 with the re-add message, and the message's commands recreate
the holds on a fresh v6 store.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import cli

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "stores" / "v4_store.sql"


def _v4_file(tmp_path: Path) -> Path:
    path = tmp_path / "v4.db"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(FIXTURE.read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
    return path


def _v4_holds(path: Path) -> list[tuple[str, str, str, str | None]]:
    """(command, column, reason, expiry) for each keep and rejection."""
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT r.column_name, e.action, e.reason, e.expires_at"
            " FROM decision_events e JOIN recommendations r ON e.recommendation_id = r.id"
            " WHERE e.action IN ('keep_alive', 'reject')"
            " ORDER BY e.seq"
        ).fetchall()
    finally:
        conn.close()
    return [
        (
            ["hold", "add"] if action == "keep_alive" else ["reject"],
            column,
            reason,
            expires_at,
        )
        for column, action, reason, expires_at in rows
    ]


def test_v4_store_refused_and_holds_readded(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Refuse the v4 file everywhere; its holds re-add on a v6 store."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "e2e_reviewer")
    path = _v4_file(tmp_path)
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune"):
        SqliteStore(path)
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before

    history = cli_runner.invoke(cli, ["history", "--table", "t", "--store", str(path)])
    assert history.exit_code == 1, history.stderr
    assert "older DataPrune version" in history.stderr
    assert "dataprune reject --table <table>" in history.stderr
    assert path.read_bytes() == before

    fresh = tmp_path / "v6.db"
    seeded = SqliteStore(fresh)
    try:
        for column in ("a", "b", "c"):
            seeded.propose("duckdb", "t", column, schema_fingerprint="fp", run_id="run1")
    finally:
        seeded.close()
    for command, column, reason, expires_at in _v4_holds(path):
        args = [
            *command,
            "--table",
            "t",
            "--column",
            column,
            "--adapter",
            "duckdb",
            "--reason",
            reason,
            "--store",
            str(fresh),
        ]
        if expires_at is not None:
            args += ["--expires-at", expires_at]
        elif command == ["reject"]:
            args += ["--no-expiry"]
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
    check = SqliteStore(fresh)
    try:
        for _command, column, reason, expires_at in _v4_holds(path):
            rec = check.get("duckdb", "t", column)
            assert rec is not None
            event = rec.events[-1]
            assert event.reason == reason
            assert event.expires_at == expires_at
    finally:
        check.close()


def test_fresh_store_stamped_6(tmp_path: Path) -> None:
    """A fresh store stamps schema version 6."""
    path = tmp_path / "fresh.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6
    finally:
        conn.close()

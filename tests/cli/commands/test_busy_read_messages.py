# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Read-only commands on a busy store use read wording, never "nothing was recorded".

`evidence` previously printed the raw "database is locked"; `history`
and `checklist` printed the write-oriented busy line. All three now
print "could not read the store: ... busy ... retry".
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from helpers import make_run_record
from store_harness import SqliteStore

from dataprune.cli.app import cli


def _seed(store_path: Path) -> None:
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "synthetic_wide_table", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()


def _hold_exclusive(store_path: Path) -> sqlite3.Connection:
    """Hold an EXCLUSIVE lock on the store for the duration of the test."""
    conn = sqlite3.connect(store_path)
    conn.execute("BEGIN EXCLUSIVE")
    return conn


@pytest.mark.parametrize(
    "args",
    [
        ["evidence", "--table", "synthetic_wide_table"],
        ["history", "--table", "synthetic_wide_table", "--column", "c"],
    ],
    ids=["evidence", "history"],
)
def test_read_only_commands_on_busy_store_use_read_wording(tmp_path, monkeypatch, cli_runner, args):
    """Evidence and history on a busy store name the read failure, cleanly."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "1")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    holder = _hold_exclusive(store_path)
    store_flag = "--store" if args[0] == "history" else "--store"
    try:
        out = cli_runner.invoke(cli, [*args, store_flag, str(store_path)])
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert out.exit_code == 1, out.stdout + out.stderr
    combined = out.stdout + out.stderr
    assert "Traceback" not in combined
    assert "database is locked" not in combined
    assert "could not read the store" in combined
    assert "nothing was recorded" not in combined


def test_checklist_on_busy_store_uses_read_wording(tmp_path, monkeypatch, cli_runner):
    """Checklist on a busy store uses the read wording."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "1")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    from helpers import seed_run

    record = make_run_record(["c"], run_id="run1", table="synthetic_wide_table")
    seed_run(store_path, record)
    holder = _hold_exclusive(store_path)
    try:
        out = cli_runner.invoke(
            cli,
            [
                "checklist",
                "--store",
                str(store_path),
            ],
        )
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert out.exit_code == 1, out.stdout + out.stderr
    combined = out.stdout + out.stderr
    assert "Traceback" not in combined
    assert "database is locked" not in combined
    assert "could not read the store" in combined
    assert "nothing was recorded" not in combined

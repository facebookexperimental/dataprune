# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A read-only store that is empty or garbage fails closed, not KEEP."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
circuit_breaker:
  max_prune_fraction: 0.5
store:
  path: dataprune.db
"""


@pytest.mark.parametrize("payload", [b"", b"this is not sqlite"])
def test_read_only_open_rejects_unusable_store(tmp_path: Path, payload: bytes) -> None:
    (tmp_path / "rec.db").write_bytes(payload)
    with pytest.raises(sqlite3.DatabaseError):
        SqliteStore(tmp_path / "rec.db", read_only=True)


def test_read_only_open_rejects_store_missing_a_table(tmp_path: Path) -> None:
    store_path = tmp_path / "rec.db"
    SqliteStore(store_path).close()
    conn = sqlite3.connect(store_path)
    conn.execute("DROP TABLE column_presence")
    conn.commit()
    conn.close()
    with pytest.raises(sqlite3.DatabaseError):
        SqliteStore(store_path, read_only=True)


def test_history_store_missing_a_table_fails_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    SqliteStore(store_path).close()
    conn = sqlite3.connect(store_path)
    conn.execute("DROP TABLE column_presence")
    conn.commit()
    conn.close()
    result = StrictCliRunner().invoke(cli, ["history", "--table", "t", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.parametrize("payload", [b"", b"this is not sqlite"])
def test_evidence_unusable_store_fails_closed(tmp_path: Path, monkeypatch, payload: bytes) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(CONFIG)
    (tmp_path / "dataprune.db").write_bytes(payload)
    result = StrictCliRunner().invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert result.exit_code == 1, result.output
    assert "could not be opened" in result.output
    assert isinstance(result.exception, SystemExit)

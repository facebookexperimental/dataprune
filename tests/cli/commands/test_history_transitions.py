# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""History shows real state transitions, per generation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _store_with_two_generations(tmp_path: Path) -> Path:
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp1", run_id="run1")
        store.decide("duckdb", "t", "a", actor="tester", action="approve", reason="ok")
        store.propose("duckdb", "t", "a", schema_fingerprint="fp2", run_id="run2")
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="tester",
            action="keep_alive",
            reason="hold",
            expires_at="2999-01-01",
        )
    finally:
        store.close()
    return store_path


def test_history_shows_real_transitions_per_generation(tmp_path: Path):
    store_path = _store_with_two_generations(tmp_path)
    shown = StrictCliRunner().invoke(
        cli,
        ["history", "--table", "t", "--column", "a", "--store", str(store_path)],
    )
    assert shown.exit_code == 0, shown.output
    assert "generation=0" in shown.output
    assert "generation=1" in shown.output
    assert "approve proposed -> approved" in shown.output
    assert "keep_alive proposed -> rejected" in shown.output
    assert "propose none -> proposed" in shown.output
    assert "approve -> approved" not in shown.output
    assert "propose -> proposed" not in shown.output
    assert "tester" in shown.output
    assert "expires_at=2999-01-01" in shown.output
    gen0_section, gen1_section = shown.output.split("generation=1")
    assert "approve" in gen0_section
    assert "approve" not in gen1_section


def test_history_mixed_case_adapter_finds_decisions(tmp_path: Path):
    """A mixed-case --adapter finds the decisions a lowercase scan recorded."""
    store_path = _store_with_two_generations(tmp_path)
    shown = StrictCliRunner().invoke(
        cli,
        [
            "history",
            "--table",
            "t",
            "--column",
            "a",
            "--adapter",
            "DuckDB",
            "--store",
            str(store_path),
        ],
    )
    assert shown.exit_code == 0, shown.output
    assert "approve proposed -> approved" in shown.output


def test_history_shows_absence_per_adapter_for_shared_column(tmp_path: Path):
    # Same table+column under two adapters: each adapter's latest
    # generation gets its own "not in latest scan" line.
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("a", "orders", "status", schema_fingerprint="fp1", run_id="run1")
        store.propose("a", "orders", "status", schema_fingerprint="fp2", run_id="run2")
        store.propose("b", "orders", "status", schema_fingerprint="fpb", run_id="run1")
    finally:
        store.close()
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("INSERT OR REPLACE INTO column_presence VALUES ('a','orders','status','run3')")
        conn.execute("INSERT OR REPLACE INTO column_presence VALUES ('b','orders','status','run3')")
        conn.commit()
    finally:
        conn.close()
    result = StrictCliRunner().invoke(
        cli, ["history", "--table", "orders", "--store", str(store_path)]
    )
    assert result.exit_code == 0, result.output
    assert result.output.count("not in latest scan") == 2

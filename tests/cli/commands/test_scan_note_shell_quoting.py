# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan re-entry notes that print a hold-remove command must shell-quote it.

A column name carrying shell syntax must not reach the pasted command
unquoted: the lift hint reuses the quoting helpers.
"""

from __future__ import annotations

from helpers import TESTS_DIR
from store_harness import SqliteStore

import dataprune.cli.commands.scan as scan_mod

HOSTILE = "c$(touch PWNED)"
TABLE = "t"


def test_scan_lift_hint_names_store_path(tmp_path, monkeypatch, cli_runner):
    """The re-entry lift hint names the real store path, not '<store>'."""

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    tree = TESTS_DIR.parent
    config = str(tree / "dataprune.yml.example")
    store_path = tmp_path / "my rec.db"

    # Invoke with the fixture directly: the stream guard only allows
    # .stdout/.stderr on cli_runner.invoke(...) results, not helpers'.
    scan_args = [
        "scan",
        "--adapter",
        "duckdb",
        "--config",
        config,
        "--no-notify",
        "--store",
        str(store_path),
    ]
    first = cli_runner.invoke(cli, scan_args)
    assert first.exit_code == 0, first.stdout + first.stderr
    store = SqliteStore(str(store_path))
    try:
        prune = [r for r in store.list() if (r.scan_verdict or "").lower() == "prune"]
        assert prune
        column = prune[0].column
        table = prune[0].table
        # Keep-alive first, then the expired reject: the reject stays
        # operative (it is last) while the hold still stands.
        store.decide(
            "duckdb",
            table,
            column,
            actor="u",
            action="keep_alive",
            reason="hold",
            expires_at="2099-01-01",
        )
        from helpers import insert_lapsed_rejection

        insert_lapsed_rejection(
            store, "duckdb", table, column, "2020-01-01", actor="u", reason="old hold"
        )
    finally:
        store.close()
    second = cli_runner.invoke(cli, scan_args)
    assert second.exit_code == 0, second.stdout + second.stderr
    # Passing None for the store path would print '<store>' here.
    assert f"--store '{store_path}'" in second.stderr
    assert "'<store>'" not in second.stderr
    assert f"--store '{store_path}'" not in second.stdout


def test_store_hold_note_quotes_column(tmp_path):
    """The live-hold note quotes a hostile column in its hold-remove command."""
    from dataprune.services.recommendations import ReentryNote

    store_path = tmp_path / "my rec.db"
    note = ReentryNote(column=HOSTILE, kind="live-hold", owner="u", expires_at="2099-01-01")
    line = scan_mod._format_reentry_note(note, table=TABLE, store_path=str(store_path))
    assert "To lift it:" in line
    assert "--column c$(" not in line
    assert f"--column '{HOSTILE}'" in line
    assert f"--store '{store_path}'" in line

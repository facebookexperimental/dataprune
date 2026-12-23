# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An explicit mapping must not move another table's key.

Rekey's own classification places ``OTHER.WIDE_EVENTS`` at
``DATAPRUNE_DEMO.OTHER.WIDE_EVENTS``. An explicit mapping
to a different table would move that schema's hold, so it
refuses and moves nothing. A mapping to the table the
spelling names still runs.
"""

from __future__ import annotations

from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli

THIS = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS"
OTHER = "DATAPRUNE_DEMO.OTHER.WIDE_EVENTS"
COLUMN = "cold"


def _setup(tmp_path: Path, table: str = OTHER) -> tuple[Path, Path]:
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        db.propose(
            "snowflake",
            table,
            COLUMN,
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
        db.decide(
            "snowflake",
            table,
            COLUMN,
            actor="a",
            action="reject",
            reason="other schema hold",
            expires_at="2099-01-01",
        )
    return store


def _rekey_args(store: Path, to_table: str) -> list[str]:
    return [
        "hold",
        "rekey",
        "--adapter",
        "snowflake",
        "--adapter-option",
        "database=DATAPRUNE_DEMO",
        "--adapter-option",
        "schema=DEMO",
        "--from",
        "OTHER.WIDE_EVENTS",
        "--to",
        to_table,
        "--store",
        str(store),
    ]


def test_explicit_mapping_to_another_table_refuses(tmp_path: Path, cli_runner) -> None:
    """Mapping another schema's key to this table refuses, moving nothing."""
    store = _setup(tmp_path)
    refused = cli_runner.invoke(cli, _rekey_args(store, THIS))
    assert refused.exit_code == 1, refused.stdout + refused.stderr
    output = refused.stdout + refused.stderr
    assert "places it at" in output
    assert OTHER in output
    assert "rekey maps a spelling only to the table it names" in output
    with SqliteStore(store, read_only=True) as db:
        rows = [row for row in db.list(adapter="snowflake") if row.column == COLUMN]
        assert [row.table for row in rows] == [OTHER]


def test_explicit_mapping_to_its_own_table_runs(tmp_path: Path, cli_runner) -> None:
    """Mapping the key to the table it names still runs, changing nothing."""
    store = _setup(tmp_path, table="OTHER.WIDE_EVENTS")
    moved = cli_runner.invoke(cli, _rekey_args(store, OTHER))
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    with SqliteStore(store, read_only=True) as db:
        rows = [row for row in db.list(adapter="snowflake") if row.column == COLUMN]
        assert [row.table for row in rows] == [OTHER]

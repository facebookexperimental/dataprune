# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`evidence` must be read-only: it reads stores but never writes them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
store:
  path: dataprune.db
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
"""


def _run(args: list[str]):
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == 0, f"{args} failed: {result.output}\n{result.exception}"
    return result


def _setup(tmp_path: Path, monkeypatch) -> tuple[Path, str]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "read_only_tester")
    (tmp_path / "dataprune.yml").write_text(CONFIG)
    store = tmp_path / "dataprune.db"
    _run(["scan", "--no-notify"])
    from store_harness import SqliteStore

    reader = SqliteStore(store, read_only=True)
    try:
        stored = reader.latest_run("duckdb", "synthetic_wide_table")
    finally:
        reader.close()
    assert stored is not None
    column = stored.record.prunable[0]
    # An expired keep-alive decision: a writing scan would move it back
    # to PROPOSED and record an observation; a read-only view must not.
    # The CLI refuses an already-past expiry, so the lapsed hold is
    # inserted the way it would have looked after lapsing.
    from helpers import insert_lapsed_keep_alive_hold
    from store_harness import SqliteStore

    with SqliteStore(store) as db:
        insert_lapsed_keep_alive_hold(
            db,
            "duckdb",
            "synthetic_wide_table",
            column,
            actor="read_only_tester",
            reason="lapsed hold",
        )
    return store, column


@pytest.mark.parametrize("fresh", [[], ["--fresh"]])
def test_evidence_leaves_store_byte_identical(tmp_path: Path, monkeypatch, fresh: list[str]):
    store, column = _setup(tmp_path, monkeypatch)
    store_bytes = store.read_bytes()

    _run(["evidence", "--table", "synthetic_wide_table", "--adapter", "duckdb", *fresh])
    assert store.read_bytes() == store_bytes

    _run(
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--adapter",
            "duckdb",
            "--column",
            column,
            *fresh,
        ]
    )
    assert store.read_bytes() == store_bytes


def test_failed_evidence_leaves_store_byte_identical(tmp_path: Path, monkeypatch):
    """A failing run must not write a failure record in read-only mode.

    pipeline.run() records failures through the store it was handed;
    evidence must not hand it one.
    """
    monkeypatch.chdir(tmp_path)
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"old_col": {"name": "old_col"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select old_col from upstream",
            },
        },
        "child_map": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "dataprune.yml").write_text(
        """\
adapter: {type: dbt}
table: orders
store:
  path: dataprune.db
"""
    )
    store = tmp_path / "dataprune.db"
    _run(["scan", "--no-notify", "--adapter-option", "manifest=manifest.json"])
    store_bytes = store.read_bytes()

    result = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            "no_such_model",
            "--adapter",
            "dbt",
            "--adapter-option",
            "manifest=manifest.json",
        ],
    )
    assert result.exit_code != 0, result.output
    assert store.read_bytes() == store_bytes


@pytest.mark.requires_nonroot
@pytest.mark.parametrize("fresh", [[], ["--fresh"]])
def test_evidence_with_unreadable_store_fails_closed(tmp_path: Path, monkeypatch, fresh: list[str]):
    """A store that exists but cannot be opened is not 'absent'.

    A column kept_on_request only by a DB decision must not show PRUNE with no
    warning just because the store could not be read.
    """
    import os

    store, column = _setup(tmp_path, monkeypatch)
    store_bytes = store.read_bytes()
    os.chmod(store, 0)
    try:
        result = StrictCliRunner().invoke(
            cli,
            [
                "evidence",
                "--table",
                "synthetic_wide_table",
                "--adapter",
                "duckdb",
                "--column",
                column,
                "--max-prune-fraction",
                "0.5",
                *fresh,
            ],
        )
    finally:
        os.chmod(store, 0o644)
    assert result.exit_code != 0, result.output
    assert "could not be opened" in result.output
    assert "dataprune.db" in result.output
    assert store.read_bytes() == store_bytes


def test_evidence_reads_store_with_dropped_columns(tmp_path: Path, monkeypatch):
    """A store with dropped columns still yields decisions.

    The events query defaults the missing columns instead of erroring
    with 'no such column' and keeping every column.
    """
    import sqlite3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "dropped_columns_tester")
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"old_col": {"name": "old_col"}, "other_col": {"name": "other_col"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select old_col, other_col from upstream",
            },
        },
        "child_map": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    store = tmp_path / "dataprune.db"
    _run(
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            "manifest=manifest.json",
            "--no-notify",
            "--store",
            str(store),
        ]
    )
    _run(
        [
            "hold",
            "add",
            "--table",
            # The decision names the canonical node ID: the alias would
            # need a manifest to resolve, and this call carries none.
            "model.test.orders",
            "--column",
            "old_col",
            "--reason",
            "contract hold",
            "--expires-at",
            "2999-01-01",
            "--store",
            str(store),
        ]
    )
    conn = sqlite3.connect(store)
    conn.execute("ALTER TABLE decision_events DROP COLUMN force")
    conn.execute("ALTER TABLE decision_events DROP COLUMN expires_at")
    conn.commit()
    conn.close()

    base_args = [
        "evidence",
        "--table",
        "orders",
        "--adapter",
        "dbt",
        "--adapter-option",
        "manifest=manifest.json",
        "--store",
        str(store),
    ]
    kept_on_request = StrictCliRunner().invoke(cli, [*base_args, "--column", "old_col"])
    assert kept_on_request.exit_code == 0, kept_on_request.output
    assert "no such column" not in kept_on_request.output
    assert "old_col (keep)" in kept_on_request.output

    other = StrictCliRunner().invoke(cli, [*base_args, "--column", "other_col"])
    assert other.exit_code == 0, other.output
    assert "no such column" not in other.output
    assert "other_col (review)" in other.output


def test_evidence_leaves_missing_store_missing(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(CONFIG)
    _run(["evidence", "--table", "synthetic_wide_table", "--adapter", "duckdb"])
    assert not (tmp_path / "dataprune.db").exists()

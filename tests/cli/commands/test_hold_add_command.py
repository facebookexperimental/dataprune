# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold add` records a keep-alive decision in the store."""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState

TABLE = "orders"
UID = "model.test.orders"


def _write_manifest(tmp_path: Path) -> Path:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            UID: {
                "unique_id": UID,
                "name": TABLE,
                "resource_type": "model",
                "relation_name": "db.sch.orders",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": TABLE,
                "columns": {"amount": {"name": "amount", "data_type": "DECIMAL"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(tmp_path: Path, manifest: Path) -> Path:
    """Run a CLI scan that proposes into a fresh store; return the store path."""
    store = tmp_path / "dataprune.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--adapter-option",
            f"manifest={manifest}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    return store


def test_hold_add_records_decision(tmp_path: Path, monkeypatch) -> None:
    """`hold add` records a KEEP_ALIVE event in the store."""
    monkeypatch.chdir(tmp_path)
    store = _scan(tmp_path, _write_manifest(tmp_path))
    kept = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "needed for Q2",
            "--store",
            str(store),
        ],
    )
    assert kept.exit_code == 0, kept.output
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        assert rec.state == RecommendationState.REJECTED
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
        assert rec.events[-1].reason == "needed for Q2"


def test_hold_add_needs_table_column_reason(tmp_path: Path, monkeypatch) -> None:
    """Missing table, column or reason is a usage error."""
    monkeypatch.chdir(tmp_path)
    for args in (
        ["hold", "add", "--column", "amount", "--reason", "hold"],
        ["hold", "add", "--table", UID, "--reason", "hold"],
        ["hold", "add", "--table", UID, "--column", "amount"],
    ):
        result = StrictCliRunner().invoke(cli, args)
        assert result.exit_code == 2, result.output


def test_hold_add_past_expiry_refuses(tmp_path: Path, monkeypatch) -> None:
    """A past --expires-at is a usage error, and records nothing."""
    monkeypatch.chdir(tmp_path)
    store = _scan(tmp_path, _write_manifest(tmp_path))
    result = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "hold",
            "--expires-at",
            "2020-01-01",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 2, result.output
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED

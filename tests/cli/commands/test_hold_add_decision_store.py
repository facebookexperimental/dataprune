# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold-add decisions live in the store."""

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
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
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
    args = [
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
    ]
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    return store


def _hold_add(
    store: Path,
    *,
    reason: str = "needed for Q2",
    expires_at: str | None = None,
    actor: str | None = None,
):
    args = [
        "hold",
        "add",
        "--table",
        UID,
        "--column",
        "amount",
        "--reason",
        reason,
        "--store",
        str(store),
    ]
    if expires_at is not None:
        args += ["--expires-at", expires_at]
    if actor is not None:
        args += ["--actor", actor]
    return StrictCliRunner().invoke(cli, args)


def _keep_events(store: Path):
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        return [e for e in rec.events if e.action == DecisionAction.KEEP_ALIVE]


def test_hold_add_records_decision_in_store(tmp_path: Path, monkeypatch) -> None:
    """Hold add records the decision in the store."""
    monkeypatch.chdir(tmp_path)
    store = _scan(tmp_path, _write_manifest(tmp_path))
    kept = _hold_add(store)
    assert kept.exit_code == 0, kept.output
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        assert rec.state == RecommendationState.REJECTED
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE


def test_hold_add_replay_records_nothing(tmp_path: Path, monkeypatch) -> None:
    """Repeating the same hold add replays: no second event."""
    monkeypatch.chdir(tmp_path)
    store = _scan(tmp_path, _write_manifest(tmp_path))
    assert _hold_add(store).exit_code == 0
    replayed = _hold_add(store)
    assert replayed.exit_code == 0, replayed.output
    assert "already recorded" in replayed.output
    assert "projection" not in replayed.output
    assert len(_keep_events(store)) == 1


def test_rescan_keeps_column_from_store_hold(tmp_path: Path, monkeypatch) -> None:
    """A rescan keeps the column from the store hold alone."""
    monkeypatch.chdir(tmp_path)
    manifest = _write_manifest(tmp_path)
    store = _scan(tmp_path, manifest)
    assert _hold_add(store).exit_code == 0
    rescanned = StrictCliRunner().invoke(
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
    assert rescanned.exit_code == 0, rescanned.output
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, "amount")
        assert rec is not None
        assert rec.scan_verdict == "keep"


def test_approve_refuses_store_hold(tmp_path: Path, monkeypatch) -> None:
    """Approve refuses a live store hold with no tag behind it."""
    monkeypatch.chdir(tmp_path)
    store = _scan(tmp_path, _write_manifest(tmp_path))
    assert _hold_add(store).exit_code == 0
    approved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "owner confirmed unused",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 1, approved.output
    assert "live keep-alive hold" in approved.output


def test_emit_withholds_store_hold(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Emit withholds an approved column a store hold protects."""
    monkeypatch.chdir(tmp_path)
    manifest = _write_manifest(tmp_path)
    store = _scan(tmp_path, manifest)
    approved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "owner confirmed unused",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    assert _hold_add(store).exit_code == 0
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            UID,
            "--store",
            str(store),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            "lineage checked by hand",
        ],
    )
    assert "DROP COLUMN" not in emitted.stdout, emitted.output
    assert "Withheld amount" in emitted.stderr

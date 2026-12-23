# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold rekey` dry-runs a move identically on two copies, changing nothing."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import deny_notify
from outcomes import assert_ok
from store_harness import SqliteStore

from dataprune.cli.app import cli

TABLE = "synthetic_wide_table"
COLUMN = "user_id"
ACTOR = "tester"
UID = "model.test.orders"


def _scan_duckdb(cli_runner, store: Path) -> None:
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "duckdb",
                "--no-notify",
                "--max-prune-fraction",
                "1.0",
                "--store",
                str(store),
            ],
        )
    )


def _event_dump(store: Path) -> list[tuple]:
    """Decision events with times normalized away, in column order."""
    with SqliteStore(store, read_only=True) as db:
        recs = db.list()
    dump = []
    for rec in sorted(recs, key=lambda r: (r.adapter, r.table, r.column, r.generation)):
        dump.append(
            (
                rec.adapter,
                rec.table,
                rec.column,
                rec.generation,
                rec.state.value,
                rec.absent_since_run_id,
            )
        )
        for event in rec.events:
            reason = event.reason
            if reason is not None and reason.startswith("proposed by scan run "):
                reason = "proposed by scan run RUN"
            dump.append(
                (
                    event.action.value,
                    event.actor,
                    reason,
                    event.expires_at,
                    event.prev_state.value if event.prev_state is not None else None,
                    event.new_state.value,
                    event.force,
                    event.request_id,
                    event.origin.value if event.origin is not None else None,
                    event.carried_from_seq,
                )
            )
    return dump


def _assert_parity(
    old_result, new_result, old_store: Path, new_store: Path, tmp_path: Path
) -> None:
    assert new_result.exit_code == old_result.exit_code
    old_out = old_result.stdout.replace(str(tmp_path / "old"), "SIDE")
    new_out = new_result.stdout.replace(str(tmp_path / "new"), "SIDE")
    assert new_out == old_out
    assert _event_dump(new_store) == _event_dump(old_store)


def _side_files(tmp_path: Path, name: str) -> Path:
    side = tmp_path / name
    side.mkdir()
    return side / "s.db"


def _write_rename_manifest(path: Path, uids: list[str]) -> None:
    nodes = {}
    for uid in uids:
        nodes[uid] = {
            "unique_id": uid,
            "name": uid.rsplit(".", 1)[-1],
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": "orders",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": nodes,
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )


def test_hold_rekey_dry_run_plans_move(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """hold rekey dry-runs a move identically on two copies, changing nothing."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    source, target = "model.demo.fct_orders", "model.demo.orders_v2"
    manifest = tmp_path / "target" / "manifest.json"
    old_store = _side_files(tmp_path, "old")
    new_store = _side_files(tmp_path, "new")
    _write_rename_manifest(manifest, [source])
    for store in (old_store, new_store):
        assert_ok(
            cli_runner.invoke(
                cli,
                [
                    "scan",
                    "--adapter",
                    "dbt",
                    "--table",
                    source,
                    "--no-notify",
                    "--store",
                    str(store),
                ],
            )
        )
        assert_ok(
            cli_runner.invoke(
                cli,
                [
                    "hold",
                    "add",
                    "--table",
                    source,
                    "--column",
                    "cold",
                    "--reason",
                    "held",
                    "--adapter",
                    "dbt",
                    "--actor",
                    ACTOR,
                    "--store",
                    str(store),
                ],
            )
        )
    _write_rename_manifest(manifest, [target])
    old = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--from",
            source,
            "--to",
            target,
            "--dry-run",
            "--store",
            str(old_store),
        ],
    )
    new = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--from",
            source,
            "--to",
            target,
            "--dry-run",
            "--store",
            str(new_store),
        ],
    )
    assert_ok(old)
    assert_ok(new)
    assert "move" in old.stdout
    _assert_parity(old, new, old_store, new_store, tmp_path)

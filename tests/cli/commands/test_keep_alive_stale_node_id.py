# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A store hold keyed by a stale node ID refuses: the model was renamed or deleted.

A dbt model renamed with the same alias leaves its store hold
keyed by a node ID the current manifest no longer contains.
Approve and scan refuse, naming the stale row and printing
the rekey remedy: move the hold to the replacement node in
place. A stale row for one table never blocks another
table's scan.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

OLD = "model.demo.orders"
NEW = "model.demo.fct_orders"
OTHER = "model.demo.customers"
COLUMN = "cold"


def _node(uid: str, name: str, alias: str) -> dict[str, Any]:
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": alias,
        "columns": {COLUMN: {"name": COLUMN}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }


def _manifest(path: Path, uids: list[str]) -> Path:
    nodes = {}
    for uid in uids:
        name = uid.split(".")[-1]
        alias = "orders" if uid in (OLD, NEW) else "customers"
        nodes[uid] = _node(uid, name, alias)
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
        )
    )
    return path


def _cfg(tmp_path: Path, manifest: Path) -> Path:
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg


def _scan_approve(cfg: Path, store: Path, *, table: str) -> None:
    scanned = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    approved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert approved.exit_code == 0, approved.output


def _run_rekey(output: str) -> None:
    """The backticked rekey remedy line, run as printed (without `dataprune`)."""
    lines = re.findall(r"`([^`]*dataprune[^`]*)`", output)
    for line in lines:
        if "rekey" in line:
            result = StrictCliRunner().invoke(cli, shlex.split(line)[1:])
            assert result.exit_code == 0, (line, result.output)
            return
    raise AssertionError(f"no rekey line in output:\n{output}")


def _run_commands(commands: tuple[tuple[str, ...], ...]) -> None:
    for args in commands:
        result = StrictCliRunner().invoke(cli, list(args))
        assert result.exit_code == 0, (args, result.output)


def _emit(cfg: Path, store: Path, *, table: str):
    return StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
            "--config",
            str(cfg),
            "--table",
            table,
        ],
    )


def test_stale_store_hold_rekeys(tmp_path: Path, monkeypatch) -> None:
    """A store hold under a stale node ID refuses; the remedy re-keys it."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    manifest = _manifest(tmp_path / "manifest.json", [NEW, OTHER])
    cfg = _cfg(tmp_path, manifest)
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", OLD, {COLUMN: "INT"}, schema_fingerprint="fp", run_id="run_legacy"
        )
        db.decide("dbt", OLD, COLUMN, actor="u", action="keep_alive", reason="hold")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            NEW,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert OLD in refused.output
    assert NEW in refused.output
    assert "stale" in refused.output.lower()
    _run_rekey(refused.output)
    # The store hold moved; rekey creates no tag for it.
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", NEW, COLUMN) is not None
        assert db.get("dbt", OLD, COLUMN) is None
    withheld = _emit(cfg, store, table=NEW)
    assert "Refusing:" not in withheld.output, withheld.output
    assert "DROP" not in withheld.output


def test_unrelated_stale_row_does_not_block_other_table(tmp_path: Path, monkeypatch) -> None:
    """A stale decision row for one table does not refuse another table's scan."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    manifest = _manifest(tmp_path / "manifest.json", [NEW, OTHER])
    cfg = _cfg(tmp_path, manifest)
    _scan_approve(cfg, store, table=OTHER)
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", OLD, {COLUMN: "INT"}, schema_fingerprint="fp", run_id="run_legacy"
        )
        db.decide("dbt", OLD, COLUMN, actor="u", action="keep_alive", reason="hold")
    scanned_other = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            OTHER,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned_other.exit_code == 0, scanned_other.output
    scanned_new = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            NEW,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned_new.exit_code != 0, scanned_new.output
    assert "stale" in scanned_new.output.lower()

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt keep-alive identity: decisions canonicalize to the node ID.

A rejection recorded under an alias is honored when the
table is scanned under its node ID, and the rejected column
never emits.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _manifest(path: Path, *, ambiguous: bool = False) -> None:
    nodes = {
        "model.demo.orders": {
            "unique_id": "model.demo.orders",
            "name": "orders",
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": "orders",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        }
    }
    if ambiguous:
        nodes["model.other.orders"] = {
            "unique_id": "model.other.orders",
            "name": "orders",
            "resource_type": "model",
            "package_name": "other",
            "schema": "analytics",
            "database": "prod",
            "alias": "orders",
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        }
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


def _setup(tmp_path: Path, *, ambiguous: bool = False) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    _manifest(manifest, ambiguous=ambiguous)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return manifest, cfg, tmp_path / "store.db"


def _scan(cfg: Path, table: str, store: Path):
    return StrictCliRunner().invoke(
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


def test_rejection_under_alias_honored_under_node_id(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    _, cfg, store = _setup(tmp_path)
    scanned = _scan(cfg, "orders", store)
    assert scanned.exit_code == 0, scanned.output
    rejected = StrictCliRunner().invoke(
        cli,
        [
            "reject",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "still needed",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    rescanned = _scan(cfg, "model.demo.orders", store)
    assert rescanned.exit_code == 0, rescanned.output
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", "model.demo.orders", "cold")
    assert rec is not None
    assert rec.state.value == "rejected"
    emitted = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert emitted.exit_code == 0, emitted.output
    assert "DROP" not in emitted.output

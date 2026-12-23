# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt protective commands work with a malformed catalog.

`approve` canonicalizes the table from the manifest alone, so a
bad `target/catalog.json` never refuses it.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli

UID = "model.demo.orders"


def _setup_project(tmp_path: Path) -> tuple[Path, Path]:
    target = tmp_path / "target"
    target.mkdir()
    (target / "manifest.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    UID: {
                        "unique_id": UID,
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
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {target / 'manifest.json'}\n")
    return cfg, target


def test_approve_resolves_despite_malformed_catalog(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    cfg, target = _setup_project(tmp_path)
    store = tmp_path / "store.db"
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    (target / "catalog.json").write_text("{bad json")
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "ok",
            "--store",
            str(store),
            "--config",
            str(cfg),
        ],
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", UID, "cold")
    assert rec is not None and rec.state.value == "approved"

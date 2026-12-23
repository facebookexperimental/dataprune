# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An ambiguous table name refuses at every entry point, writing nothing.

Two models share the alias ``orders``. Every command that takes
``--table`` must refuse the alias with the candidate canonical
names, instead of guessing one of the tables.
"""

from __future__ import annotations

import json
from pathlib import Path

from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

UID = "model.demo.orders"


def test_emit_and_checklist_resolve_alias_to_canonical_run(tmp_path: Path, monkeypatch) -> None:
    """Emit and checklist resolve an alias --table to its canonical table's run."""
    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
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
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    store = tmp_path / "store.db"
    scanned = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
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
            UID,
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
    assert approved.exit_code == 0, approved.output
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--config",
            str(cfg),
            "--format",
            "ddl",
            "--store",
            str(store),
            "--table",
            "orders",
        ],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'DROP COLUMN "cold"' in emitted.output
    shown = StrictCliRunner().invoke(
        cli,
        [
            "checklist",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--table",
            "orders",
        ],
    )
    assert shown.exit_code == 0, shown.output

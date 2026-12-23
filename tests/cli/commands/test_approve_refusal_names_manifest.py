# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approve's old-spelling refusal names the manifest it used.

Run from another project's directory, dbt's offline hooks
fall back to that directory's ``target/manifest.json``. A
refusal caused by that manifest must name it, so the
operator can tell the wrong project's manifest from a
real old spelling.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction

UID = "model.demo.orders"
COLUMN = "cold"


def _write_manifest(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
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
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )


def test_approve_from_other_project_names_its_manifest(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """The refusal names the default manifest of the working directory."""
    proj_a = tmp_path / "projA"
    proj_b = tmp_path / "projB"
    _write_manifest(proj_a / "manifest.json")
    _write_manifest(proj_b / "target" / "manifest.json")
    cfg = proj_a / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {proj_a / 'manifest.json'}\n")
    store = tmp_path / "store.db"
    monkeypatch.chdir(proj_a)
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--no-notify",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    db = SqliteStore(store)
    try:
        db.propose(
            "dbt",
            "MODEL.DEMO.ORDERS",
            COLUMN,
            schema_fingerprint="fp",
            run_id="run-old",
            verdict="keep",
            verdict_blockers=["keep_alive"],
        )
        db.decide(
            "dbt",
            "MODEL.DEMO.ORDERS",
            COLUMN,
            actor="tester",
            action=DecisionAction.REJECT,
            reason="month-end report",
        )
    finally:
        db.close()
    monkeypatch.chdir(proj_b)
    refused = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--column",
            COLUMN,
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code == 1, refused.stdout + refused.stderr
    output = refused.stdout + refused.stderr
    assert "old spellings" in output.lower()
    assert "The manifest used is target/manifest.json in the working directory" in output
    assert output.index("The manifest used is") < output.index("Fix with:")

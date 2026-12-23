# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt column types fingerprint the schema; a failed lookup keeps approvals.

A scan stores `name:type` fingerprints from the catalog's types. When
a type stops being text, the re-scan reports a `schema_types`
data-source failure and leaves the approved recommendation exactly as
it was.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState, schema_fingerprint_for_table

TABLE = "model.demo.orders"
VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CATALOG_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"


def _setup(tmp_path: Path, note_type: Any) -> tuple[Path, Path, Path, Path]:
    manifest = {
        "metadata": {"dbt_schema_version": VERSION, "adapter_type": "duckdb"},
        "nodes": {
            TABLE: {
                "unique_id": TABLE,
                "name": "orders",
                "resource_type": "model",
                "package_name": "demo",
                "database": "prod",
                "schema": "analytics",
                "alias": "orders",
                "columns": {"amount": {"name": "amount"}, "note": {"name": "note"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select amount, note from t",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.json"
    _write_catalog(catalog_path, note_type)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        f"adapter:\n  type: dbt\n  manifest: {manifest_path}\n  catalog: {catalog_path}\n"
    )
    return cfg, tmp_path / "store.db", catalog_path


def _write_catalog(catalog_path: Path, note_type: Any) -> None:
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": CATALOG_VERSION},
                "nodes": {
                    TABLE: {
                        "columns": {
                            "amount": {"type": "DECIMAL", "index": 1},
                            "note": {"type": note_type, "index": 2},
                        },
                        "stats": {},
                    },
                },
            }
        )
    )


def _scan_args() -> list[str]:
    return ["scan", "--adapter", "dbt", "--table", TABLE, "--no-notify"]


def _approve_args() -> list[str]:
    return [
        "approve",
        "--adapter",
        "dbt",
        "--table",
        TABLE,
        "--column",
        "amount",
        "--reason",
        "ok",
    ]


def run(tmp_path, monkeypatch, cli_runner, note_type):
    monkeypatch.chdir(tmp_path)
    cfg, store, catalog = _setup(tmp_path, note_type)

    def invoke(*args):
        return cli_runner.invoke(
            cli,
            [
                *args,
                "--config",
                str(cfg),
                "--store",
                str(store),
            ],
        )

    return invoke, store, catalog


def test_typed_columns_fingerprint_name_type(tmp_path: Path, monkeypatch, cli_runner) -> None:
    invoke, store, _catalog = run(tmp_path, monkeypatch, cli_runner, "")
    scanned = invoke(*_scan_args())
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", TABLE, "amount")
    assert rec is not None
    assert rec.schema_fingerprint == schema_fingerprint_for_table(
        {"amount": "DECIMAL", "note": None}
    )
    assert rec.schema_fingerprint != schema_fingerprint_for_table({"amount": None, "note": None})


def test_failed_type_lookup_keeps_approval(tmp_path: Path, monkeypatch, cli_runner) -> None:
    invoke, store, catalog = run(tmp_path, monkeypatch, cli_runner, "")
    assert invoke(*_scan_args()).exit_code == 0
    assert invoke(*_approve_args()).exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        first = db.get("dbt", TABLE, "amount")
    assert first is not None and first.state == RecommendationState.APPROVED

    _write_catalog(catalog, 5)
    failed = invoke(*_scan_args())
    assert failed.exit_code == 1, failed.stdout + failed.stderr
    text = failed.stdout + failed.stderr
    assert "schema_types" in text
    assert TABLE in text and "note" in text
    with SqliteStore(store, read_only=True) as db:
        held = db.get("dbt", TABLE, "amount")
    assert held is not None
    assert held.state == RecommendationState.APPROVED
    assert held.generation == first.generation
    assert held.schema_fingerprint == first.schema_fingerprint
    assert [event.action.value for event in held.events] == ["propose", "approve"]


def test_unchanged_typed_catalog_keeps_approval(tmp_path: Path, monkeypatch, cli_runner) -> None:
    invoke, store, _catalog = run(tmp_path, monkeypatch, cli_runner, "")
    assert invoke(*_scan_args()).exit_code == 0
    assert invoke(*_approve_args()).exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        first = db.get("dbt", TABLE, "amount")
    rescanned = invoke(*_scan_args())
    assert rescanned.exit_code == 0, rescanned.stdout + rescanned.stderr
    with SqliteStore(store, read_only=True) as db:
        kept = db.get("dbt", TABLE, "amount")
    assert kept is not None
    assert kept.state == RecommendationState.APPROVED
    assert kept.generation == first.generation
    assert kept.schema_fingerprint == first.schema_fingerprint

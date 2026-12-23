# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt column names stay exactly as written.

Schema, DDL and recommendation keys use the verbatim catalog and
manifest keys; only blank names are skipped. Lineage, data-type
lookup and the drift warning compare stripped names, so edge
whitespace never loses a consumer, a type or raises a new warning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dataprune.adapters._contract import validate_columns_result
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import Known
from dataprune.cli.app import cli

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CATALOG_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"
ORDERS = "model.demo.orders"


def _node(
    uid: str, columns: list[str], *, compiled: str = "", deps: tuple[str, ...] = ()
) -> dict[str, Any]:
    name = uid.rsplit(".", 1)[-1]
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": uid.split(".")[1],
        "database": "prod",
        "schema": "analytics",
        "alias": name,
        "columns": {column: {"name": column} for column in columns},
        "depends_on": {"nodes": list(deps)},
        "compiled_code": compiled or "select 1",
    }


def _write_project(
    tmp_path: Path,
    parent_cols: list[str],
    *,
    child_cols: list[str] | None = None,
    child_sql: str = "",
    manifest_cols: list[str] | None = None,
) -> tuple[Path, Path]:
    child = "model.demo.summary"
    nodes = {ORDERS: _node(ORDERS, manifest_cols or parent_cols)}
    child_map: dict[str, list[str]] = {}
    catalog_nodes: dict[str, Any] = {
        ORDERS: {
            "columns": {
                name: {"type": "VARCHAR", "index": index}
                for index, name in enumerate(parent_cols, 1)
            },
            "stats": {},
        }
    }
    if child_cols is not None:
        nodes[child] = _node(child, child_cols, compiled=child_sql, deps=(ORDERS,))
        child_map[ORDERS] = [child]
        catalog_nodes[child] = {
            "columns": {
                name: {"type": "VARCHAR", "index": index}
                for index, name in enumerate(child_cols, 1)
            },
            "stats": {},
        }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": VERSION,
                    "project_name": "demo",
                    "adapter_type": "duckdb",
                },
                "nodes": nodes,
                "child_map": child_map,
            }
        )
    )
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps({"metadata": {"dbt_schema_version": CATALOG_VERSION}, "nodes": catalog_nodes})
    )
    return manifest, catalog


def test_trailing_space_column_scans_and_emits_verbatim(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    manifest, _catalog = _write_project(tmp_path, ["note "])
    adapter = DbtAdapter(manifest_path=manifest)
    assert [column.name for column in adapter.get_all_columns("orders")] == ["note "]

    store = tmp_path / "rec.db"
    common = ["--store", str(store)]
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={manifest}",
            "--no-notify",
            *common,
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    approved = cli_runner.invoke(
        cli, ["approve", "--table", ORDERS, "--column", "note ", "--reason", "ok", *common]
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr
    emitted = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--table", ORDERS, *common])
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    assert 'DROP COLUMN "note "' in emitted.stdout


def test_note_and_note_space_are_distinct_columns(tmp_path: Path) -> None:
    manifest, _catalog = _write_project(tmp_path, ["note", "note "])
    adapter = DbtAdapter(manifest_path=manifest)
    columns = adapter.get_all_columns("orders")
    assert [column.name for column in columns] == ["note", "note "]
    assert validate_columns_result("dbt", "orders", columns) == columns


def test_data_type_found_for_trailing_space_column(tmp_path: Path) -> None:
    manifest, _catalog = _write_project(tmp_path, ["note "])
    adapter = DbtAdapter(manifest_path=manifest)
    (column,) = adapter.get_all_columns(ORDERS)
    assert column.data_type == Known("VARCHAR")


def test_child_naming_stripped_column_consumes_verbatim(tmp_path: Path) -> None:
    manifest, _catalog = _write_project(
        tmp_path,
        ["note "],
        child_cols=["other"],
        child_sql="select note from prod.analytics.orders",
    )
    adapter = DbtAdapter(manifest_path=manifest)
    assert adapter.get_downstream_consumers(ORDERS, "note ") == Known(["model.demo.summary"])


def test_edge_whitespace_alone_raises_no_drift_warning(tmp_path: Path) -> None:
    manifest, _catalog = _write_project(tmp_path, ["note "], manifest_cols=["note"])
    adapter = DbtAdapter(manifest_path=manifest)
    adapter.get_column_usage(ORDERS, 30)
    assert all(
        "absent from catalog" not in warning for warning in adapter.get_schema_warnings().values()
    )

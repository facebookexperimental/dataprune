# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Malformed dbt artifacts refuse as artifact errors, never tracebacks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataprune.adapters.dbt_adapter import DbtAdapter, DbtArtifactError, _load_json


def test_load_json_non_utf8_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_bytes(b'{"nodes": "\xff"}')
    with pytest.raises(DbtArtifactError, match="not valid UTF-8"):
        _load_json(path, "manifest")


def test_load_json_deeply_nested_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    depth = 1_000_000
    path.write_text("[" * depth + "]" * depth, encoding="utf-8")
    with pytest.raises(DbtArtifactError, match="too deeply nested"):
        _load_json(path, "catalog")


def test_catalog_infinite_index_falls_back_to_position(tmp_path: Path) -> None:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.demo.orders": {
                "unique_id": "model.demo.orders",
                "resource_type": "model",
                "name": "orders",
                "database": "db",
                "schema": "public",
                "alias": "orders",
                "columns": {},
                "depends_on": {"nodes": []},
                "config": {"materialized": "table"},
            }
        },
        "sources": {},
        "exposures": {},
        "metrics": {},
        "semantic_models": {},
        "unit_tests": {},
        "saved_queries": {},
        "disabled": {},
        "child_map": {"model.demo.orders": []},
        "parent_map": {"model.demo.orders": []},
        "group_map": {},
    }
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.demo.orders": {
                "unique_id": "model.demo.orders",
                "metadata": {"database": "db", "schema": "public", "name": "orders"},
                "columns": {
                    "late_col": {"type": "integer", "index": 2},
                    "first_col": {"type": "integer", "index": float("inf")},
                },
                "stats": {},
            }
        },
        "sources": {},
        "errors": None,
    }
    manifest_path = tmp_path / "manifest.json"
    catalog_path = tmp_path / "catalog.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    adapter = DbtAdapter.from_options(
        {
            "manifest": str(manifest_path),
            "catalog": str(catalog_path),
            "usage_window_days": "30",
        }
    )
    columns = adapter.get_all_columns("orders")
    assert [column.name for column in columns] == ["first_col", "late_col"]


def test_unit_test_scalar_given_is_an_artifact_error() -> None:
    from dataprune.adapters.dbt_adapter import _unit_test_mentions_column

    node = {"unique_id": "unit_test.demo.check_orders", "given": 5, "expect": {"rows": []}}
    with pytest.raises(DbtArtifactError, match="given"):
        _unit_test_mentions_column(node, "col_a")


def test_missing_configured_catalog_names_documented_scan(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {},
                "child_map": {},
            }
        )
    )
    missing = tmp_path / "nope.json"
    with pytest.raises(DbtArtifactError) as excinfo:
        DbtAdapter(manifest_path=manifest, catalog_path=missing)
    assert str(excinfo.value) == (
        f"dbt catalog not found at {missing}. Run `dbt docs generate`, "
        "or omit --adapter-option catalog=PATH to scan without it (without one, "
        "only documented columns are scanned, and child models' column lists "
        "come from their documentation)."
    )

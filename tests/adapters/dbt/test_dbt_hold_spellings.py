# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A hold applies when its column differs only in case or edge whitespace.

A tag typed from the manifest's documentation (``cold``) holds the
catalog's real column (``cold ``): the hold matcher compares spelling
keys, while removal matching stays exactly as it was. A
manifest/catalog pair differing only in edge whitespace records a
schema warning; case-only pairs stay silent.
"""

from __future__ import annotations

import json
from pathlib import Path

from dataprune.adapters.dbt_adapter import DbtAdapter

TABLE = "model.demo.orders"
VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"


def test_hold_matcher_ignores_case_and_edge_whitespace() -> None:
    match = DbtAdapter.keep_alive_tag_matcher()
    assert match(TABLE, "cold", TABLE, "cold ") is True
    assert match(TABLE, "cold ", TABLE, "cold") is True
    assert match(TABLE, "amount", TABLE, "AMOUNT") is True
    assert match(TABLE, "cold", TABLE, "cold") is True
    assert match(TABLE, "cold", TABLE, "coldx") is False
    assert match("model.demo.ORDERS", "cold", TABLE, "cold") is False


def test_removal_matcher_is_unchanged() -> None:
    match = DbtAdapter.keep_alive_tag_matcher(for_removal=True)
    assert match(TABLE, "cold", TABLE, "cold ") is False
    assert match(TABLE, "cold ", TABLE, "cold") is False
    assert match(TABLE, "amount", TABLE, "AMOUNT") is True
    assert match(TABLE, "cold", TABLE, "cold") is True


def _adapter(tmp_path: Path, manifest_cols: list[str], catalog_cols: list[str]) -> DbtAdapter:
    manifest = {
        "metadata": {"dbt_schema_version": VERSION},
        "nodes": {
            TABLE: {
                "unique_id": TABLE,
                "name": "orders",
                "resource_type": "model",
                "package_name": "demo",
                "database": "prod",
                "schema": "analytics",
                "alias": "orders",
                "columns": {c: {"name": c} for c in manifest_cols},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
                "config": {},
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            TABLE: {
                "columns": {c: {"type": "INT", "index": i} for i, c in enumerate(catalog_cols)},
                "stats": {},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def test_drift_warning_fires_for_whitespace_pairs_only(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, ["cold", "amount"], ["cold ", "AMOUNT"])
    assert [c.name for c in adapter.get_all_columns(TABLE)] == ["cold ", "AMOUNT"]
    warnings = adapter.get_schema_warnings()
    assert warnings[TABLE] == (
        f"Table {TABLE}: catalog column name(s) differ from the manifest's "
        "documentation only in edge whitespace; the catalog's exact "
        "names are used: 'cold' → 'cold '"
    )


def test_drift_warning_stays_silent_for_case_only(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, ["amount"], ["AMOUNT"])
    adapter.get_all_columns(TABLE)
    assert adapter.get_schema_warnings() == {}


def test_drift_warning_yields_to_missing_columns(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, ["cold", "gone"], ["cold "])
    adapter.get_all_columns(TABLE)
    warning = adapter.get_schema_warnings()[TABLE]
    assert "absent from catalog" in warning
    assert "edge whitespace" not in warning

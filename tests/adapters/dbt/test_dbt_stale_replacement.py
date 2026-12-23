# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt stale replacement matches the node name first, then the alias.

Candidates come from the node name, falling back to the alias when
the name matches nothing. A replacement is chosen only among
candidates in the stale key's own package; candidates still list
every package.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dataprune.adapters.dbt_adapter import DbtAdapter

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"


def _node(uid: str, name: str, alias: str, rtype: str = "model") -> dict[str, Any]:
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": rtype,
        "package_name": uid.split(".")[1],
        "schema": "analytics",
        "database": "prod",
        "alias": alias,
        "columns": {"cold": {"name": "cold"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }


def _write_manifest(tmp_path: Path, nodes: dict[str, dict[str, Any]]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": nodes,
                "child_map": {},
            }
        )
    )
    return path


def test_aliased_model_move_gets_name_replacement(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {"model.newpkg.orders": _node("model.newpkg.orders", "orders", "fct_orders")},
    )
    options = {"manifest": str(manifest)}
    assert DbtAdapter.stale_table_replacement("seed.newpkg.orders", options) == (
        True,
        "model.newpkg.orders",
        ("model.newpkg.orders",),
    )


def test_renamed_package_names_aliased_candidate(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {"model.newpkg.orders": _node("model.newpkg.orders", "orders", "fct_orders")},
    )
    options = {"manifest": str(manifest)}
    assert DbtAdapter.stale_table_replacement("model.oldpkg.orders", options) == (
        True,
        None,
        ("model.newpkg.orders",),
    )


def test_renamed_model_keeping_alias_still_replaced(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {"model.demo.fct_orders": _node("model.demo.fct_orders", "fct_orders", "orders")},
    )
    options = {"manifest": str(manifest)}
    expected = (True, "model.demo.fct_orders", ("model.demo.fct_orders",))
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options) == expected
    adapter = DbtAdapter(manifest_path=manifest)
    assert adapter.scan_stale_table_replacement("model.demo.orders") == expected


def test_other_package_same_name_is_listed_not_chosen(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {
            "model.other.orders": _node("model.other.orders", "orders", "fct_orders"),
            "model.demo.customers": _node("model.demo.customers", "customers", "customers"),
        },
    )
    options = {"manifest": str(manifest)}
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options) == (
        True,
        None,
        ("model.other.orders",),
    )


def test_other_package_default_alias_is_still_replaced(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {
            "model.other.orders": _node("model.other.orders", "orders", "orders"),
            "model.demo.customers": _node("model.demo.customers", "customers", "customers"),
        },
    )
    options = {"manifest": str(manifest)}
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options) == (
        True,
        "model.other.orders",
        ("model.other.orders",),
    )


def test_rename_plus_source_is_ambiguous(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {
            "model.demo.fct_orders": _node("model.demo.fct_orders", "fct_orders", "orders"),
            "source.demo.raw.orders": _node("source.demo.raw.orders", "orders", "", rtype="source"),
        },
    )
    options = {"manifest": str(manifest)}
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options) == (
        True,
        None,
        ("model.demo.fct_orders", "source.demo.raw.orders"),
    )


def test_rename_plus_snapshot_disagrees(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {
            "model.demo.fct_orders": _node("model.demo.fct_orders", "fct_orders", "orders"),
            "snapshot.demo.orders": _node(
                "snapshot.demo.orders", "orders", "orders_snap", rtype="snapshot"
            ),
        },
    )
    options = {"manifest": str(manifest)}
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options) == (
        True,
        None,
        ("model.demo.fct_orders", "snapshot.demo.orders"),
    )


def test_only_source_left_is_listed_not_picked(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {"source.demo.raw.orders": _node("source.demo.raw.orders", "orders", "", rtype="source")},
    )
    options = {"manifest": str(manifest)}
    assert DbtAdapter.stale_table_replacement("model.demo.orders", options) == (
        True,
        None,
        ("source.demo.raw.orders",),
    )

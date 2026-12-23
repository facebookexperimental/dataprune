# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests in child_map must not break strict lineage.

dbt 1.8+ lists unit tests in child_map. The adapter did not load the
unit_tests section, so every model with a unit test failed lineage
with "referenced by child_map but absent from the manifest".
"""

from __future__ import annotations

import json

import pytest
import yaml
from strict_cli_runner import StrictCliRunner

from dataprune.adapters.dbt_adapter import DbtAdapter, DbtArtifactError
from dataprune.adapters.protocols import Unknown
from dataprune.cli.app import cli

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CATALOG_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"


def _model(uid, name, cols, sql="select 1"):
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": "test",
        "database": "prod",
        "schema": "analytics",
        "alias": name,
        "columns": {c: {"name": c} for c in cols},
        "depends_on": {"nodes": []},
        "compiled_code": sql,
        "config": {},
        "tags": [],
        "meta": {},
    }


def _unit_test(uid, name, model_uid, given_rows):
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "unit_test",
        "package_name": "test",
        "path": "orders.yml",
        "original_file_path": "tests/orders.yml",
        "fqn": uid.split(".")[1:],
        "model": model_uid,
        "given": [
            {"input": "ref('stg_orders')", "format": "dict", "rows": given_rows},
        ],
        "expect": {"format": "dict", "rows": given_rows},
        "depends_on": {"macros": [], "nodes": [model_uid]},
        "config": {"tags": [], "meta": {}},
        "overrides": {},
        "description": "",
    }


def _write(tmp_path, nodes, unit_tests, child_map, catalog_nodes=None):
    manifest = {
        "metadata": {"dbt_schema_version": VERSION},
        "nodes": nodes,
        "unit_tests": unit_tests,
        "child_map": child_map,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = None
    if catalog_nodes is not None:
        catalog_path = tmp_path / "catalog.json"
        catalog_path.write_text(
            json.dumps(
                {
                    "metadata": {"dbt_schema_version": CATALOG_VERSION},
                    "nodes": catalog_nodes,
                    "sources": {},
                }
            )
        )
    return manifest_path, catalog_path


def _catalog_entry(cols):
    return {
        "columns": {c: {"type": "INT", "index": i + 1} for i, c in enumerate(cols)},
        "stats": {},
    }


ORDERS = "model.test.orders"
UNIT = "unit_test.test.orders.test_orders_amount"


def _adapter(tmp_path):
    manifest_path, catalog_path = _write(
        tmp_path,
        {ORDERS: _model(ORDERS, "orders", ["order_id", "amount", "status"], "select id from t")},
        {
            UNIT: _unit_test(
                UNIT,
                "test_orders_amount",
                ORDERS,
                [{"order_id": 1, "amount": 10}],
            )
        },
        {ORDERS: [UNIT]},
        catalog_nodes={ORDERS: _catalog_entry(["order_id", "amount", "status"])},
    )
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def test_unit_test_child_does_not_block_lineage(tmp_path):
    adapter = _adapter(tmp_path)
    assert adapter.get_downstream_consumers("orders", "amount").value == []


def test_unit_test_cannot_be_scanned_as_table(tmp_path):
    adapter = _adapter(tmp_path)
    with pytest.raises(DbtArtifactError, match="not a model"):
        adapter.get_all_columns("test_orders_amount")


def test_unit_test_child_is_listed_as_non_blocking(tmp_path):
    adapter = _adapter(tmp_path)
    assert adapter.get_non_blocking_consumers("orders", "amount").value == [UNIT]


def test_unit_test_child_ignored_for_unmentioned_column(tmp_path):
    adapter = _adapter(tmp_path)
    assert adapter.get_downstream_consumers("orders", "status").value == []
    assert adapter.get_non_blocking_consumers("orders", "status").value == []


def test_real_downstream_model_still_found_beside_unit_test(tmp_path):
    child = _model(
        "model.test.summary",
        "summary",
        ["amount"],
        sql="select amount from orders",
    )
    child["depends_on"] = {"nodes": [ORDERS]}
    manifest_path, catalog_path = _write(
        tmp_path,
        {
            ORDERS: _model(ORDERS, "orders", ["order_id", "amount"], "select id from t"),
            "model.test.summary": child,
        },
        {UNIT: _unit_test(UNIT, "test_orders_amount", ORDERS, [{"order_id": 1, "amount": 10}])},
        {ORDERS: [UNIT, "model.test.summary"]},
        catalog_nodes={
            ORDERS: _catalog_entry(["order_id", "amount"]),
            "model.test.summary": _catalog_entry(["amount"]),
        },
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    assert adapter.get_downstream_consumers("orders", "amount").value == ["model.test.summary"]
    assert adapter.get_non_blocking_consumers("orders", "amount").value == [UNIT]


def test_cli_scan_succeeds_with_unit_test_child(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest_path, catalog_path = _write(
        tmp_path,
        {ORDERS: _model(ORDERS, "orders", ["order_id", "amount"], "select id from t")},
        {UNIT: _unit_test(UNIT, "test_orders_amount", ORDERS, [{"order_id": 1, "amount": 10}])},
        {ORDERS: [UNIT]},
        catalog_nodes={ORDERS: _catalog_entry(["order_id", "amount"])},
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "Table: model.test.orders" in flat
    assert "absent from the manifest" not in flat
    assert "Traceback" not in flat
    # Both columns pass the lineage guard once the unit test no longer
    # makes lineage unavailable; before the fix the count was 0.
    assert "lineage_passed 2" in flat


def test_cli_scan_succeeds_without_unit_tests_section(tmp_path, monkeypatch):
    """Manifests older than dbt 1.8 have no unit_tests key at all."""
    monkeypatch.chdir(tmp_path)
    manifest_path, catalog_path = _write(
        tmp_path, {}, {}, {}, catalog_nodes={ORDERS: _catalog_entry(["order_id"])}
    )
    manifest = json.loads(manifest_path.read_text())
    manifest["nodes"] = {
        ORDERS: _model(ORDERS, "orders", ["order_id"], "select id from t"),
    }
    del manifest["unit_tests"]
    manifest_path.write_text(json.dumps(manifest))
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "dbt"}, "tables": [{"name": "orders"}]})
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(config_path),
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "lineage_passed 1" in flat


def test_nodes_entry_labeled_unit_test_fails_closed(tmp_path):
    fake_uid = "unit_test.test.orders.fake"
    fake = _unit_test(fake_uid, "fake", ORDERS, [{"order_id": 1, "amount": 10}])
    manifest_path, catalog_path = _write(
        tmp_path,
        {
            ORDERS: _model(ORDERS, "orders", ["order_id", "amount"], "select id from t"),
            fake_uid: fake,
        },
        {},
        {ORDERS: [fake_uid]},
        catalog_nodes={ORDERS: _catalog_entry(["order_id", "amount"])},
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    result = adapter.get_downstream_consumers("orders", "amount")
    assert isinstance(result, Unknown)
    assert "nodes section" in result.reason
    result = adapter.get_non_blocking_consumers("orders", "amount")
    assert isinstance(result, Unknown)
    assert "nodes section" in result.reason


def test_same_id_unit_test_does_not_hide_model_edges(tmp_path):
    upstream = "model.test.upstream"
    downstream = "model.test.downstream"
    model = _model(ORDERS, "orders", ["order_id", "amount"], "select order_id from upstream")
    model["depends_on"] = {"nodes": [upstream]}
    unit = _unit_test(ORDERS, "orders", downstream, [{"order_id": 1}])
    manifest_path, catalog_path = _write(
        tmp_path,
        {
            upstream: _model(upstream, "upstream", ["order_id"], "select 1 as order_id"),
            ORDERS: model,
        },
        {ORDERS: unit},
        {},
        catalog_nodes={
            upstream: _catalog_entry(["order_id"]),
            ORDERS: _catalog_entry(["order_id", "amount"]),
        },
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    assert adapter.get_downstream_consumers("upstream", "order_id").value == [ORDERS]


def test_missing_unit_test_child_stays_unresolved(tmp_path):
    ghost = "unit_test.test.orders.ghost"
    manifest_path, catalog_path = _write(
        tmp_path,
        {ORDERS: _model(ORDERS, "orders", ["order_id", "amount"], "select id from t")},
        {},
        {ORDERS: [ghost]},
        catalog_nodes={ORDERS: _catalog_entry(["order_id", "amount"])},
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    result = adapter.get_downstream_consumers("orders", "amount")
    assert isinstance(result, Unknown)
    assert "absent from the manifest" in result.reason


@pytest.mark.parametrize("bad_section", [[{"unique_id": UNIT}], None])
def test_malformed_unit_tests_section_stays_fail_closed(tmp_path, bad_section):
    manifest_path, catalog_path = _write(
        tmp_path,
        {ORDERS: _model(ORDERS, "orders", ["order_id", "amount"], "select id from t")},
        {},
        {ORDERS: [UNIT]},
        catalog_nodes={ORDERS: _catalog_entry(["order_id", "amount"])},
    )
    manifest = json.loads(manifest_path.read_text())
    manifest["unit_tests"] = bad_section
    manifest_path.write_text(json.dumps(manifest))
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    result = adapter.get_downstream_consumers("orders", "amount")
    assert isinstance(result, Unknown)
    assert "absent from the manifest" in result.reason


def test_fixture_key_names_do_not_match_columns(tmp_path):
    cols = ["order_id", "amount", "format", "rows", "input"]
    manifest_path, catalog_path = _write(
        tmp_path,
        {ORDERS: _model(ORDERS, "orders", cols, "select id from t")},
        {UNIT: _unit_test(UNIT, "test_orders_amount", ORDERS, [{"order_id": 1, "amount": 10}])},
        {ORDERS: [UNIT]},
        catalog_nodes={ORDERS: _catalog_entry(cols)},
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    for col in ["format", "rows", "input"]:
        assert adapter.get_downstream_consumers("orders", col).value == []
        assert adapter.get_non_blocking_consumers("orders", col).value == []


def test_sql_format_rows_match_on_raw_sql(tmp_path):
    unit = _unit_test(UNIT, "test_orders_amount", ORDERS, [{"order_id": 1, "amount": 10}])
    unit["given"] = [
        {
            "input": "ref('stg_orders')",
            "format": "sql",
            "rows": "select order_id,\namount from stg_orders",
        }
    ]
    unit["expect"] = {"format": "sql", "rows": "select\namount from orders"}
    manifest_path, catalog_path = _write(
        tmp_path,
        {ORDERS: _model(ORDERS, "orders", ["order_id", "amount"], "select id from t")},
        {UNIT: unit},
        {ORDERS: [UNIT]},
        catalog_nodes={ORDERS: _catalog_entry(["order_id", "amount"])},
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    assert adapter.get_downstream_consumers("orders", "amount").value == []
    assert adapter.get_non_blocking_consumers("orders", "amount").value == [UNIT]

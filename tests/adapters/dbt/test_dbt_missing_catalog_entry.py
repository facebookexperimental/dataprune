# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A catalog that has no entry for the scanned node must not scan silently."""

from __future__ import annotations

import json

import pytest
import yaml
from strict_cli_runner import StrictCliRunner

from dataprune.adapters.dbt_adapter import DbtAdapter, DbtArtifactError
from dataprune.adapters.protocols import Unknown
from dataprune.cli.app import cli

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"


def _node(uid, name, cols, resource_type="model", config=None, depends=(), sql="select 1"):
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": resource_type,
        "package_name": "test",
        "database": "prod",
        "schema": "analytics",
        "alias": name,
        "columns": {c: {"name": c} for c in cols},
        "depends_on": {"nodes": list(depends)},
        "compiled_code": sql,
        "config": config or {},
        "tags": [],
        "meta": {},
    }


def _write(tmp_path, nodes, catalog_nodes, child_map=None):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": nodes,
                "child_map": child_map or {},
            }
        )
    )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"
                },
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


def _adapter(tmp_path, nodes, catalog_nodes):
    manifest_path, catalog_path = _write(tmp_path, nodes, catalog_nodes)
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def test_unbuilt_model_fails_closed_with_build_guidance(tmp_path):
    adapter = _adapter(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {"model.test.orders": _catalog_entry(["a"])},
    )
    with pytest.raises(DbtArtifactError) as exc:
        adapter.get_all_columns("stg_customers")
    message = str(exc.value)
    assert "model.test.stg_customers" in message
    assert "no entry in catalog.json" in message
    assert "dbt build" in message
    assert "dbt docs generate" in message


def test_unbuilt_model_usage_also_fails_closed(tmp_path):
    adapter = _adapter(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {"model.test.orders": _catalog_entry(["a"])},
    )
    with pytest.raises(DbtArtifactError, match="no entry in catalog.json"):
        adapter.get_column_usage("stg_customers", 30)


def test_seed_missing_from_catalog_names_dbt_seed(tmp_path):
    adapter = _adapter(
        tmp_path,
        {
            "seed.test.raw_seed": _node(
                "seed.test.raw_seed", "raw_seed", ["id"], resource_type="seed"
            )
        },
        {"model.test.orders": _catalog_entry(["a"])},
    )
    with pytest.raises(DbtArtifactError) as exc:
        adapter.get_all_columns("raw_seed")
    assert "dbt seed" in str(exc.value)
    assert "dbt docs generate" in str(exc.value)


def test_lineage_for_unbuilt_model_fails_closed(tmp_path):
    adapter = _adapter(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {"model.test.orders": _catalog_entry(["a"])},
    )
    result = adapter.get_downstream_consumers("stg_customers", "id")
    assert isinstance(result, Unknown)
    assert "no entry in catalog.json" in result.reason


def test_manifest_only_scan_still_uses_documented_columns(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {
                    "model.test.stg_customers": _node(
                        "model.test.stg_customers", "stg_customers", ["id"]
                    )
                },
                "child_map": {},
            }
        )
    )
    adapter = DbtAdapter(manifest_path=manifest_path)
    assert [c.name for c in adapter.get_all_columns("stg_customers")] == ["id"]


def test_ephemeral_model_missing_from_catalog_scans_documented_columns(tmp_path):
    adapter = _adapter(
        tmp_path,
        {
            "model.test.ephemeral_m": _node(
                "model.test.ephemeral_m",
                "ephemeral_m",
                ["id"],
                config={"materialized": "ephemeral"},
            )
        },
        {"model.test.orders": _catalog_entry(["a"])},
    )
    assert [c.name for c in adapter.get_all_columns("ephemeral_m")] == ["id"]


def test_cli_unbuilt_model_fails_with_build_guidance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest_path, catalog_path = _write(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {"model.test.orders": _catalog_entry(["a"])},
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "stg_customers",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "no entry in catalog.json" in flat
    assert "dbt build" in flat
    assert "dbt docs generate" in flat
    assert "Traceback" not in flat


def test_cli_unbuilt_model_does_not_block_other_tables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest_path, catalog_path = _write(
        tmp_path,
        {
            "model.test.orders": _node("model.test.orders", "orders", ["a", "b"]),
            "model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"]),
        },
        {"model.test.orders": _catalog_entry(["a", "b"])},
    )
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {"adapter": {"type": "dbt"}, "tables": [{"name": "orders"}, {"name": "stg_customers"}]}
        )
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
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "Table: model.test.orders" in flat
    assert "model.test.stg_customers" in flat


def test_analysis_node_missing_from_catalog_scans_documented_columns(tmp_path):
    adapter = _adapter(
        tmp_path,
        {
            "analysis.test.sales_by_day": _node(
                "analysis.test.sales_by_day",
                "sales_by_day",
                ["day", "total"],
                resource_type="analysis",
            )
        },
        {"model.test.orders": _catalog_entry(["a"])},
    )
    assert [c.name for c in adapter.get_all_columns("sales_by_day")] == ["day", "total"]


def test_empty_catalog_scans_documented_columns_with_warning(tmp_path):
    adapter = _adapter(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {},
    )
    assert [c.name for c in adapter.get_all_columns("stg_customers")] == ["id"]
    assert any("catalog.json is empty" in msg for msg in adapter.get_schema_warnings().values())


def test_missing_entry_message_names_stale_or_partial_catalog(tmp_path):
    adapter = _adapter(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {"model.test.orders": _catalog_entry(["a"])},
    )
    with pytest.raises(DbtArtifactError) as exc:
        adapter.get_all_columns("stg_customers")
    message = str(exc.value)
    assert "may not have been built yet" in message
    assert "stale or partial" in message


def test_entry_with_no_columns_means_table_exists(tmp_path):
    adapter = _adapter(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {"model.test.stg_customers": {"columns": {}, "stats": {}}},
    )
    with pytest.raises(DbtArtifactError) as exc:
        adapter.get_all_columns("stg_customers")
    message = str(exc.value)
    assert "lists no columns" in message
    assert "stale or partial" in message
    assert "Build the model first" not in message
    assert "dbt docs generate" in message


def _parent_with_child(tmp_path, child, catalog_nodes=None):
    parent = _node("model.test.orders", "orders", ["a", "b"], sql="select a, b from t")
    manifest_path, catalog_path = _write(
        tmp_path,
        {"model.test.orders": parent, child["unique_id"]: child},
        catalog_nodes or {"model.test.orders": _catalog_entry(["a", "b"])},
        child_map={"model.test.orders": [child["unique_id"]]},
    )
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def test_ephemeral_child_does_not_break_strict_lineage(tmp_path):
    child = _node(
        "model.test.ephemeral_child",
        "ephemeral_child",
        ["a"],
        config={"materialized": "ephemeral"},
        depends=["model.test.orders"],
        sql="select a from orders",
    )
    adapter = _parent_with_child(tmp_path, child)
    assert adapter.get_downstream_consumers("orders", "a").value == ["model.test.ephemeral_child"]


def test_analysis_child_does_not_break_strict_lineage(tmp_path):
    child = _node(
        "analysis.test.summary",
        "summary",
        ["a"],
        resource_type="analysis",
        depends=["model.test.orders"],
        sql="select a from orders",
    )
    adapter = _parent_with_child(tmp_path, child)
    assert adapter.get_downstream_consumers("orders", "a").value == ["analysis.test.summary"]


def test_downstream_missing_node_words_lineage_unknown(tmp_path):
    child = _node(
        "model.test.child",
        "child",
        ["x"],
        depends=["model.test.orders"],
        sql="select id from orders",
    )
    parent = _node("model.test.orders", "orders", ["id"], sql="select id from t")
    manifest_path, catalog_path = _write(
        tmp_path,
        {"model.test.orders": parent, "model.test.child": child},
        {"model.test.orders": _catalog_entry(["id"])},
        child_map={"model.test.orders": ["model.test.child"]},
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    result = adapter.get_downstream_consumers("orders", "id")
    assert isinstance(result, Unknown)
    assert "lineage through" in result.reason
    assert "strict_lineage" not in result.reason
    warning = next(iter(adapter.get_schema_warnings().values()))
    assert "lineage through model.test.child is unknown" in warning
    assert "only documented columns would be scanned" not in warning


def test_child_with_empty_catalog_entry_is_flagged(tmp_path):
    child = _node(
        "model.test.child",
        "child",
        ["a"],
        depends=["model.test.orders"],
        sql="select a from orders",
    )
    adapter = _parent_with_child(
        tmp_path,
        child,
        {
            "model.test.orders": _catalog_entry(["a", "b"]),
            "model.test.child": {"columns": {}, "stats": {}},
        },
    )
    result = adapter.get_downstream_consumers("orders", "a")
    assert isinstance(result, Unknown)
    assert "lineage through" in result.reason


def test_never_in_catalog_child_with_only_raw_sql_is_flagged(tmp_path):
    for resource_type, config, uid, name in [
        ("model", {"materialized": "ephemeral"}, "model.test.ephemeral_child", "ephemeral_child"),
        ("analysis", {}, "analysis.test.summary", "summary"),
    ]:
        child = _node(
            uid,
            name,
            ["a"],
            resource_type=resource_type,
            config=config,
            depends=["model.test.orders"],
            sql="",
        )
        child["raw_code"] = "select a from orders"
        adapter = _parent_with_child(tmp_path, child)
        result = adapter.get_downstream_consumers("orders", "a")
        assert isinstance(result, Unknown)
        assert "needs compiled SQL" in result.reason
        assert "dbt compile" in result.reason


def test_analysis_scan_records_never_in_catalog_warning(tmp_path):
    adapter = _adapter(
        tmp_path,
        {
            "analysis.test.sales_by_day": _node(
                "analysis.test.sales_by_day",
                "sales_by_day",
                ["day", "total"],
                resource_type="analysis",
            )
        },
        {"model.test.orders": _catalog_entry(["a"])},
    )
    assert [c.name for c in adapter.get_all_columns("sales_by_day")] == ["day", "total"]
    assert any(
        "never appears in catalog.json" in msg for msg in adapter.get_schema_warnings().values()
    )


def test_ephemeral_scan_with_empty_error_catalog_mentions_errors(tmp_path):
    manifest_path, catalog_path = _write(
        tmp_path,
        {
            "model.test.ephemeral_m": _node(
                "model.test.ephemeral_m",
                "ephemeral_m",
                ["id"],
                config={"materialized": "ephemeral"},
            )
        },
        {},
    )
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"
                },
                "nodes": {},
                "sources": {},
                "errors": ["catalog load failed"],
            }
        )
    )
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    assert [c.name for c in adapter.get_all_columns("ephemeral_m")] == ["id"]
    assert any("reports errors" in msg for msg in adapter.get_schema_warnings().values())


def test_ephemeral_scan_warns_in_cli_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest_path, catalog_path = _write(
        tmp_path,
        {
            "model.test.ephemeral_m": _node(
                "model.test.ephemeral_m",
                "ephemeral_m",
                ["id"],
                config={"materialized": "ephemeral"},
            )
        },
        {"model.test.orders": _catalog_entry(["a"])},
    )
    report_path = tmp_path / "report.md"
    track_path = tmp_path / "runs.jsonl"
    store_path = tmp_path / "rec.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "ephemeral_m",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
            "--output",
            str(report_path),
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "never appears in catalog.json" in flat
    assert flat.count("Warning: Table model.test.ephemeral_m") == 1
    assert "never appears in catalog.json" in report_path.read_text()
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(track_path),
        ],
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads(track_path.read_text().strip().splitlines()[-1])
    assert "never appears in catalog.json" in record["warnings"]["dbt_never_in_catalog"]


def test_gated_branch_read_only_in_raw_sql_is_consumer(tmp_path):
    for resource_type, config, uid, name in [
        ("model", {"materialized": "ephemeral"}, "model.test.ephemeral_child", "ephemeral_child"),
        ("analysis", {}, "analysis.test.summary", "summary"),
    ]:
        child = _node(
            uid,
            name,
            ["a"],
            resource_type=resource_type,
            config=config,
            depends=["model.test.orders"],
            sql="select a from orders",
        )
        child["raw_code"] = "{% if target.name == 'prod' %}select id from orders{% endif %}"
        parent = _node("model.test.orders", "orders", ["id"], sql="select id from t")
        manifest_path, catalog_path = _write(
            tmp_path,
            {"model.test.orders": parent, uid: child},
            {"model.test.orders": _catalog_entry(["id"])},
            child_map={"model.test.orders": [uid]},
        )
        adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
        assert adapter.get_downstream_consumers("orders", "id").value == [uid]


def test_missing_catalog_check_runs_before_column_resolution(tmp_path):
    adapter = _adapter(
        tmp_path,
        {"model.test.stg_customers": _node("model.test.stg_customers", "stg_customers", ["id"])},
        {"model.test.orders": _catalog_entry(["a"])},
    )
    result = adapter.get_downstream_consumers("stg_customers", "id")
    assert isinstance(result, Unknown)
    assert "no entry in catalog.json" in result.reason
    # The check runs before resolution, so nothing is recorded.
    assert adapter.get_schema_warnings() == {}

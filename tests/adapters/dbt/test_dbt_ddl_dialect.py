# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt DDL renders in the warehouse dialect with the warehouse's exact names."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.dbt_adapter import DbtAdapter

TABLE = "model.demo.orders"
RELATION = "prod.analytics.orders"
MANIFEST_VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CATALOG_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"


def _manifest(
    *,
    adapter_type: str | None = "duckdb",
    database: str = "prod",
    schema: str = "analytics",
    alias: str = "orders",
    relation_name: str | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {"dbt_schema_version": MANIFEST_VERSION}
    if adapter_type is not None:
        metadata["adapter_type"] = adapter_type
    node: dict[str, Any] = {
        "unique_id": TABLE,
        "name": "orders",
        "resource_type": "model",
        "package_name": "demo",
        "database": database,
        "schema": schema,
        "alias": alias,
        "columns": {"cold": {"name": "cold"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
        "config": {"materialized": "table"},
    }
    if relation_name is not None:
        node["relation_name"] = relation_name
    return {
        "metadata": metadata,
        "nodes": {TABLE: node},
        "child_map": {},
    }


def _catalog(
    *,
    database: str = "PROD",
    schema: str = "ANALYTICS",
    name: str = "ORDERS",
) -> dict[str, Any]:
    return {
        "metadata": {"dbt_schema_version": CATALOG_VERSION},
        "nodes": {
            TABLE: {
                "metadata": {
                    "type": "BASE TABLE",
                    "database": database,
                    "schema": schema,
                    "name": name,
                    "owner": "demo",
                },
                "columns": {"cold": {"type": "TEXT", "index": 1}},
                "stats": {},
            }
        },
        "sources": {},
    }


def _adapter(
    tmp_path: Path, manifest: dict[str, Any], catalog: dict[str, Any] | None
) -> DbtAdapter:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    if catalog is None:
        return DbtAdapter(manifest_path=manifest_path)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def _record(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "table": TABLE,
        "relation_name": RELATION,
        "adapter_data": {},
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_scan_records_the_manifest_adapter_type(tmp_path: Path):
    adapter = _adapter(tmp_path, _manifest(adapter_type="  Snowflake "), None)
    assert adapter.run_record_data(TABLE)["adapter_type"] == "snowflake"


def test_scan_records_the_catalog_exact_relation(tmp_path: Path):
    adapter = _adapter(tmp_path, _manifest(adapter_type="snowflake"), _catalog())
    data = adapter.run_record_data(TABLE)
    assert data["ddl_relation"] == '"PROD"."ANALYTICS"."ORDERS"'
    assert data["ddl_names"] == "catalog"


def test_catalog_from_another_build_records_no_exact_relation(tmp_path: Path):
    adapter = _adapter(
        tmp_path,
        _manifest(adapter_type="snowflake"),
        _catalog(database="OTHER"),
    )
    data = adapter.run_record_data(TABLE)
    assert data["adapter_type"] == "snowflake"
    assert "ddl_relation" not in data
    assert data["ddl_names"] == "catalog_mismatch"


def test_catalog_missing_the_table_records_a_mismatch(tmp_path: Path):
    catalog = _catalog()
    catalog["nodes"] = {}
    adapter = _adapter(tmp_path, _manifest(adapter_type="snowflake"), catalog)
    data = adapter.run_record_data(TABLE)
    assert "ddl_relation" not in data
    assert data["ddl_names"] == "catalog_mismatch"


def test_clickhouse_shape_without_databases_records_a_two_part_relation(tmp_path: Path):
    manifest = _manifest(
        adapter_type="clickhouse",
        database="",
        schema="ANALYTICS",
        alias="orders",
        relation_name="`ANALYTICS`.`orders`",
    )
    catalog = _catalog(database="", schema="ANALYTICS", name="orders")
    adapter = _adapter(tmp_path, manifest, catalog)
    data = adapter.run_record_data(TABLE)
    assert data["ddl_relation"] == '"ANALYTICS"."orders"'
    assert data["ddl_names"] == "catalog"


def test_clickhouse_shape_with_absent_database_records_a_two_part_relation(tmp_path: Path):
    manifest = _manifest(
        adapter_type="clickhouse",
        database="",
        schema="analytics",
        alias="orders",
        relation_name="`analytics`.`orders`",
    )
    catalog = _catalog(database="", schema="analytics", name="orders")
    del catalog["nodes"][TABLE]["metadata"]["database"]
    adapter = _adapter(tmp_path, manifest, catalog)
    data = adapter.run_record_data(TABLE)
    assert data["ddl_relation"] == '"analytics"."orders"'
    assert data["ddl_names"] == "catalog"


def test_clickhouse_shape_with_another_schema_records_a_mismatch(tmp_path: Path):
    manifest = _manifest(
        adapter_type="clickhouse",
        database="",
        schema="analytics",
        alias="orders",
        relation_name="`analytics`.`orders`",
    )
    catalog = _catalog(database="", schema="OTHER", name="orders")
    adapter = _adapter(tmp_path, manifest, catalog)
    data = adapter.run_record_data(TABLE)
    assert "ddl_relation" not in data
    assert data["ddl_names"] == "catalog_mismatch"


def test_clickhouse_shape_with_a_catalog_database_records_a_mismatch(tmp_path: Path):
    manifest = _manifest(
        adapter_type="clickhouse",
        database="",
        schema="analytics",
        alias="orders",
        relation_name="`analytics`.`orders`",
    )
    catalog = _catalog(database="PROD", schema="analytics", name="orders")
    adapter = _adapter(tmp_path, manifest, catalog)
    data = adapter.run_record_data(TABLE)
    assert "ddl_relation" not in data
    assert data["ddl_names"] == "catalog_mismatch"


def test_manifest_database_without_a_catalog_database_records_a_mismatch(tmp_path: Path):
    manifest = _manifest(adapter_type="clickhouse", schema="analytics", alias="orders")
    catalog = _catalog(database="", schema="analytics", name="orders")
    del catalog["nodes"][TABLE]["metadata"]["database"]
    adapter = _adapter(tmp_path, manifest, catalog)
    data = adapter.run_record_data(TABLE)
    assert "ddl_relation" not in data
    assert data["ddl_names"] == "catalog_mismatch"


def test_scan_without_catalog_records_no_exact_relation(tmp_path: Path):
    adapter = _adapter(tmp_path, _manifest(adapter_type="snowflake"), None)
    data = adapter.run_record_data(TABLE)
    assert data["adapter_type"] == "snowflake"
    assert "ddl_relation" not in data
    assert data["ddl_names"] == "no_catalog"


@pytest.mark.parametrize(
    ("adapter_type", "dialect"),
    [
        ("bigquery", "bigquery"),
        ("databricks", "databricks"),
        ("spark", "spark"),
        ("duckdb", "duckdb"),
        ("trino", "trino"),
        ("athena", "athena"),
        ("sqlserver", "tsql"),
        ("fabric", "tsql"),
        ("synapse", "tsql"),
    ],
)
def test_manifest_names_render_exactly_without_a_catalog(adapter_type: str, dialect: str):
    from dataprune.adapters.protocols import DdlTarget

    record = _record(adapter_data={"adapter_type": adapter_type})
    assert DbtAdapter.ddl_target(record, None) == DdlTarget(dialect=dialect, relation=RELATION)


@pytest.mark.parametrize("adapter_type", ["snowflake", "postgres", "redshift"])
def test_folding_dialects_refuse_without_a_catalog(adapter_type: str):
    record = _record(adapter_data={"adapter_type": adapter_type})
    refusal = DbtAdapter.ddl_target(record, None)
    assert isinstance(refusal, str)
    assert "catalog.json" in refusal
    assert "ALTER" not in refusal.upper()


def test_clickhouse_without_catalog_refuses():
    record = _record(adapter_data={"adapter_type": "clickhouse", "ddl_names": "no_catalog"})
    refusal = DbtAdapter.ddl_target(record, None)
    assert isinstance(refusal, str)
    assert "ClickHouse matches names case-sensitively" in refusal
    assert "ALTER" not in refusal.upper()


def test_clickhouse_exact_relation_emits_in_clickhouse():
    from dataprune.adapters.protocols import DdlTarget

    record = _record(
        adapter_data={
            "adapter_type": "clickhouse",
            "ddl_relation": '"PROD"."ANALYTICS"."ORDERS"',
            "ddl_names": "catalog",
        }
    )
    assert DbtAdapter.ddl_target(record, None) == DdlTarget(
        dialect="clickhouse", relation='"PROD"."ANALYTICS"."ORDERS"'
    )


def test_explicit_dialect_does_not_overrule_the_warehouse_names():
    record = _record(adapter_data={"adapter_type": "snowflake", "ddl_names": "no_catalog"})
    for dialect in ("duckdb", "bigquery"):
        refusal = DbtAdapter.ddl_target(record, dialect)
        assert isinstance(refusal, str)
        assert "Snowflake folds unquoted names to upper case" in refusal
        assert "ALTER" not in refusal.upper()


def test_explicit_dialect_renders_exact_names_in_a_folding_warehouse():
    from dataprune.adapters.protocols import DdlTarget

    record = _record(
        adapter_data={
            "adapter_type": "snowflake",
            "ddl_relation": '"PROD"."ANALYTICS"."ORDERS"',
            "ddl_names": "catalog",
        }
    )
    assert DbtAdapter.ddl_target(record, "duckdb") == DdlTarget(
        dialect="duckdb", relation='"PROD"."ANALYTICS"."ORDERS"'
    )


def test_exact_warehouse_emits_in_the_explicit_dialect():
    from dataprune.adapters.protocols import DdlTarget

    record = _record(adapter_data={"adapter_type": "duckdb", "ddl_names": "no_catalog"})
    assert DbtAdapter.ddl_target(record, "snowflake") == DdlTarget(
        dialect="snowflake", relation=RELATION
    )
    assert DbtAdapter.ddl_target(record, "oracle") == DdlTarget(dialect="oracle", relation=RELATION)


def test_catalog_exact_relation_emits_in_a_folding_dialect():
    from dataprune.adapters.protocols import DdlTarget

    record = _record(
        adapter_data={
            "adapter_type": "snowflake",
            "ddl_relation": '"PROD"."ANALYTICS"."ORDERS"',
        }
    )
    assert DbtAdapter.ddl_target(record, None) == DdlTarget(
        dialect="snowflake", relation='"PROD"."ANALYTICS"."ORDERS"'
    )


def test_record_from_before_this_version_refuses_with_the_rescan_remedy():
    record = _record(adapter_data={"manifest": "/tmp/manifest.json"})
    refusal = DbtAdapter.ddl_target(record, None)
    assert isinstance(refusal, str)
    assert "recorded by an earlier version" in refusal
    assert "Re-scan the table with this version, then emit again." in refusal
    assert "ALTER" not in refusal.upper()


def test_exact_names_without_a_warehouse_refuse_with_the_dialect_unknown_text():
    record = _record(adapter_data={"ddl_relation": '"PROD"."ANALYTICS"."ORDERS"'})
    assert DbtAdapter.ddl_target(record, None) == (
        f"Cannot emit DDL for dbt table {TABLE}: the run "
        "does not record which warehouse the dbt project targets (the manifest's "
        "metadata.adapter_type), so the DDL dialect is unknown. Re-scan with this "
        "version from a manifest that records it, or pass --dialect."
    )


def test_exact_names_with_an_unmapped_warehouse_refuse_naming_the_type():
    record = _record(
        adapter_data={
            "adapter_type": "mydb",
            "ddl_relation": '"PROD"."ANALYTICS"."ORDERS"',
            "ddl_names": "catalog",
        }
    )
    assert DbtAdapter.ddl_target(record, None) == (
        f"Cannot emit DDL for dbt table {TABLE}: "
        "the dbt project targets mydb, "
        "which has no known DDL dialect. Pass --dialect to choose the SQL "
        "dialect for the emitted DDL."
    )


def test_names_refusal_states_the_reason_and_remedy():
    record = _record(adapter_data={"adapter_type": "snowflake", "ddl_names": "no_catalog"})
    refusal = DbtAdapter.ddl_target(record, None)
    assert isinstance(refusal, str)
    assert "Snowflake folds unquoted names to upper case" in refusal
    assert "and the run was scanned without catalog.json" in refusal
    assert "Run `dbt docs generate` and scan with catalog.json, then emit again." in refusal
    assert "Pass --dialect" not in refusal


def test_names_refusal_for_a_mismatched_catalog_states_the_remedy():
    record = _record(adapter_data={"adapter_type": "snowflake", "ddl_names": "catalog_mismatch"})
    refusal = DbtAdapter.ddl_target(record, None)
    assert isinstance(refusal, str)
    assert "has no entry for the table that matches" in refusal
    assert "Regenerate catalog.json with `dbt docs generate`" in refusal


def test_names_refusal_without_a_warehouse_names_dialect_too():
    record = _record(adapter_data={"ddl_names": "no_catalog"})
    refusal = DbtAdapter.ddl_target(record, None)
    assert isinstance(refusal, str)
    assert "metadata.adapter_type" in refusal
    assert "Pass --dialect too, or scan from a manifest that records its warehouse." in refusal
    with_dialect = DbtAdapter.ddl_target(record, "duckdb")
    assert isinstance(with_dialect, str)
    assert "Pass --dialect" not in with_dialect


def test_names_refusal_for_an_unmapped_warehouse_names_dialect_too():
    record = _record(adapter_data={"adapter_type": "oracle", "ddl_names": "no_catalog"})
    refusal = DbtAdapter.ddl_target(record, "duckdb")
    assert isinstance(refusal, str)
    assert "which has no known DDL dialect or naming rule" in refusal
    assert "Pass --dialect" not in refusal
    without_dialect = DbtAdapter.ddl_target(record, None)
    assert isinstance(without_dialect, str)
    assert without_dialect.endswith("Pass --dialect too.")


def test_unmapped_adapter_type_refuses_naming_the_type():
    record = _record(adapter_data={"adapter_type": "mydb"})
    refusal = DbtAdapter.ddl_target(record, None)
    assert isinstance(refusal, str)
    assert "mydb" in refusal
    assert "--dialect" in refusal


def test_plain_table_names_keep_the_default_target():
    record = _record(table="orders", adapter_data={"adapter_type": "snowflake"})
    assert DbtAdapter.ddl_target(record, None) is None


def test_records_without_a_relation_keep_the_default_target():
    record = _record(relation_name=None, adapter_data={"adapter_type": "snowflake"})
    assert DbtAdapter.ddl_target(record, None) is None


def test_absent_hook_keeps_the_default_target(monkeypatch):
    from dataprune.adapters._accessors import adapter_ddl_target
    from dataprune.adapters._registry import ADAPTER_REGISTRY

    class _Hookless:
        adapter_api_version = 1

    monkeypatch.setitem(ADAPTER_REGISTRY, "hookless-ddl", _Hookless)
    assert adapter_ddl_target("hookless-ddl", _record(), None) is None


def test_refusal_string_passes_through(monkeypatch):
    from dataprune.adapters._accessors import adapter_ddl_target
    from dataprune.adapters._registry import ADAPTER_REGISTRY

    class _Refusing:
        adapter_api_version = 1

        @classmethod
        def ddl_target(cls, record, dialect):
            return "hooked refusal"

    monkeypatch.setitem(ADAPTER_REGISTRY, "refusing-ddl", _Refusing)
    assert adapter_ddl_target("refusing-ddl", _record(), None) == "hooked refusal"


@pytest.mark.parametrize(
    "answer",
    [
        42,
        True,
        ("duckdb", "a.b"),
        {"dialect": "duckdb", "relation": "a.b"},
    ],
)
def test_malformed_target_answers_are_contract_errors(monkeypatch, answer: Any):
    from dataprune.adapters._accessors import adapter_ddl_target
    from dataprune.adapters._registry import ADAPTER_REGISTRY

    class _Malformed:
        adapter_api_version = 1

        @classmethod
        def ddl_target(cls, record, dialect):
            return answer

    monkeypatch.setitem(ADAPTER_REGISTRY, "malformed-ddl", _Malformed)
    with pytest.raises(AdapterContractError):
        adapter_ddl_target("malformed-ddl", _record(), None)


@pytest.mark.parametrize(
    "target",
    [
        ("nope-not-a-dialect", "a.b"),
        ("duckdb", ""),
        ("duckdb", "   "),
        ("duckdb", "a.b.c.d"),
    ],
)
def test_malformed_targets_are_contract_errors(monkeypatch, target: tuple[str, str]):
    from dataprune.adapters._accessors import adapter_ddl_target
    from dataprune.adapters._registry import ADAPTER_REGISTRY
    from dataprune.adapters.protocols import DdlTarget

    dialect, relation = target

    class _Malformed:
        adapter_api_version = 1

        @classmethod
        def ddl_target(cls, record, explicit):
            return DdlTarget(dialect=dialect, relation=relation)

    monkeypatch.setitem(ADAPTER_REGISTRY, "malformed-ddl", _Malformed)
    with pytest.raises(AdapterContractError):
        adapter_ddl_target("malformed-ddl", _record(), None)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Inventory tests: table meta, columns, kinds, refusals, defensive parsing."""

import pytest
from databricks_canned import executed_sql, inventory_handler, make_adapter

from dataprune.adapters.databricks import DatabricksAdapterError
from dataprune.adapters.databricks.connection import allowlist_refusal
from dataprune.adapters.databricks.statements import WAREHOUSE_CLOCK_SQL
from dataprune.adapters.protocols import Known
from dataprune.core.adapter_values import schema_kind


def _kinds(columns):
    """Schema kinds in the legacy shape, through core's mapper."""
    return [schema_kind(col.kind) for col in columns]


def test_inventory_returns_stored_case_columns():
    adapter, connection = make_adapter()
    assert [c.name for c in adapter.get_all_columns("main.demo.wide_events")] == [
        "user_id",
        "event_name",
        "Mixed_Case",
    ]
    # Every executed statement passes the allowlist and none reads a user
    # table: table names travel only as named parameters, never as SQL text.
    for sql, _params in connection.executed:
        assert allowlist_refusal(sql) is None
        assert "wide_events" not in sql
        assert (
            "information_schema" in sql.lower()
            or sql.startswith("SET")
            or "current_user" in sql
            or sql == WAREHOUSE_CLOCK_SQL
        )


def test_inventory_uses_named_parameters():
    _adapter, connection = make_adapter()
    _adapter.get_all_columns("main.demo.wide_events")
    inventory_sql = [sql for sql, _ in connection.executed if "INFORMATION_SCHEMA" in sql.upper()]
    assert inventory_sql
    for sql in inventory_sql:
        assert ":cat" in sql and ":sch" in sql and ":tbl" in sql
    params = [p for sql, p in connection.executed if "INFORMATION_SCHEMA.TABLES" in sql.upper()][0]
    assert params == {"cat": "main", "sch": "demo", "tbl": "wide_events"}


def test_inventory_cross_catalog_and_schema():
    adapter, _connection = make_adapter(catalog="second", schema="aux")
    # Fully qualified names win over defaults; defaults only fill partials.
    assert adapter.get_all_columns("main.demo.wide_events")
    assert [c.name for c in adapter.get_all_columns("wide_events")] == [
        "user_id",
        "event_name",
        "Mixed_Case",
    ]


def test_inventory_caches_per_table():
    adapter, connection = make_adapter()
    adapter.get_all_columns("main.demo.wide_events")
    first = len(executed_sql(connection))
    adapter.get_all_columns("main.demo.wide_events")
    assert len(executed_sql(connection)) == first


@pytest.mark.parametrize(
    ("table_type", "data_format", "kind"),
    [
        ("MANAGED", "DELTA", "native"),
        ("EXTERNAL", "DELTA", "native"),
        ("MATERIALIZED_VIEW", "DELTA", "derived"),
        ("STREAMING_TABLE", "DELTA", "derived"),
        ("FOREIGN", "DELTA", None),
        ("MANAGED", "PARQUET", None),
        ("MANAGED", None, None),
        ("SYSTEM", "DELTA", None),
    ],
)
def test_column_kinds(table_type, data_format, kind):
    adapter, _connection = make_adapter(
        inventory_handler(table_row=(table_type, data_format)),
    )
    result = adapter.get_all_columns("main.demo.wide_events")
    assert _kinds(result) == [kind] * 3
    assert [item.name for item in result] == ["user_id", "event_name", "Mixed_Case"]


@pytest.mark.parametrize(
    ("table_type", "data_format"),
    [("MANAGED", "PARQUET"), ("FOREIGN", "DELTA"), ("MANAGED", None)],
)
def test_unknown_kind_warns_with_type_and_format(table_type, data_format):
    # A table type/format outside the known mapping reports no
    # kind, and the schema warning names both values.
    adapter, _connection = make_adapter(
        inventory_handler(table_row=(table_type, data_format)),
    )
    result = adapter.get_all_columns("main.demo.wide_events")
    assert _kinds(result) == [None] * 3
    warning = adapter.get_schema_warnings()["main.demo.wide_events"]
    assert warning.startswith("column kind unknown: ")
    assert f"is table type {table_type}" in warning
    assert f"with format {data_format or 'unknown'}" in warning
    assert "every column is kept" in warning
    assert "; " not in warning


@pytest.mark.parametrize(
    ("table_type", "data_format", "kind"),
    [("MANAGED", "DELTA", "native"), ("MATERIALIZED_VIEW", "DELTA", "derived")],
)
def test_known_kind_gives_no_kind_warning(table_type, data_format, kind):
    # Control: known mappings warn nothing.
    adapter, _connection = make_adapter(
        inventory_handler(table_row=(table_type, data_format)),
    )
    result = adapter.get_all_columns("main.demo.wide_events")
    assert _kinds(result) == [kind] * 3
    assert "column kind unknown" not in str(adapter.get_schema_warnings())


def test_declared_column_kind_all_unknown_keeps_every_column():
    # With a real Databricks adapter's declarations, an
    # all-unknown result keeps every column with no
    # declare-false advice and no data-source failure.
    from guard_contexts import make_guard_context

    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.core.guards.column_kind import ColumnKindGuard, ColumnKindGuardConfig
    from dataprune.core.models import ColumnMetadata

    assert DatabricksAdapter.declared_capabilities["column_kind"] is True
    adapter, _connection = make_adapter(
        inventory_handler(table_row=("MANAGED", "PARQUET")),
    )
    columns = adapter.get_all_columns("main.demo.wide_events")
    candidates = [
        ColumnMetadata(
            name=column.name,
            table="main.demo.wide_events",
            query_count=0,
            created_date="2020-01-01",
            column_kind=schema_kind(column.kind),
        )
        for column in columns
    ]
    result = ColumnKindGuard().run(
        candidates,
        ColumnKindGuardConfig(enabled=True),
        context=make_guard_context(
            adapter_name="databricks",
            declared_capabilities=DatabricksAdapter.declared_capabilities,
        ),
    )
    assert result.passed == []
    assert [c.name for c in result.failed] == [c.name for c in candidates]
    assert result.metadata.get("evaluated") is True
    assert result.metadata.get("applicable") is not False
    warning = result.metadata.get("warning", "")
    assert "column_kind: False" not in warning
    assert "the adapter's warnings give the reason" in warning


def test_view_refused():
    adapter, _connection = make_adapter(
        inventory_handler(table_row=("VIEW", None)),
    )
    with pytest.raises(DatabricksAdapterError, match="VIEW.*scan the base table"):
        adapter.get_all_columns("main.demo.wide_events")


def test_hive_metastore_refused_without_a_query():
    adapter, connection = make_adapter()
    with pytest.raises(DatabricksAdapterError, match="legacy Hive metastore"):
        adapter.get_all_columns("hive_metastore.demo.wide_events")
    assert executed_sql(connection) == []


def test_missing_table_fails():
    adapter, _connection = make_adapter(inventory_handler(table_row=None))
    with pytest.raises(DatabricksAdapterError, match="not found or not visible"):
        adapter.get_all_columns("main.demo.wide_events")


def test_multiple_table_rows_fail():
    adapter, _connection = make_adapter(
        inventory_handler(table_rows=[("MANAGED", "DELTA"), ("VIEW", None)]),
    )
    with pytest.raises(DatabricksAdapterError, match="more than one"):
        adapter.get_all_columns("main.demo.wide_events")


def test_zero_columns_fails():
    adapter, _connection = make_adapter(inventory_handler(columns=[]))
    with pytest.raises(DatabricksAdapterError, match="has no columns"):
        adapter.get_all_columns("main.demo.wide_events")


def test_duplicate_column_name_fails():
    adapter, _connection = make_adapter(
        inventory_handler(
            columns=[("a", "STRING", 1, None), ("a", "STRING", 2, None)],
        ),
    )
    with pytest.raises(DatabricksAdapterError, match="duplicate column name"):
        adapter.get_all_columns("main.demo.wide_events")


def test_case_colliding_column_names_fail():
    adapter, _connection = make_adapter(
        inventory_handler(
            columns=[("Mixed_Case", "STRING", 1, None), ("mixed_case", "STRING", 2, None)],
        ),
    )
    with pytest.raises(DatabricksAdapterError, match="differ only by case"):
        adapter.get_all_columns("main.demo.wide_events")


def test_malformed_rows_fail_closed():
    adapter, _connection = make_adapter(
        inventory_handler(table_row=("MANAGED",)),
    )
    with pytest.raises(DatabricksAdapterError, match="documented shape"):
        adapter.get_all_columns("main.demo.wide_events")
    adapter, _connection = make_adapter(
        inventory_handler(columns=[("only_name",)]),
    )
    with pytest.raises(DatabricksAdapterError, match="documented shape"):
        adapter.get_all_columns("main.demo.wide_events")
    adapter, _connection = make_adapter(
        inventory_handler(columns=[(None, "STRING", 1, None)]),
    )
    with pytest.raises(DatabricksAdapterError, match="invalid column name"):
        adapter.get_all_columns("main.demo.wide_events")
    adapter, _connection = make_adapter(
        inventory_handler(columns=[("a", 42, 1, None)]),
    )
    with pytest.raises(DatabricksAdapterError, match="non-string data type"):
        adapter.get_all_columns("main.demo.wide_events")


def test_canonical_table_and_relation_name():
    adapter, _connection = make_adapter(catalog="main", schema="demo")
    assert adapter.canonical_table("Wide_Events") == "main.demo.wide_events"
    assert adapter.canonical_table("OTHER.Demo.Wide_Events") == "other.demo.wide_events"
    assert adapter.get_relation_name("Wide_Events") == Known("main.demo.wide_events")
    with pytest.raises(DatabricksAdapterError):
        adapter.canonical_table("a.b.c.d")

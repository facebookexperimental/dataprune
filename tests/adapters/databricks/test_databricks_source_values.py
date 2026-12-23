# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the Databricks adapter's typed source-value encodings.

Schema kinds are ``Known`` or ``Unknown``; usage rows are
``ColumnReport`` with ``Known`` counts; recency checkpoints are
``Known`` maps of ``Known(ColumnAge)``/``Unknown``, or ``Failed``;
lineage is ``Known``/``Unknown``/``Failed``; the relation is ``Known``.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from databricks_canned import (
    executed_sql,
    fixture_rows,
    inventory_handler,
    make_adapter,
)

from dataprune.adapters.databricks.statements import (
    COVERAGE_SQL,
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
    RECENCY_SQL,
    SHARE_MEMBERSHIP_SQL,
    USE_SHARE_PROOF_SQL,
)
from dataprune.adapters.protocols import (
    NOT_REPORTED,
    ColumnAge,
    Failed,
    Known,
    Unknown,
)
from dataprune.core.adapter_values import checkpoint

TABLE = "main.demo.wide_events"
DAY = 86_400


def _row(**overrides):
    base = {
        "table_type": "MANAGED",
        "t_age": 40 * DAY,
        "t_alt_age": 40 * DAY,
        "t_gap": 0,
        "s_alt_age": 6 * DAY,
        "s_gap": 2,
        "c_alt_age": 6 * DAY,
        "c_gap": 2,
        "t_created": datetime(2026, 10, 1),
        "t_altered": datetime(2026, 10, 1),
    }
    base.update(overrides)
    return (
        base["table_type"],
        base["t_age"],
        base["t_alt_age"],
        base["t_gap"],
        base["s_alt_age"],
        base["s_gap"],
        base["c_alt_age"],
        base["c_gap"],
        base["t_created"],
        base["t_altered"],
    )


def _adapter_with_row(row, **overrides):
    def on_sql(sql, _params):
        if sql == RECENCY_SQL:
            return [row] if row is not None else []
        return None

    return make_adapter(inventory_handler(on_sql=on_sql), **overrides)


def _lineage_adapter(
    *,
    share_rows=None,
    membership_rows=None,
    lineage=None,
    views=None,
    view_events=None,
    fail_on_sql=None,
    fail_with=None,
):
    def override(sql, _params):
        if fail_on_sql and fail_on_sql in sql.upper():
            raise fail_with or RuntimeError("canned failure")
        if sql == COVERAGE_SQL:
            return list(fixture_rows("coverage-covered.json"))
        if sql == USE_SHARE_PROOF_SQL:
            return list(share_rows if share_rows is not None else fixture_rows("share-proof.json"))
        if sql == SHARE_MEMBERSHIP_SQL:
            return list(
                membership_rows
                if membership_rows is not None
                else fixture_rows("share-membership-none.json")
            )
        if sql == LINEAGE_CONSUMERS_SQL:
            return list(
                lineage if lineage is not None else fixture_rows("lineage-targets-empty.json")
            )
        if sql == LINEAGE_CATALOG_VIEWS_SQL:
            return list(views if views is not None else fixture_rows("lineage-views.json"))
        if sql == LINEAGE_VIEW_EVENTS_SQL:
            return list(
                view_events if view_events is not None else fixture_rows("lineage-view-events.json")
            )
        return None

    return make_adapter(inventory_handler(on_sql=override))


@pytest.mark.parametrize(
    "table_row",
    [(("MANAGED", "DELTA")), (("EXTERNAL", "DELTA"))],
    ids=["managed", "external"],
)
def test_kind_native_is_known(table_row):
    adapter, _connection = make_adapter(inventory_handler(table_row=table_row))
    kinds = [col.kind for col in adapter.get_all_columns(TABLE)]
    assert kinds
    assert all(kind == Known("native") for kind in kinds)


@pytest.mark.parametrize(
    "table_row",
    [(("MATERIALIZED_VIEW", "DELTA")), (("STREAMING_TABLE", "DELTA"))],
    ids=["materialized-view", "streaming-table"],
)
def test_kind_derived_is_known(table_row):
    adapter, _connection = make_adapter(inventory_handler(table_row=table_row))
    kinds = [col.kind for col in adapter.get_all_columns(TABLE)]
    assert kinds
    assert all(kind == Known("derived") for kind in kinds)


@pytest.mark.parametrize(
    ("table_row", "reason"),
    [
        (
            ("MANAGED", "PARQUET"),
            "table type MANAGED with format PARQUET has no known storage kind",
        ),
        (
            ("FOREIGN", "DELTA"),
            "table type FOREIGN with format DELTA has no known storage kind",
        ),
        (
            ("MANAGED", None),
            "table type MANAGED with format unknown has no known storage kind",
        ),
    ],
    ids=["parquet", "foreign", "null-format"],
)
def test_kind_unknown_carries_reason_and_warning(table_row, reason):
    adapter, _connection = make_adapter(inventory_handler(table_row=table_row))
    kinds = [col.kind for col in adapter.get_all_columns(TABLE)]
    assert kinds
    assert all(kind == Unknown(reason) for kind in kinds)
    warning = adapter.get_schema_warnings()[TABLE]
    assert warning.startswith("column kind unknown: ")
    assert "every column is kept" in warning


def test_usage_counts_are_known_with_explicit_zero():
    adapter, _connection = make_adapter(
        inventory_handler(reads=[("user_id", 3)], read_events=(3, 0))
    )
    rows = {row.name: row for row in adapter.get_column_usage(TABLE, 7)}
    assert rows["user_id"].query_count == Known(3)
    assert rows["event_name"].query_count == Known(0)


def test_usage_rows_carry_no_data_type():
    # Usage rows carry no type: the schema owns data_type now, so
    # every usage row reads NOT_REPORTED whatever the server said.
    adapter, _connection = make_adapter(
        inventory_handler(
            columns=[("a", "STRING", 1, None), ("b", None, 2, None)],
            reads=[],
            read_events=(3, 0),
        )
    )
    rows = {row.name: row for row in adapter.get_column_usage(TABLE, 7)}
    assert rows["a"].data_type is NOT_REPORTED
    assert rows["b"].data_type is NOT_REPORTED


def test_usage_created_on_is_not_reported():
    adapter, _connection = make_adapter(inventory_handler(reads=[], read_events=(3, 0)))
    rows = adapter.get_column_usage(TABLE, 7)
    assert rows
    assert all(row.created_on is NOT_REPORTED for row in rows)


def test_recency_all_proven_is_known_true():
    adapter, _connection = _adapter_with_row(_row())
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert isinstance(result.columns, Known)
    assert result.columns.value == {
        name: Known(ColumnAge(True)) for name in ("user_id", "event_name", "Mixed_Case")
    }


def test_recency_proof_disabled_is_unknown():
    adapter, _connection = _adapter_with_row(_row(), age_proof=False)
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert isinstance(result.columns, Known)
    assert set(result.columns.value) == {"user_id", "event_name", "Mixed_Case"}
    assert all(
        value == Unknown("age proof disabled: age_proof option is off")
        for value in result.columns.value.values()
    )


def test_recency_too_recent_is_known_not_old_enough():
    adapter, _connection = _adapter_with_row(
        _row(t_age=2 * DAY, t_created=datetime(2026, 11, 16, 12))
    )
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert isinstance(result.columns, Known)
    assert set(result.columns.value) == {"user_id", "event_name", "Mixed_Case"}
    assert all(
        value
        == Known(ColumnAge(False, "table created 2026-11-16T12:00:00Z, newer than the 7d cutoff"))
        for value in result.columns.value.values()
    )


def test_recency_other_refusal_is_unknown():
    adapter, _connection = _adapter_with_row(_row(table_type="EXTERNAL"))
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert isinstance(result.columns, Known)
    assert all(
        value == Unknown("EXTERNAL table: schema changes can bypass Unity Catalog")
        for value in result.columns.value.values()
    )


def test_recency_table_lookup_failure_is_failed():
    adapter, _connection = make_adapter(inventory_handler(table_row=("VIEW", None)))
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert result.columns == Failed(
        "Recency checkpoint unavailable — table lookup failed: "
        "Table main.demo.wide_events is a VIEW: views can't be scanned — "
        "scan the base table instead.",
        code="checkpoint_query_failed",
    )


def test_recency_age_query_failure_is_failed():
    adapter, _connection = make_adapter(
        inventory_handler(fail_on="unix_timestamp", fail_with=RuntimeError("boom"))
    )
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert result.columns == Failed(
        "Recency checkpoint unavailable — age query failed: Databricks query failed: boom",
        code="checkpoint_query_failed",
    )


def test_recency_parse_failure_is_failed():
    adapter, _connection = _adapter_with_row(None)
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert result.columns == Failed(
        "Recency checkpoint unavailable — age query failed: "
        "Table main.demo.wide_events returned 0 age-proof rows; refusing to scan.",
        code="checkpoint_query_failed",
    )


def test_recency_dates_are_not_reported():
    adapter, _connection = _adapter_with_row(_row())
    result = adapter.get_recency_checkpoint_columns(TABLE, 7)
    assert result.checkpoint_as_of is NOT_REPORTED
    assert result.max_as_of is NOT_REPORTED


def test_core_view_renders_too_recent_verbatim():
    adapter, _connection = _adapter_with_row(
        _row(t_age=2 * DAY, t_created=datetime(2026, 11, 16, 12))
    )
    typed = adapter.get_recency_checkpoint_columns(TABLE, 7)
    legacy = checkpoint(typed, "databricks", TABLE)
    assert legacy.status == "ok"
    assert legacy.columns == set()
    assert legacy.unproven_reasons == {
        name: "too recent: table created 2026-11-16T12:00:00Z, newer than the 7d cutoff"
        for name in ("user_id", "event_name", "Mixed_Case")
    }
    assert legacy.warning is None


def test_lineage_known_consumers():
    adapter, _connection = _lineage_adapter(
        lineage=[("dataprune_demo.demo.other", "TABLE")],
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Known(
        ["dataprune_demo.demo.other"]
    )


def test_lineage_unknown_column_is_unknown():
    adapter, _connection = _lineage_adapter()
    assert adapter.get_downstream_consumers(TABLE, "no_such_column") == Unknown(
        "Column 'no_such_column' is not in table 'main.demo.wide_events'"
    )


def test_lineage_shared_table_is_unknown():
    adapter, _connection = _lineage_adapter(
        membership_rows=fixture_rows("share-membership-table.json"),
    )
    assert adapter.get_downstream_consumers(TABLE, "user_id") == Unknown(
        "Table main.demo.wide_events is shared; downstream consumers cannot be determined."
    )


def test_lineage_query_failure_is_failed_and_cached():
    adapter, connection = _lineage_adapter(
        fail_on_sql="COALESCE(",
        fail_with=RuntimeError("Statement has timed out after 300 seconds."),
    )
    first = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(first, Failed)
    assert "timed out" in first.error
    second = adapter.get_downstream_consumers(TABLE, "event_name")
    assert second == first
    assert sum("COALESCE(" in sql.upper() for sql in executed_sql(connection)) == 1


def test_relation_is_known_canonical_fqn():
    adapter, _connection = make_adapter(catalog="main", schema="demo")
    assert adapter.get_relation_name("Wide_Events") == Known("main.demo.wide_events")

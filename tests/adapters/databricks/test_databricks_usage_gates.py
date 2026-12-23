# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage gates: table type, shares, coverage, preflight."""

import datetime as _dt

import pytest
from databricks_canned import (
    executed_sql,
    fixture_rows,
    inventory_handler,
    load_fixture,
    make_adapter,
)

from dataprune.adapters.databricks import DatabricksAdapterError
from dataprune.adapters.databricks.connection import allowlist_refusal
from dataprune.adapters.databricks.statements import (
    COVERAGE_SQL,
    SHARE_MEMBERSHIP_SQL,
    USE_SHARE_PROOF_SQL,
)
from dataprune.core.adapter_values import usage_rows

TABLE = "main.demo.wide_events"


def _usage(adapter, table, days):
    """This adapter's usage rows in the legacy shape, through core's mapper."""
    return usage_rows(adapter.get_column_usage(table, days), "databricks")


FIRST_EVENT = _dt.datetime(2026, 11, 12, 0, 0, 0)
WINDOW_START = _dt.datetime(2026, 11, 10, 0, 0, 0)


class _TracedError(Exception):
    """A driver error carrying a stack trace outside ``str(exc)``."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.context = {
            "diagnostic-info": "java.lang.RuntimeException\n\tat org.example.Foo.bar(Foo.java:1)"
        }


def _warning(adapter, table: str = TABLE) -> str:
    return adapter.get_schema_warnings()[table]


def test_gates_pass_then_counts_returned():
    adapter, connection = make_adapter()
    result = _usage(adapter, TABLE, 7)
    assert [col.query_count for col in result] == [0, 0, 0]
    assert TABLE not in adapter.get_schema_warnings()
    gate_sql = [
        sql
        for sql in executed_sql(connection)
        if sql in (COVERAGE_SQL, USE_SHARE_PROOF_SQL, SHARE_MEMBERSHIP_SQL)
    ]
    assert gate_sql == [COVERAGE_SQL, USE_SHARE_PROOF_SQL, SHARE_MEMBERSHIP_SQL]


@pytest.mark.parametrize(
    ("table_row", "fragment"),
    [
        (("EXTERNAL", "DELTA"), "EXTERNAL"),
        (("MANAGED", "PARQUET"), "PARQUET"),
        (("FOREIGN", "DELTA"), "FOREIGN"),
        (("MATERIALIZED_VIEW", "DELTA"), "MATERIALIZED_VIEW"),
        (("STREAMING_TABLE", "DELTA"), "STREAMING_TABLE"),
        (("MANAGED", None), "unknown"),
        ((None, None), "unknown"),
        (("EXTERNAL_SHALLOW_CLONE", "DELTA"), "SHALLOW_CLONE"),
    ],
)
def test_non_managed_delta_table_reads_unknown(table_row, fragment):
    adapter, connection = make_adapter(inventory_handler(table_row=table_row))
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "MANAGED Delta" in warning
    assert fragment in warning
    # Preflight ran, but the membership probe never runs past gate 1.
    sql = executed_sql(connection)
    assert COVERAGE_SQL in sql
    assert USE_SHARE_PROOF_SQL in sql
    assert SHARE_MEMBERSHIP_SQL not in sql


def test_no_share_proof_reads_unknown():
    adapter, connection = make_adapter(
        inventory_handler(share_proof=fixture_rows("share-proof-none.json")[0][0])
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "USE SHARE" in warning
    assert "grant USE SHARE" in warning
    assert SHARE_MEMBERSHIP_SQL not in executed_sql(connection)


def test_shared_table_reads_unknown():
    adapter, _connection = make_adapter(
        inventory_handler(share_rows=fixture_rows("share-membership-table.json"))
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "`dataprune_probe_share`" in warning


def test_shared_names_sorted_and_deduped():
    adapter, _connection = make_adapter(
        inventory_handler(share_rows=[("zeta",), ("alpha",), ("zeta",)])
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    assert "`alpha`, `zeta`" in _warning(adapter)


def test_membership_query_covers_table_and_schema():
    assert "table_share_usage" in SHARE_MEMBERSHIP_SQL
    assert "schema_share_usage" in SHARE_MEMBERSHIP_SQL


def test_share_proof_query_pins_underscore_spelling():
    # The recorded query with a space returned zero rows after the grant;
    # the underscore spelling is what the proof rests on.
    assert "privilege_type = 'USE_SHARE'" in USE_SHARE_PROOF_SQL
    assert "'USE SHARE'" not in USE_SHARE_PROOF_SQL


def test_no_coverage_events_reads_unknown():
    # The fixture's covered value is NULL, not False: this test reaches
    # the NULL branch, which must fail closed to UNKNOWN.
    assert fixture_rows("coverage-empty.json")[0][0] is None
    adapter, _connection = make_adapter(
        inventory_handler(coverage=fixture_rows("coverage-empty.json")[0])
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "no recorded events" in warning
    assert "2026-11-11 21:00:00" in warning


def test_late_coverage_reads_unknown_and_names_both_instants():
    adapter, _connection = make_adapter(
        inventory_handler(coverage=fixture_rows("coverage-late.json")[0])
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "2026-11-11 21:44:13" in warning
    assert "2026-11-11 21:00:00" in warning
    assert "shorter window" in warning


def _recorded_error(name: str) -> Exception:
    return Exception(load_fixture(name)["message"])


@pytest.mark.parametrize(
    "fixture_name",
    ["error-permission-schema.json", "error-permission-catalog.json"],
)
def test_preflight_permission_names_grant_remedy(fixture_name):
    adapter, _connection = make_adapter(
        inventory_handler(
            fail_on="min(event_time)",
            fail_with=_recorded_error(fixture_name),
        )
    )
    with pytest.raises(DatabricksAdapterError) as excinfo:
        adapter.get_column_usage(TABLE, 7)
    assert "USE CATALOG" in str(excinfo.value)
    assert "system.access" in str(excinfo.value)


def test_preflight_not_found_names_enabled_schemas():
    adapter, _connection = make_adapter(
        inventory_handler(
            fail_on="min(event_time)",
            fail_with=_recorded_error("error-not-found.json"),
        )
    )
    with pytest.raises(DatabricksAdapterError) as excinfo:
        adapter.get_column_usage(TABLE, 7)
    assert "already enabled" in str(excinfo.value)


def test_preflight_timeout_raises():
    adapter, _connection = make_adapter(
        inventory_handler(
            fail_on="min(event_time)",
            fail_with=_recorded_error("error-timeout.json"),
        )
    )
    with pytest.raises(DatabricksAdapterError, match="timed out"):
        adapter.get_column_usage(TABLE, 7)


def test_preflight_error_never_carries_a_stack_trace():
    adapter, _connection = make_adapter(
        inventory_handler(
            fail_on="min(event_time)",
            fail_with=_TracedError(load_fixture("error-permission-catalog.json")["message"]),
        )
    )
    with pytest.raises(DatabricksAdapterError) as excinfo:
        adapter.get_column_usage(TABLE, 7)
    message = str(excinfo.value)
    assert "USE CATALOG" in message
    assert "org.example" not in message
    assert "diagnostic-info" not in message


def test_preflight_runs_once_per_scan():
    adapter, connection = make_adapter()
    assert len(adapter.get_column_usage(TABLE, 7)) == 3
    assert len(adapter.get_column_usage("main.demo.other_events", 7)) == 3
    sql = executed_sql(connection)
    assert sql.count(COVERAGE_SQL) == 1
    assert sql.count(USE_SHARE_PROOF_SQL) == 1
    assert sql.count(SHARE_MEMBERSHIP_SQL) == 2


def test_coverage_reprobed_for_a_new_window():
    adapter, connection = make_adapter()
    adapter.get_column_usage(TABLE, 7)
    adapter.get_column_usage(TABLE, 30)
    sql = executed_sql(connection)
    assert sql.count(COVERAGE_SQL) == 2
    assert sql.count(USE_SHARE_PROOF_SQL) == 1


def test_table_type_gate_beats_share_gate():
    adapter, _connection = make_adapter(
        inventory_handler(
            table_row=("EXTERNAL", "DELTA"),
            share_proof=fixture_rows("share-proof-none.json")[0][0],
        )
    )
    adapter.get_column_usage(TABLE, 7)
    warning = _warning(adapter)
    assert "MANAGED Delta" in warning
    assert "USE SHARE" not in warning


def test_share_gate_beats_coverage_gate():
    adapter, _connection = make_adapter(
        inventory_handler(
            share_rows=fixture_rows("share-membership-table.json"),
            coverage=fixture_rows("coverage-empty.json")[0],
        )
    )
    adapter.get_column_usage(TABLE, 7)
    warning = _warning(adapter)
    assert "dataprune_probe_share" in warning
    assert "coverage" not in warning.lower()


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"coverage": None}, "coverage"),
        ({"coverage": (True, FIRST_EVENT, WINDOW_START, "extra")}, "coverage"),
        ({"coverage": ("maybe", None, WINDOW_START)}, "coverage"),
        ({"coverage": (None, FIRST_EVENT, WINDOW_START)}, "verdict"),
        ({"coverage": (False, None, None)}, "window start"),
        ({"coverage": (False, 12345, WINDOW_START)}, "coverage"),
        ({"share_proof": None}, "Share-proof"),
        ({"share_proof": "abc"}, "Share"),
        ({"share_rows": [(None,)]}, "Share-membership"),
        ({"share_rows": [("a", "b")]}, "Share-membership"),
    ],
)
def test_malformed_gate_rows_raise(kwargs, fragment):
    adapter, _connection = make_adapter(inventory_handler(**kwargs))
    with pytest.raises(DatabricksAdapterError, match=fragment):
        adapter.get_column_usage(TABLE, 7)


def test_gate_templates_pass_allowlist_and_stay_on_system_tables():
    for sql in (COVERAGE_SQL, USE_SHARE_PROOF_SQL, SHARE_MEMBERSHIP_SQL):
        assert allowlist_refusal(sql) is None
        assert "wide_events" not in sql
    assert "created_by" not in (COVERAGE_SQL + USE_SHARE_PROOF_SQL + SHARE_MEMBERSHIP_SQL)
    assert "system.access" in COVERAGE_SQL
    assert "system.information_schema" in USE_SHARE_PROOF_SQL
    assert "system.information_schema" in SHARE_MEMBERSHIP_SQL


def test_gate_queries_use_named_parameters():
    adapter, connection = make_adapter()
    adapter.get_column_usage(TABLE, 7)
    by_sql = {sql: params for sql, params in connection.executed}
    epoch = by_sql[COVERAGE_SQL].pop("scan_epoch")
    assert by_sql[COVERAGE_SQL] == {"days": 7}
    assert abs(epoch - int(_dt.datetime.now(_dt.UTC).timestamp())) < 120
    assert by_sql[SHARE_MEMBERSHIP_SQL] == {"cat": "main", "sch": "demo", "tbl": "wide_events"}

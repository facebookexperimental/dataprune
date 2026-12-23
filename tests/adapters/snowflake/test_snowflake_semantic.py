# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Semantic Snowflake adapter tests over the SQL-evaluating emulator.

``snowflake_semantic_fake`` answers the adapter's SQL the way Snowflake
documents it (case-sensitive ``=``, VARIANT/FLATTEN rules, access-history
latency, UPPER/LIKE server filters), so these tests pin behavior the
canned-row fake cannot see: no SHOW TABLES in the read path, domain/name
case handling, sentinel and malformed shapes, LAST_DDL proofs, and
lineage parameter order. Stdlib only; hermetic. A logic harness, not
a SQL validator; the fake module's docstring lists what it does and
does not check.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import snowflake_semantic_fake
from outcomes import assert_ok
from snowflake_semantic_fake import check_sql_functions

from dataprune.adapters.protocols import Known, ScanContext, Unknown
from dataprune.adapters.snowflake import (
    SnowflakeAdapter,
    SnowflakeAdapterError,
)
from dataprune.core.adapter_values import checkpoint, usage_rows

# Live at import: the adapter binds this instant into its time bounds,
# which the fakes judge against their own live server time.
_SCAN_NOW = datetime.now(UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


DB = "DATAPRUNE_DEMO"
SCH = "DEMO"
TABLE = "WIDE_EVENTS"
FQN = f"{DB}.{SCH}.{TABLE}"
KEY = f"{DB}\x1f{SCH}\x1f{TABLE}"


def _checkpoint(adapter, table, days):
    """This adapter's checkpoint in the legacy shape, through core's mapper."""
    return checkpoint(adapter.get_recency_checkpoint_columns(table, days), "snowflake", table)


def _table_entry(**overrides):
    entry = {
        "type": "BASE TABLE",
        "columns": [["A", "TEXT"], ["B", "NUMBER"]],
        "created_days_ago": 400,
    }
    entry.update(overrides)
    return entry


def _history_row(days_ago=5.0, query_id="q1", **overrides):
    row = {"days_ago": days_ago, "query_id": query_id}
    row.update(overrides)
    return row


def _base(object_name=FQN, domain="TABLE", object_id=7, columns=()):
    return {
        "objectDomain": domain,
        "objectId": object_id,
        "objectName": object_name,
        "columns": columns,
    }


_ADAPTERS: list[SnowflakeAdapter] = []


@pytest.fixture(params=[False, True], autouse=True)
def _snowflake_concurrency(monkeypatch, request):
    """Run every test in this file in serial and concurrent mode.

    The mode travels via the environment (the same channel this file
    already uses for the fake's scenario), so ``make_adapter`` picks it
    up without changing any test's call. Verdicts must be identical in
    both modes; the concurrent adapter prefetching must not change
    what any call returns or raises. Teardown closes every adapter the
    test made, so no prefetch pool outlives its test.
    """
    monkeypatch.setenv("DATAPRUNE_TEST_SNOWFLAKE_CONCURRENT", "1" if request.param else "0")
    yield
    while _ADAPTERS:
        _ADAPTERS.pop().close()


def make_adapter(monkeypatch, tmp_path, scenario, table=FQN, strict_show=False, account=None):
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    log_path = tmp_path / "sql.log"
    # A second adapter in one test names the same two paths. Setting
    # them again would change the process environment while the first
    # adapter's workers are running and may be reading it; only a
    # value that actually moves is set.
    for name, value in (
        ("FAKE_SF_SCENARIO", str(scenario_path)),
        ("FAKE_SF_LOG", str(log_path)),
    ):
        if os.environ.get(name) != value:
            monkeypatch.setenv(name, value)
    if strict_show:
        monkeypatch.setenv("FAKE_SF_SHOW_STRICT", "1")
    else:
        monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    connection = snowflake_semantic_fake.connect()
    concurrent = os.environ.get("DATAPRUNE_TEST_SNOWFLAKE_CONCURRENT") == "1"
    adapter = SnowflakeAdapter(
        table_name=table,
        connection=connection,
        account=account,
        max_concurrency=8 if concurrent else 1,
    )
    # The scan context the CLI would pass: window 30 (every usage call
    # in this file uses 30), min_age 30, lineage on. Serial mode stores
    # it but stays fully synchronous; concurrent mode prefetches on it.
    adapter.set_scan_context(
        ScanContext(
            tables=(table,),
            usage_window_days=30,
            min_age_days=30,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    _ADAPTERS.append(adapter)
    return adapter, log_path


def _usage(adapter, table, days):
    """This adapter's usage rows in the legacy shape, through core's mapper."""
    return usage_rows(adapter.get_column_usage(table, days), "snowflake")


def _usage_counts(adapter):
    return {meta.name: meta.query_count for meta in _usage(adapter, FQN, 30)}


def test_strict_show_mode_full_read_path(monkeypatch, tmp_path):
    """The read path issues no SHOW TABLES, even under strict SHOW rules."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, log_path = make_adapter(monkeypatch, tmp_path, scenario, strict_show=True)
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    assert _usage_counts(adapter) == {"A": 1, "B": 0}
    assert adapter.get_downstream_consumers(FQN, "A") == Known([])
    logged = log_path.read_text(encoding="utf-8")
    assert "SHOW TABLES" not in logged


def test_mixed_case_domain_counts(monkeypatch, tmp_path):
    """objectDomain 'Table' (the documented casing) matches the TABLE filter."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                base=[_base(domain="Table", columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert _usage_counts(adapter) == {"A": 1, "B": 0}


def test_lowercase_object_name_counts_distinct_queries(monkeypatch, tmp_path):
    """A lowercase FQN spelling matches; repeated query ids count once."""
    base = _base(object_name=FQN.lower(), columns=[{"columnName": "B", "columnId": 2}])
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(query_id="same", base=[base]),
            _history_row(query_id="same", base=[base]),
            _history_row(query_id="other", base=[base]),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert _usage_counts(adapter) == {"A": 0, "B": 2}


def test_two_part_object_name_is_unknown(monkeypatch, tmp_path):
    """A 2-part name ending in the table reads UNKNOWN, never dropped.

    The good row sees the table, so an ignore-verdict would return
    counts instead of UNKNOWN.
    """
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
            _history_row(
                query_id="bad",
                base=[
                    _base(
                        object_name=f"{SCH}.{TABLE}",
                        columns=[{"columnName": "A", "columnId": 1}],
                    )
                ],
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []


def test_string_columns_shape_is_unknown(monkeypatch, tmp_path):
    """A non-array `columns` payload reads UNKNOWN via the NOT IS_ARRAY probe.

    The good row sees the table, so without the probe this would return
    partial counts instead of UNKNOWN.
    """
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
            _history_row(query_id="bad", base=[_base(columns="junk")]),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []


def test_json_null_columns_shape_is_unknown(monkeypatch, tmp_path):
    """A JSON-null `columns` payload reads UNKNOWN, not zero.

    The good row sees the table, so without the probe this would return
    partial counts instead of UNKNOWN.
    """
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
            _history_row(query_id="bad", base=[_base(columns=None)]),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []


def test_truncated_object_sentinel_is_unknown(monkeypatch, tmp_path):
    """A window-wide TRUNCATED object name makes usage UNKNOWN.

    The good row sees the table, so without the sentinel probe this
    would return counts instead of UNKNOWN.
    """
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
            _history_row(
                query_id="bad",
                base=[_base(object_name="TRUNCATED", columns=[])],
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []


def test_negative_object_id_sentinel_is_unknown(monkeypatch, tmp_path):
    """A window-wide objectId -1 sentinel makes usage UNKNOWN.

    The good row sees the table, so without the sentinel probe this
    would return counts instead of UNKNOWN.
    """
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
            _history_row(
                query_id="bad",
                base=[
                    _base(
                        object_name="ELSEWHERE.DB.T",
                        object_id=-1,
                        columns=[{"columnName": "A", "columnId": 1}],
                    )
                ],
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []


def test_column_matching_is_case_exact(monkeypatch, tmp_path):
    """columnName matches stored names case-exactly; wrong case is not ours."""
    entry = _table_entry(columns=[["note", "TEXT"], ["OTHER", "TEXT"]])

    exact = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "note", "columnId": 1}])]),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, exact)
    assert _usage_counts(adapter) == {"note": 1, "OTHER": 0}

    folded = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "NOTE", "columnId": 1}])]),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, folded)
    # Wrong-case `NOTE` is never credited to `note`; it matches only
    # after casefolding, so that column's usage is UNKNOWN.
    assert adapter.get_column_usage(FQN, 30) == []


def test_last_ddl_proves_columns_without_table_history_read(monkeypatch, tmp_path):
    """An old table with old LAST_DDL proves age; no TABLE history is read.

    The shortcut still runs the cached container read (a container
    break may not move the table's LAST_DDL).
    """
    scenario = {"tables": {KEY: _table_entry()}, "access_history": []}
    adapter, log_path = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}
    assert result.unproven_reasons == {}
    log = log_path.read_text(encoding="utf-8")
    assert "UPPER(OBJECT_MODIFIED_BY_DDL:objectDomain::STRING) = 'TABLE'" not in log
    assert log.count("IN ('SCHEMA', 'DATABASE')") == 1


def test_recent_add_vetoes_only_the_touched_column(monkeypatch, tmp_path):
    """LAST_DDL newer than the cutoff consults history; only A is vetoed."""
    ddl = {
        "objectDomain": "TABLE",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {"columns": [{"objectId": 11, "objectName": "A", "subOperationType": "ADD"}]},
    }
    seen = _base(columns=[{"columnName": "A", "columnId": 1}, {"columnName": "B", "columnId": 2}])
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(days_ago=10.0, ddl=ddl),
            _history_row(days_ago=40.0, query_id="old", base=[seen]),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert set(result.unproven_reasons) == {"A"}
    assert "ADD" in result.unproven_reasons["A"]


def test_lineage_dependency_and_view_shapes(monkeypatch, tmp_path):
    """Dependencies bind referenced-first; same-DB view text mentions count."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "dependencies": [
            {
                "referenced": [DB, SCH, TABLE, "TABLE"],
                "referencing": ["OTHER_DB", "MART", "V_DAILY", "VIEW"],
            },
        ],
        "views": {DB: [[SCH, "V_LOCAL", f"select a from {FQN}"]]},
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_downstream_consumers(FQN, "A") == Known(
        [
            f"{DB}.{SCH}.V_LOCAL (VIEW)",
            "OTHER_DB.MART.V_DAILY (VIEW)",
        ]
    )


def test_quoted_name_view_text_match_is_consumer(monkeypatch, tmp_path):
    """A view reading a quote-containing table counts with no dependency row."""
    table = 'DB.S."a""b"'
    scenario = {
        "tables": {'DB\x1fS\x1fa"b': {"type": "BASE TABLE", "columns": [["A", "TEXT"]]}},
        "views": {"DB": [["S", "V_Q", 'select * from "a""b"']]},
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    assert adapter.get_downstream_consumers(table, "A") == Known(["DB.S.V_Q (VIEW)"])


def test_view_scan_refused(monkeypatch, tmp_path):
    """Scanning a VIEW refuses with the base-table guidance."""
    scenario = {"tables": {KEY: _table_entry(type="VIEW")}}
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    with pytest.raises(SnowflakeAdapterError, match="scan the base table"):
        adapter.get_all_columns(FQN)


def test_dotted_quoted_names_get_independent_lineage(monkeypatch, tmp_path):
    """Two tables whose dotted renderings collide get independent dependents."""
    t1 = 'D."S.a"."b"'
    t2 = 'D.S."a.b"'
    scenario = {
        "tables": {
            "D\x1fS.a\x1fb": {"type": "BASE TABLE", "columns": [["X", "TEXT"]]},
            "D\x1fS\x1fa.b": {"type": "BASE TABLE", "columns": [["X", "TEXT"]]},
        },
        "dependencies": [
            {
                "referenced": ["D", "S", "a.b", "TABLE"],
                "referencing": ["OTHER", "MART", "V_ON_AB", "VIEW"],
            }
        ],
        "views": {"D": []},
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=t1)
    assert adapter.get_downstream_consumers(t1, "X") == Known([])
    assert adapter.get_downstream_consumers(t2, "X") == Known(["OTHER.MART.V_ON_AB (VIEW)"])


def test_dotted_quoted_names_get_independent_share_checks(monkeypatch, tmp_path):
    """Two tables whose dotted renderings collide get independent share results."""
    t1 = 'D."S.a"."b"'
    t2 = 'D.S."a.b"'
    scenario = {
        "tables": {
            "D\x1fS.a\x1fb": {"type": "BASE TABLE", "columns": [["X", "TEXT"]]},
            "D\x1fS\x1fa.b": {
                "type": "BASE TABLE",
                "columns": [["X", "TEXT"]],
                "shared_out": True,
            },
        },
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=t1)
    assert adapter._table_shared_out(t1) == (False, None)
    assert adapter._table_shared_out(t2)[0] is True


def test_shared_table_usage_unknown_and_lineage_unknown(monkeypatch, tmp_path):
    """A share grant makes usage UNKNOWN and lineage unknown."""
    scenario = {"tables": {KEY: _table_entry(shared_out=True)}}
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []
    result = adapter.get_downstream_consumers(FQN, "A")
    assert isinstance(result, Unknown)
    assert re.search("share", result.reason)


def test_rename_into_place_is_unproven(monkeypatch, tmp_path):
    """A column added under the old name, then renamed in, stays unproven.

    The rename entry carries the old objectName, so name-keyed history
    never sees the ADD: the current columns' age is unknown.
    """
    add_old = {
        "objectDomain": "Table",
        "objectName": f"{DB}.{SCH}.{TABLE}_OLD",
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 77, "objectName": "NEW_COL", "subOperationType": "ADD"}]
        },
    }
    rename = {
        "objectDomain": "Table",
        "objectName": f"{DB}.{SCH}.{TABLE}_OLD",
        "operationType": "ALTER",
        "properties": {"objectName": {"value": FQN}},
    }
    entry = _table_entry(
        columns=[["A", "TEXT"], ["NEW_COL", "TEXT"]],
        last_ddl_days_ago=10.0,
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(days_ago=12.0, query_id="add", ddl=add_old),
            _history_row(days_ago=10.0, query_id="ren", ddl=rename),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema changed since the cutoff" in result.unproven_reasons["NEW_COL"]


def test_unexplained_last_ddl_is_unproven(monkeypatch, tmp_path):
    """LAST_DDL newer than the cutoff with no covering entry proves nothing."""
    entry = _table_entry(columns=[["A", "TEXT"]], last_ddl_days_ago=10.0)
    scenario = {"tables": {KEY: entry}, "access_history": []}
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema changed since the cutoff" in result.unproven_reasons["A"]


def test_explained_last_ddl_proves_nothing(monkeypatch, tmp_path):
    """Even a same-table entry at LAST_DDL proves nothing unobserved."""
    grant = {
        "objectDomain": "TABLE",
        "objectName": FQN,
        "operationType": "GRANT",
        "properties": {},
    }
    entry = _table_entry(columns=[["A", "TEXT"]], last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=10.0, ddl=grant)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "schema changed since the cutoff" in result.unproven_reasons["A"]


def test_window_check_unexplained_last_ddl_falls_through(monkeypatch, tmp_path):
    """LAST_DDL inside the window with no DDL record proves nothing."""
    entry = _table_entry(columns=[["A", "TEXT"], ["RENAMED_IN", "TEXT"]], last_ddl_days_ago=10.0)
    scenario = {"tables": {KEY: entry}, "access_history": []}
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_window_check_unknown_operation_falls_through(monkeypatch, tmp_path):
    """An unknown DDL operation inside the window proves nothing."""
    ddl = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "RENAME_COLUMN",
        "properties": {"columns": [{"objectId": 2, "objectName": "NEW_NAME"}]},
    }
    entry = _table_entry(columns=[["A", "TEXT"], ["NEW_NAME", "TEXT"]], last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=10.0, query_id="ddl", ddl=ddl)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_window_check_unknown_sub_operation_falls_through(monkeypatch, tmp_path):
    """An unknown DDL sub-operation inside the window proves nothing."""
    ddl = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [
                {"objectId": 2, "objectName": "NEW_NAME", "subOperationType": "RENAME_COLUMN"}
            ]
        },
    }
    entry = _table_entry(columns=[["A", "TEXT"], ["NEW_NAME", "TEXT"]], last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=10.0, query_id="ddl", ddl=ddl)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_window_check_dict_shape_alter_falls_through(monkeypatch, tmp_path):
    """A dict-shape ALTER with no previous name inside the window proves nothing."""
    ddl = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": {"new_name": {"objectId": {"value": 2}, "subOperationType": "ALTER"}}
        },
    }
    entry = _table_entry(columns=[["A", "TEXT"], ["NEW_NAME", "TEXT"]], last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=10.0, query_id="ddl", ddl=ddl)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert "NEW_NAME" not in result.columns, result
    assert result.columns == set(), result


def test_window_check_creation_explains_last_ddl(monkeypatch, tmp_path):
    """No in-window DDL, but LAST_DDL at creation: the shortcut still proves."""
    entry = _table_entry(
        columns=[["A", "TEXT"], ["B", "TEXT"]],
        created_days_ago=9.0,
        last_ddl_days_ago=9.0,
    )
    scenario = {"tables": {KEY: entry}, "access_history": []}
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_window_check_rename_without_previous_array_falls_through(monkeypatch, tmp_path):
    """An in-window RENAME sub-operation with no previous name proves nothing."""
    ddl = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 2, "objectName": "B", "subOperationType": "RENAME"}]
        },
    }
    entry = _table_entry(last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=10.0, query_id="ren", ddl=ddl)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_window_check_rename_without_previous_dict_falls_through(monkeypatch, tmp_path):
    """An in-window dict-shape RENAME with no previous name proves nothing."""
    ddl = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {"columns": {"b": {"objectId": {"value": 2}, "subOperationType": "RENAME"}}},
    }
    entry = _table_entry(last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=10.0, query_id="ren", ddl=ddl)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert result.columns == set(), result


def test_window_check_rename_with_previous_vetoes_only_new_name(monkeypatch, tmp_path):
    """Control: an in-window RENAME carrying a previous name vetoes only that column."""
    ddl = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [
                {
                    "objectId": 2,
                    "objectName": "B",
                    "previousObjectName": "B_OLD",
                    "subOperationType": "RENAME",
                }
            ]
        },
    }
    entry = _table_entry(last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=10.0, query_id="ren", ddl=ddl)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 7)
    assert result.status == "ok"
    assert result.columns == {"A"}, result


def test_usage_whitespace_padded_column_keeps_its_reads(monkeypatch, tmp_path):
    """A column named with a leading space keeps the reads logged under that name."""
    entry = _table_entry(columns=[[" PAD", "TEXT"], ["B", "NUMBER"]])
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=2.0,
                query_id=f"q{i}",
                base=[_base(columns=[{"columnName": " PAD", "columnId": 1}])],
            )
            for i in range(50)
        ]
        + [
            _history_row(
                days_ago=2.0,
                query_id="qb",
                base=[_base(columns=[{"columnName": "B", "columnId": 2}])],
            )
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert _usage_counts(adapter) == {" PAD": 50, "B": 1}


def test_usage_quote_wrapped_column_name_keeps_its_reads(monkeypatch, tmp_path):
    """A stored column name that itself contains quotes keeps its reads."""
    entry = _table_entry(columns=[['"x"', "TEXT"], ["x", "TEXT"]])
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=2.0,
                query_id="q1",
                base=[_base(columns=[{"columnName": '"x"', "columnId": 1}])],
            )
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert _usage_counts(adapter) == {'"x"': 1, "x": 0}


def test_ddl_whitespace_column_drop_and_readd_is_unproven(monkeypatch, tmp_path):
    """A whitespace-padded column dropped and re-added after the cutoff is unproven."""
    drop = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 3, "objectName": " PAD", "subOperationType": "DROP"}]
        },
    }
    add = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 4, "objectName": " PAD", "subOperationType": "ADD"}]
        },
    }
    entry = _table_entry(columns=[[" PAD", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=3.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=60.0,
                query_id="old",
                base=[
                    _base(
                        columns=[
                            {"columnName": " PAD", "columnId": 1},
                            {"columnName": "B", "columnId": 2},
                        ]
                    )
                ],
            ),
            _history_row(days_ago=40.0, query_id="drop", ddl=drop),
            _history_row(days_ago=3.0, query_id="add", ddl=add),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert " PAD" not in result.columns, result
    assert result.columns == {"B"}, result


def test_ddl_plain_column_drop_and_readd_is_unproven(monkeypatch, tmp_path):
    """Control: the same drop/re-add under a plain name is also vetoed."""
    drop = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 3, "objectName": "PAD", "subOperationType": "DROP"}]
        },
    }
    add = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 4, "objectName": "PAD", "subOperationType": "ADD"}]
        },
    }
    entry = _table_entry(columns=[["PAD", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=3.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=60.0,
                query_id="old",
                base=[
                    _base(
                        columns=[
                            {"columnName": "PAD", "columnId": 1},
                            {"columnName": "B", "columnId": 2},
                        ]
                    )
                ],
            ),
            _history_row(days_ago=40.0, query_id="drop", ddl=drop),
            _history_row(days_ago=3.0, query_id="add", ddl=add),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert result.columns == {"B"}, result


def test_ddl_whitespace_column_pre_cutoff_drop_blocks_gap(monkeypatch, tmp_path):
    """A pre-cutoff DROP of a whitespace-padded column blocks the at-cutoff gap."""
    drop = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 3, "objectName": " PAD", "subOperationType": "DROP"}]
        },
    }
    add = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {"columns": [{"objectId": 4, "objectName": "X", "subOperationType": "ADD"}]},
    }
    entry = _table_entry(
        columns=[[" PAD", "TEXT"], ["B", "NUMBER"], ["X", "TEXT"]], last_ddl_days_ago=3.0
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=60.0,
                query_id="old",
                base=[
                    _base(
                        columns=[
                            {"columnName": " PAD", "columnId": 1},
                            {"columnName": "B", "columnId": 2},
                        ]
                    )
                ],
            ),
            _history_row(days_ago=40.0, query_id="drop", ddl=drop),
            _history_row(days_ago=3.0, query_id="add", ddl=add),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert " PAD" not in result.columns, result
    assert "B" in result.columns, result


def test_ddl_whitespace_column_in_replace_snapshot_not_reintroduced(monkeypatch, tmp_path):
    """A whitespace-padded column listed in a post-cutoff snapshot is not reintroduced."""
    replace = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "REPLACE",
        "properties": {
            "columns": [
                {"objectId": 1, "objectName": " PAD", "subOperationType": "ADD"},
                {"objectId": 2, "objectName": "B", "subOperationType": "ADD"},
            ],
            "creationMode": "CREATE",
        },
    }
    entry = _table_entry(columns=[[" PAD", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=3.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=60.0,
                query_id="old",
                base=[
                    _base(
                        columns=[
                            {"columnName": " PAD", "columnId": 1},
                            {"columnName": "B", "columnId": 2},
                        ]
                    )
                ],
            ),
            _history_row(days_ago=3.0, query_id="replace", ddl=replace),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert result.columns == {" PAD", "B"}, result


def test_ddl_trimmed_history_name_for_padded_column_is_unproven(monkeypatch, tmp_path):
    """History rendering a trimmed name still vetoes the padded stored column.

    The stored column is `' PAD'`; the DDL history renders it trimmed
    as `PAD` for both the pre-cutoff DROP and the post-cutoff ADD.
    The stored name must also match in normalized form, or the
    pre-drop observation would prove the re-added column old.
    """
    drop = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 3, "objectName": "PAD", "subOperationType": "DROP"}]
        },
    }
    add = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 4, "objectName": "PAD", "subOperationType": "ADD"}]
        },
    }
    entry = _table_entry(columns=[[" PAD", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=3.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=60.0,
                query_id="old",
                base=[
                    _base(
                        columns=[
                            {"columnName": " PAD", "columnId": 1},
                            {"columnName": "B", "columnId": 2},
                        ]
                    )
                ],
            ),
            _history_row(days_ago=40.0, query_id="drop", ddl=drop),
            _history_row(days_ago=3.0, query_id="add", ddl=add),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert " PAD" not in result.columns, result
    assert result.columns == {"B"}, result


def test_gap_snapshot_listing_only_normalized_twin_does_not_evict_gap(monkeypatch, tmp_path):
    """A snapshot listing `PAD` is not presence evidence for `' PAD'`.

    Both columns exist. `' PAD'` was dropped 60 days ago (before the
    cutoff); a later pre-cutoff snapshot 40 days ago lists `PAD` but
    not `' PAD'`. The snapshot must not close `' PAD'`'s at-cutoff
    gap: normalized forms may only add vetoes, never count as
    presence evidence.
    """
    drop = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 3, "objectName": " PAD", "subOperationType": "DROP"}]
        },
    }
    snapshot = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "REPLACE",
        "properties": {
            "columns": [
                {"objectId": 1, "objectName": "PAD", "subOperationType": "ADD"},
                {"objectId": 2, "objectName": "B", "subOperationType": "ADD"},
            ],
            "creationMode": "CREATE",
        },
    }
    add = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {"columns": [{"objectId": 4, "objectName": "C", "subOperationType": "ADD"}]},
    }
    entry = _table_entry(
        columns=[["PAD", "TEXT"], [" PAD", "TEXT"], ["B", "NUMBER"], ["C", "TEXT"]],
        last_ddl_days_ago=3.0,
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=60.0,
                query_id="old",
                base=[
                    _base(
                        columns=[
                            {"columnName": "PAD", "columnId": 1},
                            {"columnName": " PAD", "columnId": 2},
                            {"columnName": "B", "columnId": 3},
                        ]
                    )
                ],
            ),
            _history_row(days_ago=60.0, query_id="drop", ddl=drop),
            _history_row(days_ago=40.0, query_id="snap", ddl=snapshot),
            _history_row(days_ago=3.0, query_id="add", ddl=add),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert " PAD" not in result.columns, result
    assert result.columns == {"PAD", "B"}, result


def test_reintroduced_snapshot_listing_only_normalized_twin_flags_column(monkeypatch, tmp_path):
    """A post-cutoff snapshot listing `PAD` still flags `' PAD'` as reintroduced.

    Both columns exist. The post-cutoff CREATE/REPLACE column list
    contains `PAD` but not `' PAD'`, so `' PAD'` is reintroduced:
    a normalized match must not count as presence evidence.
    """
    replace = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "REPLACE",
        "properties": {
            "columns": [
                {"objectId": 1, "objectName": "PAD", "subOperationType": "ADD"},
                {"objectId": 2, "objectName": "B", "subOperationType": "ADD"},
            ],
            "creationMode": "CREATE",
        },
    }
    entry = _table_entry(
        columns=[["PAD", "TEXT"], [" PAD", "TEXT"], ["B", "NUMBER"]],
        last_ddl_days_ago=3.0,
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=60.0,
                query_id="old",
                base=[
                    _base(
                        columns=[
                            {"columnName": "PAD", "columnId": 1},
                            {"columnName": " PAD", "columnId": 2},
                            {"columnName": "B", "columnId": 3},
                        ]
                    )
                ],
            ),
            _history_row(days_ago=3.0, query_id="replace", ddl=replace),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 30)
    assert result.status == "ok"
    assert " PAD" not in result.columns, result
    assert result.columns == {"PAD", "B"}, result


def test_entry_newer_than_last_ddl_is_unproven(monkeypatch, tmp_path):
    """History newer than LAST_DDL means the metadata is stale: unproven."""
    grant = {
        "objectDomain": "TABLE",
        "objectName": FQN,
        "operationType": "GRANT",
        "properties": {},
    }
    entry = _table_entry(columns=[["A", "TEXT"]], last_ddl_days_ago=10.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [_history_row(days_ago=5.0, ddl=grant)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()


def test_ddl_read_failure_vetoes_observations(monkeypatch, tmp_path):
    """An unreadable DDL history plus a newer LAST_DDL vetoes path 1."""
    entry = _table_entry(
        columns=[["A", "TEXT"], ["NEW_COL", "TEXT"]],
        last_ddl_days_ago=5.0,
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=100.0,
                query_id="old",
                base=[_base(columns=[{"columnName": "NEW_COL", "columnId": 9}])],
            ),
        ],
        "raise_on": {"OBJECT_MODIFIED_BY_DDL": {"type": "OperationalError", "msg": "timeout"}},
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "checkpoint_query_failed"
    assert result.columns == set()
    assert "DDL history unreadable" in result.warning


def test_database_role_grant_is_unknown_and_lineage_unknown(monkeypatch, tmp_path):
    """A DATABASE_ROLE grantee may be granted to a share: fail closed."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "grants": [
            ["OWNERSHIP", "ROLE", "SYSADMIN"],
            ["SELECT", "DATABASE_ROLE", "DATAPRUNE_DEMO.SHARE_READER"],
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []
    result = adapter.get_downstream_consumers(FQN, "A")
    assert isinstance(result, Unknown)
    assert re.search("share", result.reason)


def test_pre_cutoff_drop_breaks_replace_continuity(monkeypatch, tmp_path):
    """Dropped pre-cutoff, re-listed post-cutoff: the old sighting is stale."""
    drop = {
        "objectDomain": "TABLE",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 7, "objectName": "NEW_COL", "subOperationType": "DROP"}]
        },
    }
    replace = {
        "objectDomain": "TABLE",
        "objectName": FQN,
        "operationType": "REPLACE",
        "properties": {
            "columns": [
                {"objectId": 1, "objectName": "A", "subOperationType": "ADD"},
                {"objectId": 9, "objectName": "NEW_COL", "subOperationType": "ADD"},
            ]
        },
    }
    entry = _table_entry(
        columns=[["A", "TEXT"], ["NEW_COL", "TEXT"]],
        last_ddl_days_ago=10.0,
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=120.0,
                query_id="old",
                base=[_base(columns=[{"columnName": "NEW_COL", "columnId": 9}])],
            ),
            _history_row(days_ago=100.0, query_id="drop", ddl=drop),
            _history_row(days_ago=10.0, query_id="rep", ddl=replace),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "at-cutoff" in result.unproven_reasons["NEW_COL"]


def test_rename_in_after_pre_cutoff_drop_vetoes_observation(monkeypatch, tmp_path):
    """A rename into a dropped name does not inherit old observations."""
    drop = {
        "objectDomain": "Table",
        "objectName": FQN,
        "operationType": "DROP",
        "properties": None,
    }
    add_old = {
        "objectDomain": "Table",
        "objectName": f"{DB}.{SCH}.{TABLE}_OLD",
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 77, "objectName": "NEW_COL", "subOperationType": "ADD"}]
        },
    }
    rename = {
        "objectDomain": "Table",
        "objectName": f"{DB}.{SCH}.{TABLE}_OLD",
        "operationType": "ALTER",
        "properties": {"objectName": {"value": FQN}},
    }
    entry = _table_entry(
        columns=[["A", "TEXT"], ["NEW_COL", "TEXT"]],
        last_ddl_days_ago=20.0,
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=100.0,
                query_id="old",
                base=[_base(columns=[{"columnName": "NEW_COL", "columnId": 9}])],
            ),
            _history_row(days_ago=95.0, query_id="drop", ddl=drop),
            _history_row(days_ago=30.0, query_id="add", ddl=add_old),
            _history_row(days_ago=20.0, query_id="ren", ddl=rename),
            # A dated entry that explains LAST_DDL, so the at-cutoff
            # gap (not the unexplained-change veto) is what's tested.
            _history_row(
                days_ago=10.0,
                query_id="alt",
                ddl={
                    "objectDomain": "TABLE",
                    "objectName": FQN,
                    "operationType": "ALTER",
                    "properties": {"columns": []},
                },
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "renamed" in result.unproven_reasons["NEW_COL"]


def test_rename_in_without_drop_record_vetoes_observation(monkeypatch, tmp_path):
    """A rename into a name with no DROP record still vetoes old sightings."""
    add_old = {
        "objectDomain": "Table",
        "objectName": f"{DB}.{SCH}.{TABLE}_OLD",
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 77, "objectName": "NEW_COL", "subOperationType": "ADD"}]
        },
    }
    rename = {
        "objectDomain": "Table",
        "objectName": f"{DB}.{SCH}.{TABLE}_OLD",
        "operationType": "ALTER",
        "properties": {"objectName": {"value": FQN}},
    }
    entry = _table_entry(
        columns=[["A", "TEXT"], ["NEW_COL", "TEXT"]],
        last_ddl_days_ago=20.0,
    )
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=100.0,
                query_id="old",
                base=[_base(columns=[{"columnName": "NEW_COL", "columnId": 9}])],
            ),
            _history_row(days_ago=30.0, query_id="add", ddl=add_old),
            _history_row(days_ago=20.0, query_id="ren", ddl=rename),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "renamed" in result.unproven_reasons["NEW_COL"]


def test_sentinel_report_names_query_ids(monkeypatch, tmp_path):
    """The cached probe reports the hit count and query ids once."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="trunc-a",
                base=[_base(object_name="TRUNCATED", columns=[])],
            ),
            _history_row(
                query_id="trunc-b",
                base=[_base(object_name="TRUNCATED", columns=[])],
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []
    warning = adapter.get_schema_warnings()[FQN]
    assert "2 (query ids: trunc-a, trunc-b)" in warning
    assert "narrow the usage window" in warning


def test_function_gate_rejects_try_cast_on_variant():
    """TRY_CAST takes string expressions only; a VARIANT path raises."""
    with pytest.raises(snowflake_semantic_fake.ProgrammingError) as exc:
        check_sql_functions(
            "SELECT DISTINCT QUERY_ID FROM T WHERE TRY_CAST(base.value:objectId AS INTEGER) = -1"
        )
    assert exc.value.errno == 1044


def test_function_gate_accepts_try_cast_on_string():
    check_sql_functions("SELECT TRY_CAST(base.value:objectId::STRING AS INTEGER) FROM T")
    check_sql_functions("SELECT TRY_CAST('7' AS INTEGER) FROM T")


def test_function_gate_rejects_unknown_function():
    with pytest.raises(snowflake_semantic_fake.ProgrammingError) as exc:
        check_sql_functions("SELECT NOT_A_REAL_FN(A) FROM T")
    assert exc.value.errno == 2023
    with pytest.raises(snowflake_semantic_fake.ProgrammingError):
        check_sql_functions("SELECT UPPRE(A) FROM T")


def test_function_gate_accepts_emitted_functions():
    check_sql_functions(
        "SELECT UPPER(A), COUNT(DISTINCT B), AVG(C) FROM T "
        "WHERE D >= DATEADD('day', -30, CURRENT_TIMESTAMP()) "
        "AND NOT IS_ARRAY(E) AND F::INT = 1"
    )
    check_sql_functions("SELECT * FROM T, LATERAL FLATTEN(G)")
    check_sql_functions("CREATE TABLE T (A NUMBER(10,2), B VARCHAR)")


def test_function_gate_rejects_unknown_cast_type():
    with pytest.raises(snowflake_semantic_fake.ProgrammingError):
        check_sql_functions("SELECT A::ITN FROM T")


def test_fake_execute_rejects_function_misuse(monkeypatch, tmp_path):
    """The execute path gates every statement, not just the validity set."""
    adapter, _ = make_adapter(monkeypatch, tmp_path, {"tables": {KEY: _table_entry()}})
    (conn, cur) = (adapter._connection, adapter._connection.cursor())
    with pytest.raises(snowflake_semantic_fake.ProgrammingError):
        cur.execute("SELECT WAT_FN(A) FROM T")
    cur.close()
    conn.close()


def test_like_honors_sql_escape_clause():
    """LIKE uses the SQL's ESCAPE char, not a hard-coded backslash."""
    from snowflake_semantic_fake import _escape_char_from_sql, _like_to_regex

    assert _escape_char_from_sql("SELECT * FROM T WHERE A LIKE %s ESCAPE '/'") == "/"
    assert _escape_char_from_sql("SELECT * FROM T WHERE A LIKE %s ESCAPE '\\\\'") == "\\"
    assert _escape_char_from_sql("SELECT * FROM T WHERE A LIKE %s") == "\\"
    slashed = _like_to_regex("A/%_B", _escape_char_from_sql("WHERE X LIKE %s ESCAPE '/'"))
    assert slashed.match("A%XB")
    assert not slashed.match("AXYB")
    with pytest.raises(snowflake_semantic_fake.ProgrammingError):
        _escape_char_from_sql("SELECT * FROM T WHERE A LIKE %s ESCAPE 'ab'")


def test_emulator_serves_null_last_ddl(monkeypatch, tmp_path):
    """The last_ddl_null scenario key serves a NULL LAST_DDL."""
    adapter, _ = make_adapter(
        monkeypatch, tmp_path, {"tables": {KEY: _table_entry(last_ddl_null=True)}}
    )
    assert adapter._table_meta(FQN).last_ddl is None


def test_replica_primary_listed_first_refuses_end_to_end(monkeypatch, tmp_path):
    """Org-wide replication rows match the current account, not the first."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [],
        "replication": [
            ["PRIMARYACCT", DB, "true", "AB11111", "MYORG"],
            ["MY_ACCOUNT1", DB, "false", "XY12345", "MYORG"],
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, account="xy12345.us-east-1")
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "secondary" in result.unproven_reasons["A"]


def test_secondary_group_without_members_refuses_end_to_end(monkeypatch, tmp_path):
    """An empty member list for a secondary group refuses."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [],
        "replication_groups": [["MY_ACCOUNT1", "RG1", "REPLICATION", False, "XY12345", "MYORG"]],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "MONITOR" in result.unproven_reasons["A"]


def test_replica_org_form_matches_session_end_to_end(monkeypatch, tmp_path):
    """Org-qualified account matches replication rows via the session."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [],
        "session": {
            "account_name": "MYACCT",
            "account_locator": "XY12345",
            "organization_name": "MYORG",
        },
        "replication": [
            ["PRIMARYACCT", DB, "true", "AB11111", "MYORG"],
            ["MYACCT", DB, "false", "XY12345", "MYORG"],
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, account="myorg-myacct")
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "is a secondary" in result.unproven_reasons["A"]


def test_lineage_excludes_information_schema_system_views(monkeypatch, tmp_path):
    """System views (NULL definitions) are not dependents; a NULL-def user view is.

    Live Snowflake lists its ~63 INFORMATION_SCHEMA system views in
    INFORMATION_SCHEMA.VIEWS with NULL definitions; counting them made
    every column appear consumed. The adapter excludes that schema
    server-side, while a NULL-definition user view still counts (secure
    views hide their text, so NULL cannot prove independence).
    """
    system_only = {"tables": {KEY: _table_entry()}, "views": {}}
    adapter, _ = make_adapter(monkeypatch, tmp_path, system_only)
    assert adapter.get_downstream_consumers(FQN, "A") == Known([])
    with_user_view = {
        "tables": {KEY: _table_entry()},
        "views": {DB: [[SCH, "V_SECURE", None]]},
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, with_user_view)
    assert adapter.get_downstream_consumers(FQN, "A") == Known([f"{DB}.{SCH}.V_SECURE (VIEW)"])


def _container_scenario(schema_stored, table_rendered, container_row):
    # A and B read 120 days ago (pre-cutoff), a matched post-cutoff
    # column ALTER (X) 15 days ago, then a container break 12 days ago.
    key = f"{DB}\x1f{schema_stored}\x1f{TABLE}"
    seen = _base(
        object_name=table_rendered,
        columns=[{"columnName": "A", "columnId": 1}, {"columnName": "B", "columnId": 2}],
    )
    mask = {
        "objectDomain": "TABLE",
        "objectName": table_rendered,
        "operationType": "ALTER",
        "properties": {"columns": [{"objectId": 9, "objectName": "X", "subOperationType": "ADD"}]},
    }
    return {
        "tables": {key: _table_entry(last_ddl_days_ago=10)},
        "access_history": [
            _history_row(days_ago=120.0, query_id="old", base=[seen]),
            _history_row(days_ago=15.0, query_id="mask", ddl=mask),
            _history_row(days_ago=12.0, query_id="swap", ddl=container_row),
        ],
    }


def _container_check(monkeypatch, tmp_path, scenario, table):
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    return _checkpoint(adapter, table, 90)


def test_ddl_container_bare_swap_target_from_sibling(monkeypatch, tmp_path):
    # ALTER SCHEMA DB.DEMO_BLUE SWAP WITH DEMO, history keeping
    # the bare target. The old exact-match filter never fetched it.
    row = {
        "objectDomain": "SCHEMA",
        "objectName": f"{DB}.DEMO_BLUE",
        "operationType": "ALTER",
        "properties": {"swapTargetName": SCH},
    }
    result = _container_check(monkeypatch, tmp_path, _container_scenario(SCH, FQN, row), FQN)
    assert result.columns == set(), result


def test_ddl_container_quoted_schema_rendered_with_quotes(monkeypatch, tmp_path):
    # Schema "demo_lc" (quoted lower case), history rendering
    # identifiers with quotes.
    table = f'{DB}."demo_lc".{TABLE}'
    row = {
        "objectDomain": "SCHEMA",
        "objectName": f'{DB}."demo_lc"',
        "operationType": "ALTER",
        "properties": {"swapTargetName": f"{DB}.DEMO_BLUE"},
    }
    result = _container_check(
        monkeypatch, tmp_path, _container_scenario("demo_lc", table, row), table
    )
    assert result.columns == set(), result


def test_ddl_container_quoted_schema_rendered_without_quotes(monkeypatch, tmp_path):
    # Control: the same quoted schema,
    # history rendering the CONTAINER row's name without quotes. The
    # old exact filter catches it anyway (UPPER folds demo_lc to
    # DEMO_LC); only quoted renderings and bare targets
    # escape it. The seen/mask rows keep the quoted rendering (so the
    # observations match and only the container filter is under test).
    table = f'{DB}."demo_lc".{TABLE}'
    row = {
        "objectDomain": "SCHEMA",
        "objectName": f"{DB}.demo_lc",
        "operationType": "ALTER",
        "properties": {"swapTargetName": f"{DB}.DEMO_BLUE"},
    }
    result = _container_check(
        monkeypatch, tmp_path, _container_scenario("demo_lc", table, row), table
    )
    assert result.columns == set(), result


def _swap_scenario(container_row, last_ddl_days=10):
    seen = _base(
        object_name=FQN,
        columns=[{"columnName": "A", "columnId": 1}, {"columnName": "B", "columnId": 2}],
    )
    mask = {
        "objectDomain": "TABLE",
        "objectName": FQN,
        "operationType": "ALTER",
        "properties": {"columns": [{"objectId": 9, "objectName": "X", "subOperationType": "ADD"}]},
    }
    return {
        "tables": {KEY: _table_entry(last_ddl_days_ago=last_ddl_days)},
        "access_history": [
            _history_row(days_ago=120.0, query_id="old", base=[seen]),
            _history_row(days_ago=15.0, query_id="mask", ddl=mask),
            _history_row(days_ago=12.0, query_id="c", ddl=container_row),
        ],
    }


def _swap_verdict(monkeypatch, tmp_path, row):
    adapter, _ = make_adapter(monkeypatch, tmp_path, _swap_scenario(row))
    return _checkpoint(adapter, FQN, 90)


def test_readable_swap_target_into_our_schema_vetoes(monkeypatch, tmp_path):
    # Control: a readable swap target into our schema poisons.
    row = {
        "objectDomain": "SCHEMA",
        "objectName": "OTHER_DB.S1",
        "operationType": "ALTER",
        "properties": {"swapTargetName": f"{DB}.{SCH}"},
    }
    assert _swap_verdict(monkeypatch, tmp_path, row).columns == set()


def test_unreadable_swap_target_vetoes(monkeypatch, tmp_path):
    # A swap target present but unreadable (non-string
    # {"value": 123}) makes the row unattributable: every table
    # sees it and it poisons, fail closed.
    row = {
        "objectDomain": "SCHEMA",
        "objectName": "OTHER_DB.S1",
        "operationType": "ALTER",
        "properties": {"swapTargetName": {"value": 123}},
    }
    r = _swap_verdict(monkeypatch, tmp_path, row)
    assert r.columns == set(), r


def test_missing_top_name_readable_other_target_vetoes(monkeypatch, tmp_path):
    # A missing top-level objectName makes the row
    # unattributable even though the swap target names a different
    # schema: the source container is unknown, so it poisons.
    row = {
        "objectDomain": "SCHEMA",
        "operationType": "ALTER",
        "properties": {"swapTargetName": "OTHER_DB.S2"},
    }
    r = _swap_verdict(monkeypatch, tmp_path, row)
    assert r.columns == set(), r


def test_json_null_operation_on_our_schema_vetoes(monkeypatch, tmp_path):
    # A JSON-null operationType reaches the client (VARIANT
    # null is not SQL NULL; the COALESCE arm passes it) and the
    # swap break poisons.
    row = {
        "objectDomain": "SCHEMA",
        "objectName": f"{DB}.{SCH}",
        "operationType": None,
        "properties": {"swapTargetName": f"{DB}.DEMO_BLUE"},
    }
    r = _swap_verdict(monkeypatch, tmp_path, row)
    assert r.columns == set(), r


def test_semantic_unrelated_table_truncation_does_not_block_shortcut(monkeypatch, tmp_path):
    # A truncated TABLE-domain DDL row for
    # another table must not block the shortcut: the scoped probe
    # only counts container-domain rows.
    scenario = {
        "tables": {KEY: _table_entry(created_days_ago=400, last_ddl_days_ago=400)},
        "access_history": [],
        "ddl_sentinel_rows": [('{"objectName": "TRUNCATED", "objectDomain": "TABLE"}',)],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_semantic_old_container_row_outside_lookback_proves(monkeypatch, tmp_path):
    # The scoped probe's time window: a
    # container-domain sentinel row 300 days ago is outside the
    # 90-day lookback, so it must not block the shortcut. The
    # canned row carries its timestamp.
    now = datetime.now(UTC)
    scenario = {
        "tables": {KEY: _table_entry(created_days_ago=400, last_ddl_days_ago=400)},
        "access_history": [],
        "ddl_sentinel_rows": [
            (
                (now - timedelta(days=300)).isoformat(),
                '{"objectName": "TRUNCATED", "objectDomain": "SCHEMA"}',
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == {"A", "B"}, result


def test_ddl_quoted_table_column_rename_in_window_vetoes(monkeypatch, tmp_path):
    # An in-window RENAME COLUMN a_old -> a on the quoted-lowercase
    # table "t_lc". History renders the table part with quotes
    # (DB.SCH."t_lc"), so only a contains server-side filter fetches
    # the row; fetched, it vetoes a. Column DDL on a quoted-lowercase
    # table is not recorded live yet; this assumes it renders
    # ...QT."t_lc" like every other top-level row for such tables.
    table = 'DATAPRUNE_DEMO.DEMO."t_lc"'
    key = "DATAPRUNE_DEMO\x1fDEMO\x1ft_lc"
    read = _base(object_name=table, columns=[{"columnName": "a", "columnId": 2}])
    ddl = {
        "objectDomain": "TABLE",
        "objectName": table,
        "operationType": "ALTER",
        "properties": {
            "columns": [
                {
                    "objectId": 2,
                    "objectName": "a",
                    "previousObjectName": "a_old",
                    "subOperationType": "ALTER",
                }
            ]
        },
    }
    scenario = {
        "tables": {
            key: _table_entry(columns=[["a", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=15)
        },
        "access_history": [
            _history_row(days_ago=10.0, query_id="read", base=[read]),
            _history_row(days_ago=15.0, query_id="ren", ddl=ddl),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    result = _checkpoint(adapter, table, 7)
    assert result.status == "ok"
    assert "a" not in result.columns, result


def test_ddl_table_name_with_embedded_quote_rename_column_in_window_vetoes(monkeypatch, tmp_path):
    # A table whose stored name contains a double quote (a"b) renders
    # as DB.SCH."a""b". The contains pattern %A"B% misses that
    # rendering, so only the IN arm over the name spellings fetches
    # the row; fetched, the in-window RENAME COLUMN vetoes a.
    table = 'DATAPRUNE_DEMO.DEMO."a""b"'
    key = 'DATAPRUNE_DEMO\x1fDEMO\x1fa"b'
    read = _base(object_name=table, columns=[{"columnName": "a", "columnId": 2}])
    ddl = {
        "objectDomain": "TABLE",
        "objectName": table,
        "operationType": "ALTER",
        "properties": {
            "columns": [
                {
                    "objectId": 2,
                    "objectName": "a",
                    "previousObjectName": "a_old",
                    "subOperationType": "ALTER",
                }
            ]
        },
    }
    scenario = {
        "tables": {
            key: _table_entry(columns=[["a", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=15)
        },
        "access_history": [
            _history_row(days_ago=10.0, query_id="read", base=[read]),
            _history_row(days_ago=15.0, query_id="ren", ddl=ddl),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    result = _checkpoint(adapter, table, 7)
    assert result.status == "ok"
    assert "a" not in result.columns, result


def test_ddl_raw_rename_target_in_window_vetoes(monkeypatch, tmp_path):
    # A TABLE rename whose target renders raw (unquoted) in
    # properties.objectName, as live history renders it. The renamed
    # target is stored lowercase (t_ren2), so the scanned table is
    # the quoted-lowercase form and the read renders it quoted; the
    # row is fetched via the raw target and vetoes the table.
    old_table = 'DATAPRUNE_SMOKE_QP.QT."t_ren"'
    new_table = 'DATAPRUNE_SMOKE_QP.QT."t_ren2"'
    raw_target = "DATAPRUNE_SMOKE_QP.QT.t_ren2"
    new_key = "DATAPRUNE_SMOKE_QP\x1fQT\x1ft_ren2"
    read = _base(
        object_name=new_table,
        columns=[{"columnName": "a", "columnId": 2}],
    )
    ddl = {
        "objectDomain": "TABLE",
        "objectName": old_table,
        "operationType": "ALTER",
        "properties": {"objectName": raw_target},
    }
    scenario = {
        "tables": {
            new_key: _table_entry(columns=[["a", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=15)
        },
        "access_history": [
            _history_row(days_ago=10.0, query_id="read", base=[read]),
            _history_row(days_ago=15.0, query_id="ren", ddl=ddl),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=new_table)
    result = _checkpoint(adapter, new_table, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "renamed" in result.unproven_reasons["a"], result


def test_ddl_quoted_table_swap_in_window_vetoes(monkeypatch, tmp_path):
    # A quoted-lowercase SWAP: the quoted parts keep their quotes in
    # both the top-level objectName and swapTargetName, so the row is
    # fetched only via a contains filter on the swap target (the
    # target ends in a quote). Fetched, it vetoes the table.
    table = 'DATAPRUNE_SMOKE_QP.QT."t_sw1"'
    key = "DATAPRUNE_SMOKE_QP\x1fQT\x1ft_sw1"
    read = _base(object_name=table, columns=[{"columnName": "a", "columnId": 2}])
    swap = {
        "objectDomain": "TABLE",
        "objectName": 'DATAPRUNE_SMOKE_QP.QT."t_sw2"',
        "operationType": "ALTER",
        "properties": {
            "swapTargetDomain": "Table",
            "swapTargetId": 30726,
            "swapTargetName": 'DATAPRUNE_SMOKE_QP.QT."t_sw1"',
        },
    }
    mirror = {
        "objectDomain": "TABLE",
        "objectName": table,
        "operationType": "ALTER",
        "properties": {
            "swapTargetDomain": "Table",
            "swapTargetId": 30727,
            "swapTargetName": 'DATAPRUNE_SMOKE_QP.QT."t_sw2"',
        },
    }
    scenario = {
        "tables": {
            key: _table_entry(columns=[["a", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=15)
        },
        "access_history": [
            _history_row(days_ago=10.0, query_id="read", base=[read]),
            _history_row(days_ago=15.0, query_id="sw1", ddl=swap),
            _history_row(days_ago=15.0, query_id="sw2", ddl=mirror),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    result = _checkpoint(adapter, table, 7)
    assert result.status == "ok"
    assert result.columns == set(), result
    assert "swapped" in result.unproven_reasons["a"], result


def test_ddl_quoted_table_create_in_window_fetched(monkeypatch, tmp_path):
    # A quoted-lowercase CREATE: the table part keeps its quotes in
    # the top-level objectName, so the row is fetched only via a
    # contains filter. Fetched, its snapshot establishes continuity
    # and the observed column proves.
    table = 'DATAPRUNE_SMOKE_QP.QT."t_ren"'
    key = "DATAPRUNE_SMOKE_QP\x1fQT\x1ft_ren"
    read = _base(object_name=table, columns=[{"columnName": "a", "columnId": 2}])
    create = {
        "objectDomain": "TABLE",
        "objectName": table,
        "operationType": "CREATE",
        "properties": {
            "columns": [
                {"objectId": 1, "objectName": "a", "subOperationType": "ADD", "type": "TEXT"},
                {
                    "objectId": 2,
                    "objectName": "B",
                    "subOperationType": "ADD",
                    "type": "NUMBER",
                },
            ],
            "creationMode": "CREATE",
        },
    }
    scenario = {
        "tables": {
            key: _table_entry(columns=[["a", "TEXT"], ["B", "NUMBER"]], last_ddl_days_ago=5)
        },
        "access_history": [
            _history_row(days_ago=10.0, query_id="read", base=[read]),
            _history_row(days_ago=5.0, query_id="crt", ddl=create),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    result = _checkpoint(adapter, table, 7)
    assert result.status == "ok"
    assert result.columns == {"a"}, result


def test_ddl_column_rename_exact_case_columns_vetoes(monkeypatch, tmp_path):
    # A column rename on an unquoted table with quoted columns:
    # column names render exact case, unquoted. The rename vetoes
    # the new name; the untouched observed column proves.
    table = "DATAPRUNE_SMOKE_QP.QT.T_COLQ"
    key = "DATAPRUNE_SMOKE_QP\x1fQT\x1fT_COLQ"
    read = _base(
        object_name=table,
        columns=[
            {"columnName": "col_b", "columnId": 2},
            {"columnName": "OTHER", "columnId": 3},
        ],
    )
    ddl = {
        "objectDomain": "TABLE",
        "objectName": table,
        "operationType": "ALTER",
        "properties": {
            "columns": [
                {
                    "objectId": 2,
                    "objectName": "col_b",
                    "previousObjectName": "col_a",
                    "subOperationType": "ALTER",
                }
            ]
        },
    }
    scenario = {
        "tables": {
            key: _table_entry(
                columns=[["col_b", "TEXT"], ["OTHER", "NUMBER"]],
                last_ddl_days_ago=15,
            )
        },
        "access_history": [
            _history_row(days_ago=10.0, query_id="read", base=[read]),
            _history_row(days_ago=15.0, query_id="ren", ddl=ddl),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    result = _checkpoint(adapter, table, 7)
    assert result.status == "ok"
    assert result.columns == {"OTHER"}, result
    assert "ALTER" in result.unproven_reasons["col_b"], result


def test_negative_column_id_sentinel_is_unknown(monkeypatch, tmp_path):
    """A numeric columnId -1 trips the column probe: UNKNOWN, never partial counts.

    The good row sees the table, so without the probe this would return
    counts instead of UNKNOWN.
    """
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
            _history_row(
                query_id="bad",
                base=[_base(columns=[{"columnName": "A", "columnId": -1}])],
            ),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert adapter.get_column_usage(FQN, 30) == []


def _route_scan_at_semantic(monkeypatch):
    """Route `scan --adapter snowflake` at the semantic fake (offline)."""

    def fake_from_cli(cls, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection=snowflake_semantic_fake.connect(),
            max_concurrency=1,
        )

    def fake_from_options(cls, options, table_name=""):
        return fake_from_cli(cls, table_name)

    monkeypatch.setattr(SnowflakeAdapter, "from_cli", classmethod(fake_from_cli))
    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))


def test_truncated_column_id_is_unknown_end_to_end(cli_runner, monkeypatch, tmp_path):
    """A string columnId 'TRUNCATED' makes usage UNKNOWN, without failing.

    The probe matches the sentinel instead of casting it to INT (which
    Snowflake rejects), so the columns are kept with the probe's
    warning and no data-source failure is recorded.
    """
    from dataprune.cli.app import cli

    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
            _history_row(
                query_id="bad",
                base=[_base(columns=[{"columnName": "A", "columnId": "TRUNCATED"}])],
            ),
        ],
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    _route_scan_at_semantic(monkeypatch)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n"
        "  type: snowflake\n"
        "tables:\n"
        "  - name: DATAPRUNE_DEMO.DEMO.WIDE_EVENTS\n"
        "lineage_guard:\n"
        "  enabled: false\n"
        "recency_guard:\n"
        "  min_age_days: 0\n",
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli, ["scan", "--config", str(cfg), "--no-notify", "--store", str(store)]
    )
    assert_ok(out)
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert_ok(exported)
    record = json.loads(track.read_text(encoding="utf-8").splitlines()[-1])
    assert record["data_source_failures"] == []
    assert record["prunable"] == []
    assert "truncated or malformed column info" in record["warnings"]["snowflake_usage_quality"]


class _ParamstyleConnection:
    """Semantic-fake connection honouring paramstyle like connector 4.8.1.

    ``paramstyle`` is the kwarg-or-global binding: only pyformat and
    format bind, mirroring ``is_pyformat`` (``_paramstyle in
    ("pyformat", "format")``); anything else raises the bind error a
    read would hit.
    """

    def __init__(self, wrapped, paramstyle):
        self._wrapped = wrapped
        self._paramstyle = paramstyle

    @property
    def is_pyformat(self):
        return self._paramstyle in ("pyformat", "format")

    def cursor(self):
        return _ParamstyleCursor(self._wrapped.cursor(), self._paramstyle)

    def close(self):
        self._wrapped.close()


class _ParamstyleCursor:
    def __init__(self, wrapped, paramstyle):
        self._wrapped = wrapped
        self._paramstyle = paramstyle

    def execute(self, sql, params=None):
        if self._paramstyle not in ("pyformat", "format"):
            raise RuntimeError(f"paramstyle '{self._paramstyle}' cannot bind %s parameters")
        return self._wrapped.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self.__dict__["_wrapped"], name)


class _QmarkConnection:
    """Non-pyformat connection counting its binding probes."""

    def __init__(self):
        self.probes = 0
        self._paramstyle = "qmark"
        self.closed = False

    @property
    def is_pyformat(self):
        self.probes += 1
        return False

    def close(self):
        self.closed = True


def test_driver_connect_pins_pyformat_paramstyle(monkeypatch, tmp_path):
    """A hostile paramstyle global does not break driver-path reads.

    The host set snowflake.connector.paramstyle to qmark; the adapter
    pins pyformat on its own connect, so the fake honors it and schema
    plus usage reads succeed.
    """
    qmark = _ParamstyleConnection(snowflake_semantic_fake.connect(), "qmark")
    with pytest.raises(RuntimeError, match="cannot bind"):
        qmark.cursor().execute("SELECT 1")
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="good",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    captured = {}

    def fake_connect(**kwargs):
        captured.update(kwargs)
        style = kwargs.get("paramstyle", driver.paramstyle)
        return _ParamstyleConnection(snowflake_semantic_fake.connect(), style)

    driver = SimpleNamespace(connect=fake_connect, paramstyle="pyformat")
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)
    monkeypatch.setattr(driver, "paramstyle", "qmark")
    adapter = SnowflakeAdapter(
        account="test-account",
        user="test-user",
        password="test-password",
        authenticator="password",
        statement_timeout=None,
        max_concurrency=1,
    )
    adapter.set_scan_context(
        ScanContext(
            tables=(FQN,),
            usage_window_days=30,
            min_age_days=30,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    adapter._connect()
    assert captured["paramstyle"] == "pyformat"
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    assert _usage_counts(adapter) == {"A": 1, "B": 0}
    adapter.close()


def test_injected_non_pyformat_connection_is_refused_once():
    """An injected qmark connection is refused once, remembered per scan.

    Every table fails with the same message, and the binding is probed
    only once: later tables re-raise the remembered refusal. Each
    table's reads funnel through _connect, so three connects stand in
    for three tables.
    """
    conn = _QmarkConnection()
    adapter = SnowflakeAdapter(table_name=FQN, connection=conn, max_concurrency=1)
    expected = (
        "The injected Snowflake connection binds parameters as 'qmark'; "
        "DataPrune needs pyformat: open it with paramstyle='pyformat'."
    )
    with pytest.raises(SnowflakeAdapterError) as first:
        adapter._connect()
    assert str(first.value) == expected
    with pytest.raises(SnowflakeAdapterError) as second:
        adapter._connect()
    with pytest.raises(SnowflakeAdapterError) as third:
        adapter._connect()
    assert str(second.value) == str(first.value) == str(third.value)
    assert second.value is first.value
    assert third.value is first.value
    assert conn.probes == 1


def test_factory_non_pyformat_connection_is_refused_and_closed():
    """A factory qmark connection is refused, closed, and remembered."""
    calls = []
    conns = []

    def factory():
        calls.append(1)
        conn = _QmarkConnection()
        conns.append(conn)
        return conn

    adapter = SnowflakeAdapter(connection_factory=factory, max_concurrency=1)
    with pytest.raises(SnowflakeAdapterError) as first:
        adapter._connect()
    assert str(first.value) == (
        "The Snowflake connection from connection_factory binds parameters "
        "as 'qmark'; DataPrune needs pyformat: open it with paramstyle='pyformat'."
    )
    assert conns[0].closed is True
    with pytest.raises(SnowflakeAdapterError) as second:
        adapter._connect()
    assert str(second.value) == str(first.value)
    assert second.value is first.value
    assert len(calls) == 1


def test_connection_without_binding_probe_is_accepted():
    """A connection without is_pyformat (fakes, other drivers) is unchanged."""
    from snowflake_canned import FakeScript, make_adapter

    adapter = make_adapter(FakeScript())
    assert not hasattr(adapter._connection, "is_pyformat")
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B", "C"]

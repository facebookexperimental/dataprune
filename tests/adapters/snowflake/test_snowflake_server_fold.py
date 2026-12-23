# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Name filters fold their binds server-side (no client/server fold assumption).

History-name filters compare a server-folded field against binds the
adapter used to fold in Python. Under a simple-case server UPPER the
two folds disagree on multi-character mappings (sharp s, the fi
ligature), so a quoted table like "stra\u00dfe" loses its rows: the
DDL read misses post-cutoff entries and the usage read under-counts.
The binds travel unfolded and the server folds them with UPPER(%s),
so both sides use one mapping. These tests run the emulator in
simple UPPER mode.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta

import pytest
import snowflake_semantic_fake

from dataprune.adapters.protocols import ScanContext
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.adapters.snowflake.schema import _TableMeta
from dataprune.adapters.snowflake.statements import (
    _container_rows_query,
    _ddl_table_rows_query,
)
from dataprune.core.adapter_values import checkpoint, usage_rows

# Live at import: the adapter binds this instant into its time bounds,
# which the fakes judge against their own live server time.
_SCAN_NOW = datetime.now(UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


DB = "DATAPRUNE_DEMO"
SCH = "DEMO"
NAME = "stra\u00dfe"
TABLE = f'{DB}.{SCH}."{NAME}"'
KEY = f"{DB}\x1f{SCH}\x1f{NAME}"


def _checkpoint(adapter, table, days):
    """This adapter's checkpoint in the legacy shape, through core's mapper."""
    return checkpoint(adapter.get_recency_checkpoint_columns(table, days), "snowflake", table)


def _usage(adapter, table, days):
    """This adapter's usage rows in the legacy shape, through core's mapper."""
    return usage_rows(adapter.get_column_usage(table, days), "snowflake")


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


def _base(object_name=TABLE, domain="TABLE", object_id=7, columns=()):
    return {
        "objectDomain": domain,
        "objectId": object_id,
        "objectName": object_name,
        "columns": columns,
    }


_ADAPTERS: list[SnowflakeAdapter] = []


@pytest.fixture(params=[False, True], autouse=True)
def _snowflake_concurrency(monkeypatch, request):
    """Run every test in this file in serial and concurrent mode."""
    monkeypatch.setenv("DATAPRUNE_TEST_SNOWFLAKE_CONCURRENT", "1" if request.param else "0")
    yield
    while _ADAPTERS:
        _ADAPTERS.pop().close()


def make_adapter(monkeypatch, tmp_path, scenario, table=TABLE):
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    log_path = tmp_path / "sql.log"
    monkeypatch.setenv("FAKE_SF_LOG", str(log_path))
    connection = snowflake_semantic_fake.connect()
    concurrent = os.environ.get("DATAPRUNE_TEST_SNOWFLAKE_CONCURRENT") == "1"
    adapter = SnowflakeAdapter(
        table_name=table,
        connection=connection,
        max_concurrency=8 if concurrent else 1,
    )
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
    return adapter, scenario_path


def _fetched(scenario_path, query):
    """Rows one DDL read returns, fetched directly through the emulator."""
    os.environ["FAKE_SF_SCENARIO"] = str(scenario_path)
    conn = snowflake_semantic_fake.connect()
    cur = conn.cursor()
    cur.execute(*query)
    return cur.fetchall()


def _meta(db=DB, sch=SCH, name=NAME):
    return _TableMeta(db=db, sch=sch, name=name, table_type="BASE TABLE")


def test_simple_upper_post_cutoff_add_is_fetched_and_vetoes(monkeypatch, tmp_path):
    """A post-cutoff ADD on "stra\u00dfe" vetoes the added column only."""
    ddl = {
        "objectDomain": "TABLE",
        "objectName": TABLE,
        "operationType": "ALTER",
        "properties": {"columns": [{"objectId": 11, "objectName": "A", "subOperationType": "ADD"}]},
    }
    seen = _base(columns=[{"columnName": "A", "columnId": 1}, {"columnName": "B", "columnId": 2}])
    scenario = {
        "upper_mode": "simple",
        "tables": {KEY: _table_entry(last_ddl_days_ago=10)},
        "access_history": [
            _history_row(days_ago=10.0, ddl=ddl),
            _history_row(days_ago=40.0, query_id="old", base=[seen]),
        ],
    }
    adapter, scenario_path = make_adapter(monkeypatch, tmp_path, scenario)
    retention = datetime.now(UTC) - timedelta(days=365)
    assert len(_fetched(scenario_path, _ddl_table_rows_query(_meta(), retention))) == 1
    result = _checkpoint(adapter, TABLE, 30)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert set(result.unproven_reasons) == {"A"}
    assert "ADD" in result.unproven_reasons["A"]


def test_simple_upper_usage_counts_quoted_table_reads(monkeypatch, tmp_path):
    """Reads of "stra\u00dfe" count instead of reading as unused."""
    read = _base(columns=[{"columnName": "A", "columnId": 1}])
    scenario = {
        "upper_mode": "simple",
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(days_ago=5.0, query_id="r1", base=[read]),
            _history_row(days_ago=6.0, query_id="r2", base=[read]),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario)
    assert {m.name: m.query_count for m in _usage(adapter, TABLE, 30)} == {"A": 2, "B": 0}


def test_simple_upper_ascii_spelling_add_is_fetched_and_vetoes(monkeypatch, tmp_path):
    """An ASCII-folded spelling of "stra\u00dfe" still vetoes the added column.

    Only Python's full fold conflates ``STRASSE`` with the stored
    name; the twin binds keep the row while the client re-match
    stays the authority. A match-grade ALTER touching no real
    column explains LAST_DDL, so the veto-grade ADD touch is what
    unproves A: without the row, A proves (the lost veto).
    """
    db, sch = "DB1", "SCH"
    table = f'{db}."{sch}"."{NAME}"'
    key = f"{db}\x1f{sch}\x1f{NAME}"
    exact = f'{db}.{sch}."{NAME}"'
    spelled = f'{db}."{sch}"."STRASSE"'
    explained = {
        "objectDomain": "TABLE",
        "objectName": exact,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 12, "objectName": "ZZZ", "subOperationType": "ADD"}]
        },
    }
    ddl = {
        "objectDomain": "TABLE",
        "objectName": spelled,
        "operationType": "ALTER",
        "properties": {"columns": [{"objectId": 11, "objectName": "A", "subOperationType": "ADD"}]},
    }
    # The pre-cutoff sighting uses the exact spelling (a veto-grade
    # row never observes).
    seen = _base(
        object_name=exact,
        columns=[{"columnName": "A", "columnId": 1}, {"columnName": "B", "columnId": 2}],
    )
    scenario = {
        "upper_mode": "simple",
        "tables": {key: _table_entry(last_ddl_days_ago=10)},
        "access_history": [
            _history_row(days_ago=10.0, ddl=explained),
            _history_row(days_ago=11.0, query_id="add", ddl=ddl),
            _history_row(days_ago=40.0, query_id="old", base=[seen]),
        ],
    }
    adapter, scenario_path = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    retention = datetime.now(UTC) - timedelta(days=365)
    assert len(_fetched(scenario_path, _ddl_table_rows_query(_meta(db, sch, NAME), retention))) == 2
    result = _checkpoint(adapter, table, 30)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert set(result.unproven_reasons) == {"A"}
    assert "ADD" in result.unproven_reasons["A"]


def test_simple_upper_ascii_spelling_poison_is_fetched(monkeypatch, tmp_path):
    """A bare ASCII-folded spelling poisons instead of being dropped."""
    db, sch = "DB1", "SCH"
    table = f'{db}."{sch}"."{NAME}"'
    key = f"{db}\x1f{sch}\x1f{NAME}"
    ddl = {"objectDomain": "TABLE", "objectName": "STRASSE", "operationType": "ALTER"}
    seen = _base(
        object_name=f'{db}.{sch}."{NAME}"',
        columns=[{"columnName": "A", "columnId": 1}, {"columnName": "B", "columnId": 2}],
    )
    scenario = {
        "upper_mode": "simple",
        "tables": {key: _table_entry(last_ddl_days_ago=10)},
        "access_history": [
            _history_row(days_ago=10.0, ddl=ddl),
            _history_row(days_ago=40.0, query_id="old", base=[seen]),
        ],
    }
    adapter, scenario_path = make_adapter(monkeypatch, tmp_path, scenario, table=table)
    retention = datetime.now(UTC) - timedelta(days=365)
    assert len(_fetched(scenario_path, _ddl_table_rows_query(_meta(db, sch, NAME), retention))) == 1
    result = _checkpoint(adapter, table, 30)
    assert result.status == "ok"
    assert result.columns == set()
    assert set(result.unproven_reasons) == {"A", "B"}


def test_simple_upper_container_row_for_quoted_database_is_fetched(monkeypatch, tmp_path):
    """A RENAME in database "stra\u00dfe" reaches the container consult.

    The keep arms already save this row on the pre-fix read (its
    fields hold a sharp s, outside the unquoted-identifier set), so
    both reads fetch it; this pins that the server fold keeps it.
    """
    db = NAME
    key = f"{db}\x1f{SCH}\x1fT"
    ddl = {
        "objectDomain": "SCHEMA",
        "objectName": f"{db}.NEWSCH",
        "operationType": "RENAME",
        "properties": {"objectName": f"{db}.OLDSCH"},
    }
    scenario = {
        "upper_mode": "simple",
        "tables": {key: _table_entry()},
        "access_history": [_history_row(days_ago=10.0, ddl=ddl)],
    }
    _, scenario_path = make_adapter(monkeypatch, tmp_path, scenario)
    retention = datetime.now(UTC) - timedelta(days=365)
    assert len(_fetched(scenario_path, _container_rows_query(retention, (db,)))) == 1

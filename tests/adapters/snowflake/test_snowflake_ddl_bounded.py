# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bounded DDL-history reads over the SQL-evaluating emulator.

The TABLE DDL read anchors its name filter to the final name part
(IN spellings and exact 1-/2-part forms plus an ends-with LIKE),
keeping rows with unattributable name fields through a keep-gate;
the container read narrows to the scanned databases the same way.
These tests pin the narrowed row counts absolutely (a short name no
longer fetches sibling rows) and the proof outcomes exactly.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import snowflake_semantic_fake

from dataprune.adapters.protocols import ScanContext
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.adapters.snowflake.schema import _TableMeta
from dataprune.adapters.snowflake.statements import (
    _container_rows_query,
    _ddl_table_rows_query,
)
from dataprune.core.adapter_values import checkpoint

# Live at import: the adapter binds this instant into its time bounds,
# which the fakes judge against their own live server time.
_SCAN_NOW = datetime.now(UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


def _checkpoint(adapter, table, days):
    """This adapter's checkpoint in the legacy shape, through core's mapper."""
    return checkpoint(adapter.get_recency_checkpoint_columns(table, days), "snowflake", table)


_ADAPTERS: list[SnowflakeAdapter] = []


@pytest.fixture(params=[False, True], autouse=True)
def _snowflake_concurrency(monkeypatch, request):
    """Run every test in this file in serial and concurrent mode."""
    monkeypatch.setenv("DATAPRUNE_TEST_SNOWFLAKE_CONCURRENT", "1" if request.param else "0")
    yield
    while _ADAPTERS:
        _ADAPTERS.pop().close()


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


def _scenario_path(tmp_path, scenario, monkeypatch, name="scenario.json"):
    path = tmp_path / name
    path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(path))
    return path


def make_adapter(monkeypatch, tmp_path, scenario, table):
    _scenario_path(tmp_path, scenario, monkeypatch)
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
    return adapter, log_path


def _fetched_table_rows(scenario_path, meta, days=365):
    """Rows the TABLE DDL read returns for one table, fetched directly."""
    os.environ["FAKE_SF_SCENARIO"] = str(scenario_path)
    conn = snowflake_semantic_fake.connect()
    retention = datetime.now(UTC) - timedelta(days=days)
    sql, params = _ddl_table_rows_query(meta, retention)
    cur = conn.cursor()
    cur.execute(sql, params)
    return cur.fetchall()


def _fetched_container_rows(scenario_path, dbs, days=365):
    """Rows the container DDL read returns, fetched directly."""
    os.environ["FAKE_SF_SCENARIO"] = str(scenario_path)
    conn = snowflake_semantic_fake.connect()
    retention = datetime.now(UTC) - timedelta(days=days)
    try:
        sql, params = _container_rows_query(retention, dbs)
    except TypeError:
        # Before the narrowing the builder takes no databases.
        sql, params = _container_rows_query(retention)
    cur = conn.cursor()
    cur.execute(sql, params)
    return cur.fetchall()


def _ddl(domain, name, op, properties=None, **extra):
    row = {"objectDomain": domain, "objectName": name, "operationType": op}
    if properties is not None:
        row["properties"] = properties
    row.update(extra)
    return row


def _alter_entry(top, column="A", **overrides):
    ddl = _ddl(
        "TABLE",
        top,
        "ALTER",
        {"columns": [{"objectId": 11, "objectName": column, "subOperationType": "ADD"}]},
    )
    ddl.update(overrides)
    return ddl


ID_DB = "ID"
ID_SCH = "S"
ID_TABLE = "ID"
ID_FQN = f"{ID_DB}.{ID_SCH}.{ID_TABLE}"
ID_KEY = f"{ID_DB}\x1f{ID_SCH}\x1f{ID_TABLE}"
ID_META = _TableMeta(db=ID_DB, sch=ID_SCH, name=ID_TABLE, table_type="BASE TABLE")


def _id_history():
    """History around a table named like its database.

    Rows 1-3 are about the table (one ALTER, one RENAME INTO it,
    one blank-top row whose properties name it); the rest are
    unrelated rows the old contains filter fetched because they
    hold the letters "ID".
    """
    return [
        _history_row(days_ago=10.0, query_id="self", ddl=_alter_entry(f"{ID_FQN}")),
        _history_row(
            days_ago=11.0,
            query_id="rename",
            ddl=_ddl("TABLE", "ID.S.WIDE", "ALTER TABLE", {"objectName": ID_FQN}),
        ),
        _history_row(
            days_ago=12.0,
            query_id="blank",
            ddl=_ddl("TABLE", "", "ALTER TABLE", {"objectName": ID_FQN}),
        ),
        _history_row(days_ago=13.0, query_id="sib1", ddl=_alter_entry("ID.S.WIDE", column="B")),
        _history_row(days_ago=14.0, query_id="sib2", ddl=_alter_entry("ID.S.MID", column="B")),
        _history_row(days_ago=15.0, query_id="sib3", ddl=_alter_entry("XID.S.W", column="B")),
        _history_row(days_ago=16.0, query_id="otherdb", ddl=_alter_entry("OTHER.S.W", column="B")),
    ]


def test_id_named_like_database_fetches_only_its_rows(monkeypatch, tmp_path):
    """ID in database ID: sibling rows holding "ID" stay server-side."""
    scenario = {"tables": {ID_KEY: _table_entry()}, "access_history": _id_history()}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_table_rows(path, ID_META)
    assert len(fetched) == 3


def _observed(table, days_ago=40.0, query_id="obs"):
    return _history_row(
        days_ago=days_ago,
        query_id=query_id,
        base=[
            {
                "objectDomain": "TABLE",
                "objectId": 7,
                "objectName": table,
                "columns": [{"columnName": "A"}, {"columnName": "B"}],
            }
        ],
    )


def test_id_named_like_database_proves_identically(monkeypatch, tmp_path):
    """The narrowed read proves the same columns with the same reasons."""
    history = [
        _history_row(days_ago=10.0, query_id="self", ddl=_alter_entry(f"{ID_FQN}")),
        _history_row(days_ago=13.0, query_id="sib1", ddl=_alter_entry("ID.S.WIDE", column="B")),
        _history_row(days_ago=14.0, query_id="sib2", ddl=_alter_entry("ID.S.MID", column="B")),
        _history_row(days_ago=15.0, query_id="sib3", ddl=_alter_entry("XID.S.W", column="B")),
        _history_row(days_ago=16.0, query_id="otherdb", ddl=_alter_entry("OTHER.S.W", column="B")),
        _observed(ID_FQN),
    ]
    scenario = {"tables": {ID_KEY: _table_entry()}, "access_history": history}
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, ID_FQN)
    result = _checkpoint(adapter, ID_FQN, 30)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert set(result.unproven_reasons) == {"A"}
    assert "ADD" in result.unproven_reasons["A"]


A_DB = "DATAPRUNE_DEMO"
A_SCH = "DEMO"
A_TABLE = "A"
A_FQN = f"{A_DB}.{A_SCH}.{A_TABLE}"
A_KEY = f"{A_DB}\x1f{A_SCH}\x1f{A_TABLE}"
A_META = _TableMeta(db=A_DB, sch=A_SCH, name=A_TABLE, table_type="BASE TABLE")


def _a_history():
    """History around a one-letter table in a schema full of A* tables."""
    rows = [
        _history_row(days_ago=10.0, query_id="self", ddl=_alter_entry(A_FQN)),
        _history_row(
            days_ago=11.0,
            query_id="two",
            ddl=_ddl("TABLE", f"{A_SCH}.{A_TABLE}", "ALTER TABLE", {"objectName": A_FQN}),
        ),
        _history_row(
            days_ago=12.0,
            query_id="one",
            ddl=_ddl("TABLE", A_TABLE, "ALTER TABLE", {}),
        ),
    ]
    for i, sib in enumerate(["AX", "AY", "XA", "MAX", "ALPHA", "BETA"]):
        rows.append(
            _history_row(
                days_ago=13.0 + i, query_id=f"sib{i}", ddl=_alter_entry(f"{A_DB}.{A_SCH}.{sib}")
            )
        )
    rows.append(
        _history_row(days_ago=20.0, query_id="wsib", ddl=_alter_entry("OTHER.S.W", column="B"))
    )
    return rows


def test_short_name_in_full_schema_fetches_only_its_rows(monkeypatch, tmp_path):
    """A one-letter table no longer fetches its A* siblings' rows."""
    scenario = {"tables": {A_KEY: _table_entry()}, "access_history": _a_history()}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_table_rows(path, A_META)
    assert len(fetched) == 3


def test_short_name_in_full_schema_proves_identically(monkeypatch, tmp_path):
    """The narrowed read proves the same columns with the same reasons."""
    history = [
        _history_row(days_ago=10.0, query_id="self", ddl=_alter_entry(A_FQN)),
    ]
    for i, sib in enumerate(["AX", "AY", "XA", "MAX", "ALPHA", "BETA"]):
        history.append(
            _history_row(
                days_ago=13.0 + i, query_id=f"sib{i}", ddl=_alter_entry(f"{A_DB}.{A_SCH}.{sib}")
            )
        )
    history.append(
        _history_row(days_ago=20.0, query_id="wsib", ddl=_alter_entry("OTHER.S.W", column="B"))
    )
    history.append(_observed(A_FQN))
    scenario = {"tables": {A_KEY: _table_entry()}, "access_history": history}
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, A_FQN)
    result = _checkpoint(adapter, A_FQN, 30)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert set(result.unproven_reasons) == {"A"}
    assert "ADD" in result.unproven_reasons["A"]


W_DB = "DATAPRUNE_DEMO"
W_SCH = "DEMO"
W_TABLE = "WIDE_EVENTS"
W_FQN = f"{W_DB}.{W_SCH}.{W_TABLE}"
W_KEY = f"{W_DB}\x1f{W_SCH}\x1f{W_TABLE}"
W_META = _TableMeta(db=W_DB, sch=W_SCH, name=W_TABLE, table_type="BASE TABLE")


def test_keep_gate_returns_blank_quote_and_long_names(monkeypatch, tmp_path):
    """Unattributable tops with naming properties are all fetched."""
    shapes = [
        "",
        "   ",
        '"WIDE_EVENTS',
        'WIDE_EVENTS"',
        '"WIDE_EVENTS"x',
        "A.B.C.WIDE_EVENTS",
        "WIDE_EVENTS.A.B.C",
    ]
    rows = [
        _history_row(
            days_ago=10.0 + i,
            query_id=f"g{i}",
            ddl=_ddl("TABLE", top, "ALTER TABLE", {"objectName": W_FQN}),
        )
        for i, top in enumerate(shapes)
    ]
    rows.append(
        _history_row(days_ago=30.0, query_id="other", ddl=_alter_entry("OTHER.S.W", column="B"))
    )
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": rows}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_table_rows(path, W_META)
    assert len(fetched) == len(shapes)


def test_keep_gate_returns_non_string_names(monkeypatch, tmp_path):
    """Non-string tops with naming properties are all fetched."""
    tops = [123, True, {"value": W_FQN}, ["x"], None]
    rows = [
        _history_row(
            days_ago=10.0 + i,
            query_id=f"n{i}",
            ddl=_ddl("TABLE", top, "ALTER TABLE", {"objectName": W_FQN}),
        )
        for i, top in enumerate(tops)
    ]
    rows.append(
        _history_row(
            days_ago=10.0 + len(tops),
            query_id="missing",
            ddl={
                "objectDomain": "TABLE",
                "operationType": "ALTER TABLE",
                "properties": {"objectName": W_FQN},
            },
        )
    )
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": rows}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_table_rows(path, W_META)
    assert len(fetched) == len(tops) + 1


def test_solitary_and_two_part_forms_still_fetched(monkeypatch, tmp_path):
    """1-part and 2-part renderings the client poisons or vetoes on."""
    tops = [
        W_TABLE,
        f'"{W_TABLE}"',
        f"{W_SCH}.{W_TABLE}",
        f'"{W_SCH}"."{W_TABLE}"',
        f'{W_SCH}."{W_TABLE}"',
        f'"{W_SCH}".{W_TABLE}',
        f"{W_SCH}.{W_TABLE} ",
        '"wide_events"',
    ]
    rows = [
        _history_row(days_ago=10.0 + i, query_id=f"p{i}", ddl=_alter_entry(top))
        for i, top in enumerate(tops)
    ]
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": rows}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_table_rows(path, W_META)
    assert len(fetched) == len(tops)


def test_case_and_space_forms_still_fetched(monkeypatch, tmp_path):
    """Case variants and whitespace edges the client attributes."""
    tops = [
        W_FQN.lower(),
        f'"{W_DB}"."{W_SCH}"."{W_TABLE}"'.lower(),
        f"{W_FQN} ",
        f"  {W_FQN}",
        f"{W_FQN}\t",
        f'{W_DB}.{W_SCH}."{W_TABLE}"',
    ]
    rows = [
        _history_row(days_ago=10.0 + i, query_id=f"c{i}", ddl=_alter_entry(top))
        for i, top in enumerate(tops)
    ]
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": rows}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_table_rows(path, W_META)
    assert len(fetched) == len(tops)


def test_doubled_quote_names_fetched_through_spellings(monkeypatch, tmp_path):
    """Quoted names with dots and quotes still match their renderings."""
    cases = [
        ("DATAPRUNE_DEMO", "DEMO", 'a"b'),
        ("DATAPRUNE_DEMO", "s.ch", "TBL"),
        ("DATAPRUNE_DEMO", "DEMO", "t_lc"),
    ]
    for db, sch, name in cases:
        fqn = f"{db}.{sch}.{name}"
        key = f"{db}\x1f{sch}\x1f{name}"
        tops = [
            fqn,
            ".".join(f'"{p}"' for p in (db, sch, name)),
            fqn.upper(),
        ]
        rows = [
            _history_row(days_ago=10.0 + i, query_id=f"q{i}", ddl=_alter_entry(top))
            for i, top in enumerate(tops)
        ]
        scenario = {"tables": {key: _table_entry()}, "access_history": rows}
        path = _scenario_path(tmp_path, scenario, monkeypatch, name=f"{name}.json")
        meta = _TableMeta(db=db, sch=sch, name=name, table_type="BASE TABLE")
        assert len(_fetched_table_rows(path, meta)) == len(tops)


def test_rename_target_and_clone_source_shapes(monkeypatch, tmp_path):
    """RENAME/SWAP targets and CREATE clone sources fetch as before."""
    rows = [
        # A rename into this table: top names another table.
        _history_row(
            days_ago=10.0,
            query_id="rename",
            ddl=_ddl("TABLE", "DATAPRUNE_DEMO.DEMO.OLD", "ALTER TABLE", {"objectName": W_FQN}),
        ),
        # A swap with this table.
        _history_row(
            days_ago=11.0,
            query_id="swap",
            ddl=_ddl("TABLE", "DATAPRUNE_DEMO.DEMO.OLD", "ALTER TABLE", {"swapTargetName": W_FQN}),
        ),
        # A CREATE whose clone source is this table (subject is the top).
        _history_row(
            days_ago=12.0,
            query_id="clone",
            ddl=_ddl("TABLE", "DATAPRUNE_DEMO.DEMO.NEW", "CREATE TABLE", {"objectName": W_FQN}),
        ),
        # A dict-shaped rename target.
        _history_row(
            days_ago=13.0,
            query_id="wrapped",
            ddl=_ddl(
                "TABLE", "DATAPRUNE_DEMO.DEMO.OLD", "ALTER TABLE", {"objectName": {"value": W_FQN}}
            ),
        ),
        _history_row(days_ago=14.0, query_id="other", ddl=_alter_entry("OTHER.S.W", column="B")),
    ]
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": rows}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_table_rows(path, W_META)
    assert len(fetched) == 4


def _container_history():
    """Container history across three databases plus unattributable rows."""
    rows = []
    qid = 0

    def add(ddl, days_ago=None):
        nonlocal qid
        qid += 1
        rows.append(
            _history_row(
                days_ago=10.0 if days_ago is None else days_ago, query_id=f"cr{qid}", ddl=ddl
            )
        )

    for db in ("DATAPRUNE_DEMO", "OTHERDB", "THIRDDB"):
        add(_ddl("SCHEMA", f"{db}.DEMO", "ALTER SCHEMA", {}))
        add(_ddl("DATABASE", db, "ALTER DATABASE", {}))
    # A rename into a scanned schema, seen through its target.
    add(_ddl("SCHEMA", "OTHERDB.OSCH", "ALTER SCHEMA", {"objectName": "DATAPRUNE_DEMO.DEMO"}))
    # Unattributable rows every scan keeps.
    add(_ddl("SCHEMA", "", "ALTER SCHEMA", {"objectName": "OTHERDB.OSCH"}))
    add(_ddl("SCHEMA", "DEMO", "ALTER SCHEMA", {}))
    add(_ddl("DATABASE", '"OTHERDB', "ALTER DATABASE", {}))
    add(_ddl("SCHEMA", "A.B.C.D", "ALTER SCHEMA", {}))
    add(_ddl("DATABASE", "OTHERDB", "ALTER DATABASE", {"objectName": 123}))
    # Server-filtered ops and other domains stay out on both sides.
    add(_ddl("SCHEMA", "DATAPRUNE_DEMO.DEMO", "GRANT", {}))
    add(_ddl("TABLE", W_FQN, "ALTER TABLE", {}))
    return rows


def test_container_read_narrowed_to_scanned_databases(monkeypatch, tmp_path):
    """Only scanned-database rows plus unattributable rows are fetched."""
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": _container_history()}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_container_rows(path, ("DATAPRUNE_DEMO",))
    # 2 scanned rows + the rename target + 5 unattributable rows.
    assert len(fetched) == 8


def test_container_read_unfiltered_without_scan_context(monkeypatch, tmp_path):
    """A direct call without databases reads every container row."""
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": _container_history()}
    path = _scenario_path(tmp_path, scenario, monkeypatch)
    fetched = _fetched_container_rows(path, ())
    # All 6 naming rows + the rename target + 5 unattributable rows.
    assert len(fetched) == 12


def test_container_cache_keyed_by_database_set(monkeypatch, tmp_path):
    """Each database set fetches once; repeats hit the cache.

    The database sets switch without a cache reset between them,
    so a single-slot cache would serve the first set's rows for
    the second set's tables.
    """
    scenario = {"tables": {W_KEY: _table_entry()}, "access_history": _container_history()}
    adapter, log_path = make_adapter(monkeypatch, tmp_path, scenario, W_FQN)

    def container_reads():
        log = Path(str(log_path)).read_text(encoding="utf-8")
        return log.count("IN ('SCHEMA', 'DATABASE')")

    meta = adapter._table_meta(W_FQN)
    adapter._scan_tables_canonical = (W_FQN,)
    first = adapter._container_rows(meta)
    assert container_reads() == 1
    assert adapter._container_rows(meta) is first
    assert container_reads() == 1
    adapter._scan_tables_canonical = (W_FQN, "OTHERDB.OSCH.T")
    second = adapter._container_rows(meta)
    assert container_reads() == 2
    assert second is not first
    assert adapter._container_rows(meta) is second
    assert container_reads() == 2
    # The first set's index is still cached under its own key.
    adapter._scan_tables_canonical = (W_FQN,)
    assert adapter._container_rows(meta) is first
    assert container_reads() == 2


def test_container_uncovered_table_reads_unfiltered(monkeypatch, tmp_path):
    """A consulted table outside the scan's set still sees its containers.

    The scan context lists only database A while the consulted table
    lives in B: the container read goes unfiltered, so B's container
    break still vetoes, exactly as the unfiltered read proves.
    """
    b_fqn = "OTHERDB.OSCH.T"
    b_key = "OTHERDB\x1fOSCH\x1fT"
    ddl = _ddl("SCHEMA", "OTHERDB.OSCH", "ALTER", {"objectName": "OTHERDB.NEWOSCH"})
    scenario = {
        "tables": {
            A_KEY: _table_entry(),
            b_key: _table_entry(last_ddl_days_ago=40),
        },
        "access_history": [
            _observed(b_fqn),
            _history_row(days_ago=10.0, query_id="brk", ddl=ddl),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, A_FQN)
    result = _checkpoint(adapter, b_fqn, 30)
    assert result.status == "ok"
    assert result.columns == set()
    assert set(result.unproven_reasons) == {"A", "B"}


def test_container_narrowing_keeps_proof_outcomes(monkeypatch, tmp_path):
    """A scanned-container break still vetoes through the narrowed read."""
    ddl = _ddl("SCHEMA", f"{W_DB}.{W_SCH}", "ALTER SCHEMA", {"swapTargetName": "OTHERDB.OSCH"})
    scenario = {
        "tables": {W_KEY: _table_entry(last_ddl_days_ago=40)},
        "access_history": [
            _history_row(
                days_ago=10.0,
                query_id="obs",
                base=[
                    {
                        "objectDomain": "TABLE",
                        "objectId": 7,
                        "objectName": W_FQN,
                        "columns": [{"columnName": "A"}, {"columnName": "B"}],
                    }
                ],
            ),
            _history_row(days_ago=10.0, query_id="brk", ddl=ddl),
        ],
    }
    adapter, _ = make_adapter(monkeypatch, tmp_path, scenario, W_FQN)
    result = _checkpoint(adapter, W_FQN, 30)
    assert result.status == "ok"
    assert result.columns == set()
    assert set(result.unproven_reasons) == {"A", "B"}

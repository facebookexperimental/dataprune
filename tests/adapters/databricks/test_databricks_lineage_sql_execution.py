# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The lineage SQL, executed in DuckDB over recorded-shaped rows.

The templates are transpiled with sqlglot (Databricks to DuckDB) and run
for real: a shortened retention, a dropped lower(), or a changed target
filter changes the result. Consumer targets and the recorded view
definition come from the fixtures; dates are relative (days ago) except
the recorded event and alteration instants, which assert the exact
epoch conversion. Timestamps are stored as ISO strings: sqlglot renders
unix_timestamp as EPOCH(STRPTIME(...)), which needs text input, and the
test converts the float epoch with int(), as the connector returns
BIGINT.
"""

import calendar

from databricks_canned import fixture_rows
from databricks_sql_harness import duckdb_connection, execute

from dataprune.adapters.databricks.statements import (
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
)

DEMO_FQN = "dataprune_demo.demo.wide_events"
BASE_FQN = "dataprune_demo.aux.wide_events_view_base"
CATALOG = "dataprune_demo"
RECORDED_EVENT = "2026-11-12 19:14:54"


def _scan_epoch(conn) -> int:
    """The engine's own now as whole seconds: seeds and bounds agree."""
    (epoch,) = conn.execute("SELECT extract(epoch FROM now())::BIGINT").fetchone()
    return epoch


RECORDED_ALTERED = "2026-11-12 19:14:53"


def _sql_str(value: str | None) -> str:
    if value is None:
        return "NULL"
    return "'" + value.replace("'", "''") + "'"


def _lineage_table(conn) -> None:
    conn.execute(
        "CREATE TABLE table_lineage (source_table_full_name VARCHAR, "
        "target_table_full_name VARCHAR, target_path VARCHAR, target_type VARCHAR, "
        "event_date DATE, target_table_catalog VARCHAR, event_time VARCHAR)"
    )


def _insert_table_lineage(conn, rows) -> None:
    values = ", ".join(
        f"({_sql_str(source)}, {_sql_str(target)}, {_sql_str(path)}, {_sql_str(type)}, "
        f"current_date - {days}, {_sql_str(catalog)}, {_sql_str(event_time)})"
        for source, target, path, type, days, catalog, event_time in rows
    )
    conn.execute(f"INSERT INTO table_lineage VALUES {values}")


def _l1_rows() -> list:
    rows = []
    for consumer, target_type in fixture_rows("lineage-targets-view.json"):
        rows.append((BASE_FQN, consumer, None, target_type, 1, None, None))
    rows.extend(
        [
            (BASE_FQN, "dataprune_demo.demo.old_100", None, "TABLE", 100, None, None),
            (BASE_FQN, "dataprune_demo.demo.old_390", None, "TABLE", 390, None, None),
            (BASE_FQN, "dataprune_demo.demo.old_400", None, "TABLE", 400, None, None),
            (BASE_FQN, None, None, None, 1, None, None),
            (BASE_FQN, "dataprune_demo.demo.named_but_typeless", None, None, 1, None, None),
            (
                "dataprune_demo.demo.other",
                "dataprune_demo.demo.other_target",
                None,
                "TABLE",
                1,
                None,
                None,
            ),
            (BASE_FQN, None, "/some/path", "PATH", 1, None, None),
            (BASE_FQN, "dataprune_demo.demo.both", "/some/path", "TABLE", 1, None, None),
            (BASE_FQN, "dataprune_demo.demo.dup", None, "TABLE", 1, None, None),
            (BASE_FQN, "dataprune_demo.demo.dup", None, "TABLE", 2, None, None),
            (
                "DATAPRUNE_DEMO.AUX.WIDE_EVENTS_VIEW_BASE",
                "dataprune_demo.demo.upper",
                None,
                "TABLE",
                1,
                None,
                None,
            ),
        ]
    )
    return rows


def test_lineage_consumers_sql_returns_recorded_and_old_targets():
    conn = duckdb_connection()
    _lineage_table(conn)
    _insert_table_lineage(conn, _l1_rows())
    consumers = {
        row[0]
        for row in execute(
            conn, LINEAGE_CONSUMERS_SQL, {"fqn": BASE_FQN, "scan_epoch": _scan_epoch(conn)}
        )
    }
    expected = {consumer for consumer, _ in fixture_rows("lineage-targets-view.json")}
    expected |= {
        "dataprune_demo.demo.old_100",
        "dataprune_demo.demo.old_390",
        "/some/path",
        "dataprune_demo.demo.both",
        "dataprune_demo.demo.dup",
        "dataprune_demo.demo.upper",
    }
    assert consumers == expected


def test_lineage_consumers_sql_empty_for_demo_table():
    conn = duckdb_connection()
    _lineage_table(conn)
    _insert_table_lineage(conn, _l1_rows())
    assert (
        execute(conn, LINEAGE_CONSUMERS_SQL, {"fqn": DEMO_FQN, "scan_epoch": _scan_epoch(conn)})
        == []
    )


def test_lineage_view_events_sql_retention_and_filters():
    conn = duckdb_connection()
    _lineage_table(conn)
    _insert_table_lineage(
        conn,
        [
            ("x", "dataprune_demo.aux.wide_events_view", None, "VIEW", 1, CATALOG, RECORDED_EVENT),
            ("x", "dataprune_demo.demo.v_old", None, "VIEW", 100, CATALOG, "2026-08-10 00:00:00"),
            ("x", "dataprune_demo.demo.v_400", None, "VIEW", 400, CATALOG, "2025-10-01 00:00:00"),
            ("x", "dataprune_demo.demo.v_table", None, "TABLE", 1, CATALOG, RECORDED_EVENT),
            (
                "x",
                "dataprune_demo.demo.v_other",
                None,
                "VIEW",
                1,
                "dataprune_other",
                RECORDED_EVENT,
            ),
            ("x", "DATAPRUNE_DEMO.DEMO.V_UPPER", None, "VIEW", 1, "DATAPRUNE_DEMO", RECORDED_EVENT),
        ],
    )
    events = {
        name: int(epoch)
        for name, epoch in execute(
            conn, LINEAGE_VIEW_EVENTS_SQL, {"cat": CATALOG, "scan_epoch": _scan_epoch(conn)}
        )
    }
    assert events == {
        "dataprune_demo.aux.wide_events_view": 1794510894,
        "dataprune_demo.demo.v_old": calendar.timegm((2026, 8, 10, 0, 0, 0, 0, 0, 0)),
        "dataprune_demo.demo.v_upper": 1794510894,
    }


def test_lineage_catalog_views_sql_lists_views():
    conn = duckdb_connection()
    conn.execute(
        "CREATE TABLE tables (table_catalog VARCHAR, table_schema VARCHAR, "
        "table_name VARCHAR, table_type VARCHAR, last_altered VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE views (table_catalog VARCHAR, table_schema VARCHAR, "
        "table_name VARCHAR, view_definition VARCHAR)"
    )
    definition = fixture_rows("lineage-views.json")[0][2]
    tables_rows = [
        (CATALOG, "aux", "wide_events_view", "VIEW", RECORDED_ALTERED),
        (CATALOG, "demo", "wide_events", "TABLE", RECORDED_ALTERED),
        (CATALOG, "information_schema", "sys_view", "VIEW", RECORDED_ALTERED),
        (CATALOG, "demo", "v_null", "VIEW", RECORDED_ALTERED),
        ("dataprune_other", "demo", "v_other", "VIEW", RECORDED_ALTERED),
    ]
    values = ", ".join(
        f"({_sql_str(c)}, {_sql_str(s)}, {_sql_str(n)}, {_sql_str(t)}, {_sql_str(a)})"
        for c, s, n, t, a in tables_rows
    )
    conn.execute(f"INSERT INTO tables VALUES {values}")
    conn.execute(
        "INSERT INTO views VALUES "
        f"({_sql_str(CATALOG)}, 'aux', 'wide_events_view', {_sql_str(definition)})"
    )
    got = {
        (schema, name, view_definition, int(altered_epoch))
        for schema, name, view_definition, altered_epoch in execute(
            conn, LINEAGE_CATALOG_VIEWS_SQL, {"cat": CATALOG}
        )
    }
    assert got == {
        ("aux", "wide_events_view", definition, 1794510893),
        ("demo", "v_null", None, 1794510893),
    }

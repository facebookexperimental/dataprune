# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The usage-count SQL, executed in DuckDB over recorded-shaped rows.

The templates are transpiled with sqlglot (Databricks to DuckDB) and run
for real: a dropped ``lower()``, a rewritten column-less predicate, or a
changed window bound changes the result. The raw rows are built from the
recorded aggregates (counts and column names are recorded; event ids are
synthetic), plus adversarial rows the query must exclude or catch.
"""

import sqlglot
from databricks_canned import fixture_rows
from databricks_sql_harness import duckdb_connection, execute
from sqlglot import exp

from dataprune.adapters.databricks.statements import USAGE_READ_EVENTS_SQL, USAGE_READS_SQL

DEMO_FQN = "dataprune_demo.demo.wide_events"
WINDOW_DAYS = 7


def _scan_epoch(conn) -> int:
    """The engine's own now as whole seconds: seeds and bounds agree."""
    (epoch,) = conn.execute("SELECT extract(epoch FROM now())::BIGINT").fetchone()
    return epoch


def _lineage_tables(conn) -> None:
    conn.execute(
        "CREATE TABLE column_lineage (source_table_full_name VARCHAR, "
        "source_column_name VARCHAR, event_id VARCHAR, event_time TIMESTAMP, "
        "event_date DATE)"
    )
    conn.execute(
        "CREATE TABLE table_lineage (source_table_full_name VARCHAR, event_id VARCHAR, "
        "event_time TIMESTAMP, event_date DATE, target_type VARCHAR)"
    )


def _column_values(rows: list[tuple[str, str, str, int]]) -> str:
    """Raw column-lineage VALUES: (table, column, event, days_ago)."""
    return ", ".join(
        f"('{table}', '{column}', '{event}', now() - INTERVAL {days} DAY, current_date - {days})"
        for table, column, event, days in rows
    )


def _table_values(rows: list[tuple[str, bool, int]]) -> str:
    """Raw table-lineage VALUES: (event, has_target, days_ago)."""
    values = []
    for event, target, days in rows:
        target_sql = "'TABLE'" if target else "NULL"
        values.append(
            f"('{DEMO_FQN}', '{event}', now() - INTERVAL {days} DAY, "
            f"current_date - {days}, {target_sql})"
        )
    return ", ".join(values)


def _demo_column_rows() -> list[tuple[str, str, str, int]]:
    """Raw rows reproducing the recorded demo aggregates."""
    rows: list[tuple[str, str, str, int]] = []
    for column, count in fixture_rows("reads-per-column.json"):
        for i in range(count):
            rows.append((DEMO_FQN, column, f"demo-{column}-{i}", 1))
    # Adversarial rows: out-of-window, another table, an uppercase table
    # (lower() must catch it), and an uppercase spelling (a separate group:
    # the SQL does not casefold, the adapter sums).
    rows.extend(
        [
            (DEMO_FQN, "region", "old", 40),
            ("dataprune_demo.demo.other", "region", "other-1", 1),
            ("DATAPRUNE_DEMO.DEMO.WIDE_EVENTS", "upper_probe", "upper-1", 1),
            (DEMO_FQN, "ORDER_TOTAL", "upper-spell-1", 1),
        ]
    )
    return rows


def test_reads_sql_reproduces_recorded_counts():
    conn = duckdb_connection()
    _lineage_tables(conn)
    conn.execute(f"INSERT INTO column_lineage VALUES {_column_values(_demo_column_rows())}")
    counts = dict(
        execute(
            conn,
            USAGE_READS_SQL,
            {"days": WINDOW_DAYS, "fqn": DEMO_FQN, "scan_epoch": _scan_epoch(conn)},
        )
    )
    for column, count in fixture_rows("reads-per-column.json"):
        assert counts[column] == count
    assert counts["upper_probe"] == 1
    assert counts["ORDER_TOTAL"] == 1
    assert counts["order_total"] == 8
    assert len(counts) == 14


def test_reads_sql_window_bounds():
    """The usage query's date filters admit the window edge, nothing past it.

    The partition bound is :days + 1 (8 days back, inclusive) and the
    event-time bound is :days (7 days back). A 6-day row counts under
    both; an 8-day row is past the event-time bound; a row dated 8 days
    back but stamped 1 day ago counts, pinning the partition bound's
    inclusivity. Narrowing either bound drops a counted row.
    """
    conn = duckdb_connection()
    _lineage_tables(conn)
    rows = [
        (DEMO_FQN, "region", "edge-6d", 6),
        (DEMO_FQN, "region", "edge-8d", 8),
    ]
    # One transaction, so its timestamp pins now() and current_date
    # for the seeds and the query alike: on separate reads, a midnight
    # between them would date the edge row 9 days back and drop it.
    conn.execute("BEGIN TRANSACTION")
    conn.execute(f"INSERT INTO column_lineage VALUES {_column_values(rows)}")
    conn.execute(
        "INSERT INTO column_lineage VALUES "
        f"('{DEMO_FQN}', 'region', 'edge-date-bound', now() - INTERVAL 1 DAY, current_date - 8)"
    )
    counts = dict(
        execute(
            conn,
            USAGE_READS_SQL,
            {"days": WINDOW_DAYS, "fqn": DEMO_FQN, "scan_epoch": _scan_epoch(conn)},
        )
    )
    conn.execute("COMMIT")
    assert counts == {"region": 2}


def _run_read_events(
    table_rows: list[tuple[str, bool, int]], column_events: list[str]
) -> tuple[int, int]:
    conn = duckdb_connection()
    _lineage_tables(conn)
    if table_rows:
        conn.execute(f"INSERT INTO table_lineage VALUES {_table_values(table_rows)}")
    if column_events:
        values = _column_values([(DEMO_FQN, "region", event, 1) for event in column_events])
        conn.execute(f"INSERT INTO column_lineage VALUES {values}")
    (row,) = execute(
        conn,
        USAGE_READ_EVENTS_SQL,
        {"days": WINDOW_DAYS, "fqn": DEMO_FQN, "scan_epoch": _scan_epoch(conn)},
    )
    # DuckDB's count_if returns NULL over zero rows; Spark returns 0. The
    # predicate is what is under test, so the harness normalizes the empty case.
    return (row[0], row[1] if row[1] is not None else 0)


def test_read_events_sql_counts_demo_events():
    assert _run_read_events(
        [(f"e{i}", False, 1) for i in range(8)], [f"e{i}" for i in range(8)]
    ) == (
        8,
        0,
    )


def test_read_events_sql_ignores_target_events_without_columns():
    assert _run_read_events([(f"clone-{i}", True, 1) for i in range(3)], []) == (3, 0)


def test_read_events_sql_counts_column_less_reads():
    assert _run_read_events([("lonely", False, 1)], []) == (1, 1)


def test_read_events_sql_empty_tables():
    assert _run_read_events([], []) == (0, 0)


def test_read_events_sql_mixed_events():
    # Only the no-target event without column rows is column-less: the
    # target event without column rows must NOT count.
    assert _run_read_events(
        [("a", False, 1), ("b", True, 1), ("c", False, 1), ("d", True, 1)],
        ["a", "d"],
    ) == (4, 1)


def test_read_events_sql_respects_window():
    assert _run_read_events([("old", False, 40)], []) == (0, 0)


def test_reads_sql_has_lower_table_match_and_distinct_counts():
    parsed = sqlglot.parse_one(USAGE_READS_SQL, read="databricks")
    lowers = [
        node for node in parsed.find_all(exp.Lower) if node.this.name == "source_table_full_name"
    ]
    assert lowers
    assert [node for node in parsed.find_all(exp.Count) if isinstance(node.this, exp.Distinct)]
    assert any(
        node.this.name == "event_time"
        for node in parsed.find_all(exp.GTE)
        if isinstance(node.this, exp.Column)
    )


def test_read_events_sql_has_column_less_predicate_and_window():
    parsed = sqlglot.parse_one(USAGE_READ_EVENTS_SQL, read="databricks")
    lowers = [
        node for node in parsed.find_all(exp.Lower) if node.this.name == "source_table_full_name"
    ]
    assert lowers
    assert list(parsed.find_all(exp.Is))
    assert list(parsed.find_all(exp.Not))
    assert any(
        node.this.name == "event_time"
        for node in parsed.find_all(exp.GTE)
        if isinstance(node.this, exp.Column)
    )

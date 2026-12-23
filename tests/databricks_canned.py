# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Canned-cursor helpers for the Databricks adapter tests.

No network, no browser, no Databricks packages: the adapter talks only to
these fakes through ``connection_factory``.

Recorded rows live in ``tests/fixtures/databricks_live/`` (see
PROVENANCE.md there); ``load_fixture`` / ``fixture_rows`` decode them to
the connector's Python types. The small synthetic defaults below keep the
recorded shapes (0-based ordinals) with placeholder names; tests that need
recorded values use fixtures. The adapter parses defensively so an
unexpected shape fails closed. Keep every row here in the documented
inventory column order.
"""

from __future__ import annotations

import calendar
import datetime as _dt
import json
import re
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from helpers import TESTS_DIR

from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.databricks.statements import (
    COLUMNS_SQL,
    COVERAGE_SQL,
    IDENTITY_SQL,
    LINEAGE_CATALOG_VIEWS_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
    RECENCY_SQL,
    SHARE_MEMBERSHIP_SQL,
    TABLE_META_SQL,
    USAGE_READ_EVENTS_SQL,
    USAGE_READS_SQL,
    USE_SHARE_PROOF_SQL,
    WAREHOUSE_CLOCK_SQL,
)
from dataprune.core import clock as _product_clock

FIXTURES_DIR = TESTS_DIR / "fixtures" / "databricks_live"

_SET_TIMEOUT_RE = re.compile(r"^SET\s+STATEMENT_TIMEOUT\s*=\s*\d+$", re.IGNORECASE)
IDENTITY_ROW = ("scan-principal", "main", "demo")

# Recorded-shaped inventory row: (table_type, data_source_format)
MANAGED_DELTA_ROW = ("MANAGED", "DELTA")

# Recorded-shaped placeholder inventory rows:
# (column_name, full_data_type, ordinal_position, partition_index)
DEFAULT_COLUMNS = [
    ("user_id", "BIGINT", 0, None),
    ("event_name", "STRING", 1, None),
    ("Mixed_Case", "STRING", 2, None),
]

# Gate defaults live after the loader: they are recorded fixture rows.


def _decode_cell(value: Any, connector_type: str, *, fixture: str, column: str) -> Any:
    """One fixture cell as the connector returns it, by connector type."""
    if value is None:
        return None
    if connector_type in ("string", "map", "struct", "array"):
        if not isinstance(value, str):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} expects a string for "
                f"{connector_type}, got {value!r}."
            )
        return value
    if connector_type in ("int", "bigint"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} expects an integer for "
                f"{connector_type}, got {value!r}."
            )
        return value
    if connector_type == "boolean":
        if not isinstance(value, bool):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} expects a boolean, got {value!r}."
            )
        return value
    if connector_type in ("double", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} expects a number for "
                f"{connector_type}, got {value!r}."
            )
        return float(value)
    if connector_type == "decimal":
        if not isinstance(value, str):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} expects a decimal string, got {value!r}."
            )
        try:
            return Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} holds an unparsable decimal {value!r}."
            ) from exc
    if connector_type in ("timestamp", "date"):
        if not isinstance(value, str):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} expects a timestamp string, got {value!r}."
            )
        if value.endswith("Z"):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} holds an offset timestamp {value!r}; "
                "the connector returns naive timestamps."
            )
        try:
            parsed = _dt.datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} holds an unparsable recorded_at {value!r}."
            ) from exc
        if parsed.tzinfo is not None:
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} holds an offset timestamp {value!r}; "
                "the connector returns naive timestamps."
            )
        return parsed.date() if connector_type == "date" else parsed
    if connector_type == "binary":
        if not isinstance(value, str) or not value.startswith("0x"):
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} expects a 0x-prefixed hex "
                f"string for binary, got {value!r}."
            )
        try:
            return bytes.fromhex(value[2:])
        except ValueError as exc:
            raise ValueError(
                f"Fixture {fixture!r}: column {column!r} holds unparsable hex {value!r}."
            ) from exc
    raise ValueError(
        f"Fixture {fixture!r}: unknown connector type {connector_type!r} for column {column!r}."
    )


def load_fixture_file(path: str | Path) -> dict[str, Any]:
    """One fixture file, validated: probe, run, SQL, columns, types, rows."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Fixture {path}: unreadable ({exc}).") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Fixture {path}: expected a JSON object.")
    for key in ("probe", "run_utc", "sql", "columns", "types", "rows"):
        if key not in raw:
            raise ValueError(f"Fixture {path}: missing key {key!r}.")
    if len(raw["columns"]) != len(raw["types"]):
        raise ValueError(
            f"Fixture {path}: {len(raw['columns'])} columns but {len(raw['types'])} types."
        )
    if not isinstance(raw["rows"], list):
        raise ValueError(f"Fixture {path}: rows must be a list.")
    return raw


def load_fixture(name: str) -> dict[str, Any]:
    """A fixture by file name, from the recorded-shapes directory."""
    return load_fixture_file(FIXTURES_DIR / name)


def fixture_rows(name: str) -> list[tuple[Any, ...]]:
    """A fixture's rows decoded to the connector's Python types."""
    return fixture_rows_from_file(FIXTURES_DIR / name, name=name)


def fixture_rows_from_file(path: str | Path, *, name: str | None = None) -> list[tuple[Any, ...]]:
    """A fixture file's rows decoded to the connector's Python types."""
    fixture = load_fixture_file(path)
    name = name or Path(path).name
    decoded: list[tuple[Any, ...]] = []
    for row in fixture["rows"]:
        if not isinstance(row, list) or len(row) != len(fixture["columns"]):
            raise ValueError(
                f"Fixture {name!r}: row {row!r} does not match {len(fixture['columns'])} columns."
            )
        decoded.append(
            tuple(
                _decode_cell(cell, connector_type, fixture=name, column=column)
                for cell, connector_type, column in zip(row, fixture["types"], fixture["columns"])
            )
        )
    return decoded


# Recorded gate rows: (covered, first_event, window_start) for the
# coverage query, a USE SHARE proof count, and share-membership rows.
# Coverage predates the window by default. Recorded count rows: per-column
# reads and one (read_events, column_less_reads) pair.
DEFAULT_COVERAGE = fixture_rows("coverage-covered.json")[0]
DEFAULT_SHARE_PROOF = fixture_rows("share-proof.json")[0][0]
DEFAULT_SHARE_ROWS: list[tuple[Any, ...]] = fixture_rows("share-membership-none.json")
DEFAULT_READS: list[tuple[Any, ...]] = fixture_rows("reads-per-column.json")
DEFAULT_READ_EVENTS = fixture_rows("read-events.json")[0]
DEFAULT_LINEAGE_TARGETS: list[tuple[Any, ...]] = fixture_rows("lineage-targets-empty.json")
DEFAULT_LINEAGE_VIEWS: list[tuple[Any, ...]] = fixture_rows("lineage-views.json")
DEFAULT_LINEAGE_VIEW_EVENTS: list[tuple[Any, ...]] = fixture_rows("lineage-view-events.json")


class CannedCursor:
    """A DBAPI-shaped cursor answering from a handler keyed by SQL."""

    def __init__(self, handler: Callable[[str, dict[str, Any]], list[tuple[Any, ...]]], log: list):
        self._handler = handler
        self._log = log
        self._rows: list[tuple[Any, ...]] = []
        self.description = [("col",)]
        self.closed = False

    def execute(self, sql: str, params: Any = None) -> None:
        self._log.append((sql, dict(params) if isinstance(params, dict) else params))
        self._rows = self._handler(sql, dict(params) if isinstance(params, dict) else {})
        self.description = [("col",)] * (len(self._rows[0]) if self._rows else 1)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def close(self) -> None:
        self.closed = True


class CannedConnection:
    """A DBAPI-shaped connection handing out canned cursors."""

    def __init__(self, handler: Callable[[str, dict[str, Any]], list[tuple[Any, ...]]]):
        self.executed: list = []
        self._handler = handler
        self.closed = False

    def cursor(self) -> CannedCursor:
        return CannedCursor(self._handler, self.executed)

    def close(self) -> None:
        self.closed = True


def inventory_handler(
    *,
    table_row: tuple[Any, ...] | None = MANAGED_DELTA_ROW,
    table_rows: list[tuple[Any, ...]] | None = None,
    columns: list[tuple[Any, ...]] | None = None,
    coverage: tuple[Any, ...] | None = DEFAULT_COVERAGE,
    share_proof: Any = DEFAULT_SHARE_PROOF,
    share_rows: list[tuple[Any, ...]] | None = None,
    reads: list[tuple[Any, ...]] | None = None,
    read_events: tuple[Any, ...] | None = DEFAULT_READ_EVENTS,
    lineage_targets: list[tuple[Any, ...]] | None = None,
    lineage_views: list[tuple[Any, ...]] | None = None,
    lineage_view_events: list[tuple[Any, ...]] | None = None,
    on_sql: Callable[[str, dict[str, Any]], list[tuple[Any, ...]] | None] | None = None,
    fail_on: str | None = None,
    fail_with: Exception | None = None,
    server_now: _dt.datetime | None = None,
    server_skew: _dt.timedelta | None = None,
    coverage_first_event: _dt.datetime | None = None,
    recency_stamps: dict[str, Any] | None = None,
) -> Callable[[str, dict[str, Any]], list[tuple[Any, ...]]]:
    """Answer known statements by exact template match.

    ``coverage=None`` answers the coverage query with zero rows and
    ``share_proof=None`` answers the share-proof query with zero rows
    (both malformed: the aggregate queries always return exactly one
    row). ``read_events=None`` answers the read-events query with zero
    rows (also malformed). The lineage queries default to the recorded
    fixtures: no targets, the recorded catalog views, and the recorded
    view events. A statement the handler does not know raises ValueError
    instead of silently answering []: a test must provide rows for
    every query its code runs (via ``on_sql`` or the row parameters).
    ``fail_on`` names a SQL substring whose execution raises ``fail_with``
    (used for timeout/permission failure tests). The warehouse clock
    query answers with the fake server time: ``server_now`` when set,
    else the product clock binding plus ``server_skew``. When the
    product binds ``scan_epoch``, the evaluated answers (coverage
    with ``coverage_first_event``, recency with ``recency_stamps``)
    judge against the bound instant; otherwise they judge against
    the fake server time, as the server clock would. Stamps are
    naive UTC wall times, as the connector returns them.
    """
    column_rows = DEFAULT_COLUMNS if columns is None else columns
    targets = DEFAULT_LINEAGE_TARGETS if lineage_targets is None else lineage_targets
    views = DEFAULT_LINEAGE_VIEWS if lineage_views is None else lineage_views
    view_events = (
        DEFAULT_LINEAGE_VIEW_EVENTS if lineage_view_events is None else lineage_view_events
    )

    def _server_epoch_and_now() -> tuple[int, _dt.datetime]:
        now = server_now
        if now is None:
            now = _product_clock.datetime.now(_dt.UTC)
            if server_skew is not None:
                now = now + server_skew
        if now.tzinfo is None:
            now = now.replace(tzinfo=_dt.UTC)
        return calendar.timegm(now.utctimetuple()), now

    def _reference_epoch(params: dict[str, Any]) -> int:
        bound = params.get("scan_epoch")
        if isinstance(bound, bool) or not isinstance(bound, int):
            return _server_epoch_and_now()[0]
        return bound

    def handle(sql: str, params: dict[str, Any]) -> list[tuple[Any, ...]]:
        if fail_on and fail_on in sql:
            raise fail_with or RuntimeError("canned failure")
        if on_sql is not None:
            override = on_sql(sql, params)
            if override is not None:
                return override
        if _SET_TIMEOUT_RE.match(sql.strip()):
            return []
        if sql == IDENTITY_SQL:
            return [IDENTITY_ROW]
        if sql == WAREHOUSE_CLOCK_SQL:
            epoch, now = _server_epoch_and_now()
            return [(epoch * 1_000_000 + now.microsecond,)]
        if sql == TABLE_META_SQL:
            if table_rows is not None:
                return list(table_rows)
            return [table_row] if table_row is not None else []
        if sql == COLUMNS_SQL:
            return list(column_rows)
        if sql == COVERAGE_SQL:
            if coverage_first_event is not None:
                ref = _reference_epoch(params)
                days = params.get("days", 0)
                window_start = _dt.datetime.fromtimestamp(ref - days * 86400, tz=_dt.UTC).replace(
                    tzinfo=None
                )
                return [
                    (
                        coverage_first_event <= window_start,
                        coverage_first_event,
                        window_start,
                    )
                ]
            return [coverage] if coverage is not None else []
        if sql == USE_SHARE_PROOF_SQL:
            return [(share_proof,)] if share_proof is not None else []
        if sql == SHARE_MEMBERSHIP_SQL:
            return list(share_rows if share_rows is not None else DEFAULT_SHARE_ROWS)
        if sql == USAGE_READS_SQL:
            return list(reads if reads is not None else DEFAULT_READS)
        if sql == USAGE_READ_EVENTS_SQL:
            return [read_events] if read_events is not None else []
        if sql == RECENCY_SQL and recency_stamps is not None:
            ref = _reference_epoch(params)

            def _age(stamp: _dt.datetime) -> int:
                naive = stamp.replace(tzinfo=None) if stamp.tzinfo is not None else stamp
                return ref - calendar.timegm(naive.timetuple())

            created = recency_stamps["t_created"]
            altered = recency_stamps["t_altered"]
            s_created = recency_stamps["s_created"]
            s_altered = recency_stamps["s_altered"]
            c_created = recency_stamps["c_created"]
            c_altered = recency_stamps["c_altered"]
            return [
                (
                    recency_stamps.get("table_type", "MANAGED"),
                    _age(created),
                    _age(altered),
                    _age(created) - _age(altered),
                    _age(s_altered),
                    _age(s_created) - _age(s_altered),
                    _age(c_altered),
                    _age(c_created) - _age(c_altered),
                    created,
                    altered,
                )
            ]
        if sql == LINEAGE_CONSUMERS_SQL:
            return list(targets)
        if sql == LINEAGE_CATALOG_VIEWS_SQL:
            return list(views)
        if sql == LINEAGE_VIEW_EVENTS_SQL:
            return list(view_events)
        raise ValueError(f"Unhandled statement (no canned rows): {sql!r}")

    return handle


def make_adapter(
    handler: Callable[[str, dict[str, Any]], list[tuple[Any, ...]]] | None = None,
    *,
    table_name: str = "",
    statement_timeout: int | None = 300,
    **overrides: Any,
) -> tuple[DatabricksAdapter, CannedConnection]:
    """Adapter over a canned connection, plus the connection for assertions."""
    connection = CannedConnection(handler or inventory_handler())
    adapter = DatabricksAdapter(
        table_name=table_name,
        connection_factory=lambda: connection,
        server_hostname="example.cloud.databricks.com",
        http_path="/sql/1.0/warehouses/abc123",
        auth_mode="pat",
        statement_timeout=statement_timeout,
        **overrides,
    )
    return adapter, connection


def executed_sql(connection: CannedConnection) -> list[str]:
    return [sql for sql, _params in connection.executed]

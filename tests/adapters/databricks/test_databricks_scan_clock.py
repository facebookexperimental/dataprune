# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One clock per scan for Databricks: a bound instant, checked on the warehouse.

The scan freezes one instant; every statement binds it as ``scan_epoch``
instead of reading the server clock, so recency ages are relative to
it. The first warehouse read checks the server clock against the
client bracket and refuses past the skew tolerance. The fake server
follows the product clock binding, so stepping the client steps the
server: on a base without the binds, the server decides and stepped
verdicts move; with the binds, verdicts equal the pinned scan.
"""

from __future__ import annotations

import calendar
import threading
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from databricks_canned import (
    CannedConnection,
    inventory_handler,
    make_adapter,
)
from databricks_sql_harness import duckdb_connection, execute

from dataprune.adapters.databricks import DatabricksAdapter, DatabricksAdapterError
from dataprune.adapters.databricks.statements import (
    COVERAGE_SQL,
    LINEAGE_CONSUMERS_SQL,
    LINEAGE_VIEW_EVENTS_SQL,
    RECENCY_SQL,
    USAGE_READ_EVENTS_SQL,
    USAGE_READS_SQL,
)
from dataprune.adapters.protocols import ScanContext
from dataprune.core.adapter_values import checkpoint
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import Verdict
from dataprune.core.pipeline import DataPrunePipeline

TABLE = "main.demo.wide_events"
OTHER_TABLE = "main.demo.other_events"
TABLES = (TABLE, OTHER_TABLE)
CLOCK_TOKEN = "unix_micros"

_ADAPTERS: list[DatabricksAdapter] = []


def _context(now: datetime) -> ScanContext:
    return ScanContext(
        tables=TABLES,
        usage_window_days=7,
        min_age_days=30,
        lineage_enabled=True,
        now=now,
        today=now.astimezone().date(),
    )


def _stamps(created: datetime) -> dict:
    """Recency stamps for a never-altered table created at ``created``.

    Schema and catalog altered a century ago with zero gaps, so only
    the table's own age can refuse. Naive UTC, as the connector
    returns them.
    """
    naive = created.replace(tzinfo=None) if created.tzinfo is not None else created
    ancient = naive - timedelta(days=3650)
    return {
        "t_created": naive,
        "t_altered": naive,
        "s_created": ancient,
        "s_altered": ancient,
        "c_created": ancient,
        "c_altered": ancient,
    }


def _clock_reads(connection: CannedConnection) -> int:
    return sum(CLOCK_TOKEN in sql for sql, _ in connection.executed)


class _SteppingClock:
    """A test clock starting at ``start``, advanced explicitly.

    Rebinds ``datetime``/``date`` in the modules the scan reads the
    clock through (core clock, Databricks connection), like the
    pinned-clock fixtures do. Construction still yields exact real
    values, and isinstance checks delegate to the real types, so
    only ``now()``/``today()`` observe the stepped time.
    """

    def __init__(self, monkeypatch, start: datetime) -> None:
        import dataprune.adapters.databricks.connection as connection_mod
        import dataprune.core.clock as clock_mod

        self.current = start
        state = self

        class _SteppingMeta(type):
            def __instancecheck__(cls, instance):
                return isinstance(instance, cls._real)

            def __subclasscheck__(cls, subclass):
                return issubclass(subclass, cls._real)

        class _SteppingDate(date, metaclass=_SteppingMeta):
            _real = date

            def __new__(cls, *args, **kwargs):
                return date(*args, **kwargs)

            @classmethod
            def today(cls):
                return state.current.astimezone().date()

        class _SteppingDatetime(datetime, metaclass=_SteppingMeta):
            _real = datetime

            def __new__(cls, *args, **kwargs):
                return datetime(*args, **kwargs)

            @classmethod
            def now(cls, tz=None):
                if tz is None:
                    return state.current.replace(tzinfo=None)
                return state.current.astimezone(tz)

        for module in (clock_mod, connection_mod):
            if hasattr(module, "datetime"):
                monkeypatch.setattr(module, "datetime", _SteppingDatetime)
            if hasattr(module, "date"):
                monkeypatch.setattr(module, "date", _SteppingDate)

    def advance(self, step: timedelta) -> None:
        self.current = self.current + step


def _start_of_night() -> datetime:
    """23:59:59 local tonight, derived from the live clock."""
    return datetime.now().astimezone().replace(hour=23, minute=59, second=59, microsecond=0)


def _pipeline(adapter: DatabricksAdapter, min_age_days: int) -> DataPrunePipeline:
    config = DataPruneConfig(table=TABLE, adapter={"type": "databricks"})
    config.lineage_guard.enabled = True
    config.recency_guard.min_age_days = min_age_days
    config.circuit_breaker.enabled = False
    return DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        config=config,
    )


def _freeze_clocks(monkeypatch, fixed: datetime) -> None:
    """Pin the client and fake-server clock reads at ``fixed``."""
    import dataprune.adapters.databricks.connection as connection_mod
    import dataprune.core.clock as clock_mod

    class _FrozenMeta(type):
        def __instancecheck__(cls, instance):
            return isinstance(instance, datetime)

        def __subclasscheck__(cls, subclass):
            return issubclass(subclass, datetime)

    class _Frozen(datetime, metaclass=_FrozenMeta):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return fixed.replace(tzinfo=None)
            return fixed.astimezone(tz)

    for module in (connection_mod, clock_mod):
        if hasattr(module, "datetime"):
            monkeypatch.setattr(module, "datetime", _Frozen)


def _scenario(monkeypatch, *, stepped: bool, start: datetime):
    """One two-table scan; the server steps past midnight between tables when asked."""
    stepper = _SteppingClock(monkeypatch, start)
    clock = ScanClock.capture()
    naive = start.astimezone(UTC).replace(tzinfo=None)
    handler = inventory_handler(
        reads=[],
        recency_stamps=_stamps(naive - timedelta(days=29)),
        lineage_targets=[],
        lineage_views=[],
        lineage_view_events=[],
    )
    adapter, connection = make_adapter(handler)
    _ADAPTERS.append(adapter)
    adapter.set_scan_context(_context(clock.now))
    pipeline = _pipeline(adapter, 30)
    verdicts: dict[str, dict[str, str]] = {}
    recency: dict[str, Any] = {}
    for table in TABLES:
        if stepped and table != TABLES[0]:
            stepper.advance(timedelta(days=2, seconds=2))
        result = pipeline.run(table, clock=clock)
        verdicts[table] = {card.column.name: card.verdict.name for card in result.evidence_cards}
        recency[table] = checkpoint(
            adapter.get_recency_checkpoint_columns(table, 30), "databricks", table
        )
    return verdicts, connection, clock, recency


def test_scan_crossing_midnight_matches_the_pinned_scan(monkeypatch) -> None:
    """A server step past midnight and the 29/30-day line moves no verdict.

    The tables were created 29 days before the scan start: under the
    bound instant both tables' recency refuses as too recent. On a
    base without the binds, the fake's server clock decides, and the
    second table proves old.
    """
    start = _start_of_night()
    stepped, stepped_connection, clock, stepped_recency = _scenario(
        monkeypatch, stepped=True, start=start
    )
    pinned, _, _, pinned_recency = _scenario(monkeypatch, stepped=False, start=start)
    assert stepped == pinned
    # Both tables refused as too recent: evaluated, not failed closed.
    for table in TABLES:
        for recency in (stepped_recency[table], pinned_recency[table]):
            assert recency.status == "ok"
            assert recency.columns == set()
            assert recency.unproven_reasons
            assert all(
                reason.startswith("too recent: ") for reason in recency.unproven_reasons.values()
            )
    assert set(stepped[OTHER_TABLE].values()) == {Verdict.KEEP.name}
    # Every bound statement carried the frozen start, not the stepped time.
    epochs = {
        params["scan_epoch"]
        for _, params in stepped_connection.executed
        if params and "scan_epoch" in params
    }
    assert epochs == {int(start.timestamp())}
    assert int(clock.now.timestamp()) == int(start.timestamp())


def test_every_statement_binds_the_scan_start(monkeypatch) -> None:
    """Usage, recency, lineage and coverage all bind the context instant."""
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    epoch = calendar.timegm(fixed.utctimetuple())
    adapter, connection = make_adapter(
        inventory_handler(
            lineage_views=[("demo", "v1", "", 1000)],
            lineage_view_events=[],
        )
    )
    _ADAPTERS.append(adapter)
    adapter.set_scan_context(_context(fixed))
    adapter.get_column_usage(TABLE, 7)
    adapter.get_recency_checkpoint_columns(TABLE, 90)
    adapter.get_downstream_consumers(TABLE, "user_id")
    by_sql = {sql: params for sql, params in connection.executed}
    for sql in (
        USAGE_READS_SQL,
        USAGE_READ_EVENTS_SQL,
        RECENCY_SQL,
        COVERAGE_SQL,
        LINEAGE_CONSUMERS_SQL,
        LINEAGE_VIEW_EVENTS_SQL,
    ):
        assert by_sql[sql]["scan_epoch"] == epoch
    assert _clock_reads(connection) == 1


def test_templates_read_no_server_clock_but_the_check() -> None:
    """Every server-clock call is gone except the one clock statement."""
    import dataprune.adapters.databricks.statements as statements

    for name in dir(statements):
        if name in ("WAREHOUSE_CLOCK_SQL", "ALLOWED_STATEMENTS"):
            continue
        if not name.isupper() or name.startswith("_"):
            continue
        value = getattr(statements, name)
        if isinstance(value, str):
            assert "current_timestamp()" not in value, name
            assert "current_date()" not in value, name
            assert "now(" not in value, name
        elif isinstance(value, tuple) and all(isinstance(item, str) for item in value):
            for item in value:
                assert "current_timestamp()" not in item, name
                assert "current_date()" not in item, name
                assert "now(" not in item, name


def _checked_adapter(monkeypatch, *, skew: timedelta | None, **kwargs):
    """An adapter whose fake server runs ``skew`` off the frozen client."""
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    _freeze_clocks(monkeypatch, fixed)
    handler = inventory_handler(server_skew=skew, **kwargs)
    adapter, connection = make_adapter(handler)
    _ADAPTERS.append(adapter)
    adapter.set_scan_context(_context(fixed))
    return adapter, connection


@pytest.mark.parametrize(
    "skew",
    [
        timedelta(0),
        timedelta(minutes=14, seconds=59),
        timedelta(minutes=-14, seconds=-59),
        timedelta(minutes=15),
        timedelta(minutes=-15),
    ],
)
def test_tolerated_skew_reads(monkeypatch, skew) -> None:
    """Inside ±15:00 the first read runs and answers."""
    adapter, connection = _checked_adapter(monkeypatch, skew=skew)
    assert isinstance(adapter.get_column_usage(TABLE, 7), list)
    assert _clock_reads(connection) == 1


@pytest.mark.parametrize(
    ("skew", "reading"),
    [
        (timedelta(minutes=15, seconds=1), "more than 15 min ahead"),
        (timedelta(minutes=-15, seconds=-1), "more than 15 min behind"),
        (timedelta(hours=2), "120 min ahead"),
        (timedelta(hours=-2), "120 min behind"),
    ],
)
def test_skew_past_tolerance_refuses_without_executing(monkeypatch, skew, reading) -> None:
    """Past ±15:00 the refusal names the amount, and only the clock ran."""
    adapter, connection = _checked_adapter(monkeypatch, skew=skew)
    with pytest.raises(DatabricksAdapterError, match=reading):
        adapter.get_column_usage(TABLE, 7)
    assert [sql for sql, _ in connection.executed if CLOCK_TOKEN not in sql] == [
        "SET STATEMENT_TIMEOUT = 300",
        "SELECT current_user(), current_catalog(), current_schema()",
    ]
    assert _clock_reads(connection) == 1


def test_skew_just_past_tolerance_reads_more_than_15_min(monkeypatch) -> None:
    """A refusal just past the line says "more than 15 min", not "15m 00s"."""
    adapter, _ = _checked_adapter(monkeypatch, skew=timedelta(minutes=15, seconds=1))
    with pytest.raises(DatabricksAdapterError, match="more than 15 min") as excinfo:
        adapter.get_column_usage(TABLE, 7)
    # The refusal names both instants: the warehouse's and this machine's.
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    assert (fixed + timedelta(minutes=15, seconds=1)).isoformat() in str(excinfo.value)
    assert fixed.isoformat() in str(excinfo.value)


def test_direct_call_refuses_before_any_read(monkeypatch) -> None:
    """The check also guards direct calls with no scan context."""
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    _freeze_clocks(monkeypatch, fixed)
    handler = inventory_handler(server_skew=timedelta(hours=1))
    adapter, connection = make_adapter(handler)
    _ADAPTERS.append(adapter)
    with pytest.raises(DatabricksAdapterError, match="60 min ahead"):
        adapter.get_all_columns(TABLE)
    assert _clock_reads(connection) == 1


def test_unparseable_clock_micros_refuse(monkeypatch) -> None:
    """A clock answer outside the documented shape refuses the scan."""
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    _freeze_clocks(monkeypatch, fixed)
    handler = inventory_handler(
        on_sql=lambda sql, params: [("not-micros",)] if CLOCK_TOKEN in sql else None,
    )
    adapter, _ = make_adapter(handler)
    _ADAPTERS.append(adapter)
    adapter.set_scan_context(_context(fixed))
    with pytest.raises(DatabricksAdapterError, match="could not be read") as excinfo:
        adapter.get_column_usage(TABLE, 7)
    assert str(excinfo.value).startswith("The Databricks clock could not be read")


def test_clock_read_failure_is_not_sticky(monkeypatch) -> None:
    """A failed clock read retries on the next fetch; only refusals stick."""
    attempts: list[int] = []
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    _freeze_clocks(monkeypatch, fixed)

    def _flaky(sql: str, params):
        if CLOCK_TOKEN in sql:
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("warehouse hiccup")
        return

    handler = inventory_handler(on_sql=_flaky)
    adapter, connection = make_adapter(handler)
    _ADAPTERS.append(adapter)
    adapter.set_scan_context(_context(fixed))
    with pytest.raises(DatabricksAdapterError, match="warehouse hiccup"):
        adapter.get_column_usage(TABLE, 7)
    assert isinstance(adapter.get_column_usage(TABLE, 7), list)
    assert _clock_reads(connection) == 2
    assert adapter._clock_checked and adapter._clock_refusal is None


def test_refusal_is_sticky_until_a_new_scan_or_close(monkeypatch) -> None:
    """A skew refusal replays without a warehouse read until reset."""
    adapter, connection = _checked_adapter(monkeypatch, skew=timedelta(hours=1))
    with pytest.raises(DatabricksAdapterError, match="60 min ahead"):
        adapter.get_column_usage(TABLE, 7)
    assert _clock_reads(connection) == 1
    # A second table replays the same refusal: one clock read per scan.
    with pytest.raises(DatabricksAdapterError, match="60 min ahead"):
        adapter.get_column_usage(OTHER_TABLE, 7)
    assert _clock_reads(connection) == 1
    assert adapter._clock_checked and adapter._clock_refusal is not None
    adapter.set_scan_context(_context(datetime(2024, 5, 4, 12, 0, tzinfo=UTC)))
    assert not adapter._clock_checked
    with pytest.raises(DatabricksAdapterError, match="60 min ahead"):
        adapter.get_column_usage(TABLE, 7)
    assert _clock_reads(connection) == 2
    adapter.close()
    assert not adapter._clock_checked


def test_concurrent_first_reads_check_once(monkeypatch) -> None:
    """Two racing first reads share one clock check."""
    adapter, connection = _checked_adapter(monkeypatch, skew=None)
    gate = threading.Barrier(2)
    errors: list[BaseException] = []

    def _read() -> None:
        try:
            gate.wait(timeout=10)
            adapter.get_column_usage(TABLE, 7)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
    assert errors == []
    assert all(not thread.is_alive() for thread in threads)
    assert _clock_reads(connection) == 1


def test_close_during_a_hanging_clock_read_returns_at_once(monkeypatch) -> None:
    """close() never waits on an in-flight clock read; its outcome is dropped.

    The reader's check finishes after close()'s reset bumped the
    generation, so nothing is stored: the next read checks again.
    """
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    _freeze_clocks(monkeypatch, fixed)
    read_started = threading.Event()
    release = threading.Event()

    def _hanging(sql: str, params):
        if CLOCK_TOKEN in sql:
            read_started.set()
            assert release.wait(timeout=30), "the clock read was never released"
        return

    handler = inventory_handler(on_sql=_hanging)
    adapter, connection = make_adapter(handler)
    _ADAPTERS.append(adapter)
    adapter.set_scan_context(_context(fixed))
    errors: list[BaseException] = []

    def _read() -> None:
        try:
            adapter.get_column_usage(TABLE, 7)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    try:
        assert read_started.wait(timeout=30), "the clock read never started"
        adapter.close()
        assert not adapter._clock_checked
    finally:
        release.set()
        reader.join(timeout=30)
    assert not reader.is_alive(), "the released reader never finished"
    assert errors == []
    # The hanging read's outcome was dropped (its generation died with
    # close()), so the call's next statement checked again and stored:
    # one hang plus one fresh check, then no more.
    assert adapter._clock_checked and adapter._clock_refusal is None
    assert _clock_reads(connection) == 2
    assert isinstance(adapter.get_column_usage(TABLE, 7), list)
    assert _clock_reads(connection) == 2


def test_scan_instant_comes_from_the_context() -> None:
    """With a scan context, bounds and binds read it, not the module clock."""
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    adapter, _ = make_adapter(inventory_handler())
    _ADAPTERS.append(adapter)
    adapter.set_scan_context(_context(fixed))
    assert adapter._now() == fixed
    assert adapter._scan_epoch() == calendar.timegm(fixed.utctimetuple())


def test_direct_call_binds_the_client_clock(monkeypatch) -> None:
    """With no scan context, the bind reads the client clock at call time."""
    fixed = datetime(2024, 5, 4, 12, 0, tzinfo=UTC)
    _freeze_clocks(monkeypatch, fixed)
    adapter, connection = make_adapter(inventory_handler())
    _ADAPTERS.append(adapter)
    adapter.get_column_usage(TABLE, 7)
    epochs = {
        params["scan_epoch"]
        for _, params in connection.executed
        if params and "scan_epoch" in params
    }
    assert epochs == {calendar.timegm(fixed.utctimetuple())}


def _utc_seconds(value: datetime) -> float:
    """Epoch seconds of an engine timestamp read in a UTC session.

    A naive value is a UTC wall time there; ``timestamp()`` alone would
    read it in this machine's zone.
    """
    return (value if value.tzinfo is not None else value.replace(tzinfo=UTC)).timestamp()


def _engine_epoch(conn) -> int:
    """The engine's own now as whole seconds: seeds and binds agree."""
    (epoch,) = conn.execute("SELECT extract(epoch FROM now())::BIGINT").fetchone()
    return epoch


def test_recency_template_computes_ages_off_the_bound_instant() -> None:
    """The rewritten recency SQL runs and ages every stamp off scan_epoch."""
    conn = duckdb_connection()
    conn.execute("SET TimeZone='UTC'")
    # Stamps as text: the transpiled unix_timestamp() parses strings.
    conn.execute(
        "CREATE TABLE tables (table_catalog VARCHAR, table_schema VARCHAR, "
        "table_name VARCHAR, table_type VARCHAR, created VARCHAR, "
        "last_altered VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE schemata (catalog_name VARCHAR, schema_name VARCHAR, "
        "created VARCHAR, last_altered VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE catalogs (catalog_name VARCHAR, created VARCHAR, last_altered VARCHAR)"
    )
    # One transaction, so its timestamp pins now() for the seeds and
    # the query alike.
    conn.execute("BEGIN TRANSACTION")
    conn.execute(
        "INSERT INTO tables VALUES ('main', 'demo', 'wide_events', 'MANAGED', "
        "strftime(now() - INTERVAL 29 DAY, '%Y-%m-%d %H:%M:%S'), "
        "strftime(now() - INTERVAL 29 DAY, '%Y-%m-%d %H:%M:%S'))"
    )
    conn.execute(
        "INSERT INTO schemata VALUES ('main', 'demo', "
        "strftime(now() - INTERVAL 400 DAY, '%Y-%m-%d %H:%M:%S'), "
        "strftime(now() - INTERVAL 400 DAY, '%Y-%m-%d %H:%M:%S'))"
    )
    conn.execute(
        "INSERT INTO catalogs VALUES ('main', "
        "strftime(now() - INTERVAL 400 DAY, '%Y-%m-%d %H:%M:%S'), "
        "strftime(now() - INTERVAL 400 DAY, '%Y-%m-%d %H:%M:%S'))"
    )
    rows = execute(
        conn,
        RECENCY_SQL,
        {"cat": "main", "sch": "demo", "tbl": "wide_events", "scan_epoch": _engine_epoch(conn)},
    )
    conn.execute("COMMIT")
    conn.close()
    assert len(rows) == 1
    (table_type, t_age, t_alt_age, t_gap, s_alt_age, s_gap, c_alt_age, c_gap, _, _) = rows[0]
    assert table_type == "MANAGED"
    assert 29 * 86400 <= t_age <= 29 * 86400 + 60
    assert t_alt_age == t_age
    assert t_gap == 0
    assert 400 * 86400 <= s_alt_age <= 400 * 86400 + 60
    assert s_gap == 0
    assert 400 * 86400 <= c_alt_age <= 400 * 86400 + 60
    assert c_gap == 0


def test_coverage_template_computes_the_window_off_the_bound_instant() -> None:
    """The rewritten coverage SQL runs and windows event_time off scan_epoch."""
    conn = duckdb_connection()
    # UTC, so the engine's day arithmetic matches the expectation's on any
    # machine: in a local zone a 395-day window can cross a DST change
    # and land an hour off (the moved-clock job found one at +30 years).
    conn.execute("SET TimeZone='UTC'")
    conn.execute("CREATE TABLE table_lineage (event_time TIMESTAMP, event_date DATE)")
    conn.execute("BEGIN TRANSACTION")
    conn.execute(
        "INSERT INTO table_lineage VALUES "
        "(now() - INTERVAL 400 DAY, current_date - 400), "
        "(now() - INTERVAL 10 DAY, current_date - 10)"
    )
    epoch = _engine_epoch(conn)
    rows = execute(conn, COVERAGE_SQL, {"days": 395, "scan_epoch": epoch})
    conn.execute("COMMIT")
    conn.close()
    assert len(rows) == 1
    (covered, first_event, window_start) = rows[0]
    assert covered is True
    assert _utc_seconds(window_start) == pytest.approx(epoch - 395 * 86400, abs=60)
    assert _utc_seconds(first_event) == pytest.approx(epoch - 400 * 86400, abs=60)

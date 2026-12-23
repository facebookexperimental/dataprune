# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One scan clock for Snowflake: the context instant, bound everywhere, checked.

``set_scan_context`` takes the scan-start instant from the context in
both modes; every time bound (usage window, DDL retention, recency
cutoff, sentinels) binds it, never the warehouse clock; and the first
connection use checks the warehouse clock against the client, refusing
the scan past the skew tolerance. The stepping tests fail on a base
whose serial mode reads a live clock; the skew tests fail on a base
with no check.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta

import pytest
import snowflake_semantic_fake
from snowflake_canned import FQN, TABLE, FakeConnection, FakeScript

from dataprune.adapters.protocols import ScanContext
from dataprune.adapters.snowflake import SnowflakeAdapter, SnowflakeAdapterError
from dataprune.core.adapter_values import usage_rows
from dataprune.core.clock import ScanClock

DB = "DATAPRUNE_DEMO"
SCH = "DEMO"
NAME = "WIDE_EVENTS"
OTHER = "OTHER_TABLE"
OTHER_FQN = f"{DB}.{SCH}.{OTHER}"

_ADAPTERS: list[SnowflakeAdapter] = []


@pytest.fixture(autouse=True)
def _close_adapters():
    """Close every adapter the test made, so no pool outlives its test."""
    yield
    while _ADAPTERS:
        _ADAPTERS.pop().close()


def _context(*tables: str) -> ScanContext:
    """A scan context clocked at the call, through the pinned bindings."""
    clock = ScanClock.capture()
    return ScanContext(
        tables=tables,
        usage_window_days=30,
        min_age_days=90,
        lineage_enabled=True,
        now=clock.now,
        today=clock.today,
    )


def _serial(script: FakeScript, table: str = FQN) -> SnowflakeAdapter:
    adapter = SnowflakeAdapter(
        table_name=table, connection=FakeConnection(script), max_concurrency=1
    )
    adapter.set_scan_context(_context(table))
    _ADAPTERS.append(adapter)
    return adapter


def _scenario() -> dict:
    """Two mirrored tables, each read once 29 days ago."""

    def _table() -> dict:
        return {"type": "BASE TABLE", "columns": [["A", "TEXT"]], "created_days_ago": 400}

    def _read(fqn: str, query_id: str) -> dict:
        return {
            "days_ago": 29.0,
            "query_id": query_id,
            "base": [
                {
                    "objectDomain": "TABLE",
                    "objectId": 7,
                    "objectName": fqn,
                    "columns": [{"columnName": "A", "columnId": 1}],
                }
            ],
        }

    return {
        "tables": {
            f"{DB}\x1f{SCH}\x1f{NAME}": _table(),
            f"{DB}\x1f{SCH}\x1f{OTHER}": _table(),
        },
        "access_history": [_read(FQN, "q1"), _read(OTHER_FQN, "q2")],
    }


def _semantic_adapter(monkeypatch, tmp_path, *, serial: bool) -> SnowflakeAdapter:
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_scenario()), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    log_path = tmp_path / "sql.log"
    monkeypatch.setenv("FAKE_SF_LOG", str(log_path))
    connection = snowflake_semantic_fake.connect()
    adapter = SnowflakeAdapter(
        table_name=FQN,
        connection=connection,
        max_concurrency=1 if serial else 8,
    )
    adapter.set_scan_context(_context(FQN, OTHER_FQN))
    _ADAPTERS.append(adapter)
    return adapter


class _SteppingClock:
    """A test clock starting at ``start``, advancing per table.

    Rebinds ``datetime`` in the modules the product reads the clock
    through (the adapter package, its connection mixin, and the core
    clock module the fakes' default server time follows), like the
    pinned-clock fixtures do. ``step_between_tables`` advances the
    clock the first time a new table is described.
    """

    def __init__(self, monkeypatch, start: datetime) -> None:
        from datetime import datetime as real_datetime

        import dataprune.adapters.snowflake as snowflake_pkg
        import dataprune.adapters.snowflake.connection as connection_mod

        try:
            import dataprune.core.clock as clock_mod
        except ImportError:
            # Before the clock check existed there is no core clock
            # module to step; the adapter bindings alone still show
            # the live-clock behavior gap.
            clock_mod = None

        self.current = start
        state = self

        class _SteppingMeta(type):
            """isinstance checks behave like the real datetime (as in the fixtures)."""

            def __instancecheck__(cls, instance):
                return isinstance(instance, real_datetime)

            def __subclasscheck__(cls, subclass):
                return issubclass(subclass, real_datetime)

        class _SteppingDatetime(real_datetime, metaclass=_SteppingMeta):
            @classmethod
            def now(cls, tz=None):
                if tz is None:
                    return state.current.replace(tzinfo=None)
                return state.current.astimezone(tz)

        modules = [snowflake_pkg, connection_mod]
        if clock_mod is not None:
            modules.append(clock_mod)
        for module in modules:
            monkeypatch.setattr(module, "datetime", _SteppingDatetime)

    def step_between_tables(self, monkeypatch, adapter: SnowflakeAdapter, step: timedelta) -> None:
        seen: set[str] = set()
        original = adapter._table_meta

        def _stepping_table_meta(table: str):
            key = table or adapter.table_name
            if key not in seen and seen:
                self.current = self.current + step
            seen.add(key)
            return original(table)

        monkeypatch.setattr(adapter, "_table_meta", _stepping_table_meta)


def _mapped_counts(adapter: SnowflakeAdapter, table: str) -> list[tuple[str, object]]:
    rows = usage_rows(adapter.get_column_usage(table, 30), "snowflake")
    return [(row.name, row.query_count) for row in rows]


def _statements(connection) -> list[str]:
    """Executed SQL on either fake (canned records bare strings, semantic pairs)."""
    executed = getattr(connection, "cursor_obj", connection).executed
    return [entry if isinstance(entry, str) else entry[0] for entry in executed]


def _clock_reads(connection) -> int:
    return sum("CURRENT_TIMESTAMP" in sql for sql in _statements(connection))


def test_serial_scan_binds_the_frozen_instant(frozen_clock) -> None:
    """Serial mode freezes the instant; the window and observed bounds bind it."""
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 1)],
        observed_rows=[(FQN, "A")],
        last_ddl=frozen_clock - timedelta(days=10),
    )
    adapter = _serial(script)
    assert adapter._scan_now == frozen_clock
    adapter.get_column_usage(TABLE, 30)
    checkpoint_rows = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert checkpoint_rows is not None
    cursor = adapter._connection.cursor_obj
    aggregates = [
        params for sql, params in zip(cursor.executed, cursor.params) if "GROUP BY" in sql
    ]
    assert len(aggregates) == 1
    assert aggregates[0][0] == frozen_clock - timedelta(days=30)
    observed = [
        params
        for sql, params in zip(cursor.executed, cursor.params)
        if "SELECT DISTINCT base.value:objectName" in sql
    ]
    assert len(observed) == 1
    assert observed[0][:2] == (
        frozen_clock - timedelta(days=365),
        frozen_clock - timedelta(days=90),
    )


def test_stepping_clock_keeps_every_bound_at_scan_start(
    frozen_clock, monkeypatch, tmp_path
) -> None:
    """A serial scan that crosses midnight judges every table against the start instant.

    Fails on a base whose serial mode reads a live clock: the second
    table's bounds come from the stepped clock, past the start.
    """
    adapter = _semantic_adapter(monkeypatch, tmp_path, serial=True)
    clock = _SteppingClock(monkeypatch, frozen_clock)
    clock.step_between_tables(monkeypatch, adapter, timedelta(days=2))
    adapter.get_column_usage(FQN, 30)
    adapter.get_column_usage(OTHER_FQN, 30)
    connection = adapter._connection
    aggregates = [params for sql, params in connection.executed if "GROUP BY" in sql]
    assert len(aggregates) == 2
    for params in aggregates:
        assert params[0] == frozen_clock - timedelta(days=30)
    for _sql, params in connection.executed:
        for bind in params:
            if isinstance(bind, datetime):
                assert bind <= frozen_clock


def test_stepping_clock_verdicts_match_pinned_scan(frozen_clock, monkeypatch, tmp_path) -> None:
    """Stepped tables read the same verdicts as a scan pinned at the start instant.

    Each table's only read is 29 days old: inside the 30-day window
    at the scan start, outside it once the clock steps two days. The
    control adapter stays pinned, so its verdicts are the reference.

    Pin: the base fake evaluates usage windows from its own epoch and
    never sees the product clock, so this passes on base too; on head
    it guards the freeze (live bounds would age the row out).
    """
    control = _semantic_adapter(monkeypatch, tmp_path, serial=True)
    expected = _mapped_counts(control, OTHER_FQN)
    adapter = _semantic_adapter(monkeypatch, tmp_path, serial=True)
    clock = _SteppingClock(monkeypatch, frozen_clock)
    clock.step_between_tables(monkeypatch, adapter, timedelta(days=2))
    first = _mapped_counts(adapter, FQN)
    second = _mapped_counts(adapter, OTHER_FQN)
    assert first == second == expected
    assert ("A", 1) in second


def test_concurrent_prefetch_key_matches_consumption_key(monkeypatch, tmp_path) -> None:
    """Pin: the bound instant keeps the prefetched usage reads consumable."""
    adapter = _semantic_adapter(monkeypatch, tmp_path, serial=False)
    rows = adapter.get_column_usage(FQN, 30)
    assert [row.name for row in rows] == ["A"]
    executed = [sql for sql, _params in adapter._connection.executed]
    assert sum("GROUP BY" in sql for sql in executed) == 1
    assert sum("OUTER => TRUE" in sql for sql in executed) == 1


@pytest.mark.parametrize(
    ("skew_minutes", "raises", "direction"),
    [(16, True, "ahead"), (-16, True, "behind"), (14, False, ""), (-14, False, "")],
)
def test_warehouse_clock_skew(skew_minutes: int, raises: bool, direction: str) -> None:
    """16 minutes off refuses either way; 14 minutes proceeds either way."""
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        server_skew=timedelta(minutes=skew_minutes),
    )
    adapter = _serial(script)
    if raises:
        with pytest.raises(SnowflakeAdapterError) as exc_info:
            adapter.get_column_usage(TABLE, 30)
        assert f"(16 min {direction})" in str(exc_info.value)
    else:
        assert [row.name for row in adapter.get_column_usage(TABLE, 30)] == ["A"]


def test_warehouse_clock_boundary_is_exact(frozen_clock) -> None:
    """Exactly 15 minutes proceeds; a second past it refuses."""
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        server_now=frozen_clock + timedelta(minutes=15),
    )
    assert [row.name for row in _serial(script).get_column_usage(TABLE, 30)] == ["A"]
    script = FakeScript(
        usage_agg_rows=[(FQN, "A", 1)],
        server_now=frozen_clock + timedelta(minutes=15, seconds=1),
    )
    with pytest.raises(SnowflakeAdapterError, match="15 min ahead"):
        _serial(script).get_column_usage(TABLE, 30)


def test_skew_refusal_names_both_instants(frozen_clock) -> None:
    """The refusal line names the warehouse instant and the client instant."""
    server = frozen_clock + timedelta(minutes=16)
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)], server_now=server)
    with pytest.raises(SnowflakeAdapterError) as exc_info:
        _serial(script).get_column_usage(TABLE, 30)
    assert str(exc_info.value) == (
        f"The Snowflake clock reads {server.isoformat()} but this machine reads "
        f"{frozen_clock.isoformat()} (16 min ahead); ages and windows would be "
        "wrong, so the scan refuses. Fix the clock and rerun."
    )


def test_skew_refusal_is_sticky_for_the_scan() -> None:
    """One clock read per scan: the second table replays the same refusal."""
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        server_skew=timedelta(minutes=16),
    )
    adapter = _serial(script)
    with pytest.raises(SnowflakeAdapterError) as first:
        adapter.get_column_usage(TABLE, 30)
    with pytest.raises(SnowflakeAdapterError) as second:
        adapter.get_column_usage(OTHER_FQN, 30)
    assert str(second.value) == str(first.value)
    assert _clock_reads(adapter._connection) == 1


def test_new_scan_context_clears_and_rechecks() -> None:
    """A new scan re-checks the clock instead of replaying the refusal."""
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        server_skew=timedelta(minutes=16),
    )
    adapter = _serial(script)
    with pytest.raises(SnowflakeAdapterError, match="16 min ahead"):
        adapter.get_column_usage(TABLE, 30)
    assert _clock_reads(adapter._connection) == 1
    adapter.set_scan_context(_context(FQN))
    with pytest.raises(SnowflakeAdapterError, match="16 min ahead"):
        adapter.get_column_usage(TABLE, 30)
    assert _clock_reads(adapter._connection) == 2
    script.server_skew = None
    adapter.set_scan_context(_context(FQN))
    assert [row.name for row in adapter.get_column_usage(TABLE, 30)] == ["A"]
    assert _clock_reads(adapter._connection) == 3


@pytest.mark.parametrize("server_now", ["not-a-timestamp", datetime(2026, 12, 14, 10, 0, 1)])
def test_unreadable_warehouse_clock_refuses(server_now: object) -> None:
    """A non-datetime or naive warehouse clock refuses, failing closed."""
    script = FakeScript(usage_agg_rows=[(FQN, "A", 1)], server_now=server_now)
    with pytest.raises(SnowflakeAdapterError, match="could not be read"):
        _serial(script).get_column_usage(TABLE, 30)


def test_direct_call_without_scan_context_checks_the_clock_first() -> None:
    """A direct call's bounds read the client clock too, so it checks first.

    With 30 minutes of skew the call refuses at the first connection
    use, before any other statement reaches the warehouse; the
    refusal is sticky until close.
    """
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        server_skew=timedelta(minutes=30),
    )
    adapter = SnowflakeAdapter(table_name=FQN, connection=FakeConnection(script), max_concurrency=1)
    _ADAPTERS.append(adapter)
    with pytest.raises(SnowflakeAdapterError, match="30 min ahead"):
        adapter.get_column_usage(TABLE, 30)
    executed = adapter._connection.cursor_obj.executed
    assert [sql for sql in executed if "CURRENT_TIMESTAMP" not in sql] == []
    with pytest.raises(SnowflakeAdapterError, match="30 min ahead"):
        adapter.get_column_usage(TABLE, 30)
    assert _clock_reads(adapter._connection) == 1


class _HangingClockCursor:
    """A connector-shaped cursor whose clock read hangs until it is cancelled."""

    def __init__(self, conn: _HangingClockConnection) -> None:
        self._conn = conn
        self.description: list[object] = []
        self._request_id: str | None = None
        self._sfqid = None

    def _preprocess_pyformat_query(self, sql, params=None):
        return sql

    def execute(self, sql, params=None):
        self._conn.executed.append(sql)
        if sql.startswith("SELECT CURRENT_TIMESTAMP()"):
            self._request_id = "clock-request"
            self._conn.clock_read_started.set()
            # A hang guard, not an ordering assumption: the test fails
            # by name if the cancel never comes.
            if not self._conn.cancelled.wait(timeout=60):
                raise AssertionError("the clock read was never cancelled")
            raise RuntimeError("000604 (57014): SQL execution canceled")

    def fetchall(self):
        return []

    def close(self):
        pass


class _HangingClockConnection:
    """Injected connection: pyformat, cancellable by (sql, request_id)."""

    is_pyformat = True

    def __init__(self) -> None:
        self.executed: list[str] = []
        self.cancel_calls: list[tuple[str, str]] = []
        self.clock_read_started = threading.Event()
        self.cancelled = threading.Event()

    def cursor(self):
        return _HangingClockCursor(self)

    def close(self):
        pass

    def _cancel_query(self, sql, request_id):
        self.cancel_calls.append((sql, request_id))
        self.cancelled.set()
        return {"success": True}


def test_close_on_another_thread_cancels_a_hanging_clock_read() -> None:
    """close() never waits on a clock read in flight: it cancels it at once.

    Thread A's first use hangs in the clock read; close() on another
    thread returns within its bound and cancels that read by request
    id, and A's call fails instead of hanging.
    """
    conn = _HangingClockConnection()
    adapter = SnowflakeAdapter(table_name=FQN, connection=conn, max_concurrency=1)
    _ADAPTERS.append(adapter)
    outcome: list[BaseException] = []

    def first_use() -> None:
        try:
            adapter.get_column_usage(TABLE, 30)
        except BaseException as exc:
            outcome.append(exc)

    reader = threading.Thread(target=first_use, daemon=True)
    reader.start()
    closer = threading.Thread(target=adapter.close, daemon=True)
    try:
        assert conn.clock_read_started.wait(timeout=60), "the clock read never started"
        closer.start()
        # close()'s own bound is about 7 s (cancel round plus close);
        # it must finish without the reader's help.
        closer.join(timeout=30)
        assert not closer.is_alive(), "close() waited on the clock read"
        reader.join(timeout=30)
        assert not reader.is_alive(), "the clock read was not cancelled"
    finally:
        conn.cancelled.set()
        closer.join(timeout=30)
        reader.join(timeout=30)
    assert conn.cancel_calls == [("SELECT CURRENT_TIMESTAMP()", "clock-request")]
    assert len(outcome) == 1 and isinstance(outcome[0], SnowflakeAdapterError)


def test_direct_call_without_scan_context_proceeds_within_tolerance() -> None:
    """A direct call with an agreeing warehouse clock reads as before."""
    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        server_skew=timedelta(minutes=14),
    )
    adapter = SnowflakeAdapter(table_name=FQN, connection=FakeConnection(script), max_concurrency=1)
    _ADAPTERS.append(adapter)
    assert [row.name for row in adapter.get_column_usage(TABLE, 30)] == ["A"]
    assert _clock_reads(adapter._connection) == 1


def test_concurrent_first_use_checks_clock_once(monkeypatch, tmp_path) -> None:
    """Concurrent mode checks at the first connection use, before any wave."""
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps({**_scenario(), "server_skew_minutes": 16}))
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    log_path = tmp_path / "sql.log"
    monkeypatch.setenv("FAKE_SF_LOG", str(log_path))
    adapter = SnowflakeAdapter(
        table_name=FQN,
        connection=snowflake_semantic_fake.connect(),
        max_concurrency=8,
    )
    adapter.set_scan_context(_context(FQN))
    _ADAPTERS.append(adapter)
    with pytest.raises(SnowflakeAdapterError, match="16 min ahead"):
        adapter.get_column_usage(FQN, 30)
    assert _clock_reads(adapter._connection) == 1


def test_concurrent_first_use_races_share_one_outcome() -> None:
    """Two threads racing the first connection use see the same sticky refusal."""
    import threading

    script = FakeScript(
        columns=["A"],
        usage_agg_rows=[(FQN, "A", 1)],
        server_skew=timedelta(minutes=16),
    )
    adapter = _serial(script)
    errors: list[str] = []

    def _connect_for_read() -> None:
        try:
            adapter._connection_for_read()
        except SnowflakeAdapterError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=_connect_for_read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(errors) == 2
    assert errors[0] == errors[1]
    assert "16 min ahead" in errors[0]
    assert _clock_reads(adapter._connection) == 1


@pytest.mark.parametrize("concurrency", [1, 8])
def test_scan_now_is_the_context_instant(concurrency: int) -> None:
    """The adapter judges against the context's instant, never its own read."""
    fixed = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)
    adapter = SnowflakeAdapter(
        table_name=FQN,
        connection=FakeConnection(FakeScript(columns=["A"])),
        max_concurrency=concurrency,
    )
    adapter.set_scan_context(
        ScanContext(
            tables=(FQN,),
            usage_window_days=30,
            min_age_days=90,
            lineage_enabled=True,
            now=fixed,
            today=fixed.astimezone().date(),
        )
    )
    assert adapter._scan_now == fixed
    _ADAPTERS.append(adapter)

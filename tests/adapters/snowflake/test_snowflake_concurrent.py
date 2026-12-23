# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Concurrent Snowflake reads: parity, deferral, proof, lifecycle, kill switch.

Built on the semantic fake (``tests/snowflake_semantic_fake.py``), which
answers SQL like Snowflake documents it. Serial runs
(``max_concurrency=1``) are the baseline: concurrent runs must produce
identical verdicts and, on the happy path, the identical multiset of
executed statements (apart from exact-key dedupe, asserted explicitly).
Time-bound params are frozen per scan in concurrent mode and fresh per
call in serial mode, so statement comparison normalizes datetimes.
"""

from __future__ import annotations

import functools
import json
import os
import re
import signal
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime

import pytest
import snowflake_semantic_fake
import yaml

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.prefetch import SingleFlight
from dataprune.adapters.protocols import Failed, Known, ScanContext, Unknown
from dataprune.adapters.snowflake import (
    SnowflakeAdapter,
    SnowflakeAdapterError,
)
from dataprune.adapters.snowflake.connection import (
    _SESSION_IDENTITY_SQL,
    _WAREHOUSE_CLOCK_SQL,
    _ReadCancelledError,
)
from dataprune.cli.app import cli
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
TABLE2 = "SECOND_EVENTS"
FQN2 = f"{DB}.{SCH}.{TABLE2}"
KEY2 = f"{DB}\x1f{SCH}\x1f{TABLE2}"

# Bind reprs name the datetime class that built them; match any
# spelling (plain or subclass) so normalization does not depend on
# which datetime implementation the interpreter provides.
_DATETIME_RE = re.compile(r"[\w.]*[Dd]atetime\([^)]*\)")
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00")

_ADAPTERS: list[SnowflakeAdapter] = []


def _usage(adapter, table, days):
    """This adapter's usage rows in the legacy shape, through core's mapper."""
    return usage_rows(adapter.get_column_usage(table, days), "snowflake")


def _checkpoint(adapter, table, days):
    """This adapter's checkpoint in the legacy shape, through core's mapper."""
    return checkpoint(adapter.get_recency_checkpoint_columns(table, days), "snowflake", table)


@pytest.fixture(autouse=True)
def _close_adapters():
    """Close every adapter a test made, so no prefetch pool outlives its test."""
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


def _base(object_name=FQN, domain="TABLE", object_id=7, columns=()):
    return {
        "objectDomain": domain,
        "objectId": object_id,
        "objectName": object_name,
        "columns": columns,
    }


def _make(monkeypatch, tmp_path, scenario, *, concurrent, min_age=30, tables=(FQN,), tag="run"):
    scenario_path = tmp_path / f"scenario-{tag}.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    log_path = tmp_path / f"sql-{tag}.log"
    monkeypatch.setenv("FAKE_SF_LOG", str(log_path))
    connection = snowflake_semantic_fake.connect()
    adapter = SnowflakeAdapter(
        table_name=tables[0],
        connection=connection,
        max_concurrency=8 if concurrent else 1,
    )
    adapter.set_scan_context(
        ScanContext(
            tables=tables,
            usage_window_days=30,
            min_age_days=min_age,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    _ADAPTERS.append(adapter)
    return adapter, log_path, connection


class _SubmitSpy:
    """Records PrefetchQueue.submit calls (keys + retain) for an adapter.

    Submission is what the adapter decided, independent of whether a
    worker ever executed the read — a log assertion after close()
    is blind to reads cancelled before execution.
    """

    def __init__(self, adapter) -> None:
        self.keys: list[tuple] = []
        queue = adapter._prefetch
        orig_submit = queue.submit

        def spy(key, fn, *, retain=False):
            self.keys.append((key, retain))
            return orig_submit(key, fn, retain=retain)

        queue.submit = spy

    def submitted_sql(self, marker: str) -> bool:
        return any(marker in sql for (sql, _params), _ in self.keys)


def _await_log(log_path, marker: str) -> str:
    """Log text once a speculative read has executed, while the scan is open.

    Prefetching only submits a read: a worker starts it when the pool
    gets to it, and close() drops a read that has not started (it is
    refused, never executed). A test that claims a speculative read
    ran must therefore wait for it before ending the scan. A hang
    guard, not an ordering assumption: it fails by name if the read
    never executes.
    """
    _wait_for(
        lambda: marker in log_path.read_text(encoding="utf-8"),
        f"the speculative read {marker!r} to execute",
    )
    return log_path.read_text(encoding="utf-8")


def _statements(log_path) -> Counter:
    """Executed statements as a multiset; datetime params normalized."""
    counts: Counter = Counter()
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("SQL "):
            continue
        sql, _, params = line[4:].partition(" PARAMS ")
        counts[(sql, _DATETIME_RE.sub("datetime", params))] += 1
    return counts


def _full_sequence(adapter, table, min_age=30):
    columns = adapter.get_all_columns(table)
    usage = {meta.name: meta.query_count for meta in _usage(adapter, table, 30)}
    recency = _checkpoint(adapter, table, min_age)
    downstream = adapter.get_downstream_consumers(table, "A")
    return (
        columns,
        usage,
        (recency.status, recency.columns, recency.unproven_reasons),
        downstream,
    )


def _happy_scenario():
    return {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
        ],
        "dependencies": [],
        "views": {DB: []},
    }


def test_statement_parity_shortcut_path(monkeypatch, tmp_path):
    """Happy path, shortcut proves age: serial and concurrent execute the same reads."""
    scenario = _happy_scenario()
    serial, serial_log, _ = _make(monkeypatch, tmp_path, scenario, concurrent=False, tag="serial")
    serial_result = _full_sequence(serial, FQN)
    serial.close()
    serial_statements = _statements(serial_log)
    concurrent, concurrent_log, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tag="concurrent"
    )
    concurrent_result = _full_sequence(concurrent, FQN)
    concurrent.close()  # every submitted read was consumed, so the log is complete
    assert concurrent_result == serial_result
    assert _statements(concurrent_log) == serial_statements


def _normalize_result(result):
    """Result with run-time timestamps blanked: serial and concurrent runs happen at different times."""
    columns, usage, recency, downstream = result
    status, proven, reasons = recency
    return (
        columns,
        usage,
        (status, proven, {name: _ISO_RE.sub("TS", reason) for name, reason in reasons.items()}),
        downstream,
    )


def test_statement_parity_consult_path(monkeypatch, tmp_path):
    """Happy path, shortcut denied so the consult runs: same reads, same verdicts."""
    entry = _table_entry(last_ddl_days_ago=5.0)
    scenario = {
        "tables": {KEY: entry},
        "access_history": [
            _history_row(
                days_ago=100.0,
                query_id="old",
                base=[_base(columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    serial, serial_log, _ = _make(monkeypatch, tmp_path, scenario, concurrent=False, tag="serial")
    serial_result = _full_sequence(serial, FQN)
    serial.close()
    serial_statements = _statements(serial_log)
    concurrent, concurrent_log, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tag="concurrent"
    )
    concurrent_result = _full_sequence(concurrent, FQN)
    concurrent.close()  # every submitted read was consumed, so the log is complete
    assert _normalize_result(concurrent_result) == _normalize_result(serial_result)
    assert _statements(concurrent_log) == serial_statements


def _snapshot_ddl(columns, operation="REPLACE", object_name=FQN):
    return {
        "objectDomain": "TABLE",
        "objectName": object_name,
        "operationType": operation,
        "properties": {
            "columns": [
                {"objectId": idx, "objectName": name, "subOperationType": "ADD"}
                for idx, name in enumerate(columns, start=1)
            ]
        },
    }


def _read_history(days_ago, columns, qid):
    return _history_row(
        days_ago=days_ago,
        query_id=qid,
        base=[
            _base(
                columns=[
                    {"columnName": name, "columnId": idx}
                    for idx, name in enumerate(columns, start=1)
                ]
            )
        ],
    )


@pytest.mark.parametrize("concurrent", [False, True])
def test_pre_cutoff_omission_counts_as_drop(monkeypatch, tmp_path, concurrent):
    """A pre-cutoff replace omitting X drops it, in both modes."""
    scenario = {
        "tables": {
            KEY: _table_entry(columns=[["X", "TEXT"], ["B", "TEXT"]], last_ddl_days_ago=10.0)
        },
        "access_history": [
            _read_history(200.0, ["X", "B"], "old"),
            _history_row(days_ago=100.0, query_id="pre", ddl=_snapshot_ddl(["B"])),
            _history_row(days_ago=10.0, query_id="post", ddl=_snapshot_ddl(["X", "B"])),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=concurrent, min_age=90, tag="omission"
    )
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == {"B"}
    assert "absent from a pre-cutoff" in result.unproven_reasons["X"]


def _alter_ddl(column, sub_op, object_name=FQN):
    return {
        "objectDomain": "TABLE",
        "objectName": object_name,
        "operationType": "ALTER",
        "properties": {
            "columns": [{"objectId": 1, "objectName": column, "subOperationType": sub_op}]
        },
    }


@pytest.mark.parametrize("concurrent", [False, True])
def test_two_part_replace_omission_marks_reintroduced(monkeypatch, tmp_path, concurrent):
    """A fold-only post-cutoff replace omitting X vetoes it, in both modes."""
    two_part = f"{SCH}.{TABLE}"
    scenario = {
        "tables": {
            KEY: _table_entry(columns=[["A", "TEXT"], ["X", "TEXT"]], last_ddl_days_ago=40.0)
        },
        "access_history": [
            _read_history(200.0, ["A", "X"], "old"),
            _history_row(
                days_ago=300.0, query_id="create", ddl=_snapshot_ddl(["A", "X"], operation="CREATE")
            ),
            _history_row(
                days_ago=60.0, query_id="drop_x", ddl=_snapshot_ddl(["A"], object_name=two_part)
            ),
            _history_row(
                days_ago=50.0,
                query_id="readd_x",
                ddl=_snapshot_ddl(["A", "X"], object_name=two_part),
            ),
            _history_row(
                days_ago=40.0, query_id="comment", ddl=_alter_ddl("A", "ALTER_COLUMN_ALTER_COMMENT")
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=concurrent, min_age=90, tag="foldpost"
    )
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == set()
    assert "reintroduced" in result.unproven_reasons["X"]


@pytest.mark.parametrize("concurrent", [False, True])
def test_two_part_pre_cutoff_omission_counts_as_drop(monkeypatch, tmp_path, concurrent):
    """A fold-only pre-cutoff replace omitting X drops it, in both modes."""
    two_part = f"{SCH}.{TABLE}"
    scenario = {
        "tables": {
            KEY: _table_entry(columns=[["A", "TEXT"], ["X", "TEXT"]], last_ddl_days_ago=10.0)
        },
        "access_history": [
            _read_history(200.0, ["A", "X"], "old"),
            _history_row(
                days_ago=300.0, query_id="create", ddl=_snapshot_ddl(["A", "X"], operation="CREATE")
            ),
            _history_row(
                days_ago=100.0, query_id="pre", ddl=_snapshot_ddl(["A"], object_name=two_part)
            ),
            _history_row(days_ago=10.0, query_id="post", ddl=_snapshot_ddl(["A", "X"])),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=concurrent, min_age=90, tag="foldpre"
    )
    result = _checkpoint(adapter, FQN, 90)
    assert result.status == "ok"
    assert result.columns == {"A"}
    assert "absent from a pre-cutoff" in result.unproven_reasons["X"]


@pytest.mark.parametrize("concurrent", [False, True])
def test_column_added_during_scan_reads_is_unproven(monkeypatch, tmp_path, concurrent):
    """A column added between the TABLES and COLUMNS reads is unproven."""
    scenario = {
        "tables": {KEY: _table_entry(last_ddl_days_ago=200.0)},
        "access_history": [],
        "dependencies": [],
        "views": {DB: []},
    }
    orig_execute = snowflake_semantic_fake.Cursor.execute
    fired = []

    def racing_execute(self, sql, params=None):
        out = orig_execute(self, sql, params)
        if "INFORMATION_SCHEMA.TABLES" in sql and not fired:
            fired.append(True)
            entry = self._conn.scenario["tables"][KEY]
            entry["columns"] = entry["columns"] + [["NEWCOL", "TEXT"]]
            entry["last_ddl_days_ago"] = 0.0
        return out

    monkeypatch.setattr(snowflake_semantic_fake.Cursor, "execute", racing_execute)
    adapter, _, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=concurrent, min_age=90, tag="race"
    )
    result = _checkpoint(adapter, FQN, 90)
    assert fired
    assert result.status == "ok"
    assert result.columns == set()
    assert "metadata changed" in result.unproven_reasons["NEWCOL"]


@pytest.mark.parametrize("concurrent", [False, True])
def test_container_swap_between_tables_vetoes_second(monkeypatch, tmp_path, concurrent):
    """A schema swap between two tables vetoes the second, in both modes."""
    scenario = {
        "tables": {
            KEY: _table_entry(last_ddl_days_ago=200.0),
            KEY2: _table_entry(last_ddl_days_ago=200.0),
        },
        "access_history": [],
        "containers": {f"SCHEMA:{DB}.{SCH}": 400, f"DATABASE:{DB}": 400},
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _log, conn = _make(
        monkeypatch,
        tmp_path,
        scenario,
        concurrent=concurrent,
        min_age=90,
        tables=(FQN, FQN2),
        tag="swap",
    )
    first = _checkpoint(adapter, FQN, 90)
    assert first.columns == {"A", "B"}
    conn.scenario["container_last_altered"] = {
        f"SCHEMA:{DB}.{SCH}": 0.001,
        f"DATABASE:{DB}": 400,
    }
    second = _checkpoint(adapter, FQN2, 90)
    assert second.status == "ok"
    assert second.columns == set()
    assert "LAST_ALTERED" in second.unproven_reasons["A"]
    assert "lag window" in second.unproven_reasons["A"]


@pytest.mark.parametrize("concurrent", [False, True])
def test_new_scan_context_rereads_cached_columns(monkeypatch, tmp_path, concurrent):
    """A second scan on one adapter re-reads, in both modes."""
    scenario = {
        "tables": {KEY: _table_entry(last_ddl_days_ago=200.0)},
        "access_history": [],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _log, conn = _make(
        monkeypatch, tmp_path, scenario, concurrent=concurrent, min_age=90, tag="rescan"
    )
    first = _checkpoint(adapter, FQN, 90)
    assert first.columns == {"A", "B"}
    conn.scenario["tables"][KEY]["columns"] = conn.scenario["tables"][KEY]["columns"] + [
        ["NEWCOL", "TEXT"]
    ]
    adapter.set_scan_context(
        ScanContext(
            tables=(FQN,),
            usage_window_days=30,
            min_age_days=90,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    second = _checkpoint(adapter, FQN, 90)
    assert second.columns == {"A", "B", "NEWCOL"}


def test_unknown_engine_flag_submits_no_usage_prefetch(monkeypatch, tmp_path):
    """An unreadable hybrid flag submits no usage reads nobody consumes."""
    scenario = {
        "tables": {KEY: _table_entry(is_hybrid="MAYBE")},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _log, _conn = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tag="flagprefetch"
    )
    spy = _SubmitSpy(adapter)
    adapter.get_all_columns(FQN)
    assert not spy.submitted_sql("COUNT(DISTINCT QUERY_ID)")
    assert adapter.get_column_usage(FQN, 30) == []
    assert "hybrid/Iceberg flags could not be read" in " ".join(
        adapter.get_schema_warnings().values()
    )


def test_exact_key_dedupe_views_read_once(monkeypatch, tmp_path):
    """Two tables in one database: the shared VIEWS read runs once concurrently."""
    scenario = {
        "tables": {KEY: _table_entry(), KEY2: _table_entry()},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
            _history_row(
                base=[_base(object_name=FQN2, columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }

    def run(concurrent, tag):
        adapter, log_path, _ = _make(
            monkeypatch,
            tmp_path,
            scenario,
            concurrent=concurrent,
            tables=(FQN, FQN2),
            tag=tag,
        )
        results = (_full_sequence(adapter, FQN), _full_sequence(adapter, FQN2))
        adapter.close()  # every submitted read was consumed, so the log is complete
        return results, _statements(log_path)

    serial_results, serial_statements = run(False, "serial")
    concurrent_results, concurrent_statements = run(True, "concurrent")
    assert concurrent_results == serial_results
    views = [key for key in serial_statements if "INFORMATION_SCHEMA.VIEWS" in key[0]]
    assert len(views) == 1
    assert serial_statements[views[0]] == 2
    assert concurrent_statements[views[0]] == 1
    assert concurrent_statements + Counter({views[0]: 1}) == serial_statements


# A hang guard for the single-flight tests' waits, never an ordering
# assumption: every step waits on an event, and a guard that expires
# fails the test by name instead of letting it proceed.
_FLIGHT_GUARD_SECONDS = 60.0


class _FollowerSignal(dict):
    """A single-flight table that signals when a second caller joins.

    ``SingleFlight.run`` stores the entry from the leader and looks the
    key up from every caller. A lookup that finds the entry from a
    thread other than the one that stored it is a follower, which waits
    for the leader instead of fetching. The leader's own lookup during
    cleanup also finds its entry, so the storing thread never signals:
    only a genuine follower can release the test.
    """

    def __init__(self, joined: threading.Event) -> None:
        super().__init__()
        self._joined = joined
        self._stored_by: dict[object, int] = {}

    def __setitem__(self, key, value) -> None:
        self._stored_by[key] = threading.get_ident()
        super().__setitem__(key, value)

    def get(self, key, default=None):
        found = super().get(key, default)
        if found is not None and self._stored_by.get(key) != threading.get_ident():
            self._joined.set()
        return found


def _signalling_single_flight(adapter) -> threading.Event:
    """Give ``adapter`` a fresh single-flight that reports a joining follower."""
    joined = threading.Event()
    flight = SingleFlight()
    flight._inflight = _FollowerSignal(joined)
    adapter._single_flight = flight
    return joined


class _FlightAbandonedError(Exception):
    """The test gave up on a held fetch: it raises instead of proceeding."""


class _HeldFetch:
    """Holds the leader's warehouse read until the test releases it.

    The read proceeds only on ``release()``. If the test abandons it
    (a signal it waited for never came) or its own hang guard expires,
    it raises instead, so no timeout ever lets the fetch continue, and
    an expired guard is recorded for the test to fail on by name.
    """

    def __init__(self, read, *, failing) -> None:
        self.calls: list[int] = []
        self.fetching = threading.Event()
        self.guard_expired = threading.Event()
        self._read = read
        self._failing = failing
        self._release = threading.Event()
        self._abandoned = False

    def __call__(self, sql, params=()):
        self.calls.append(1)
        self.fetching.set()
        if not self._release.wait(timeout=_FLIGHT_GUARD_SECONDS):
            self.guard_expired.set()
            raise _FlightAbandonedError("the held fetch was never released")
        if self._abandoned:
            raise _FlightAbandonedError("the test abandoned the held fetch")
        if self._failing():
            raise SnowflakeAdapterError("warehouse down")
        return self._read(sql, params)

    def release(self) -> None:
        self._release.set()

    def abandon(self) -> None:
        self._abandoned = True
        self._release.set()


def _run_contended_pair(adapter, meta, held: _HeldFetch, joined: threading.Event):
    """Two threads call ``_container_rows`` together; one must join the other.

    Releases the held fetch only once the leader is inside it and the
    second thread has joined its in-flight entry. A signal that never
    comes fails the test by name; the held fetch is then abandoned (it
    raises, never proceeds) only so that no thread outlives the test.
    Returns each thread's outcome: the index it got, or what it raised.
    """
    start = threading.Barrier(2)
    outcomes: list[object] = []

    def caller() -> None:
        try:
            start.wait(timeout=_FLIGHT_GUARD_SECONDS)
            outcomes.append(adapter._container_rows(meta))
        except BaseException as exc:
            outcomes.append(exc)

    threads = [threading.Thread(target=caller, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    missed = None
    if not held.fetching.wait(timeout=_FLIGHT_GUARD_SECONDS):
        missed = "the leader never reached its fetch"
    elif not joined.wait(timeout=_FLIGHT_GUARD_SECONDS):
        missed = "the second caller never joined the in-flight fetch"
    if missed is not None:
        held.abandon()
    else:
        held.release()
    for thread in threads:
        thread.join(timeout=_FLIGHT_GUARD_SECONDS)
    if missed is not None:
        pytest.fail(missed)
    if held.guard_expired.is_set():
        pytest.fail("the held fetch's hang guard expired before the release")
    if any(thread.is_alive() for thread in threads):
        pytest.fail("a caller thread did not finish after the release")
    return outcomes


def test_container_rows_single_flight_under_contention(monkeypatch, tmp_path):
    """Two threads missing the container cache together issue one query.

    The first fetch is held until the second thread has joined it, so
    without sharing both threads would fetch. With sharing, the second
    waits and receives the first thread's index. The table meta is read
    once on the main thread first: ``_table_meta`` consumes prefetched
    reads, which only the main thread may do.
    """
    scenario = {"tables": {KEY: _table_entry()}, "access_history": []}
    adapter, _log_path, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tables=(FQN,), tag="singleflight"
    )
    meta = adapter._table_meta(FQN)
    held = _HeldFetch(adapter._access_rows, failing=lambda: False)
    joined = _signalling_single_flight(adapter)
    adapter._access_rows = held

    outcomes = _run_contended_pair(adapter, meta, held, joined)

    assert len(held.calls) == 1
    assert len(outcomes) == 2
    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    assert outcomes[0] is outcomes[1]


def test_container_rows_error_shared_no_retry_storm(monkeypatch, tmp_path):
    """Two threads sharing a failing container fetch get one error, once.

    The failure is not retained: a later caller fetches fresh. The
    table meta is read once on the main thread first, as above.
    """
    scenario = {"tables": {KEY: _table_entry()}, "access_history": []}
    adapter, _log_path, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tables=(FQN,), tag="singleflight-err"
    )
    meta = adapter._table_meta(FQN)
    failing = [True]
    held = _HeldFetch(adapter._access_rows, failing=lambda: failing[0])
    joined = _signalling_single_flight(adapter)
    adapter._access_rows = held

    outcomes = _run_contended_pair(adapter, meta, held, joined)

    assert len(held.calls) == 1
    assert len(outcomes) == 2
    assert all(isinstance(outcome, SnowflakeAdapterError) for outcome in outcomes), outcomes
    assert outcomes[0] is outcomes[1]
    failing[0] = False
    adapter._container_rows(meta)
    assert len(held.calls) == 2


def test_gate_failure_sentinel_hit_verdict_matches_serial(monkeypatch, tmp_path):
    """Sentinel hit: usage UNKNOWN in both modes; probe/aggregate ran speculatively."""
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
    serial, serial_log, _ = _make(monkeypatch, tmp_path, scenario, concurrent=False, tag="serial")
    assert serial.get_column_usage(FQN, 30) == []
    concurrent, concurrent_log, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tag="concurrent"
    )
    assert concurrent.get_column_usage(FQN, 30) == []
    # The probe and aggregate were executed speculatively behind the
    # failing sentinel gate; their (empty) results were never consumed.
    # Wait for them before close(), which drops a read not yet started.
    _await_log(concurrent_log, "COUNT(DISTINCT QUERY_ID)")
    concurrent.close()
    assert "COUNT(DISTINCT QUERY_ID)" not in serial_log.read_text(encoding="utf-8")


def test_gate_failure_shared_table_verdict_matches_serial(monkeypatch, tmp_path):
    """Shared table: usage UNKNOWN, lineage unknown; no dependents read concurrently."""
    scenario = {
        "tables": {KEY: _table_entry(shared_out=True)},
        "access_history": [],
    }
    serial, serial_log, _ = _make(monkeypatch, tmp_path, scenario, concurrent=False, tag="serial")
    assert serial.get_column_usage(FQN, 30) == []
    result = serial.get_downstream_consumers(FQN, "A")
    assert isinstance(result, Unknown)
    assert re.search("share", result.reason)
    concurrent, concurrent_log, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tag="concurrent"
    )
    spy = _SubmitSpy(concurrent)
    assert concurrent.get_column_usage(FQN, 30) == []
    result = concurrent.get_downstream_consumers(FQN, "A")
    assert isinstance(result, Unknown)
    assert re.search("share", result.reason)
    # Usage reads behind the shared gate ran speculatively (waited for
    # before close(), which drops a read not yet started)...
    concurrent_log_text = _await_log(concurrent_log, "COUNT(DISTINCT QUERY_ID)")
    concurrent.close()
    serial_log_text = serial_log.read_text(encoding="utf-8")
    assert "COUNT(DISTINCT QUERY_ID)" not in serial_log_text
    # ...but the lineage reads were never even submitted: the shared
    # check gates them, so none can run however late a worker starts.
    assert not spy.submitted_sql("OBJECT_DEPENDENCIES")
    assert "OBJECT_DEPENDENCIES" not in concurrent_log_text


def test_error_deferral_failing_read_raises_at_consumption(monkeypatch, tmp_path):
    """A failing prefetched read surfaces only when its consumer runs."""
    scenario = dict(_happy_scenario())
    scenario["raise_on"] = {
        "OBJECT_DEPENDENCIES": {"type": "OperationalError", "msg": "timeout"},
    }
    adapter, _, _ = _make(monkeypatch, tmp_path, scenario, concurrent=True, tag="concurrent")
    # The dependents read was prefetched during usage and failed in a
    # worker, but neither of these calls consumes it, so neither raises.
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    assert {meta.name: meta.query_count for meta in _usage(adapter, FQN, 30)} == {
        "A": 1,
        "B": 0,
    }
    result = adapter.get_downstream_consumers(FQN, "A")
    assert isinstance(result, Failed)
    assert re.search("timeout", result.error)


def test_error_deferral_never_consumed_failure_is_dropped(monkeypatch, tmp_path):
    """A failing read behind a failing gate never affects the scan."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                query_id="bad",
                base=[_base(object_name="TRUNCATED", columns=[])],
            ),
        ],
        "raise_on": {
            "COUNT(DISTINCT QUERY_ID)": {"type": "OperationalError", "msg": "timeout"},
        },
    }
    adapter, log_path, _ = _make(monkeypatch, tmp_path, scenario, concurrent=True, tag="concurrent")
    # Sentinel hit returns UNKNOWN; the aggregate's worker failure is dropped.
    assert adapter.get_column_usage(FQN, 30) == []
    # The aggregate really ran and failed in its worker (waited for while
    # the scan is open), and close() still raises nothing.
    _await_log(log_path, "COUNT(DISTINCT QUERY_ID)")
    adapter.close()


class _BarrierConnection:
    """Wraps a connection; gates warehouse reads at a barrier.

    ``enter`` counts gated statements in flight and releases once the
    threshold is reached; a timeout fails the test, so a serial
    execution (never enough in flight) cannot pass.
    """

    def __init__(self, real, gate) -> None:
        self._real = real
        self._gate = gate

    def cursor(self):
        return _BarrierCursor(self._real.cursor(), self._gate)

    def close(self):
        self._real.close()


class _BarrierCursor:
    def __init__(self, real, gate) -> None:
        self._real = real
        self._gate = gate

    @property
    def description(self):
        return self._real.description

    def execute(self, sql, params=None):
        entered = self._gate.enter(sql)
        try:
            return self._real.execute(sql, params)
        finally:
            if entered:
                self._gate.exit()

    def fetchall(self):
        return self._real.fetchall()

    def close(self):
        self._real.close()


class _Gate:
    _MARKERS = (
        "INFORMATION_SCHEMA.COLUMNS",
        "SHOW GRANTS",
        "BASE_OBJECTS_ACCESSED",
        "OBJECT_DEPENDENCIES",
        "INFORMATION_SCHEMA.VIEWS",
        "SHOW REPLICATION",
        "CURRENT_ACCOUNT_NAME",
        "INFORMATION_SCHEMA.SCHEMATA",
        "INFORMATION_SCHEMA.DATABASES",
        "OBJECT_MODIFIED_BY_DDL",
    )

    def __init__(self, threshold: int, timeout: float = 10.0) -> None:
        self._threshold = threshold
        self._timeout = timeout
        self._lock = threading.Lock()
        self._in_flight = 0
        self.max_in_flight = 0
        self._event = threading.Event()

    def enter(self, sql: str) -> bool:
        if not any(marker in sql for marker in self._MARKERS):
            return False
        with self._lock:
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
            if self._in_flight >= self._threshold:
                self._event.set()
        if not self._event.wait(timeout=self._timeout):
            raise AssertionError(
                f"barrier timed out: only {self.max_in_flight} gated reads "
                f"were in flight, expected {self._threshold}"
            )
        return True

    def exit(self) -> None:
        with self._lock:
            self._in_flight -= 1


def test_barrier_proves_warehouse_reads_overlap(monkeypatch, tmp_path):
    """At least four warehouse reads are in flight at once (no timing asserts)."""
    scenario = _happy_scenario()
    serial, _, _ = _make(monkeypatch, tmp_path, scenario, concurrent=False, tag="serial")
    serial_result = _full_sequence(serial, FQN)

    gate = _Gate(threshold=4)
    real = snowflake_semantic_fake.connect()
    adapter = SnowflakeAdapter(
        table_name=FQN,
        connection=_BarrierConnection(real, gate),
        max_concurrency=8,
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
    assert _full_sequence(adapter, FQN) == serial_result
    assert gate.max_in_flight >= 4
    adapter.close()


def _prefetch_thread_names() -> list[str]:
    return [t.name for t in threading.enumerate() if "prefetch" in t.name]


def _assert_no_prefetch_threads() -> None:
    _wait_for(
        lambda: not _prefetch_thread_names(),
        lambda: f"prefetch workers to exit (still alive: {_prefetch_thread_names()})",
    )


def _assert_no_open_cursors(connection) -> None:
    """Every cursor opened is closed: close() returns promptly, workers settle right after."""
    _wait_for(
        lambda: connection.closed_cursors == len(connection.executed),
        lambda: (
            f"every cursor to close ({connection.closed_cursors} of "
            f"{len(connection.executed)} closed)"
        ),
    )


def test_lifecycle_no_leaked_threads_or_cursors(monkeypatch, tmp_path):
    """After the scan, and after an exception mid-scan: no threads, every cursor closed."""
    adapter, _, connection = _make(
        monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="concurrent"
    )
    _full_sequence(adapter, FQN)
    adapter.close()
    assert adapter._prefetch is None
    _assert_no_open_cursors(connection)
    _assert_no_prefetch_threads()

    # Mid-scan exception: usage prefetches a failing dependents read,
    # lineage consumption raises, close still cleans everything up.
    scenario = dict(_happy_scenario())
    scenario["raise_on"] = {
        "OBJECT_DEPENDENCIES": {"type": "OperationalError", "msg": "timeout"},
    }
    adapter, _, connection = _make(monkeypatch, tmp_path, scenario, concurrent=True, tag="failing")
    adapter.get_all_columns(FQN)
    adapter.get_column_usage(FQN, 30)
    result = adapter.get_downstream_consumers(FQN, "A")
    assert isinstance(result, Failed)
    assert re.search("timeout", result.error)
    adapter.close()
    _assert_no_open_cursors(connection)
    _assert_no_prefetch_threads()

    # A second scan context closes the first queue: no threads leak
    # across scans, and the second scan still runs.
    adapter, _, connection = _make(
        monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="second"
    )
    adapter.get_all_columns(FQN)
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
    _assert_no_prefetch_threads()
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    adapter.close()
    _assert_no_prefetch_threads()


def test_kill_switch_serial_mode_has_no_prefetch(monkeypatch, tmp_path):
    adapter, _, _ = _make(monkeypatch, tmp_path, _happy_scenario(), concurrent=False, tag="serial")
    assert adapter.max_concurrency == 1
    assert adapter._prefetch is None
    assert [c.name for c in _full_sequence(adapter, FQN)[0]] == ["A", "B"]
    assert _prefetch_thread_names() == []


def test_max_concurrency_default_and_validation() -> None:
    assert SnowflakeAdapter().max_concurrency == 8
    assert SnowflakeAdapter(max_concurrency=1).max_concurrency == 1
    assert SnowflakeAdapter(max_concurrency=3).max_concurrency == 3
    assert SnowflakeAdapter(max_concurrency=32).max_concurrency == 32
    for bad in (0, -1, 33, 100000, True, 1.5, "2"):
        with pytest.raises(SnowflakeAdapterError, match="max_concurrency"):
            SnowflakeAdapter(max_concurrency=bad)  # type: ignore[arg-type]


def test_max_concurrency_option_beats_env_and_blank_means_unset(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "pass")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    monkeypatch.delenv("SNOWFLAKE_MAX_CONCURRENCY", raising=False)

    assert SnowflakeAdapter.from_options({}).max_concurrency == 8
    assert SnowflakeAdapter.from_options({"max_concurrency": "3"}).max_concurrency == 3
    monkeypatch.setenv("SNOWFLAKE_MAX_CONCURRENCY", "5")
    assert SnowflakeAdapter.from_options({}).max_concurrency == 5
    # Flag beats env; blank flag falls through to env.
    assert SnowflakeAdapter.from_options({"max_concurrency": "3"}).max_concurrency == 3
    assert SnowflakeAdapter.from_options({"max_concurrency": "  "}).max_concurrency == 5
    monkeypatch.delenv("SNOWFLAKE_MAX_CONCURRENCY")
    assert SnowflakeAdapter.from_options({"max_concurrency": "  "}).max_concurrency == 8
    for bad in ("0", "-1", "1.5", "abc", "1_000", "+8", "٣", "33", "100000"):
        monkeypatch.setenv("SNOWFLAKE_MAX_CONCURRENCY", bad)
        with pytest.raises(SnowflakeAdapterError, match="max_concurrency"):
            SnowflakeAdapter.from_options({})
    with pytest.raises(SnowflakeAdapterError, match="max_concurrency"):
        SnowflakeAdapter.from_options({"max_concurrency": "0"})
    # An env-sourced error names the env var, so the fix is findable.
    monkeypatch.setenv("SNOWFLAKE_MAX_CONCURRENCY", "abc")
    with pytest.raises(SnowflakeAdapterError, match="SNOWFLAKE_MAX_CONCURRENCY"):
        SnowflakeAdapter.from_options({})
    monkeypatch.setenv("SNOWFLAKE_MAX_CONCURRENCY", "32")
    assert SnowflakeAdapter.from_options({}).max_concurrency == 32
    assert "max_concurrency" in {spec.key for spec in SnowflakeAdapter.option_specs}


def test_max_concurrency_with_too_many_digits_is_refused_cleanly(monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "pass")
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    with pytest.raises(SnowflakeAdapterError, match="max_concurrency"):
        SnowflakeAdapter.from_options({"max_concurrency": "9" * 5000})


def test_max_concurrency_unknown_option_still_rejected() -> None:
    with pytest.raises(SnowflakeAdapterError, match="Unknown Snowflake option"):
        SnowflakeAdapter.from_options({"max_concurrenc": "2"})


def test_set_scan_context_closes_previous_queue(monkeypatch, tmp_path) -> None:
    """A second scan context closes the first queue (no stale results, no leak)."""
    adapter, _, _ = _make(monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="first")
    first = adapter._prefetch
    assert first is not None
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
    assert adapter._prefetch is not first
    with pytest.raises(RuntimeError, match="closed"):
        first.submit("k", lambda: 1)
    assert not first.contains("k")
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]


def test_lookahead_submits_probe_only(monkeypatch, tmp_path) -> None:
    """Lookahead submits the next table's visibility probe, never its TABLES read.

    The probe is time-insensitive; the TABLES row carries LAST_DDL,
    and reading it a table early would prove a later-added column old.
    Comparison is on canonical tables, so raw config spellings match.
    """
    scenario = {
        "tables": {KEY: _table_entry(), KEY2: _table_entry()},
        "access_history": [],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _, _ = _make(
        monkeypatch,
        tmp_path,
        scenario,
        concurrent=True,
        tables=("dataprune_demo.demo.wide_events", "dataprune_demo.demo.second_events"),
        tag="lookahead",
    )
    spy = _SubmitSpy(adapter)
    adapter.get_all_columns(FQN)
    probe_submitted = any(
        "ACCOUNT_USAGE.TABLES" in sql and params[2] == "SECOND_EVENTS"
        for (sql, params), _ in spy.keys
    )
    tables_submitted = any(
        "INFORMATION_SCHEMA.TABLES" in sql and params[2] == "SECOND_EVENTS"
        for (sql, params), _ in spy.keys
    )
    assert probe_submitted
    assert not tables_submitted


def test_lineage_disabled_submits_no_lineage(monkeypatch, tmp_path) -> None:
    """With lineage off, no lineage reads are ever submitted."""
    adapter, _, _ = _make(
        monkeypatch,
        tmp_path,
        _happy_scenario(),
        concurrent=True,
        tag="lineage-off",
    )
    adapter.set_scan_context(
        ScanContext(
            tables=(FQN,),
            usage_window_days=30,
            min_age_days=30,
            lineage_enabled=False,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    spy = _SubmitSpy(adapter)
    adapter.get_column_usage(FQN, 30)
    _checkpoint(adapter, FQN, 30)
    assert not spy.submitted_sql("OBJECT_DEPENDENCIES")
    assert not spy.submitted_sql("INFORMATION_SCHEMA.VIEWS")


@pytest.mark.parametrize("min_age", [0, 400])
def test_recency_wave_gated_on_min_age(monkeypatch, tmp_path, min_age) -> None:
    """At min_age 0 (vacuous) and > 365 (unprovable), no recency reads run.

    get_all_columns drives wave 2 (the container-rows gate); the
    recency call then covers recency entry (never reached at 0/400).
    A min_age of 400 alone would return before any read, so calling
    only get_recency would make the test vacuous.
    """
    adapter, _, _ = _make(
        monkeypatch,
        tmp_path,
        _happy_scenario(),
        concurrent=True,
        min_age=min_age,
        tag=f"minage{min_age}",
    )
    spy = _SubmitSpy(adapter)
    adapter.get_all_columns(FQN)
    _checkpoint(adapter, FQN, min_age)
    for marker in (
        "CURRENT_ACCOUNT_NAME",
        "SHOW REPLICATION",
        "INFORMATION_SCHEMA.SCHEMATA",
        "INFORMATION_SCHEMA.DATABASES",
        "IN ('SCHEMA', 'DATABASE')",
    ):
        assert not spy.submitted_sql(marker), marker


def test_lineage_not_submitted_before_share_check(monkeypatch, tmp_path) -> None:
    """A shared table submits no lineage reads: the share check gates them.

    A log assertion after close() cannot prove this: close() cancels
    queued reads before they log, so early lineage would be invisible.
    """
    scenario = {
        "tables": {KEY: _table_entry(shared_out=True)},
        "access_history": [],
    }
    adapter, _, _ = _make(monkeypatch, tmp_path, scenario, concurrent=True, tag="shared-spy")
    spy = _SubmitSpy(adapter)
    assert adapter.get_column_usage(FQN, 30) == []
    result = adapter.get_downstream_consumers(FQN, "A")
    assert isinstance(result, Unknown)
    assert re.search("share", result.reason)
    assert not spy.submitted_sql("OBJECT_DEPENDENCIES")
    assert not spy.submitted_sql("INFORMATION_SCHEMA.VIEWS")


def test_connection_factory_called_once_on_main_thread(monkeypatch, tmp_path) -> None:
    """Connection setup runs on the main thread before any worker; workers never connect."""
    calls: list[int] = []
    main_ident = threading.get_ident()
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_happy_scenario()), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)

    def factory():
        calls.append(threading.get_ident())
        return snowflake_semantic_fake.connect()

    adapter = SnowflakeAdapter(table_name=FQN, connection_factory=factory, max_concurrency=8)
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
    spy = _SubmitSpy(adapter)
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    assert len(calls) == 1
    assert calls[0] == main_ident
    assert len(spy.keys) > 0
    adapter.close()


def test_connection_setup_failure_mapped_and_redacted(monkeypatch, tmp_path) -> None:
    """A failing factory raises a mapped, redacted error in both modes (no leak, no traceback)."""

    def factory():
        raise RuntimeError("could not reach myacct123.snowflakecomputing.com for myacct123")

    for concurrent in (False, True):
        adapter = SnowflakeAdapter(
            table_name=FQN,
            connection_factory=factory,
            account="myacct123",
            max_concurrency=8 if concurrent else 1,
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
        with pytest.raises(SnowflakeAdapterError) as excinfo:
            adapter.get_all_columns(FQN)
        message = str(excinfo.value)
        assert "myacct123" not in message
        assert "myacct123.snowflakecomputing.com" not in message
        assert "Failed to open a Snowflake cursor" in message
        assert "*.snowflakecomputing.com" in message
        assert "<account>" in message
        adapter.close()


class _ScenarioMutatingConnection:
    """Wraps a fake connection; mutates the scenario once a marker SQL runs.

    Models a DDL landing mid-scan: the first execution of the marker
    applies ``mutate`` to the shared scenario dict, so later reads see
    the new state.
    """

    def __init__(self, wrapped, marker: str, mutate) -> None:
        self._wrapped = wrapped
        self._marker = marker
        self._mutate = mutate
        self._applied = False

    def cursor(self):
        return _ScenarioMutatingCursor(self._wrapped.cursor(), self)

    def close(self):
        self._wrapped.close()

    def _maybe_mutate(self, sql: str, params) -> None:
        if not self._applied and self._marker in sql:
            self._applied = True
            self._mutate(self._wrapped.scenario, sql, params)


class _ScenarioMutatingCursor:
    def __init__(self, wrapped, owner) -> None:
        self._wrapped = wrapped
        self._owner = owner

    @property
    def description(self):
        return self._wrapped.description

    def execute(self, sql, params=None):
        self._owner._maybe_mutate(sql, params)
        return self._wrapped.execute(sql, params)

    def fetchall(self):
        return self._wrapped.fetchall()

    def close(self):
        self._wrapped.close()


def test_new_column_added_mid_scan_not_proven_old(monkeypatch, tmp_path) -> None:
    """A column added while the previous table is evaluated is not proven old.

    The next table's TABLES read happens at its own start (only the
    visibility probe is prefetched ahead), so its LAST_DDL is fresh:
    a column added after that read cannot pass the age check. Serial
    and concurrent must agree.
    """
    cols4 = [["A", "TEXT"], ["B", "NUMBER"], ["C", "TEXT"], ["D", "TEXT"]]
    scenario = {
        "tables": {
            KEY: _table_entry(columns=[list(c) for c in cols4]),
            KEY2: _table_entry(columns=[list(c) for c in cols4]),
        },
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
            _history_row(
                base=[_base(object_name=FQN2, columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }

    def add_newcol(scenario_dict, sql, params):
        entry = scenario_dict["tables"][KEY2]
        entry["columns"] = [list(c) for c in cols4] + [["NEWCOL", "TEXT"]]
        entry["last_ddl_days_ago"] = 0.0

    def run(concurrent: bool, tag: str):
        scenario_path = tmp_path / f"scenario-{tag}.json"
        scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
        monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
        monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
        real = snowflake_semantic_fake.connect()
        conn = _ScenarioMutatingConnection(real, "COUNT(DISTINCT QUERY_ID)", add_newcol)
        adapter = SnowflakeAdapter(
            table_name=FQN, connection=conn, max_concurrency=8 if concurrent else 1
        )
        adapter.set_scan_context(
            ScanContext(
                tables=(FQN, FQN2),
                usage_window_days=30,
                min_age_days=30,
                lineage_enabled=True,
                now=_SCAN_NOW,
                today=_SCAN_TODAY,
            )
        )
        # Table 1's usage aggregate is the injection point: it runs
        # while table 1 is evaluated, before table 2's meta read.
        _full_sequence(adapter, FQN)
        recency2 = _checkpoint(adapter, FQN2, 30)
        columns2 = adapter.get_all_columns(FQN2)
        adapter.close()
        return columns2, recency2

    serial_columns, serial_recency = run(False, "serial")
    concurrent_columns, concurrent_recency = run(True, "concurrent")
    assert "NEWCOL" in [c.name for c in serial_columns]
    assert "NEWCOL" in [c.name for c in concurrent_columns]
    # Table 2's fresh LAST_DDL vetoes every observed column in both
    # modes (no explaining DDL entry), so the two runs agree exactly;
    # the added column is never proven old.
    assert serial_recency.columns == concurrent_recency.columns
    assert serial_recency.status == concurrent_recency.status
    assert "NEWCOL" not in concurrent_recency.columns
    assert "NEWCOL" in concurrent_recency.unproven_reasons


class _FailOnceConnection:
    """Wraps a fake connection; the first matching execute raises, then succeeds."""

    def __init__(self, wrapped, marker) -> None:
        self._wrapped = wrapped
        self._marker = marker
        self._failed = False

    def cursor(self):
        return _FailOnceCursor(self._wrapped.cursor(), self)

    def close(self):
        self._wrapped.close()

    def _maybe_fail(self, sql: str) -> None:
        if not self._failed and self._marker(sql):
            self._failed = True
            raise snowflake_semantic_fake.OperationalError(msg="boom", errno=999)


class _FailOnceCursor:
    def __init__(self, wrapped, owner) -> None:
        self._wrapped = wrapped
        self._owner = owner

    @property
    def description(self):
        return self._wrapped.description

    def execute(self, sql, params=None):
        self._owner._maybe_fail(sql)
        return self._wrapped.execute(sql, params)

    def fetchall(self):
        return self._wrapped.fetchall()

    def close(self):
        self._wrapped.close()


def _is_usage_sentinel(sql: str) -> bool:
    return (
        "SELECT DISTINCT QUERY_ID" in sql
        and "LIMIT 11" in sql
        and "OBJECT_MODIFIED_BY_DDL" not in sql
    )


_MARKERS = {
    "sentinel": _is_usage_sentinel,
    "views": lambda sql: "INFORMATION_SCHEMA.VIEWS" in sql,
    "container_rows": lambda sql: "IN ('SCHEMA', 'DATABASE')" in sql,
    "deps": lambda sql: "OBJECT_DEPENDENCIES" in sql,
}


def _sticky_outcome(adapter, marker: str):
    """Per-call outcomes for one fail-once marker: (ok, value) or (raise, type)."""
    outcomes = []

    def attempt(fn):
        try:
            outcomes.append(("ok", fn()))
        except Exception as exc:  # noqa: BLE001 - outcomes compare error kinds
            outcomes.append(("raise", type(exc).__name__))

    if marker == "sentinel":
        attempt(lambda: {m.name: m.query_count for m in _usage(adapter, FQN, 30)})
        attempt(lambda: {m.name: m.query_count for m in _usage(adapter, FQN2, 30)})
    elif marker == "views":
        attempt(lambda: adapter.get_downstream_consumers(FQN, "A"))
        attempt(lambda: adapter.get_downstream_consumers(FQN2, "A"))
    elif marker == "container_rows":
        # A container-rows failure surfaces as checkpoint_query_failed,
        # not a raise: capture (status, columns) to see it.
        attempt(lambda: (lambda r: (r.status, r.columns))(_checkpoint(adapter, FQN, 30)))
        attempt(lambda: (lambda r: (r.status, r.columns))(_checkpoint(adapter, FQN2, 30)))
    elif marker == "deps":
        attempt(lambda: adapter.get_downstream_consumers(FQN, "A"))
        attempt(lambda: adapter.get_downstream_consumers(FQN, "B"))
    return outcomes


@pytest.mark.parametrize("marker", ["sentinel", "views", "container_rows", "deps"])
def test_transient_failure_retried_like_serial(monkeypatch, tmp_path, marker) -> None:
    """A transient failure is retried on the next consumer, exactly as serial does.

    A failed prefetched read must not stay cached: the next consumer
    of the same key re-executes. Without eviction, later tables (or
    later columns) would inherit the first failure's verdict.
    """
    scenario = {
        "tables": {KEY: _table_entry(), KEY2: _table_entry()},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
            _history_row(
                base=[_base(object_name=FQN2, columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }

    def run(concurrent: bool, tag: str):
        scenario_path = tmp_path / f"scenario-{tag}.json"
        scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
        monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
        monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
        real = snowflake_semantic_fake.connect()
        conn = _FailOnceConnection(real, _MARKERS[marker])
        adapter = SnowflakeAdapter(
            table_name=FQN, connection=conn, max_concurrency=8 if concurrent else 1
        )
        adapter.set_scan_context(
            ScanContext(
                tables=(FQN, FQN2),
                usage_window_days=30,
                min_age_days=30,
                lineage_enabled=True,
                now=_SCAN_NOW,
                today=_SCAN_TODAY,
            )
        )
        outcomes = _sticky_outcome(adapter, marker)
        adapter.close()
        return outcomes

    serial = run(False, "serial")
    concurrent = run(True, "concurrent")
    if marker == "container_rows":
        assert serial[0][1][0] == "checkpoint_query_failed"
        assert serial[1][1] == ("ok", {"A", "B"})
    elif marker == "sentinel":
        assert serial[0][0] == "raise"
        assert serial[1][0] == "ok"
    else:
        # Lineage failures are Failed values, not raises: the first
        # consumer sees the failure, the retry succeeds.
        assert serial[0][0] == "ok"
        assert isinstance(serial[0][1], Failed)
        assert serial[1][0] == "ok"
        assert isinstance(serial[1][1], Known)
    assert concurrent == serial


class _CliSnowflake(SnowflakeAdapter):
    """Snowflake adapter wired to the semantic fake, for CLI-level tests."""

    SUBMITS: list = []
    # Capability declarations read own-class only; mirror the
    # production adapter's declaration on this subclass.
    declared_capabilities = dict(SnowflakeAdapter.declared_capabilities)

    @classmethod
    def driver_available(cls) -> bool:
        return True

    def _connect(self):
        return self._session.connect(lambda: snowflake_semantic_fake.connect(), lambda conn: None)

    def _prefetch_reads(self, queries, *, table, retain=False):
        self.SUBMITS.extend(queries)
        super()._prefetch_reads(queries, table=table, retain=retain)


def test_cli_two_table_scan_prefetches_next_probe(tmp_path, monkeypatch, cli_runner) -> None:
    """CLI two-table scan: the next table's probe is submitted during the current table.

    The config names are raw spellings (lowercase FQN, bare name with
    database/schema defaults), so this also proves the lookahead
    compares canonical tables. The probe for table 2 must be
    submitted before table 1's usage aggregate.
    """
    _CliSnowflake.SUBMITS.clear()
    monkeypatch.setitem(ADAPTER_REGISTRY, "clisf", _CliSnowflake)
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "pass")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "DATAPRUNE_DEMO")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "DEMO")
    scenario = {
        "tables": {KEY: _table_entry(), KEY2: _table_entry()},
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
            _history_row(
                base=[_base(object_name=FQN2, columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "clisf"},
                "tables": [
                    {"name": "dataprune_demo.demo.wide_events"},
                    {"name": "second_events"},
                ],
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--no-notify", "--config", str(config_path), "--max-prune-fraction", "1.0"],
    )
    assert result.exit_code == 0, result.stdout

    def index_of(marker: str, params_pred) -> int:
        for i, (sql, params) in enumerate(_CliSnowflake.SUBMITS):
            if marker in sql and params_pred(params):
                return i
        raise AssertionError(f"no {marker} submission")

    probe = index_of("ACCOUNT_USAGE.TABLES", lambda p: p[2] == "SECOND_EVENTS")
    agg = index_of("COUNT(DISTINCT QUERY_ID)", lambda p: "WIDE_EVENTS" in str(p))
    assert probe < agg


@pytest.mark.parametrize("is_dynamic", [None, "MAYBE", "NO"])
def test_cli_scan_unreadable_dynamic_flag_keeps_columns(
    tmp_path, monkeypatch, cli_runner, is_dynamic
) -> None:
    """End to end: an unreadable IS_DYNAMIC leaves the kind unknown, so nothing prunes."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "clisf", _CliSnowflake)
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "acct")
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "pass")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", DB)
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", SCH)
    scenario = {
        "tables": {
            KEY: _table_entry(
                columns=[["A", "TEXT"], ["X", "TEXT"]],
                last_ddl_days_ago=200.0,
                is_dynamic=is_dynamic,
            )
        },
        "access_history": [_read_history(5.0, ["A"], "recent_a")],
        "dependencies": [],
        "views": {DB: []},
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "clisf"},
                "lineage_guard": {"enabled": True},
                "circuit_breaker": {"enabled": True, "max_prune_fraction": 1.0},
                "recency_guard": {"min_age_days": 90},
            }
        ),
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config_path),
            "--table",
            FQN,
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.stdout
    if is_dynamic != "NO":
        # The damaged cell is named under its own warning key,
        # verdicts and exit code are unchanged, no data-source
        # failure is recorded, and no message advises disabling
        # the guard or claims the source could not be read.
        assert "IS_DYNAMIC flag could not be read" in result.stdout
        assert "snowflake_column_kind" in result.stdout
        assert "column_kind: False" not in result.stdout
        assert "the adapter's warnings give the reason" in result.stdout
        assert "could not be read" not in result.stdout.replace(
            "IS_DYNAMIC flag could not be read", ""
        )
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.stdout
    record = json.loads(track.read_text(encoding="utf-8").splitlines()[-1])
    if is_dynamic == "NO":
        assert "X" in record["prunable"]
    else:
        assert record["prunable"] == []
        assert record["data_source_failures"] == []
        warnings = record["warnings"]
        assert "IS_DYNAMIC flag could not be read" in warnings["snowflake_column_kind"]
        assert "IS_DYNAMIC" not in warnings.get("snowflake_usage_quality", "")


def test_grants_submitted_at_usage_not_wave_2(monkeypatch, tmp_path) -> None:
    """The share check reads at usage entry, not a table early (its window must not widen)."""
    adapter, _, _ = _make(monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="grants")
    spy = _SubmitSpy(adapter)
    adapter.get_all_columns(FQN)
    assert not spy.submitted_sql("SHOW GRANTS")
    adapter.get_column_usage(FQN, 30)
    assert spy.submitted_sql("SHOW GRANTS")


def test_recency_setup_submitted_at_recency_not_wave_2(monkeypatch, tmp_path) -> None:
    """Recency setup reads start at recency entry, not a table early."""
    adapter, _, _ = _make(monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="setup")
    spy = _SubmitSpy(adapter)
    adapter.get_all_columns(FQN)
    adapter.get_column_usage(FQN, 30)
    for marker in (
        "CURRENT_ACCOUNT_NAME",
        "SHOW REPLICATION",
        "INFORMATION_SCHEMA.SCHEMATA",
        "INFORMATION_SCHEMA.DATABASES",
    ):
        assert not spy.submitted_sql(marker), marker
    _checkpoint(adapter, FQN, 30)
    for marker in (
        "CURRENT_ACCOUNT_NAME",
        "SHOW REPLICATION",
        "INFORMATION_SCHEMA.SCHEMATA",
        "INFORMATION_SCHEMA.DATABASES",
    ):
        assert spy.submitted_sql(marker), marker


def test_lineage_submitted_at_recency_not_usage(monkeypatch, tmp_path) -> None:
    """Lineage reads start at recency entry, not at usage (their window starts at recency)."""
    adapter, _, _ = _make(monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="linrec")
    spy = _SubmitSpy(adapter)
    adapter.get_all_columns(FQN)
    adapter.get_column_usage(FQN, 30)
    assert not spy.submitted_sql("OBJECT_DEPENDENCIES")
    assert not spy.submitted_sql("INFORMATION_SCHEMA.VIEWS")
    _checkpoint(adapter, FQN, 30)
    assert spy.submitted_sql("OBJECT_DEPENDENCIES")
    assert spy.submitted_sql("INFORMATION_SCHEMA.VIEWS")


def test_recency_entry_wave_is_submitted(monkeypatch, tmp_path) -> None:
    """Recency entry submits its setup wave (it must not silently never run)."""
    adapter, _, _ = _make(monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="recwave")
    spy = _SubmitSpy(adapter)
    _checkpoint(adapter, FQN, 30)
    assert spy.submitted_sql("CURRENT_ACCOUNT_NAME")
    assert spy.submitted_sql("SHOW REPLICATION")


def test_previous_table_unconsumed_reads_discarded(monkeypatch, tmp_path) -> None:
    """The next table's wave 1 discards the previous table's unconsumed speculative reads."""
    scenario = {
        "tables": {KEY: _table_entry(), KEY2: _table_entry()},
        "access_history": [
            _history_row(
                query_id="bad",
                base=[_base(object_name="TRUNCATED", columns=[])],
            ),
            _history_row(
                base=[_base(object_name=FQN2, columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _, _ = _make(
        monkeypatch,
        tmp_path,
        scenario,
        concurrent=True,
        tables=(FQN, FQN2),
        tag="discard",
    )
    queue = adapter._prefetch
    discarded: list[list] = []
    orig_discard = queue.discard

    def spied_discard(keys):
        discarded.append(sorted(keys, key=lambda k: k[0]))
        return orig_discard(keys)

    queue.discard = spied_discard
    # Sentinel hit on table 1: probe + aggregate are submitted but never consumed.
    assert adapter.get_column_usage(FQN, 30) == []
    # Starting table 2 discards them.
    adapter.get_all_columns(FQN2)
    assert discarded, "discard never ran at the next table's wave 1"
    flat = [key for keys in discarded for key in keys]
    assert any("COUNT(DISTINCT QUERY_ID)" in sql for sql, _ in flat)


def test_close_returns_promptly_despite_wedged_worker(monkeypatch, tmp_path) -> None:
    """close() never waits on the warehouse: a wedged worker cannot stall it."""
    started = threading.Event()
    release = threading.Event()
    # A cursor that blocks with no request id (cancel skips it):
    # close() must still return promptly.

    class _WedgedCursor:
        def __init__(self) -> None:
            self.description = []
            self._clocked = False

        def execute(self, sql, params=None):
            if sql == _WAREHOUSE_CLOCK_SQL:
                # The warehouse clock check is a trivial round-trip:
                # only the wedged read blocks.
                self._clocked = True
                return self
            started.set()
            release.wait()
            return self

        def fetchall(self):
            if self._clocked:
                from datetime import UTC, datetime

                return [(datetime.now(UTC),)]
            return []

        def close(self):
            pass

    class _WedgedConnection:
        def cursor(self):
            return _WedgedCursor()

        def close(self):
            pass

    adapter = SnowflakeAdapter(table_name=FQN, connection=_WedgedConnection(), max_concurrency=2)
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
    conn = adapter._connection_for_read()
    # Force a submit so a worker picks up the wedged read.
    adapter._prefetch.submit("wedged", lambda: adapter._execute_on(conn, "SELECT 1", ()))
    assert started.wait(timeout=5)
    started_at = time.monotonic()
    adapter.close()
    assert time.monotonic() - started_at < 5
    # Let the wedged worker finish so the suite stays clean.
    release.set()
    _assert_no_prefetch_threads()


def test_submit_failure_falls_back_to_synchronous(monkeypatch, tmp_path) -> None:
    """A submit failure can never fail a read serial would perform: it runs synchronously."""
    adapter, _, _ = _make(monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="subfail")
    queue = adapter._prefetch

    def boom(*args, **kwargs):
        raise RuntimeError("no new thread")

    queue.submit = boom
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    assert adapter.get_column_usage(FQN, 30) != []


def test_workers_never_call_connect(monkeypatch, tmp_path) -> None:
    """Worker callables never connect: all _connect calls are on the main thread."""
    adapter, _, _ = _make(
        monkeypatch, tmp_path, _happy_scenario(), concurrent=True, tag="noconnect"
    )
    main_ident = threading.get_ident()
    idents: list[int] = []
    orig_connect = adapter._connect

    def spied_connect():
        idents.append(threading.get_ident())
        return orig_connect()

    adapter._connect = spied_connect
    _full_sequence(adapter, FQN)
    assert idents, "expected at least one _connect call"
    assert all(ident == main_ident for ident in idents)


class _BlockingDepsConnection:
    """Wraps a fake connection; the dependents read blocks until cancelled by request id."""

    # Real connector shape: the default paramstyle is pyformat.
    is_pyformat = True

    def __init__(self, wrapped) -> None:
        self._wrapped = wrapped
        self._lock = threading.Lock()
        self._inflight: dict = {}
        self.cancelled: list = []
        # Set once the dependents read is executing: blocked here with
        # its request id assigned, so a cancel round can reach it.
        self.dependents_in_flight = threading.Event()

    def cursor(self):
        return _BlockingDepsCursor(self._wrapped.cursor(), self)

    def _register(self, cursor, sql, request_id, event) -> None:
        with self._lock:
            self._inflight[request_id] = (cursor, sql, event)
        self.dependents_in_flight.set()

    def wait_dependents_in_flight(self) -> None:
        """Wait until a worker is executing the dependents read.

        Prefetching only submits the read: a worker starts it when the
        pool gets to it, which on a loaded machine can be after the scan
        ends. A read still queued then is dropped, never started, so
        there is nothing to cancel. A hang guard, not an ordering
        assumption: it fails by name if the read never starts.
        """
        if not self.dependents_in_flight.wait(timeout=60):
            pytest.fail("the dependents read never started")

    def _unregister(self, request_id) -> None:
        with self._lock:
            self._inflight.pop(request_id, None)

    def _cancel_query(self, sql, request_id):
        with self._lock:
            entry = self._inflight.get(request_id)
        # Strict match: only the exact (interpolated) SQL the server
        # saw cancels; a %s template matches nothing.
        if entry is None or entry[1] != sql:
            return {"success": False}
        self.cancelled.append(request_id)
        entry[2].set()
        return {"success": True}

    def close(self):
        self._wrapped.close()


class _BlockingDepsCursor:
    def __init__(self, wrapped, owner) -> None:
        self._wrapped = wrapped
        self._owner = owner
        self._request_id = None
        self._event = threading.Event()

    @property
    def description(self):
        return self._wrapped.description

    def _preprocess_pyformat_query(self, sql, params=None):
        return self._wrapped._preprocess_pyformat_query(sql, params)

    def execute(self, sql, params=None):
        if "OBJECT_DEPENDENCIES" in sql:
            # Register the interpolated text: that is what the
            # server saw and what a strict cancel must send.
            sent = self._preprocess_pyformat_query(sql, params)
            self._request_id = uuid.uuid4()
            self._owner._register(self, sent, self._request_id, self._event)
            try:
                self._event.wait(timeout=30)
                raise RuntimeError("query cancelled")
            finally:
                self._owner._unregister(self._request_id)
        return self._wrapped.execute(sql, params)

    def fetchall(self):
        return self._wrapped.fetchall()

    def close(self):
        self._wrapped.close()


def test_scan_end_cancels_unconsumed_reads(monkeypatch, tmp_path) -> None:
    """Scan end cancels unconsumed reads by request id instead of waiting for them.

    All columns used: lineage never evaluates, so the dependents read
    (submitted at recency entry) is never consumed. close() must
    cancel it, not wait for it.
    """
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [
            _history_row(
                base=[
                    _base(
                        columns=[
                            {"columnName": "A", "columnId": 1},
                            {"columnName": "B", "columnId": 2},
                        ]
                    )
                ]
            ),
        ],
        "dependencies": [],
        "views": {DB: []},
    }
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    real = snowflake_semantic_fake.connect()
    conn = _BlockingDepsConnection(real)
    adapter = SnowflakeAdapter(table_name=FQN, connection=conn, max_concurrency=8)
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
    # Both columns used (kept) and old: no lineage evaluation follows.
    assert adapter.get_column_usage(FQN, 30) != []
    assert _checkpoint(adapter, FQN, 30).columns == {"A", "B"}
    conn.wait_dependents_in_flight()
    started_at = time.monotonic()
    adapter.close()
    assert time.monotonic() - started_at < 5
    assert conn.cancelled, "scan end must cancel the unconsumed dependents read"
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")


def test_group_member_reads_cached_per_scan(monkeypatch, tmp_path) -> None:
    """Group-member reads run once per scan: the second table's recency skips the cached group.

    The second table is in a different database, so its secondary
    refusal is not cached (unlike the same-database case, which
    short-circuits before the group check) and it reaches the
    group-member prefetch — where the per-scan group cache skips it.
    """
    fqn3 = "DATAPRUNE_DEMO2.DEMO.WIDE_EVENTS"
    key3 = "DATAPRUNE_DEMO2\x1fDEMO\x1fWIDE_EVENTS"
    scenario = {
        "tables": {KEY: _table_entry(), key3: _table_entry()},
        "access_history": [],
        "replication": [],
        "replication_groups": [["my_account1", "RG1", "REPLICATION", False, "XY12345", "myorg"]],
        "group_members": {"RG1": ["OTHER_DB"]},
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _, _ = _make(
        monkeypatch,
        tmp_path,
        scenario,
        concurrent=True,
        tables=(FQN, fqn3),
        tag="groups",
    )
    spy = _SubmitSpy(adapter)
    _checkpoint(adapter, FQN, 30)
    _checkpoint(adapter, fqn3, 30)
    member_submits = [key for (key, _) in spy.keys if "SHOW DATABASES IN" in key[0]]
    assert len(member_submits) == 1


def test_close_closes_queue_before_connection(monkeypatch, tmp_path) -> None:
    """close() closes the queue (then cancels in-flight reads) before the (owned) connection."""
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_happy_scenario()), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    real = snowflake_semantic_fake.connect()
    events: list[str] = []

    class _RecordingConnection:
        def __init__(self, wrapped) -> None:
            self._wrapped = wrapped

        def cursor(self):
            return self._wrapped.cursor()

        def close(self):
            events.append("conn")
            self._wrapped.close()

    recording = _RecordingConnection(real)
    adapter = SnowflakeAdapter(
        table_name=FQN,
        connection_factory=lambda: recording,
        max_concurrency=8,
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
    _full_sequence(adapter, FQN)
    queue = adapter._prefetch
    assert queue is not None
    orig_close = queue.close

    def spied_close(*args, **kwargs):
        events.append("queue")
        return orig_close(*args, **kwargs)

    queue.close = spied_close
    adapter.close()
    assert events == ["queue", "conn"]


class _CancelProbeConnection:
    """Fake connection for cancel tests: cursors block until cancelled.

    ``block_reads``: execute blocks on an event (released by a
    successful cancel) instead of delegating. ``id_delay`` assigns
    the request id that many seconds after execute starts (0:
    immediately); ``never_assign`` leaves it None forever.
    ``_cancel_query`` strict-matches the exact (interpolated) SQL
    plus request id, waits ``cancel_delay``, then optionally blocks
    on ``cancel_block`` to model a hung network call. ``close_began``
    (an event set when close() starts) lets a test prove no read
    starts after close() begins: every execute entry after it is
    recorded in ``late_starts``.
    """

    is_pyformat = True

    def __init__(
        self,
        wrapped,
        *,
        block_reads: bool = True,
        id_delay: float = 0.0,
        never_assign: bool = False,
        cancel_delay: float = 0.0,
        cancel_block: threading.Event | None = None,
        cancel_hang: bool = False,
        cancel_raises: bool = False,
        close_began: threading.Event | None = None,
    ) -> None:
        self._wrapped = wrapped
        self._lock = threading.Lock()
        self._inflight: dict = {}
        self._events: list[threading.Event] = []
        self.starts: list[str] = []
        self.late_starts: list[str] = []
        self.cancel_calls: list = []
        self.cancel_attempts: list = []
        self.cancelled: list = []
        self._block_reads = block_reads
        self._id_delay = id_delay
        self._never_assign = never_assign
        self._cancel_delay = cancel_delay
        self._cancel_block = cancel_block
        self._cancel_hang = cancel_hang
        self._cancel_raises = cancel_raises
        self._close_began = close_began

    def cursor(self):
        return _CancelProbeCursor(self._wrapped.cursor(), self)

    def _register(self, cursor, sql, request_id, event) -> None:
        with self._lock:
            self._inflight[request_id] = (cursor, sql, event)

    def _unregister(self, request_id) -> None:
        with self._lock:
            self._inflight.pop(request_id, None)

    def _cancel_query(self, sql, request_id):
        # Every attempt is recorded, including ones for finished
        # reads the adapter should never have tried to cancel.
        self.cancel_attempts.append((sql, request_id))
        if self._cancel_raises:
            raise RuntimeError("cancel failed")
        with self._lock:
            entry = self._inflight.get(request_id)
        if entry is None or entry[1] != sql:
            return {"success": False}
        self.cancel_calls.append(request_id)
        if self._cancel_delay:
            time.sleep(self._cancel_delay)
        if self._cancel_hang:
            # Sleep-loop on the release event: time.sleep restarts
            # after a signal in a non-main thread, so this hang
            # survives SIGINT (an Event.wait would be interrupted
            # by it and the cancel would end spuriously).
            while self._cancel_block is not None and not self._cancel_block.is_set():
                time.sleep(0.05)
        elif self._cancel_block is not None:
            self._cancel_block.wait(timeout=30)
        self.cancelled.append(request_id)
        entry[2].set()
        return {"success": True}

    def release_all(self) -> None:
        """Release every blocked cursor (test cleanup)."""
        with self._lock:
            events = list(self._events)
        for event in events:
            event.set()

    def close(self):
        self._wrapped.close()


class _CancelProbeCursor:
    def __init__(self, wrapped, owner: _CancelProbeConnection) -> None:
        self._wrapped = wrapped
        self._owner = owner
        self._request_id = None
        self._event = threading.Event()

    @property
    def description(self):
        return self._wrapped.description

    def _preprocess_pyformat_query(self, sql, params=None):
        return self._wrapped._preprocess_pyformat_query(sql, params)

    def execute(self, sql, params=None):
        owner = self._owner
        with owner._lock:
            owner.starts.append(sql)
            if owner._close_began is not None and owner._close_began.is_set():
                owner.late_starts.append(sql)
            owner._events.append(self._event)
        if sql == _WAREHOUSE_CLOCK_SQL:
            # The warehouse clock check is a trivial round-trip, not
            # a long-running read: it never blocks behind
            # block_reads, so connection setup stays prompt.
            return self._wrapped.execute(sql, params)
        sent = self._preprocess_pyformat_query(sql, params)
        if owner._never_assign:
            if owner._block_reads:
                self._event.wait(timeout=10)
                raise RuntimeError("query cancelled")
            return self._wrapped.execute(sql, params)

        def _assign() -> None:
            self._request_id = uuid.uuid4()
            owner._register(self, sent, self._request_id, self._event)

        if owner._id_delay:
            threading.Timer(owner._id_delay, _assign).start()
        else:
            _assign()
        try:
            if owner._block_reads:
                if not self._event.wait(timeout=10):
                    raise TimeoutError("no cancel arrived")
                raise RuntimeError("query cancelled")
            return self._wrapped.execute(sql, params)
        finally:
            owner._unregister(self._request_id)

    def fetchall(self):
        return self._wrapped.fetchall()

    def close(self):
        self._wrapped.close()


def _wait_for(condition, what: str | Callable[[], str], *, timeout: float = 60.0) -> None:
    """Wait for a readiness predicate (no fixed sleeps in tests).

    A hang guard, not an ordering assumption: on timeout it fails
    by name, saying what never happened. ``what`` may be a callable,
    built at failure time, to report the state that was still wrong.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    label = what() if callable(what) else what
    pytest.fail(f"{label}: not reached within {timeout:g} s")


def _write_scenario(monkeypatch, tmp_path) -> None:
    """Point the semantic fake at the happy-path scenario (before connect())."""
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_happy_scenario()), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)


def _probe_adapter(monkeypatch, tmp_path, conn, *, max_concurrency: int) -> SnowflakeAdapter:
    _write_scenario(monkeypatch, tmp_path)
    adapter = SnowflakeAdapter(table_name=FQN, connection=conn, max_concurrency=max_concurrency)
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
    return adapter


def test_close_starts_no_read_after_close_begins(monkeypatch, tmp_path) -> None:
    """close() closes the queue first, so no read starts after close() begins.

    With the old order (cancel first), the first cancel frees a
    worker that picks up a pending read — a statement starting
    after the signal that is never cancelled. The cancel round-trip
    is deliberately slow (0.3 s) so the old order reliably shows it.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    close_began = threading.Event()
    conn = _CancelProbeConnection(real, cancel_delay=0.3, close_began=close_began)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    for index in range(3):
        adapter._prefetch.submit(
            f"read-{index}",
            functools.partial(adapter._execute_on, handle, "SELECT %s", (index,)),
        )
    _wait_for(lambda: len(conn._inflight) == 2, "both reads in flight")
    close_began.set()
    started_at = time.monotonic()
    adapter.close()
    assert time.monotonic() - started_at < 5
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")
    assert conn.late_starts == []
    # The warehouse clock check plus the two submitted reads.
    assert len(conn.starts) == 3
    assert len(conn.cancelled) == 2


def test_cancel_calls_run_concurrently_under_one_deadline(monkeypatch, tmp_path) -> None:
    """A hanging cancel cannot stall close(): cancels share one ~2 s deadline.

    The cancel POST has no timeout of its own; sequential or
    unbounded cancels would let one hung network call stall
    Ctrl-C for the connector's retry budget.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    cancel_block = threading.Event()
    conn = _CancelProbeConnection(real, cancel_block=cancel_block)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    adapter._prefetch.submit(
        "read-0", functools.partial(adapter._execute_on, handle, "SELECT %s", (0,))
    )
    _wait_for(lambda: len(conn._inflight) == 1, "the read in flight")
    finished: list[float] = []

    def _close() -> None:
        started_at = time.monotonic()
        adapter.close()
        finished.append(time.monotonic() - started_at)

    thread = threading.Thread(target=_close, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "close() hung on a hanging cancel"
    assert finished and finished[0] < 5
    # close() attempted the cancel (it is still hung on cancel_block).
    assert len(conn.cancel_calls) == 1
    # Release the hung cancel so the worker finishes and the suite stays clean.
    cancel_block.set()
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")
    # The released cancel, not the fake read's own timeout, freed the read.
    assert len(conn.cancelled) == 1


def test_second_scan_context_cancels_previous_reads(monkeypatch, tmp_path) -> None:
    """A second set_scan_context uses the same cancel + no-wait teardown as close().

    The previous scan's still-running reads must be cancelled, not
    drained: the old code called previous.close() with wait=True.
    """
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_happy_scenario()), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    real = snowflake_semantic_fake.connect()
    conn = _BlockingDepsConnection(real)
    adapter = SnowflakeAdapter(table_name=FQN, connection=conn, max_concurrency=8)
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
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    assert adapter.get_column_usage(FQN, 30) != []
    # Recency submits the dependents read, which blocks until cancelled.
    assert _checkpoint(adapter, FQN, 30).columns == {"A", "B"}
    conn.wait_dependents_in_flight()
    started_at = time.monotonic()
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
    assert time.monotonic() - started_at < 5
    assert conn.cancelled, "second scan context must cancel the previous scan's reads"
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")
    assert [c.name for c in adapter.get_all_columns(FQN)] == ["A", "B"]
    adapter.close()


def test_finished_reads_are_never_cancelled(monkeypatch, tmp_path) -> None:
    """Unregistering: a read that finished is never cancelled.

    Without unregistering, close() would see the finished cursors
    still registered (their request ids stay set) and attempt to
    cancel them.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    conn = _CancelProbeConnection(real, block_reads=False)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=8)
    assert [c.name for c in _full_sequence(adapter, FQN)[0]] == ["A", "B"]
    adapter.close()
    assert conn.cancel_attempts == []


def test_late_request_id_is_polled_not_missed(monkeypatch, tmp_path) -> None:
    """A request id assigned shortly after execute starts is still cancelled.

    The connector assigns the id just before sending; close()
    must poll briefly for it instead of snapshotting once.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    conn = _CancelProbeConnection(real, id_delay=0.1)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    adapter._prefetch.submit(
        "read-0", functools.partial(adapter._execute_on, handle, "SELECT %s", (0,))
    )
    _wait_for(lambda: len(adapter._inflight_cursors) == 1, "the read registered")
    started_at = time.monotonic()
    adapter.close()
    assert time.monotonic() - started_at < 5
    assert len(conn.cancelled) == 1
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")


def test_cursor_that_never_assigns_request_id_does_not_block_close(monkeypatch, tmp_path) -> None:
    """A cursor that never assigns a request id bounds the poll.

    The poll must time out (0.25 s), not wait forever for an id
    that never comes; and with no id, no cancel is attempted.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    conn = _CancelProbeConnection(real, never_assign=True)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    adapter._prefetch.submit(
        "read-0", functools.partial(adapter._execute_on, handle, "SELECT %s", (0,))
    )
    _wait_for(lambda: len(adapter._inflight_cursors) == 1, "the read registered")
    finished: list[float] = []

    def _close() -> None:
        started_at = time.monotonic()
        adapter.close()
        finished.append(time.monotonic() - started_at)

    thread = threading.Thread(target=_close, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "close() hung polling for a request id that never comes"
    assert finished and finished[0] < 5
    assert conn.cancel_calls == []
    conn.release_all()
    _wait_for(lambda: _prefetch_thread_names() == [], "prefetch workers to exit")


class _RecordingThread(threading.Thread):
    """``threading.Thread`` that records (name, daemon) of every thread it creates."""

    created: list = []

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        _RecordingThread.created.append((self.name, self.daemon))


def test_cancel_threads_are_daemon(monkeypatch, tmp_path) -> None:
    """Cancels run on daemon threads, so a hung cancel never blocks process exit.

    The test records the threads the adapter creates during
    close() and asserts the cancel thread is a daemon thread — no
    wait for process exit needed. A non-daemon cancel thread
    would hold the process until the cancel endpoint returns.
    """
    _RecordingThread.created.clear()
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    conn = _CancelProbeConnection(real)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    adapter._prefetch.submit(
        "read-0", functools.partial(adapter._execute_on, handle, "SELECT %s", (0,))
    )
    _wait_for(lambda: len(conn._inflight) == 1, "the read in flight")
    monkeypatch.setattr(threading, "Thread", _RecordingThread)
    adapter.close()
    cancel_threads = [
        (name, daemon) for name, daemon in _RecordingThread.created if name == "snowflake-cancel"
    ]
    assert cancel_threads, "close() created no cancel thread"
    assert all(daemon is True for _, daemon in cancel_threads)


def test_three_hung_cancels_share_one_total_deadline(monkeypatch, tmp_path) -> None:
    """Three hung cancels return within one shared deadline, not one per cancel.

    The cancels run concurrently and are joined against a single
    total deadline: with a per-cancel deadline, three hung
    cancels would take three deadlines to give up.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    cancel_block = threading.Event()
    conn = _CancelProbeConnection(real, cancel_block=cancel_block)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=3)
    handle = adapter._connection_for_read()
    for index in range(3):
        adapter._prefetch.submit(
            f"read-{index}",
            functools.partial(adapter._execute_on, handle, "SELECT %s", (index,)),
        )
    _wait_for(lambda: len(conn._inflight) == 3, "all three reads in flight")
    finished: list[float] = []

    def _close() -> None:
        started_at = time.monotonic()
        adapter.close()
        finished.append(time.monotonic() - started_at)

    thread = threading.Thread(target=_close, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive(), "close() hung on hung cancels"
    assert finished and finished[0] < 5
    # close() attempted all three cancels (each still hung on cancel_block).
    assert len(conn.cancel_calls) == 3
    cancel_block.set()
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")
    # The released cancels, not the fake reads' own timeout, freed the reads.
    assert len(conn.cancelled) == 3


def test_cancel_thread_exceptions_are_swallowed(monkeypatch, tmp_path) -> None:
    """A cancel that raises is swallowed: the thread exception hook is never called.

    The hook is patched with a recorder: an escaping exception
    would reach it (and print a traceback). Capturing stderr
    cannot observe this under pytest, which intercepts thread
    tracebacks into its own warning.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    conn = _CancelProbeConnection(real, cancel_raises=True)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    adapter._prefetch.submit(
        "read-0", functools.partial(adapter._execute_on, handle, "SELECT %s", (0,))
    )
    _wait_for(lambda: len(conn._inflight) == 1, "the read in flight")
    calls: list = []
    monkeypatch.setattr(threading, "excepthook", lambda args: calls.append(args))
    adapter.close()
    # The cancel was attempted and raised; nothing reached the hook.
    assert len(conn.cancel_attempts) == 1
    assert calls == []
    conn.release_all()
    _wait_for(lambda: _prefetch_thread_names() == [], "prefetch workers to exit")


def test_second_cancel_round_sends_no_new_cancels(monkeypatch, tmp_path) -> None:
    """A second cancel round while the first is still waiting sends no new cancels.

    The first round clears the registry when it starts, so a
    re-entrant close (for example the exit backstop) finds
    nothing to cancel and skips the round instead of waiting again.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    cancel_block = threading.Event()
    conn = _CancelProbeConnection(real, cancel_block=cancel_block)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    adapter._prefetch.submit(
        "read-0", functools.partial(adapter._execute_on, handle, "SELECT %s", (0,))
    )
    _wait_for(lambda: len(conn._inflight) == 1, "the read in flight")
    close_thread = threading.Thread(target=adapter.close, daemon=True)
    close_thread.start()
    _wait_for(lambda: len(conn.cancel_attempts) == 1, "the first cancel round to start")
    started_at = time.monotonic()
    adapter._cancel_inflight()
    assert time.monotonic() - started_at < 1
    assert len(conn.cancel_attempts) == 1
    cancel_block.set()
    close_thread.join(timeout=10)
    assert not close_thread.is_alive()
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")


def test_interrupt_during_cancel_wait_propagates(monkeypatch, tmp_path) -> None:
    """An interrupt during the cancel wait propagates out of close(), promptly.

    A close that runs after a normally completed scan must not
    swallow a first Ctrl-C: the process would exit 0 instead of
    130. The signal is sent from a helper thread once the cancels
    are in flight and the wait has begun. The wait ends with the
    interrupt, well under the deadline: a close that kept waiting
    would return only at the deadline, or not raise at all.
    Two reads are in flight: with one, an interrupted join marks
    that thread stopped, so a follow-up join returns at once and
    waiting out the deadline would look identical; with two, the
    second thread's wait exposes it.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    cancel_block = threading.Event()
    conn = _CancelProbeConnection(real, cancel_block=cancel_block, cancel_hang=True)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    handle = adapter._connection_for_read()
    for index in range(2):
        adapter._prefetch.submit(
            f"read-{index}",
            functools.partial(adapter._execute_on, handle, "SELECT %s", (index,)),
        )
    _wait_for(lambda: len(conn._inflight) == 2, "both reads in flight")

    def _interrupt() -> None:
        _wait_for(lambda: len(conn.cancel_attempts) == 2, "both cancel attempts to start")
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGINT)

    interrupter = threading.Thread(target=_interrupt, daemon=True)
    interrupter.start()
    started_at = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        adapter.close()
    assert time.monotonic() - started_at < 1.5
    interrupter.join(timeout=5)
    cancel_block.set()
    # A re-entrant close finds the cleared registry and finishes.
    adapter.close()
    _wait_for(lambda: not conn._inflight, "every in-flight read unregistered")


class _GatedCursorConnection(_CancelProbeConnection):
    """Probe connection whose cursor() gates: a worker that started but has not registered.

    ``cursor()`` sets ``in_cursor``, then waits on ``cursor_gate``
    (bounded at 10 s) before returning: the worker is inside
    ``conn.cursor()`` while the cancel round begins, so it registers
    after the snapshot.
    """

    def __init__(self, wrapped, *, in_cursor, cursor_gate, **kwargs) -> None:
        super().__init__(wrapped, **kwargs)
        self._in_cursor = in_cursor
        self._cursor_gate = cursor_gate

    def cursor(self):
        self._in_cursor.set()
        assert self._cursor_gate.wait(timeout=10)
        return super().cursor()


def test_close_refuses_read_registering_after_cancel_began(monkeypatch, tmp_path) -> None:
    """A read stuck in cursor() when close() begins is refused, never executed.

    The worker started (it is inside ``conn.cursor()``) but has not
    registered when the cancel round snapshots, so no server-side
    cancel covers it. The epoch refusal stops it before execute;
    without it the statement runs after close on the injected
    connection, which stays open.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    in_cursor = threading.Event()
    cursor_gate = threading.Event()
    close_began = threading.Event()
    conn = _GatedCursorConnection(
        real,
        block_reads=False,
        close_began=close_began,
        in_cursor=in_cursor,
        cursor_gate=cursor_gate,
    )
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    key = (_SESSION_IDENTITY_SQL, ())
    adapter._prefetch_reads([key], table=FQN)
    assert in_cursor.wait(timeout=10)
    future = adapter._prefetch._futures[key]
    close_began.set()
    adapter.close()
    cursor_gate.set()
    with pytest.raises(SnowflakeAdapterError, match="read cancelled") as exc_info:
        future.result(timeout=10)
    assert type(exc_info.value) is _ReadCancelledError
    assert str(exc_info.value).startswith("read cancelled:")
    assert _SESSION_IDENTITY_SQL not in conn.starts
    assert conn.late_starts == []
    adapter.close()


def test_new_scan_context_refuses_previous_scan_late_read(monkeypatch, tmp_path) -> None:
    """A previous scan's read stuck in cursor() is refused when a new scan starts.

    Same race as the close path, through ``set_scan_context``: the
    teardown bumps the epoch, and the late read from the previous
    scan never executes.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    in_cursor = threading.Event()
    cursor_gate = threading.Event()
    conn = _GatedCursorConnection(
        real,
        block_reads=False,
        in_cursor=in_cursor,
        cursor_gate=cursor_gate,
    )
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    key = (_SESSION_IDENTITY_SQL, ())
    adapter._prefetch_reads([key], table=FQN)
    assert in_cursor.wait(timeout=10)
    future = adapter._prefetch._futures[key]
    adapter.set_scan_context(
        ScanContext(
            tables=(FQN2,),
            usage_window_days=30,
            min_age_days=30,
            lineage_enabled=True,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    cursor_gate.set()
    with pytest.raises(SnowflakeAdapterError, match="read cancelled"):
        future.result(timeout=10)
    assert _SESSION_IDENTITY_SQL not in conn.starts
    adapter.close()


def test_reads_after_new_epoch_run_normally(monkeypatch, tmp_path) -> None:
    """Reads submitted after a cancel round run normally.

    The epoch only refuses reads submitted before the round began:
    a prefetched read submitted after, and a synchronous read after
    close on an injected connection, both execute.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    in_cursor = threading.Event()
    cursor_gate = threading.Event()
    cursor_gate.set()  # never gate: every read registers promptly
    conn = _GatedCursorConnection(
        real,
        block_reads=False,
        in_cursor=in_cursor,
        cursor_gate=cursor_gate,
    )
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    adapter.close()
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
    adapter._prefetch_reads([(_SESSION_IDENTITY_SQL, ())], table=FQN)
    rows, _columns = adapter._fetch_with_columns(_SESSION_IDENTITY_SQL)
    assert isinstance(rows, list)
    adapter._execute_with_columns(_SESSION_IDENTITY_SQL)
    assert conn.starts.count(_SESSION_IDENTITY_SQL) == 2
    adapter.close()


class _NoCancelQueryConnection(_GatedCursorConnection):
    """Gated probe without _cancel_query: close() takes the early return.

    Models an older connector (or an injected connection) where no
    server-side cancel is possible: the cancel round returns before
    touching the registry, so only the epoch bump — which must come
    first — refuses reads that have not registered yet.
    """

    _cancel_query = None


def test_close_refuses_late_read_without_cancel_query(monkeypatch, tmp_path) -> None:
    """Without _cancel_query, a late read is still refused by the epoch bump.

    The connection has no usable cancel, so the cancel round takes an
    early return. The bump must already have happened there: a read
    stuck in cursor() when close() begins is refused and never
    executes, exactly as with a cancellable connection.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    in_cursor = threading.Event()
    cursor_gate = threading.Event()
    close_began = threading.Event()
    conn = _NoCancelQueryConnection(
        real,
        block_reads=False,
        close_began=close_began,
        in_cursor=in_cursor,
        cursor_gate=cursor_gate,
    )
    assert not callable(getattr(conn, "_cancel_query", None))
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    key = (_SESSION_IDENTITY_SQL, ())
    adapter._prefetch_reads([key], table=FQN)
    assert in_cursor.wait(timeout=10)
    future = adapter._prefetch._futures[key]
    close_began.set()
    adapter.close()
    cursor_gate.set()
    with pytest.raises(SnowflakeAdapterError, match="read cancelled"):
        future.result(timeout=10)
    assert _SESSION_IDENTITY_SQL not in conn.starts
    assert conn.late_starts == []
    adapter.close()


def test_worker_held_before_execute_keeps_submit_epoch(monkeypatch, tmp_path) -> None:
    """A worker held before _execute_on still carries its submit-time epoch.

    The worker picks up the prefetched item, then waits before calling
    the read. The cancel round bumps the epoch while it waits, so the
    read is refused when released: its epoch was captured at submit,
    not at call time.
    """
    _write_scenario(monkeypatch, tmp_path)
    real = snowflake_semantic_fake.connect()
    conn = _CancelProbeConnection(real, block_reads=False)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    worker_started = threading.Event()
    worker_gate = threading.Event()
    orig_submit = adapter._prefetch.submit

    def gated_submit(key, fn, *, retain=False):
        def gated():
            worker_started.set()
            assert worker_gate.wait(timeout=10)
            return fn()

        return orig_submit(key, gated, retain=retain)

    monkeypatch.setattr(adapter._prefetch, "submit", gated_submit)
    key = (_SESSION_IDENTITY_SQL, ())
    adapter._prefetch_reads([key], table=FQN)
    assert worker_started.wait(timeout=10)
    future = adapter._prefetch._futures[key]
    adapter.close()
    worker_gate.set()
    with pytest.raises(SnowflakeAdapterError, match="read cancelled"):
        future.result(timeout=10)
    assert _SESSION_IDENTITY_SQL not in conn.starts


class _QmarkProbeConnection(_CancelProbeConnection):
    """Probe connection whose binding is not pyformat: prefetch must skip it."""

    is_pyformat = False
    _paramstyle = "qmark"


def test_prefetch_skips_injected_connection_failing_binding_check(monkeypatch, tmp_path) -> None:
    """No prefetch wave runs on an injected connection that failed the check.

    The wave runs before any ``_connect()``, so the binding check has
    not run either: prefetch submits nothing and executes nothing,
    and the later synchronous ``_connect()`` raises the remembered
    refusal.
    """
    real = snowflake_semantic_fake.connect()
    conn = _QmarkProbeConnection(real, block_reads=False)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    key = (_SESSION_IDENTITY_SQL, ())
    adapter._prefetch_reads([key], table=FQN)
    assert not adapter._prefetch.contains(key)
    assert conn.starts == []
    with pytest.raises(SnowflakeAdapterError, match="binds parameters as 'qmark'"):
        adapter._connect()
    adapter.close()


def test_prefetch_runs_on_injected_pyformat_connection(monkeypatch, tmp_path) -> None:
    """An injected pyformat connection still prefetches normally."""
    real = snowflake_semantic_fake.connect()
    conn = _CancelProbeConnection(real, block_reads=False)
    adapter = _probe_adapter(monkeypatch, tmp_path, conn, max_concurrency=2)
    key = (_SESSION_IDENTITY_SQL, ())
    adapter._prefetch_reads([key], table=FQN)
    assert adapter._prefetch.contains(key)
    rows = adapter._fetch(*key)
    assert isinstance(rows, list)
    assert _SESSION_IDENTITY_SQL in conn.starts
    adapter.close()


_CONTAINER_ROWS_MARKER = "IN ('SCHEMA', 'DATABASE')"
_CONTAINER_TIMES_MARKERS = ("INFORMATION_SCHEMA.SCHEMATA", "INFORMATION_SCHEMA.DATABASES")
_SENTINEL_MARKER = "base.value:objectName::STRING = 'TRUNCATED'"
_COLUMNS_MARKER = "INFORMATION_SCHEMA.COLUMNS"
_PROBE_MARKER = "base.value:columns, OUTER => TRUE"
_AGGREGATE_MARKER = "COUNT(DISTINCT QUERY_ID)"


def _wave_label(sql: str) -> str:
    """Wave-2 submit name, by a marker unique to its query."""
    if _COLUMNS_MARKER in sql:
        return "columns"
    if _SENTINEL_MARKER in sql:
        return "sentinel"
    if _AGGREGATE_MARKER in sql:
        return "aggregate"
    if _PROBE_MARKER in sql:
        return "probe"
    if _CONTAINER_ROWS_MARKER in sql:
        return "container"
    raise AssertionError(f"unexpected wave-2 submit: {sql[:80]}")


def _refusing_tables(count):
    """N table entries in one secondary database, with their FQNs."""
    entries = {}
    tables = []
    for index in range(count):
        name = f"REFUSE_T{index}"
        entries[f"{DB}\x1f{SCH}\x1f{name}"] = _table_entry()
        tables.append(f"{DB}.{SCH}.{name}")
    return entries, tables


def _refusing_scenario(entries):
    return {
        "tables": entries,
        "access_history": [],
        "session": {
            "account_name": "MYACCT",
            "account_locator": "XY12345",
            "organization_name": "MYORG",
        },
        "replication": [["MYACCT", DB, "false", "XY12345", "MYORG"]],
        "dependencies": [],
        "views": {DB: []},
    }


@pytest.mark.parametrize("count", [1, 4, 8])
def test_refusing_database_prefetches_scan_wide_reads_once(monkeypatch, tmp_path, count) -> None:
    """A refusing database submits its scan-wide reads once, retained.

    The first table submits before its recency caches the refusal;
    later tables skip both the container DDL read and the
    container-times reads, which the refusal would discard. The
    retained DDL read executes exactly once.
    """
    entries, tables = _refusing_tables(count)
    adapter, log_path, _ = _make(
        monkeypatch,
        tmp_path,
        _refusing_scenario(entries),
        concurrent=True,
        tables=tuple(tables),
        tag=f"refuse{count}",
    )
    spy = _SubmitSpy(adapter)
    for table in tables:
        _, _, (_, _, reasons), _ = _full_sequence(adapter, table)
        assert "is a secondary" in reasons["A"]
    container = [(key, retain) for (key, retain) in spy.keys if _CONTAINER_ROWS_MARKER in key[0]]
    assert len(container) == 1
    assert container[0][1] is True
    times = [
        key for (key, _) in spy.keys if any(marker in key[0] for marker in _CONTAINER_TIMES_MARKERS)
    ]
    assert len(times) == 2
    text = _await_log(log_path, _CONTAINER_ROWS_MARKER)
    assert text.count(_CONTAINER_ROWS_MARKER) == 1


@pytest.mark.parametrize("count", [1, 4, 8])
def test_refusing_scan_matches_serial(monkeypatch, tmp_path, count) -> None:
    """Skipped speculative reads change no verdict on a refusing scan."""
    entries, tables = _refusing_tables(count)
    scenario = _refusing_scenario(entries)
    adapter_c, _, _ = _make(
        monkeypatch,
        tmp_path,
        scenario,
        concurrent=True,
        tables=tuple(tables),
        tag=f"refuse-c{count}",
    )
    adapter_s, _, _ = _make(
        monkeypatch,
        tmp_path,
        scenario,
        concurrent=False,
        tables=tuple(tables),
        tag=f"refuse-s{count}",
    )
    for table in tables:
        assert _full_sequence(adapter_c, table) == _full_sequence(adapter_s, table)


def test_primary_database_prefetch_unchanged(monkeypatch, tmp_path) -> None:
    """A primary database prefetches as today: DDL once retained, times per table."""
    entries = {
        KEY: _table_entry(),
        KEY2: _table_entry(),
    }
    scenario = {
        "tables": entries,
        "access_history": [
            _history_row(base=[_base(columns=[{"columnName": "A", "columnId": 1}])]),
            _history_row(
                base=[_base(object_name=FQN2, columns=[{"columnName": "A", "columnId": 1}])],
            ),
        ],
        "replication": [],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter_c, log_c, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=True, tables=(FQN, FQN2), tag="prim-c"
    )
    spy = _SubmitSpy(adapter_c)
    for table in (FQN, FQN2):
        _full_sequence(adapter_c, table)
    container = [(key, retain) for (key, retain) in spy.keys if _CONTAINER_ROWS_MARKER in key[0]]
    assert len(container) == 1
    assert container[0][1] is True
    assert len(adapter_c._container_rows_cache) == 1
    times = [
        key for (key, _) in spy.keys if any(marker in key[0] for marker in _CONTAINER_TIMES_MARKERS)
    ]
    assert len(times) == 4
    sentinel = [(key, retain) for (key, retain) in spy.keys if _SENTINEL_MARKER in key[0]]
    assert sentinel
    assert all(retain for _, retain in sentinel)
    text = _await_log(log_c, _CONTAINER_ROWS_MARKER)
    assert text.count(_CONTAINER_ROWS_MARKER) == 1
    adapter_s, log_s, _ = _make(
        monkeypatch, tmp_path, scenario, concurrent=False, tables=(FQN, FQN2), tag="prim-s"
    )
    for table in (FQN, FQN2):
        _full_sequence(adapter_s, table)
    serial_text = log_s.read_text(encoding="utf-8")
    assert serial_text.count(_CONTAINER_ROWS_MARKER) == 1


def test_wave_two_submit_order(monkeypatch, tmp_path) -> None:
    """Wave 2 submits columns first, the scan-wide reads retained in place."""
    scenario = {
        "tables": {KEY: _table_entry()},
        "access_history": [],
        "replication": [],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, _, _ = _make(monkeypatch, tmp_path, scenario, concurrent=True, tag="order")
    spy = _SubmitSpy(adapter)
    adapter.get_all_columns(FQN)
    # Wave 1's meta and account-usage submits precede the columns read;
    # wave 2 starts at it.
    at = next(index for index, (key, _) in enumerate(spy.keys) if _COLUMNS_MARKER in key[0])
    assert at >= 1
    wave2 = spy.keys[at:]
    assert [(_wave_label(key[0]), retain) for (key, retain) in wave2] == [
        ("columns", False),
        ("sentinel", True),
        ("probe", False),
        ("aggregate", False),
        ("container", True),
    ]


@pytest.mark.parametrize("count", [1, 4, 8])
def test_shared_tables_schedule_usage_sentinel_once(monkeypatch, tmp_path, count) -> None:
    """Shared tables submit the window-wide sentinel; it schedules once.

    A shared table returns before the sentinel check, so it never
    consumes the read — without retain, every table would schedule
    and execute it again.
    """
    entries = {}
    tables = []
    for index in range(count):
        name = f"SHARED_T{index}"
        entries[f"{DB}\x1f{SCH}\x1f{name}"] = _table_entry(shared_out=True)
        tables.append(f"{DB}.{SCH}.{name}")
    scenario = {
        "tables": entries,
        "access_history": [],
        "replication": [],
        "dependencies": [],
        "views": {DB: []},
    }
    adapter, log_path, _ = _make(
        monkeypatch,
        tmp_path,
        scenario,
        concurrent=True,
        tables=tuple(tables),
        tag=f"shared{count}",
    )
    spy = _SubmitSpy(adapter)
    scheduled = []
    for table in tables:
        _full_sequence(adapter, table)
        key = next(key for (key, _) in spy.keys if _SENTINEL_MARKER in key[0])
        scheduled.append(adapter._prefetch._futures.get(key))
    assert len({id(future) for future in scheduled}) == 1
    last = scheduled[-1]
    assert last is not None
    last.result(timeout=60)
    assert log_path.read_text(encoding="utf-8").count(_SENTINEL_MARKER) == 1

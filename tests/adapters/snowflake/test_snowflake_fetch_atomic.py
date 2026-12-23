# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A prefetched read is consumed atomically, even from two threads.

``_fetch_with_columns`` promises that a miss costs time, never
correctness. Reading a prefetched result with ``contains()`` and then
``get()`` breaks that promise the moment two threads read the same
key: both see the entry, one consumes it, and the other gets a
``KeyError`` instead of a miss. The read is one atomic take instead.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime

from snowflake_canned import FQN, TABLE, FakeConnection, FakeScript

from dataprune.adapters.protocols import ScanContext
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.adapters.snowflake.statements import _table_meta_query

# Live at import: the adapter binds this instant into its time bounds,
# which the fakes judge against their own live server time.
_SCAN_NOW = datetime.now(UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


def test_two_threads_reading_one_prefetched_key_both_get_rows(monkeypatch) -> None:
    """One thread takes the prefetched result, the other misses and executes.

    The prefetched read completes first, so only the missing thread
    runs a statement during the race. ``contains`` pauses until both
    threads have asked it, which is exactly the interleaving where a
    check-then-get read loses the entry to the other thread; an
    atomic take never asks ``contains`` at all.
    """
    adapter = SnowflakeAdapter(
        table_name=TABLE, connection=FakeConnection(FakeScript(columns=["A"])), max_concurrency=2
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
    prefetch = adapter._prefetch
    assert prefetch is not None
    sql, params = _table_meta_query("DATAPRUNE_DEMO", "DEMO", "WIDE_EVENTS")
    prefetched = threading.Event()
    orig_submit = prefetch.submit

    def recording_submit(key, fn, *, retain=False):
        def run():
            try:
                return fn()
            finally:
                prefetched.set()

        return orig_submit(key, run, retain=retain)

    monkeypatch.setattr(prefetch, "submit", recording_submit)
    adapter._prefetch_reads([(sql, params)], table=FQN)
    assert prefetched.wait(timeout=10)

    both_checked = threading.Barrier(2)
    orig_contains = prefetch.contains

    def contains_then_pause(key):
        found = orig_contains(key)
        if key == (sql, params):
            both_checked.wait(timeout=10)
        return found

    monkeypatch.setattr(prefetch, "contains", contains_then_pause)
    start = threading.Barrier(2)
    results: list[object] = []
    errors: list[BaseException] = []

    def reader() -> None:
        start.wait(timeout=10)
        try:
            results.append(adapter._fetch_with_columns(sql, params))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
    finally:
        for thread in threads:
            thread.join(timeout=10)
    try:
        assert not any(thread.is_alive() for thread in threads)
        assert errors == []
        assert len(results) == 2
        assert results[0] == results[1]
        executed = adapter._connection.cursor_obj.executed
        # One execution by the prefetch worker, one by the thread that missed.
        assert sum(1 for statement in executed if statement == sql) == 2
    finally:
        adapter.close()

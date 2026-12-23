# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Concurrent scans must propose exactly once, never crash.

Two scans of a new table racing through record_observation used to both
read "no row yet" and both insert the same recommendation row; the loser died
with UNIQUE constraint failed. The gate below holds eight openers until
all are ready so every trial collides deterministically.
"""

from __future__ import annotations

_RACE_READY = None
_RACE_GO = None


def _init_propose_race(ready, go) -> None:
    """Share the start gate with pool workers via the pool initializer."""
    global _RACE_READY, _RACE_GO
    _RACE_READY = ready
    _RACE_GO = go


def _race_propose_worker(args) -> bool:
    """Propose three columns the instant all racers hold an open store.

    The gate sits after the open (and any migration): record_observation
    would re-stagger the racers on its presence upserts, while propose()
    reaches the same _propose_one read-check-insert with nothing ahead
    of it, so all eight read "no row yet" before any commits.
    """
    import os

    from store_harness import SqliteStore

    path_str, table, run_id = args
    assert _RACE_READY is not None and _RACE_GO is not None
    store = SqliteStore(path_str)
    try:
        _RACE_READY.put(os.getpid())
        assert _RACE_GO.wait(timeout=60)
        for column in ("a", "b", "c"):
            store.propose(
                "duckdb",
                table,
                column,
                schema_fingerprint="fp",
                run_id=run_id,
                verdict="prune",
            )
    finally:
        store.close()
    return True


def _run_propose_race(tmp_path, trial: int) -> None:
    import multiprocessing
    import queue

    from store_harness import SqliteStore

    path = tmp_path / f"propose-race-{trial}.db"
    # Create the store in the parent before starting workers: this
    # test is about the propose race, not the open race, and a
    # worker that dies opening the store must not leave the parent
    # waiting on a ready signal that never comes.
    SqliteStore(path).close()
    # Spawn, never fork: fork with live threads (a full suite always has
    # some) warns and can deadlock the child. Workers and the initializer
    # are module-level so the spawned child re-imports them by name.
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Queue()
    go = ctx.Event()
    with ctx.Pool(8, initializer=_init_propose_race, initargs=(ready, go)) as pool:
        pending = pool.map_async(_race_propose_worker, [(str(path), "t", f"run{trial}")] * 8)
        for _ in range(8):
            # Poll the pending results while waiting for ready signals:
            # a worker that died at open used to hide its error behind
            # a 60 s queue timeout; now its exception surfaces at once.
            while True:
                try:
                    ready.get(timeout=5)
                    break
                except queue.Empty:
                    if pending.ready():
                        pending.get()
                        raise AssertionError("workers exited before all were ready")
        go.set()
        assert pending.get(timeout=120) == [True] * 8
    store = SqliteStore(path)
    try:
        rows = store._conn.execute(
            "SELECT COUNT(*) FROM recommendations WHERE table_name = 't'"
        ).fetchone()[0]
        events = store._conn.execute(
            "SELECT COUNT(*) FROM decision_events WHERE action = 'propose'"
        ).fetchone()[0]
    finally:
        store.close()
    assert rows == 3, f"expected one row per column, got {rows}"
    assert events == 3, f"expected one PROPOSE event per column, got {events}"


def test_concurrent_propose_inserts_once(tmp_path):
    for trial in range(5):
        _run_propose_race(tmp_path, trial)


def test_propose_without_verdict_keeps_stored_verdict(tmp_path):
    from store_harness import SqliteStore

    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1", verdict="prune")
        rec = store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run2")
    finally:
        store.close()
    # Touch path: last-seen refreshes, the stored verdict and its blockers stay.
    assert rec.scan_verdict == "prune"
    assert rec.last_seen_run_id == "run2"

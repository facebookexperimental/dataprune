# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Two concurrent decisions on one column: exactly one coherent transition wins.

Both racers read PROPOSED and approve. The write transaction holds
BEGIN IMMEDIATE from the first read, so the loser re-reads the
winner's APPROVED row and gets an illegal transition instead of
recording a second approval.
"""

from __future__ import annotations

_RACE_READY = None
_RACE_GO = None


def _init_decide_race(ready, go) -> None:
    """Share the start gate with pool workers via the pool initializer."""
    global _RACE_READY, _RACE_GO
    _RACE_READY = ready
    _RACE_GO = go


def _race_decide_worker(path_str: str) -> str:
    """Approve one PROPOSED column the instant both racers are ready."""
    import os

    from store_harness import SqliteStore

    from dataprune.core.recommendations import IllegalTransitionError

    assert _RACE_READY is not None and _RACE_GO is not None
    store = SqliteStore(path_str)
    try:
        _RACE_READY.put(os.getpid())
        assert _RACE_GO.wait(timeout=60)
        try:
            store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
            return "won"
        except IllegalTransitionError:
            return "lost"
    finally:
        store.close()


def test_two_decisions_one_column_exactly_one_wins(tmp_path):
    import multiprocessing
    import queue

    from store_harness import SqliteStore

    from dataprune.core.recommendations import RecommendationState

    path = tmp_path / "decide-race.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    # Spawn, never fork: fork with live threads (a full suite always has
    # some) warns and can deadlock the child. Workers and the initializer
    # are module-level so the spawned child re-imports them by name.
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Queue()
    go = ctx.Event()
    with ctx.Pool(2, initializer=_init_decide_race, initargs=(ready, go)) as pool:
        pending = pool.map_async(_race_decide_worker, [str(path)] * 2)
        for _ in range(2):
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
        assert sorted(pending.get(timeout=120)) == ["lost", "won"]
    store = SqliteStore(path, read_only=True)
    try:
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.state == RecommendationState.APPROVED
        assert [e.action.value for e in rec.events] == ["propose", "approve"]
    finally:
        store.close()

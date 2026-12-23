# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the shared prefetch helper.

A dummy callable stands in for warehouse reads: no adapter, no SQL, no
driver. The barrier test proves worker threads really overlap without
timing asserts; the lifecycle tests prove no thread outlives ``close()``.
"""

from __future__ import annotations

import _thread
import concurrent.futures
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from dataprune.adapters.prefetch import (
    PREFETCH_MISS,
    PrefetchQueue,
    SingleFlight,
    SingleFlightError,
)


def test_get_pops_by_default() -> None:
    """A consumed entry is gone: the next consumer re-executes, as serial does."""
    calls: list[int] = []
    queue = PrefetchQueue[str, int](max_workers=2)

    def fn() -> int:
        calls.append(1)
        return 1

    queue.submit("k", fn)
    assert queue.get("k") == 1
    assert not queue.contains("k")
    with pytest.raises(KeyError):
        queue.get("k")
    queue.submit("k", fn)
    assert queue.get("k") == 1
    assert len(calls) == 2
    queue.close()


def test_retained_key_survives_get() -> None:
    """A retain=True entry stays cached across consumers (cross-table dedupe)."""
    calls: list[int] = []
    queue = PrefetchQueue[str, int](max_workers=2)

    def fn() -> int:
        calls.append(1)
        return 1

    queue.submit("k", fn, retain=True)
    assert queue.get("k") == 1
    assert queue.contains("k")
    assert queue.get("k") == 1
    assert len(calls) == 1
    queue.close()


def test_failure_is_evicted_not_retained() -> None:
    """A failed entry is dropped on consumption, even with retain=True."""
    calls: list[str] = []
    queue = PrefetchQueue[str, str](max_workers=2)

    def boom() -> str:
        calls.append("boom")
        raise ValueError("boom")

    queue.submit("bad", boom, retain=True)
    with pytest.raises(ValueError, match="boom"):
        queue.get("bad")
    assert not queue.contains("bad")
    queue.submit("bad", lambda: calls.append("ok") or "ok")
    assert queue.get("bad") == "ok"
    assert calls == ["boom", "ok"]
    queue.close()


class _WorkerBaseException(BaseException):
    """A BaseException (not Exception) from a worker: the pool must capture it."""


def test_pool_captures_base_exception_not_just_exception() -> None:
    """A worker raising BaseException surfaces at get(), it does not kill the worker thread.

    The pool catches BaseException, so the future completes and
    get() re-raises it. Catching only Exception would let the
    exception escape the worker thread, leaving the future
    permanently pending and get() hanging — the test joins the
    get() thread with a timeout so the test fails instead of
    hanging the suite.
    """
    queue = PrefetchQueue[str, str](max_workers=2)

    def boom() -> str:
        raise _WorkerBaseException("boom")

    queue.submit("k", boom)
    outcomes: list[str] = []

    def _consume() -> None:
        try:
            queue.get("k")
        except _WorkerBaseException:
            outcomes.append("raised")
        except BaseException:  # noqa: BLE001 - any other outcome is a failure
            outcomes.append("wrong")

    thread = threading.Thread(target=_consume, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "get() hung: the worker's BaseException never reached its future"
    assert outcomes == ["raised"]
    queue.close()


def test_pool_error_surfaces_at_consumption_not_submit_or_close() -> None:
    def boom() -> str:
        raise ValueError("boom")

    queue = PrefetchQueue[str, str](max_workers=2)
    queue.submit("bad", boom)  # no raise here
    queue.submit("never", boom)
    with pytest.raises(ValueError, match="boom"):
        queue.get("bad")
    queue.close()  # the never-consumed failure stays silent
    assert not queue.contains("bad")


def test_double_submit_runs_once() -> None:
    calls: list[int] = []
    queue = PrefetchQueue[str, int](max_workers=2)

    def fn() -> int:
        calls.append(1)
        return 1

    queue.submit("k", fn)
    queue.submit("k", fn)
    assert queue.get("k") == 1
    assert len(calls) == 1
    queue.close()


def test_double_submit_under_contention_runs_once() -> None:
    calls: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)
    queue = PrefetchQueue[str, int](max_workers=2)

    def fn() -> int:
        with lock:
            calls.append(1)
        return 1

    def worker() -> None:
        # Submit only: with pop-on-get, a get here would let a later
        # submit re-execute, so the single consumption happens below.
        barrier.wait(timeout=10)
        queue.submit("k", fn)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert queue.get("k") == 1
    assert len(calls) == 1
    queue.close()


def test_discard_cancels_pending_and_drops() -> None:
    started: list[int] = []
    lock = threading.Lock()
    queue = PrefetchQueue[int, int](max_workers=2)

    def fn(value: int) -> int:
        with lock:
            started.append(value)
        time.sleep(0.2)
        return value

    for value in range(3):
        queue.submit(value, lambda value=value: fn(value))
    # Wait until two callables are running; the third is still pending.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(started) < 2:
        time.sleep(0.005)
    assert sorted(started) == [0, 1]
    queue.discard([2])
    assert not queue.contains(2)
    with pytest.raises(KeyError):
        queue.get(2)
    queue.close()
    # The pending one never started; the running ones drained.
    assert sorted(started) == [0, 1]


def test_discard_running_drops_result() -> None:
    started = threading.Event()
    release = threading.Event()
    queue = PrefetchQueue[str, str](max_workers=2)

    def fn() -> str:
        started.set()
        release.wait(timeout=10)
        return "v"

    queue.submit("k", fn)
    assert started.wait(timeout=5)
    queue.discard(["k"])
    assert not queue.contains("k")
    # Resubmitting starts fresh: the discarded run's result is dropped.
    queue.submit("k", lambda: "new")
    release.set()
    assert queue.get("k") == "new"
    queue.close()


def test_missing_key_raises_key_error() -> None:
    queue = PrefetchQueue[str, str](max_workers=2)
    with pytest.raises(KeyError):
        queue.get("nope")
    queue.close()


def test_take_returns_miss_for_a_key_it_does_not_hold() -> None:
    """take() reports a miss as a value; get() keeps raising KeyError."""
    queue = PrefetchQueue[str, str](max_workers=2)
    try:
        assert queue.take("nope") is PREFETCH_MISS
        queue.submit("k", lambda: "v")
        assert queue.take("k") == "v"
        assert queue.take("k") is PREFETCH_MISS
        with pytest.raises(KeyError):
            queue.get("k")
    finally:
        queue.close()


def test_take_hands_a_held_entry_to_exactly_one_thread() -> None:
    """Two threads taking one key together: one gets the value, one a miss.

    The take is a single check-and-consume under the queue's lock, so
    whichever thread reaches it second finds the entry gone and misses;
    neither raises, whatever the interleaving.
    """
    queue = PrefetchQueue[str, str](max_workers=2)
    gate = threading.Event()

    def held() -> str:
        assert gate.wait(timeout=10)
        return "v"

    queue.submit("k", held)
    start = threading.Barrier(2)
    outcomes: list[object] = []
    errors: list[BaseException] = []

    def taker() -> None:
        start.wait(timeout=10)
        try:
            outcomes.append(queue.take("k"))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=taker) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
    finally:
        gate.set()
        for thread in threads:
            thread.join(timeout=10)
        queue.close()
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert sorted(outcomes, key=repr) == sorted(["v", PREFETCH_MISS], key=repr)


def test_take_on_a_retained_key_returns_the_value_each_time() -> None:
    queue = PrefetchQueue[str, str](max_workers=2)
    try:
        queue.submit("k", lambda: "v", retain=True)
        assert queue.take("k") == "v"
        assert queue.take("k") == "v"
    finally:
        queue.close()


def test_invalid_max_workers_rejected() -> None:
    for bad in (0, -1, 1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            PrefetchQueue(max_workers=bad)  # type: ignore[arg-type]


def test_barrier_proves_workers_overlap() -> None:
    """Four callables meet at a barrier: serial execution would time out.

    No sleeps and no wall-clock asserts: the barrier itself fails the
    test if fewer than four workers are ever in flight at once.
    """
    barrier = threading.Barrier(4, timeout=10)
    queue = PrefetchQueue[int, int](max_workers=4)

    def fn(value: int) -> int:
        barrier.wait(timeout=10)
        return value

    for value in range(4):
        queue.submit(value, lambda value=value: fn(value))
    assert [queue.get(value) for value in range(4)] == [0, 1, 2, 3]
    queue.close()


def test_close_cancels_pending_and_drains_running() -> None:
    started: list[int] = []
    lock = threading.Lock()
    queue = PrefetchQueue[int, int](max_workers=2)

    def fn(value: int) -> int:
        with lock:
            started.append(value)
        time.sleep(0.2)
        return value

    for value in range(3):
        queue.submit(value, lambda value=value: fn(value))
    # Wait until two callables are running (cancellation can no longer
    # catch them); the third is still pending behind them.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(started) < 2:
        time.sleep(0.005)
    assert sorted(started) == [0, 1]
    queue.close()
    # The running callables drain; the pending one never starts.
    assert sorted(started) == [0, 1]
    assert len(queue) == 0


def test_close_nowait_returns_while_worker_runs() -> None:
    started = threading.Event()
    release = threading.Event()
    queue = PrefetchQueue[str, str](max_workers=2)

    def fn() -> str:
        started.set()
        release.wait(timeout=10)
        return "v"

    queue.submit("k", fn)
    assert started.wait(timeout=5)
    queue.close(wait=False)  # returns at once; the worker finishes behind it
    release.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not [t for t in threading.enumerate() if "prefetch" in t.name]:
            break
        time.sleep(0.01)
    assert [t for t in threading.enumerate() if "prefetch" in t.name] == []


def test_close_timeout_bounds_the_wait() -> None:
    started = threading.Event()
    queue = PrefetchQueue[str, str](max_workers=2)

    def fn() -> str:
        started.set()
        time.sleep(2)
        return "v"

    queue.submit("k", fn)
    assert started.wait(timeout=5)
    started_at = time.monotonic()
    queue.close(wait=True, timeout=0.2)
    assert time.monotonic() - started_at < 1  # bounded, not the worker's 2 s
    # Let the orphaned worker finish so later tests see a clean slate.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not [t for t in threading.enumerate() if "prefetch" in t.name]:
            break
        time.sleep(0.01)
    assert [t for t in threading.enumerate() if "prefetch" in t.name] == []


def test_close_is_idempotent_and_submit_after_close_raises() -> None:
    queue = PrefetchQueue[str, str](max_workers=2)
    queue.submit("a", lambda: "A")
    assert queue.get("a") == "A"
    queue.close()
    queue.close()
    with pytest.raises(RuntimeError, match="closed"):
        queue.submit("b", lambda: "B")


def test_context_manager_closes() -> None:
    with PrefetchQueue[str, str](max_workers=2) as queue:
        queue.submit("a", lambda: "A")
        assert queue.get("a") == "A"
    assert not queue.contains("a")


def test_pool_threads_are_daemon() -> None:
    """Abandoned work never blocks process exit: pool threads are daemon."""
    queue = PrefetchQueue[int, int](max_workers=2)
    queue.submit(1, lambda: 1)
    workers = [t for t in threading.enumerate() if t.name.startswith("prefetch-")]
    assert len(workers) == 2
    assert all(t.daemon for t in workers)
    assert queue.get(1) == 1
    queue.close()


def _get_on_consumer_thread(
    queue: PrefetchQueue[str, str], key: str, timeout: float = 5.0
) -> dict[str, object]:
    """Run ``queue.get(key)`` on a consumer thread; fail instead of hanging.

    With the ``future.done()`` guard removed, ``get()`` spins forever
    on a worker-raised ``TimeoutError``; the join timeout turns that
    into a test failure instead of hanging the suite.
    """
    outcome: dict[str, object] = {}

    def _consume() -> None:
        try:
            outcome["value"] = queue.get(key)
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            outcome["error"] = exc

    thread = threading.Thread(target=_consume, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    assert not thread.is_alive(), "get() did not return: spinning on a worker TimeoutError?"
    return outcome


def test_worker_timeout_error_surfaces_not_loops() -> None:
    """A worker raising TimeoutError surfaces it; get() must not spin.

    Covers the immediate case, a late case (after several wait
    slices), and the ``concurrent.futures`` class, which is the
    builtin under another name.
    """
    cases: list[tuple[str, BaseException, float]] = [
        ("immediate", TimeoutError("x"), 0.0),
        ("after slices", TimeoutError("y"), 0.6),
        ("futures", concurrent.futures.TimeoutError("z"), 0.0),
    ]
    for _name, err, delay in cases:
        queue = PrefetchQueue[str, str](max_workers=2)
        try:

            def boom(_err: BaseException = err, _delay: float = delay) -> str:
                if _delay:
                    time.sleep(_delay)
                raise _err

            queue.submit("k", boom)
            outcome = _get_on_consumer_thread(queue, "k")
            assert outcome.get("error") is err, (
                f"expected the worker's TimeoutError, got {outcome!r}"
            )
            assert not queue.contains("k"), "failed entry must be evicted"
        finally:
            queue.close()


def test_pool_threads_block_sigint() -> None:
    """Workers block SIGINT so the kernel delivers it to the main thread."""
    if not hasattr(signal, "pthread_sigmask"):
        pytest.skip("no pthread_sigmask on this platform")
    queue = PrefetchQueue[int, set[int]](max_workers=2)
    try:
        queue.submit(1, lambda: signal.pthread_sigmask(signal.SIG_BLOCK, set()))
        assert signal.SIGINT in queue.get(1)
    finally:
        queue.close()


def test_single_flight_shares_one_fetch() -> None:
    """Concurrent callers for one key share one fetch and its result."""
    flight = SingleFlight[str, int]()
    calls: list[int] = []
    lock = threading.Lock()
    start = threading.Barrier(4)

    def fn() -> int:
        with lock:
            calls.append(1)
        # Every caller joins during this window: without sharing,
        # each would run the fetch.
        time.sleep(0.3)
        return 7

    results: list[int] = []

    def caller() -> None:
        start.wait(timeout=10)
        results.append(flight.run("k", fn))

    threads = [threading.Thread(target=caller) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert sorted(results) == [7, 7, 7, 7]
    assert len(calls) == 1


def test_single_flight_shares_error_without_retry_storm() -> None:
    """Concurrent waiters share one failure; a later caller retries fresh."""
    flight = SingleFlight[str, int]()
    calls: list[int] = []
    lock = threading.Lock()
    start = threading.Barrier(4)

    def boom() -> int:
        with lock:
            calls.append(1)
        time.sleep(0.3)
        raise ValueError("boom")

    errors: list[str] = []

    def caller() -> None:
        start.wait(timeout=10)
        try:
            flight.run("k", boom)
        except ValueError:
            errors.append("boom")

    threads = [threading.Thread(target=caller) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == ["boom"] * 4
    assert len(calls) == 1
    # Failures are not retained: the next caller fetches fresh.
    with pytest.raises(ValueError, match="boom"):
        flight.run("k", boom)
    assert len(calls) == 2


def test_single_flight_different_keys_run_in_parallel() -> None:
    """Different keys fetch in parallel: the lock is per key, not global."""
    flight = SingleFlight[str, str]()
    barrier = threading.Barrier(2, timeout=10)

    def fn(value: str) -> str:
        barrier.wait(timeout=10)
        return value

    results: dict[str, str] = {}

    def caller(key: str) -> None:
        results[key] = flight.run(key, lambda: fn(key))

    threads = [threading.Thread(target=caller, args=(key,)) for key in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert results == {"a": "a", "b": "b"}


def test_single_flight_interrupted_leader_never_returns_none() -> None:
    """A leader hit by KeyboardInterrupt: waiters raise, never return None.

    The leader's interruption escapes the Exception handler
    unpublished, so only the waiters' success-flag check stands
    between them and the unset result.
    """
    flight = SingleFlight[str, int]()
    started = threading.Event()
    release = threading.Event()

    def fn() -> int:
        started.set()
        assert release.wait(timeout=10)
        raise KeyboardInterrupt("interrupted")

    leader_outcome: list[str] = []
    waiter_outcomes: list[str] = []

    def leader() -> None:
        try:
            flight.run("k", fn)
            leader_outcome.append("returned")
        except KeyboardInterrupt:
            leader_outcome.append("interrupted")

    def waiter() -> None:
        try:
            value = flight.run("k", fn)
            waiter_outcomes.append(f"returned {value!r}")
        except SingleFlightError:
            waiter_outcomes.append("interrupted")
        except BaseException:  # noqa: BLE001 - any other outcome is a failure
            waiter_outcomes.append("wrong")

    leader_thread = threading.Thread(target=leader)
    leader_thread.start()
    assert started.wait(timeout=10)
    waiters = [threading.Thread(target=waiter) for _ in range(5)]
    for thread in waiters:
        thread.start()
    # Grace: every waiter joins the leader's fetch before it is released.
    time.sleep(0.5)
    release.set()
    leader_thread.join(timeout=10)
    for thread in waiters:
        thread.join(timeout=10)
    assert not leader_thread.is_alive()
    assert not any(thread.is_alive() for thread in waiters)
    assert leader_outcome == ["interrupted"]
    assert waiter_outcomes == ["interrupted"] * 5


class _RaiseOnSetDict(dict):
    """Dict whose first __setitem__ sets the item, then raises."""

    def __init__(self, exc_type: type[BaseException]) -> None:
        super().__init__()
        self._exc_type = exc_type
        self._raised = False

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if not self._raised:
            self._raised = True
            raise self._exc_type("injected at registration")


class _ExitInterruptOnceLock:
    """Wraps a lock; raises once on the Nth __exit__, releasing first.

    The release precedes the raise, so the publish can still acquire
    the lock: the injection lands in the exit itself, not in a
    lock held forever.
    """

    def __init__(
        self,
        real: threading.Lock,
        exc_type: type[BaseException],
        target_exit: int,
        sleep: float = 0.0,
        on_target: threading.Event | None = None,
    ) -> None:
        self._real = real
        self._exc_type = exc_type
        self._target_exit = target_exit
        self._sleep = sleep
        self._on_target = on_target
        self._exits = 0
        self._raised = False

    def __enter__(self) -> bool:
        return self._real.__enter__()

    def __exit__(self, *exc: object) -> None:
        result = self._real.__exit__(*exc)
        self._exits += 1
        if self._exits == self._target_exit and not self._raised:
            self._raised = True
            if self._on_target is not None:
                self._on_target.set()
            if self._sleep:
                time.sleep(self._sleep)
            raise self._exc_type("injected at lock exit")
        return result


class _InterruptOnceLock:
    """Wraps a lock; raises once on acquire when armed, then delegates."""

    def __init__(self, real: threading.Lock, exc_type: type[BaseException]) -> None:
        self._real = real
        self._exc_type = exc_type
        self.armed = False
        self._raised = False

    def __enter__(self) -> bool:
        if self.armed and not self._raised:
            self._raised = True
            raise self._exc_type("injected at publish")
        return self._real.__enter__()

    def __exit__(self, *exc: object) -> None:
        self._real.__exit__(*exc)


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
def test_single_flight_publish_interrupt_wakes_waiters_and_frees_key(exc_type) -> None:
    """An interrupt in the publish still wakes waiters and frees the key.

    The lock raises once, on the leader's publish acquire: without
    the interrupt-safe publish, the waiters block forever and the
    key wedges on the stale entry.
    """
    flight = SingleFlight[str, int]()
    lock = _InterruptOnceLock(threading.Lock(), exc_type)
    flight._lock = lock
    calls: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def fn() -> int:
        calls.append(1)
        started.set()
        assert release.wait(timeout=10)
        return 42

    leader_outcome: list[str] = []
    waiter_outcomes: list[object] = []

    def leader() -> None:
        try:
            flight.run("k", fn)
            leader_outcome.append("returned")
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            leader_outcome.append(type(exc).__name__)

    def waiter() -> None:
        try:
            waiter_outcomes.append(flight.run("k", fn))
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            waiter_outcomes.append(f"raised {type(exc).__name__}")

    # Daemon threads: on a regression the waiters block forever, and
    # the test must fail on the join timeouts, not hang the suite.
    leader_thread = threading.Thread(target=leader, daemon=True)
    leader_thread.start()
    assert started.wait(timeout=10)
    waiters = [threading.Thread(target=waiter, daemon=True) for _ in range(2)]
    for thread in waiters:
        thread.start()
    # Grace: every waiter joins the leader's fetch before it is released.
    time.sleep(0.5)
    lock.armed = True
    release.set()
    leader_thread.join(timeout=10)
    for thread in waiters:
        thread.join(timeout=10)
    assert not leader_thread.is_alive()
    assert not any(thread.is_alive() for thread in waiters)
    assert leader_outcome == [exc_type.__name__]
    assert waiter_outcomes == [42, 42]
    assert len(calls) == 1
    # The key is usable afterwards: a fresh fetch runs.
    assert flight.run("k", fn) == 42
    assert len(calls) == 2


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
def test_single_flight_interrupt_after_registration_frees_key(exc_type) -> None:
    """An interrupt right after registration frees the key.

    The lock raises on the registration exit: without the single
    try/finally, the entry stays registered, the event is never
    set, and later callers block on the stale entry.
    """
    flight = SingleFlight[str, int]()
    lock = _ExitInterruptOnceLock(threading.Lock(), exc_type, target_exit=1)
    flight._lock = lock
    calls: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def fn() -> int:
        calls.append(1)
        started.set()
        assert release.wait(timeout=10)
        return 42

    leader_outcome: list[str] = []

    def leader() -> None:
        try:
            flight.run("k", fn)
            leader_outcome.append("returned")
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            leader_outcome.append(type(exc).__name__)

    leader_thread = threading.Thread(target=leader, daemon=True)
    leader_thread.start()
    leader_thread.join(timeout=10)
    assert not leader_thread.is_alive()
    assert leader_outcome == [exc_type.__name__]
    assert calls == []
    # The key is free: later callers share one fresh fetch.
    results: list[int] = []

    def waiter() -> None:
        results.append(flight.run("k", fn))

    waiters = [threading.Thread(target=waiter, daemon=True) for _ in range(2)]
    for thread in waiters:
        thread.start()
    assert started.wait(timeout=10)
    # Grace: the second waiter joins before the fetch is released.
    time.sleep(0.5)
    release.set()
    for thread in waiters:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in waiters)
    assert sorted(results) == [42, 42]
    assert len(calls) == 1


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
def test_single_flight_fallback_keeps_new_entry(exc_type) -> None:
    """The publish fallback removes only this leader's entry.

    A new entry created while the leader's publish is interrupted
    must survive: dropping it would force a duplicate fetch.
    """
    flight = SingleFlight[str, int]()
    in_exit = threading.Event()
    lock = _ExitInterruptOnceLock(
        threading.Lock(), exc_type, target_exit=2, sleep=2.0, on_target=in_exit
    )
    flight._lock = lock
    calls: list[int] = []
    release1 = threading.Event()
    release2 = threading.Event()

    def fn() -> int:
        idx = len(calls)
        calls.append(1)
        (release1 if idx == 0 else release2).wait(timeout=10)
        return idx

    leader_outcome: list[str] = []
    second_result: list[int] = []
    third_result: list[int] = []

    def first_leader() -> None:
        try:
            flight.run("k", fn)
            leader_outcome.append("returned")
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            leader_outcome.append(type(exc).__name__)

    def second_caller() -> None:
        second_result.append(flight.run("k", fn))

    def third_caller() -> None:
        third_result.append(flight.run("k", fn))

    leader_thread = threading.Thread(target=first_leader, daemon=True)
    leader_thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and len(calls) < 1:
        time.sleep(0.005)
    assert len(calls) == 1
    release1.set()
    assert in_exit.wait(timeout=10)
    # While the first leader's exit sleeps, a second caller registers
    # a new entry and starts its own fetch.
    second_thread = threading.Thread(target=second_caller, daemon=True)
    second_thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and len(calls) < 2:
        time.sleep(0.005)
    assert len(calls) == 2
    leader_thread.join(timeout=10)
    assert not leader_thread.is_alive()
    assert leader_outcome == [exc_type.__name__]
    # A third caller joins the surviving entry instead of fetching again.
    third_thread = threading.Thread(target=third_caller, daemon=True)
    third_thread.start()
    time.sleep(0.5)  # Grace: the third caller joins before the fetch is released.
    release2.set()
    second_thread.join(timeout=10)
    third_thread.join(timeout=10)
    assert not second_thread.is_alive()
    assert not third_thread.is_alive()
    assert second_result == [1]
    assert third_result == [1]
    assert len(calls) == 2


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
def test_single_flight_leader_flag_set_before_registration(exc_type) -> None:
    """The leader flag is set before registration.

    The dict raises on the registration setitem: with the flag set
    first, the publish still runs and frees the key; with the lines
    swapped, the entry stays registered and later callers block.
    """
    flight = SingleFlight[str, int]()
    flight._inflight = _RaiseOnSetDict(exc_type)
    calls: list[int] = []

    def fn() -> int:
        calls.append(1)
        return 42

    leader_outcome: list[str] = []
    followup_results: list[int] = []

    def leader() -> None:
        try:
            flight.run("k", fn)
            leader_outcome.append("returned")
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            leader_outcome.append(type(exc).__name__)

    def followup() -> None:
        followup_results.append(flight.run("k", fn))

    leader_thread = threading.Thread(target=leader, daemon=True)
    leader_thread.start()
    leader_thread.join(timeout=10)
    assert not leader_thread.is_alive()
    assert leader_outcome == [exc_type.__name__]
    assert calls == []
    # The key is free: a later call fetches fresh, never blocks.
    followup_thread = threading.Thread(target=followup, daemon=True)
    followup_thread.start()
    followup_thread.join(timeout=10)
    assert not followup_thread.is_alive()
    assert followup_results == [42]
    assert len(calls) == 1


def test_pool_threads_do_not_outlive_close() -> None:
    before = {t.name for t in threading.enumerate() if "prefetch" in t.name}
    assert before == set()
    queue = PrefetchQueue[int, int](max_workers=4)
    queue.submit(1, lambda: 1)
    assert queue.get(1) == 1
    queue.close()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not [t for t in threading.enumerate() if "prefetch" in t.name]:
            break
        time.sleep(0.01)
    assert [t for t in threading.enumerate() if "prefetch" in t.name] == []


@contextmanager
def _real_interrupt_guard(alarm_seconds: int = 30) -> Iterator[None]:
    """Deliver a real SIGINT to this thread, and bound the wait.

    Installs the interrupting handler when the inherited one would
    swallow SIGINT (SIG_IGN) or kill the worker (SIG_DFL), and arms
    SIGALRM so a stuck wait fails instead of hanging the suite.
    Restores both after.
    """
    previous_sigint = signal.getsignal(signal.SIGINT)
    if previous_sigint in (signal.SIG_IGN, signal.SIG_DFL):
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def _interrupted_get_timed_out(signum: int, frame: object) -> None:
        pytest.fail("the interrupted get() did not settle within 30 s")

    previous_sigalrm = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _interrupted_get_timed_out)
    signal.alarm(alarm_seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_sigalrm)
        if previous_sigint in (signal.SIG_IGN, signal.SIG_DFL):
            signal.signal(signal.SIGINT, previous_sigint)


def _interrupt_main_soon(delay: float = 0.3) -> threading.Timer:
    """Fire a real SIGINT at the main thread after ``delay`` seconds."""
    timer = threading.Timer(delay, _thread.interrupt_main)
    timer.daemon = True
    timer.start()
    return timer


def _join_timer(timer: threading.Timer) -> None:
    timer.cancel()
    timer.join(timeout=10)
    assert not timer.is_alive()


def test_worker_base_exception_is_evicted_not_replayed() -> None:
    """A worker's BaseException evicts the entry: the next get misses, never replays."""
    queue = PrefetchQueue[str, str](max_workers=2)

    def boom() -> str:
        raise _WorkerBaseException("boom")

    queue.submit("bad", boom, retain=True)
    with pytest.raises(_WorkerBaseException, match="boom"):
        queue.get("bad")
    assert not queue.contains("bad")
    with pytest.raises(KeyError):
        queue.get("bad")
    queue.close()


def test_interrupted_pending_get_never_runs_after_close() -> None:
    """An interrupt during get() of a pending key cancels it: close() cannot orphan it.

    Both workers are provably busy when "late" is submitted, so it is
    still pending when the real SIGINT lands mid-wait. Without the
    cancel, close() has no reference to it, and a worker runs it
    after close ("late ran after close"). This queue's workers die
    only after draining the queue past "late", so their death
    proves the outcome instead of a sleep.
    """
    release = threading.Event()
    started: list[str] = []
    lock = threading.Lock()
    ran: list[str] = []
    queue = PrefetchQueue[str, str](max_workers=2)

    def blocker() -> str:
        with lock:
            started.append("b")
        release.wait(timeout=10)
        return "b"

    def late() -> str:
        ran.append("late")
        return "late"

    queue.submit("blocker-0", blocker)
    queue.submit("blocker-1", blocker)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(started) < 2:
        time.sleep(0.005)
    assert len(started) == 2
    queue.submit("late", late)
    with _real_interrupt_guard():
        timer = _interrupt_main_soon()
        try:
            with pytest.raises(KeyboardInterrupt):
                queue.get("late")
        finally:
            _join_timer(timer)
    assert not queue.contains("late")
    queue.close(wait=False)
    release.set()
    # Scoped to this queue's own workers: another queue's daemon
    # worker in the same process must not fail this test.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if all(not thread.is_alive() for thread in queue._pool._threads):
            break
        time.sleep(0.01)
    assert all(not thread.is_alive() for thread in queue._pool._threads)
    assert ran == []


def test_interrupted_running_get_drops_result() -> None:
    """An interrupt during get() of a running key returns promptly and drops the result.

    A running future cannot be cancelled: the worker finishes in the
    background and its result is dropped with no error.
    """
    started = threading.Event()
    release = threading.Event()
    ran: list[str] = []
    queue = PrefetchQueue[str, str](max_workers=2)

    def fn() -> str:
        started.set()
        assert release.wait(timeout=10)
        ran.append("v")
        return "v"

    queue.submit("k", fn)
    assert started.wait(timeout=5)
    with _real_interrupt_guard():
        timer = _interrupt_main_soon()
        try:
            began = time.monotonic()
            with pytest.raises(KeyboardInterrupt):
                queue.get("k")
            elapsed = time.monotonic() - began
        finally:
            _join_timer(timer)
    # Prompt: the worker is still gated on the release below.
    assert elapsed < 3
    assert not queue.contains("k")
    with pytest.raises(KeyError):
        queue.get("k")
    release.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not ran:
        time.sleep(0.005)
    assert ran == ["v"]
    assert not queue.contains("k")
    assert len(queue) == 0
    queue.close()


def test_interrupted_retained_pending_get_cancels_and_evicts() -> None:
    """An interrupt during get() of a retained pending key cancels and evicts it.

    A sentinel queued behind the cancelled entry still runs, which
    proves the workers drained past it while it never ran.
    """
    release = threading.Event()
    started: list[str] = []
    lock = threading.Lock()
    ran: list[str] = []
    queue = PrefetchQueue[str, str](max_workers=2)

    def blocker() -> str:
        with lock:
            started.append("b")
        release.wait(timeout=10)
        return "b"

    def late() -> str:
        ran.append("late")
        return "late"

    queue.submit("blocker-0", blocker)
    queue.submit("blocker-1", blocker)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(started) < 2:
        time.sleep(0.005)
    assert len(started) == 2
    queue.submit("late", late, retain=True)
    with _real_interrupt_guard():
        timer = _interrupt_main_soon()
        try:
            with pytest.raises(KeyboardInterrupt):
                queue.get("late")
        finally:
            _join_timer(timer)
    assert not queue.contains("late")
    queue.submit("sentinel", lambda: "s")
    release.set()
    assert queue.get("sentinel") == "s"
    assert ran == []
    queue.close()


def test_stale_failure_keeps_resubmitted_retain_flag() -> None:
    """A stale consumer's failure must not clear a resubmitted entry's flag.

    K is submitted retained with a failing fn; while its consumer
    waits, K is discarded and resubmitted retained with a fresh fn.
    The stale failure must leave the new entry retained: it then
    serves two consecutive gets (with a no-op resubmit between)
    without re-executing. On base the flag is cleared and the
    second get re-executes.
    """
    started = threading.Event()
    gate = threading.Event()
    runs_stale: list[str] = []
    runs_fresh: list[str] = []

    def stale() -> str:
        started.set()
        assert gate.wait(timeout=10)
        runs_stale.append("stale")
        raise RuntimeError("stale")

    def fresh() -> str:
        runs_fresh.append("fresh")
        return "fresh"

    queue = PrefetchQueue(max_workers=2)
    try:
        queue.submit("K", stale, retain=True)
        outcome: list[BaseException] = []
        waiting = threading.Event()
        stale_future = queue._futures["K"]
        real_result = stale_future.result

        def result(timeout=None):
            # The consumer has taken the stale entry and is waiting
            # on it: discarding before this point could leave it to
            # consume the fresh entry instead.
            waiting.set()
            return real_result(timeout=timeout)

        stale_future.result = result

        def consume() -> None:
            try:
                queue.get("K")
            except RuntimeError as exc:
                outcome.append(exc)

        consumer = threading.Thread(target=consume)
        consumer.start()
        assert started.wait(timeout=10)
        assert waiting.wait(timeout=10)
        queue.discard(["K"])
        queue.submit("K", fresh, retain=True)
        gate.set()
        consumer.join(timeout=10)
        assert not consumer.is_alive()
        assert [str(exc) for exc in outcome] == ["stale"]
        assert queue.contains("K")
        assert "K" in queue._retained
        assert queue.get("K") == "fresh"
        queue.submit("K", fresh, retain=True)
        assert queue.get("K") == "fresh"
        assert runs_fresh == ["fresh"]
    finally:
        queue.close()

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Readiness helpers: what they wait for, and how they fail.

No test here sleeps to guess at readiness. A short timeout is used
only where the outcome is forced (a lock another connection holds,
an event nobody sets),
and every join keeps the full default bound, so load can delay these
tests but not change their verdicts.
"""

from __future__ import annotations

import signal
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from sync import (
    DEFAULT_TIMEOUT,
    SingleFlightWaiters,
    WaiterCountingEvent,
    blocked_until,
    count_single_flight_waiters,
    held_sqlite_lock,
    interrupt_main_when,
)

from dataprune.adapters.prefetch import SingleFlight


def _spawn(target: Callable[[], None]) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def _join(*threads: threading.Thread) -> None:
    for thread in threads:
        thread.join(timeout=DEFAULT_TIMEOUT)
        assert not thread.is_alive(), f"{thread.name} never finished"


def _park_in_slices() -> None:
    """Stay in Python until interrupted or bounded by the helper.

    ``_thread.interrupt_main`` does not wake a long blocking wait:
    the handler runs when the block next comes back to Python, so a
    test parks the way the code it stands in for does, in slices.
    Sleep slices, never an event: an asynchronous interrupt can land
    between a condition releasing its lock and re-acquiring it, and
    the wait then releases an unlocked lock instead of interrupting.
    The helper's itimer bounds the block.
    """
    while True:
        time.sleep(0.01)


def _database(tmp_path: Path) -> Path:
    path = tmp_path / "store.db"
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("CREATE TABLE t (x)")
    finally:
        conn.close()
    return path


def _attempt(path: Path, statement: str) -> str:
    """Run one statement on a fresh connection: ``ok`` or ``locked``."""
    conn = sqlite3.connect(path, timeout=0.1, isolation_level=None)
    try:
        try:
            conn.execute(statement).fetchall()
        except sqlite3.OperationalError as exc:
            assert "database is locked" in str(exc), exc
            return "locked"
        return "ok"
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()


@pytest.mark.parametrize(
    ("mode", "reading", "reserving", "excluding"),
    [
        ("read", "ok", "ok", "locked"),
        ("reserved", "ok", "locked", "locked"),
        ("exclusive", "locked", "locked", "locked"),
    ],
)
def test_held_sqlite_lock_blocks_what_its_mode_blocks(
    tmp_path: Path, mode: str, reading: str, reserving: str, excluding: str
) -> None:
    """Inside the block the lock is held, no stronger than its mode."""
    path = _database(tmp_path)
    with held_sqlite_lock(path, mode) as lock:  # type: ignore[arg-type]
        assert {
            "reading": _attempt(path, "SELECT count(*) FROM t"),
            "reserving": _attempt(path, "BEGIN IMMEDIATE"),
            "excluding": _attempt(path, "BEGIN EXCLUSIVE"),
        } == {"reading": reading, "reserving": reserving, "excluding": excluding}
    assert not lock.thread.is_alive()
    assert _attempt(path, "BEGIN EXCLUSIVE") == "ok"
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT count(*) FROM t").fetchone() == (0,)
    finally:
        conn.close()


def test_held_sqlite_lock_returns_only_once_the_lock_is_held(tmp_path: Path) -> None:
    """A contended lock is waited for: the block starts after the holder leaves."""
    path = _database(tmp_path)
    trying = threading.Event()
    entered = threading.Event()
    let_go = threading.Event()
    errors: list[BaseException] = []

    def second() -> None:
        try:
            trying.set()
            with held_sqlite_lock(path, "exclusive"):
                entered.set()
                assert let_go.wait(timeout=DEFAULT_TIMEOUT)
        except BaseException as exc:  # noqa: BLE001 - asserted in the test thread
            errors.append(exc)

    with held_sqlite_lock(path, "exclusive"):
        thread = _spawn(second)
        assert trying.wait(timeout=DEFAULT_TIMEOUT)
        assert not entered.wait(timeout=0.2), "the second block started with no lock"
    try:
        assert entered.wait(timeout=DEFAULT_TIMEOUT), "the second lock was never held"
        assert _attempt(path, "BEGIN EXCLUSIVE") == "locked"
    finally:
        let_go.set()
    _join(thread)
    assert errors == []


def test_held_sqlite_lock_releases_on_its_event_or_on_release(tmp_path: Path) -> None:
    """Both release routes free the lock inside the block, and exit stays clean."""
    path = _database(tmp_path)
    with held_sqlite_lock(path, "exclusive") as lock:
        lock.release_event.set()
        _join(lock.thread)
        assert _attempt(path, "BEGIN EXCLUSIVE") == "ok"
    with held_sqlite_lock(path, "exclusive") as lock:
        lock.release()
        assert not lock.thread.is_alive()
        assert _attempt(path, "BEGIN EXCLUSIVE") == "ok"
        lock.release()


def test_held_sqlite_lock_timeout_leaves_no_holder_behind(tmp_path: Path) -> None:
    """An expired acquisition fails by name and takes nothing later."""
    path = _database(tmp_path)
    with (
        held_sqlite_lock(path, "exclusive"),
        pytest.raises(AssertionError, match="timed out after 0.2 s waiting for the exclusive"),
        held_sqlite_lock(path, "exclusive", timeout=0.2),
    ):
        pass
    assert _attempt(path, "BEGIN EXCLUSIVE") == "ok"


def test_held_sqlite_lock_surfaces_a_holder_failure(tmp_path: Path) -> None:
    """A holder that cannot open the database fails the caller, not a thread."""
    missing = tmp_path / "missing" / "store.db"
    with (
        pytest.raises(AssertionError, match="could not take the read SQLite lock"),
        held_sqlite_lock(missing, "read"),
    ):
        pass


def test_held_sqlite_lock_releases_when_the_block_raises(tmp_path: Path) -> None:
    """A failing block leaves neither the lock nor the thread behind."""
    path = _database(tmp_path)
    with (
        pytest.raises(ValueError, match="the block failed"),
        held_sqlite_lock(path, "exclusive") as lock,
    ):
        raise ValueError("the block failed")
    assert not lock.thread.is_alive()
    assert _attempt(path, "BEGIN EXCLUSIVE") == "ok"


def test_waiter_counting_event_observes_parked_threads() -> None:
    """Three parked threads are counted, then the count drops as they wake."""
    event = WaiterCountingEvent(what="the test to release the waiters")
    results: list[bool] = []
    threads = [_spawn(lambda: results.append(event.wait())) for _ in range(3)]
    try:
        event.wait_for_waiters(3)
        assert event.waiter_count == 3
    finally:
        event.set()
    _join(*threads)
    assert results == [True, True, True]
    assert event.waiter_count == 0
    assert event.wait() is True


def test_wait_for_waiters_times_out_naming_how_many_parked() -> None:
    """Too few waiters is a loud failure, never a longer guess."""
    event = WaiterCountingEvent(what="the test to release the waiter")
    thread = _spawn(lambda: event.wait())
    try:
        event.wait_for_waiters(1)
        with pytest.raises(AssertionError, match="waiting for 3 waiters.*only 1 parked"):
            event.wait_for_waiters(3, timeout=0.2)
    finally:
        event.set()
    _join(thread)


def test_bare_wait_is_bounded_and_an_explicit_timeout_still_returns_false() -> None:
    """Code that waits with no timeout of its own cannot hang a worker."""
    event = WaiterCountingEvent(timeout=0.2, what="a fetch to finish")
    with pytest.raises(AssertionError, match="timed out after 0.2 s waiting for a fetch"):
        event.wait()
    assert event.waiter_count == 0
    assert event.wait(timeout=0.05) is False


def test_single_flight_callers_are_observed_parked_on_one_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N callers park on the leader's fetch before it is released; one fetch runs."""
    waiters = count_single_flight_waiters(monkeypatch)
    flight = SingleFlight[str, int]()
    started = threading.Event()
    release = threading.Event()
    blocked = blocked_until(release, what="the fetch to be released")
    calls: list[int] = []
    results: list[int] = []
    errors: list[BaseException] = []

    def fetch() -> int:
        calls.append(1)
        started.set()
        blocked()
        return 7

    def caller() -> None:
        try:
            results.append(flight.run("k", fetch))
        except BaseException as exc:  # noqa: BLE001 - asserted in the test thread
            errors.append(exc)

    leader = _spawn(caller)
    parked: list[threading.Thread] = []
    try:
        assert started.wait(timeout=DEFAULT_TIMEOUT), "the fetch never started"
        parked = [_spawn(caller) for _ in range(3)]
        waiters.event().wait_for_waiters(3)
        assert waiters.event().waiter_count == 3
        assert calls == [1]
    finally:
        release.set()
    _join(leader, *parked)
    assert errors == []
    assert sorted(results) == [7, 7, 7, 7]
    assert calls == [1]


def test_single_flight_waiters_keep_successive_entries_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh fetch for a settled key is the next entry, with its own waiters."""
    waiters = count_single_flight_waiters(monkeypatch)
    flight = SingleFlight[str, int]()
    assert flight.run("k", lambda: 1) == 1
    started = threading.Event()
    release = threading.Event()
    blocked = blocked_until(release, what="the second fetch to be released")
    results: list[int] = []
    errors: list[BaseException] = []

    def fetch() -> int:
        started.set()
        blocked()
        return 2

    def caller() -> None:
        try:
            results.append(flight.run("k", fetch))
        except BaseException as exc:  # noqa: BLE001 - asserted in the test thread
            errors.append(exc)

    leader = _spawn(caller)
    parked: list[threading.Thread] = []
    try:
        assert started.wait(timeout=DEFAULT_TIMEOUT), "the second fetch never started"
        parked = [_spawn(caller)]
        waiters.event(1).wait_for_waiters(1)
        assert waiters.event(0).waiter_count == 0
    finally:
        release.set()
    _join(leader, *parked)
    assert errors == []
    assert sorted(results) == [2, 2]


def test_single_flight_entry_that_is_never_created_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observing a fetch nobody started fails by name."""
    waiters = count_single_flight_waiters(monkeypatch)
    with pytest.raises(AssertionError, match="single-flight entry 0 to be created; 0 created"):
        waiters.event(timeout=0.1)


def test_interrupt_lands_once_and_only_after_the_event() -> None:
    """One KeyboardInterrupt, delivered with the event already set."""
    ready = threading.Event()
    deliveries: list[bool] = []
    previous = signal.getsignal(signal.SIGINT)

    def handler(signum: int, frame: object) -> None:
        deliveries.append(ready.is_set())
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handler)
    try:
        with (
            interrupt_main_when(ready, what="the test to reach its wait") as thread,
            pytest.raises(KeyboardInterrupt),
        ):
            ready.set()
            _park_in_slices()
        assert signal.getsignal(signal.SIGINT) is handler
    finally:
        signal.signal(signal.SIGINT, previous)
    assert deliveries == [True]
    assert not thread.is_alive()


def test_never_set_event_fails_within_its_timeout_without_interrupting() -> None:
    """The bound fails a stuck block; no SIGINT is delivered on the way."""
    deliveries: list[int] = []
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: deliveries.append(signum))
    try:
        with (
            pytest.raises(pytest.fail.Exception, match="did not finish within 0.2 s"),
            interrupt_main_when(
                threading.Event(), timeout=0.2, what="an event nobody sets"
            ) as thread,
        ):
            _park_in_slices()
    finally:
        signal.signal(signal.SIGINT, previous)
    assert deliveries == []
    assert not thread.is_alive()
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


@pytest.mark.parametrize("inherited", [signal.SIG_IGN, signal.SIG_DFL])
def test_a_non_interrupting_handler_is_replaced_for_the_block(inherited: int) -> None:
    """Ignored or default SIGINT would swallow the interrupt or kill the worker."""
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, inherited)
    try:
        with (
            pytest.raises(AssertionError, match="finished without an interrupt"),
            interrupt_main_when(threading.Event()),
        ):
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.getsignal(signal.SIGINT) == inherited
    finally:
        signal.signal(signal.SIGINT, previous)


def test_an_ignored_sigint_still_interrupts_the_block() -> None:
    """The launcher ignoring SIGINT does not make the interrupt a no-op."""
    ready = threading.Event()
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with interrupt_main_when(ready), pytest.raises(KeyboardInterrupt):
            ready.set()
            _park_in_slices()
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous)


def test_a_block_that_finishes_first_fails() -> None:
    """A test whose interrupt never landed proves nothing, so it fails."""
    with (
        pytest.raises(AssertionError, match="finished without an interrupt"),
        interrupt_main_when(threading.Event(), what="an event nobody sets"),
    ):
        pass


def test_an_armed_itimer_is_refused_not_clobbered() -> None:
    """Another bound already running keeps its itimer."""
    signal.setitimer(signal.ITIMER_REAL, 30)
    try:
        with (
            pytest.raises(RuntimeError, match="already armed"),
            interrupt_main_when(threading.Event()),
        ):
            pass
        assert signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def test_interrupt_main_when_refuses_another_thread() -> None:
    """Signal handlers belong to the main thread, so the helper says so."""
    errors: list[str] = []

    def enter() -> None:
        try:
            with interrupt_main_when(threading.Event()):
                pass
        except RuntimeError as exc:
            errors.append(str(exc))

    _join(_spawn(enter))
    assert errors == ["interrupt_main_when must be entered on the main thread"]


def test_blocked_until_stays_in_flight_until_released() -> None:
    """A fake returns when the test sets the event, not after a guess."""
    release = threading.Event()
    calling = threading.Event()
    done = threading.Event()
    blocked = blocked_until(release, what="the fake to be released")

    def fake() -> None:
        calling.set()
        blocked()
        done.set()

    thread = _spawn(fake)
    assert calling.wait(timeout=DEFAULT_TIMEOUT)
    assert not done.wait(timeout=0.2), "the fake returned before it was released"
    release.set()
    _join(thread)
    assert done.is_set()
    blocked()


def test_blocked_until_times_out_loudly() -> None:
    """A fake nobody releases fails naming what it waited for."""
    blocked = blocked_until(threading.Event(), timeout=0.1, what="the fetch to be released")
    with pytest.raises(AssertionError, match="timed out after 0.1 s waiting for the fetch"):
        blocked()


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan")])
def test_a_timeout_that_could_not_end_is_refused(timeout: float) -> None:
    """No helper accepts a wait with no end."""
    with pytest.raises(ValueError, match="finite number of seconds"):
        blocked_until(threading.Event(), timeout=timeout)
    with pytest.raises(ValueError, match="finite number of seconds"):
        WaiterCountingEvent(timeout=timeout)
    with pytest.raises(ValueError, match="finite number of seconds"):
        held_sqlite_lock("store.db", "read", timeout=timeout)
    with (
        pytest.raises(ValueError, match="finite number of seconds"),
        interrupt_main_when(threading.Event(), timeout=timeout),
    ):
        pass


def test_unknown_modes_and_counts_are_refused() -> None:
    """A mode or count with no meaning is an error, never a silent default."""
    with pytest.raises(ValueError, match="SQLite lock mode"):
        held_sqlite_lock("store.db", "shared")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="waiter count"):
        WaiterCountingEvent().wait_for_waiters(0)
    with pytest.raises(ValueError, match="entry index"):
        SingleFlightWaiters().event(-1)

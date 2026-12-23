# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Readiness helpers: tests wait on events, never on time.

A fixed sleep guesses how long another thread needs, so it flakes
under load and wastes the difference when the box is quiet. These
helpers wait for the thing itself instead: a lock is held, callers
are parked, an event is set. Every wait for readiness has a finite
timeout and fails with a message naming what it waited for, so a
stuck test fails instead of hanging a worker; a held lock alone
stays held until its test releases it. Import them the way
the shared helpers are imported: ``from sync import blocked_until``.
"""

from __future__ import annotations

import _thread
import math
import signal
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any, Literal

import pytest

DEFAULT_TIMEOUT = 10.0

SqliteLockMode = Literal["read", "reserved", "exclusive"]

# A deferred BEGIN takes no lock until the first read, so the read
# mode reads the schema: every database has one, tables or not.
_SQLITE_LOCK_STATEMENTS: dict[SqliteLockMode, tuple[str, ...]] = {
    "read": ("BEGIN", "SELECT count(*) FROM sqlite_master"),
    "reserved": ("BEGIN IMMEDIATE",),
    "exclusive": ("BEGIN EXCLUSIVE",),
}

# One wait slice for the interrupter: short enough that leaving the
# block is noticed promptly, long enough not to spin.
_INTERRUPTER_SLICE_SECONDS = 0.05


def _check_timeout(timeout: float) -> float:
    """Return ``timeout`` as a float, refusing a wait that could not end."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a finite number of seconds above zero, got {timeout!r}")
    return float(timeout)


def _join(thread: threading.Thread, what: str) -> None:
    """Join ``thread`` with the default bound, failing when it stays alive."""
    thread.join(timeout=DEFAULT_TIMEOUT)
    if thread.is_alive():
        raise AssertionError(f"{what} did not finish within {DEFAULT_TIMEOUT:g} s")


class _HeldSqliteLock:
    """One SQLite lock held by a background thread until it is released."""

    def __init__(self, path: str | Path, mode: SqliteLockMode, timeout: float) -> None:
        if mode not in _SQLITE_LOCK_STATEMENTS:
            modes = ", ".join(sorted(_SQLITE_LOCK_STATEMENTS))
            raise ValueError(f"SQLite lock mode must be one of {modes}, got {mode!r}")
        self._path = path
        self._mode = mode
        self._timeout = _check_timeout(timeout)
        self.release_event = threading.Event()
        self.thread = threading.Thread(
            target=self._hold, name=f"held-sqlite-lock-{mode}", daemon=True
        )
        self._settled = threading.Event()
        self._deadline = 0.0
        self._entered = False
        self._error: BaseException | None = None
        self._error_reported = False

    def __enter__(self) -> _HeldSqliteLock:
        if self._entered:
            raise RuntimeError("a held_sqlite_lock cannot be entered twice")
        self._entered = True
        self._deadline = time.monotonic() + self._timeout
        self.thread.start()
        settled = self._settled.wait(timeout=max(0.0, self._deadline - time.monotonic()))
        if settled and self._error is None:
            return self
        # Release before failing, so no thread is left that could
        # take the lock after the test has moved on.
        self.release_event.set()
        _join(self.thread, f"the {self._mode} SQLite lock holder for {self._path}")
        self._error_reported = True
        # SQLite reporting the lock held and this wait expiring are
        # the same deadline, so either one is the one timeout.
        locked = isinstance(self._error, sqlite3.OperationalError) and (
            "locked" in str(self._error).lower()
        )
        if not settled or locked:
            raise AssertionError(
                f"timed out after {self._timeout:g} s waiting for the {self._mode} "
                f"SQLite lock on {self._path} to be held"
            ) from self._error
        raise AssertionError(
            f"could not take the {self._mode} SQLite lock on {self._path}: {self._error}"
        ) from self._error

    def __exit__(self, *exc: object) -> None:
        self.release()

    def release(self) -> None:
        """Release the lock and join the holder, failing on a holder error.

        Synchronous and idempotent: the lock is free and the thread
        gone when this returns, whether the caller, another thread
        setting ``release_event``, or leaving the block released it.
        """
        self.release_event.set()
        if self.thread.ident is not None:
            _join(self.thread, f"the {self._mode} SQLite lock holder for {self._path}")
        if self._error is not None and not self._error_reported:
            self._error_reported = True
            raise AssertionError(
                f"the {self._mode} SQLite lock holder for {self._path} failed: {self._error}"
            ) from self._error

    def _hold(self) -> None:
        """Take the lock, report it held, and keep it until released."""
        conn: sqlite3.Connection | None = None
        try:
            # SQLite's own busy timeout is the rest of the budget, so
            # a contended lock is waited for by SQLite, not polled.
            conn = sqlite3.connect(
                self._path,
                timeout=max(0.0, self._deadline - time.monotonic()),
                isolation_level=None,
            )
            for statement in _SQLITE_LOCK_STATEMENTS[self._mode]:
                conn.execute(statement).fetchall()
            self._settled.set()
            # The one unbounded wait here, on purpose: the lock is
            # held until released, never dropped after N seconds.
            # Leaving the block always sets the event, and the
            # thread is a daemon, so it cannot hold a worker open.
            self.release_event.wait()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller, never swallowed
            self._error = exc
        finally:
            self._settled.set()
            if conn is not None:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except sqlite3.Error as exc:
                    self._error = self._error or exc
                finally:
                    conn.close()


def held_sqlite_lock(
    path: str | Path, mode: SqliteLockMode, *, timeout: float = DEFAULT_TIMEOUT
) -> _HeldSqliteLock:
    """Hold an SQLite lock on ``path`` from a background thread.

    The block starts only once the lock is held, and the lock stays
    held until the caller releases it (``release()`` on the yielded
    handle, or its ``release_event`` set from any thread) or the
    block ends, on an exception too. Exit joins the holder with a
    bound and re-raises a holder failure. What each mode blocks is
    SQLite's locking rule for the database's journal mode: in a
    rollback-journal database ``read`` allows readers and a reserved
    lock but not an exclusive one, ``reserved`` allows readers only,
    and ``exclusive`` allows neither. No row is written.

    Args:
        path: Database file to lock.
        mode: ``read`` (shared), ``reserved`` (BEGIN IMMEDIATE) or
            ``exclusive`` (BEGIN EXCLUSIVE).
        timeout: Seconds to wait for the lock to be held.

    Returns:
        A context manager yielding the lock handle, with
        ``release_event``, ``thread`` and ``release()``.

    Raises:
        ValueError: The mode is unknown or the timeout could not end.
        AssertionError: The lock was not held within ``timeout``, the
            holder failed, or it did not finish when released.
    """
    return _HeldSqliteLock(path, mode, timeout)


class WaiterCountingEvent(threading.Event):
    """An event that counts the threads parked in ``wait()``.

    A test waits until N callers are provably parked instead of
    sleeping and hoping they arrived. A bare ``wait()`` is bounded
    by the constructor timeout and raises when it expires, so code
    that waits with no timeout of its own cannot hang a worker; an
    explicit timeout keeps the ``threading.Event`` contract and
    returns False, for a caller that decides what expiry means.

    Args:
        timeout: Seconds a bare ``wait()`` may park.
        what: What the event stands for, named when a wait expires.
    """

    def __init__(
        self, *, timeout: float = DEFAULT_TIMEOUT, what: str = "the event to be set"
    ) -> None:
        super().__init__()
        self._timeout = _check_timeout(timeout)
        self._what = what
        self._condition = threading.Condition()
        self._waiters = 0

    @property
    def waiter_count(self) -> int:
        """Threads currently inside ``wait()``."""
        with self._condition:
            return self._waiters

    def wait(self, timeout: float | None = None) -> bool:
        """Park until the event is set, counted while parked.

        Args:
            timeout: Seconds to park; None uses the constructor
                bound and raises when it expires.

        Returns:
            True once set, or False when an explicit timeout expires.

        Raises:
            ValueError: The timeout could not end.
            AssertionError: A bare wait expired with the event unset.
        """
        bare = timeout is None
        bound = self._timeout if timeout is None else _check_timeout(timeout)
        with self._condition:
            self._waiters += 1
            self._condition.notify_all()
        try:
            settled = super().wait(timeout=bound)
        finally:
            with self._condition:
                self._waiters -= 1
                self._condition.notify_all()
        if bare and not settled:
            raise AssertionError(f"timed out after {bound:g} s waiting for {self._what}")
        return settled

    def wait_for_waiters(self, count: int, timeout: float = DEFAULT_TIMEOUT) -> None:
        """Wait until at least ``count`` threads are parked in ``wait()``.

        Args:
            count: Parked threads to wait for, at least one.
            timeout: Seconds to wait for them to park.

        Raises:
            ValueError: ``count`` is below one or the timeout could
                not end.
            AssertionError: Fewer than ``count`` threads parked in
                time, naming how many did.
        """
        if count < 1:
            raise ValueError(f"waiter count must be at least one, got {count!r}")
        bound = _check_timeout(timeout)
        with self._condition:
            if not self._condition.wait_for(lambda: self._waiters >= count, timeout=bound):
                raise AssertionError(
                    f"timed out after {bound:g} s waiting for {count} waiters "
                    f"(waiting for {self._what}); only {self._waiters} parked"
                )


class SingleFlightWaiters:
    """The waiter-counting events of one test's single-flight entries.

    Events are kept in creation order, so a retry or a fresh fetch
    after an interrupted leader is the next index, never the settled
    entry a caller already observed.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._events: list[WaiterCountingEvent] = []

    def _record(self, event: WaiterCountingEvent) -> None:
        """Keep one created entry's event and wake its observers."""
        with self._condition:
            self._events.append(event)
            self._condition.notify_all()

    def event(self, index: int = 0, timeout: float = DEFAULT_TIMEOUT) -> WaiterCountingEvent:
        """Return the index-th entry's event, waiting for it to exist.

        Args:
            index: Entry in creation order, from zero.
            timeout: Seconds to wait for that entry to be created.

        Returns:
            That entry's waiter-counting event.

        Raises:
            ValueError: ``index`` is negative or the timeout could
                not end.
            AssertionError: No such entry was created in time, naming
                how many were.
        """
        if index < 0:
            raise ValueError(f"entry index must not be negative, got {index!r}")
        bound = _check_timeout(timeout)
        with self._condition:
            if not self._condition.wait_for(lambda: len(self._events) > index, timeout=bound):
                raise AssertionError(
                    f"timed out after {bound:g} s waiting for single-flight entry "
                    f"{index} to be created; {len(self._events)} created"
                )
            return self._events[index]


def count_single_flight_waiters(
    monkeypatch: pytest.MonkeyPatch, *, wait_timeout: float = DEFAULT_TIMEOUT
) -> SingleFlightWaiters:
    """Count the callers parked on each in-flight single-flight fetch.

    Test-only instrumentation: each entry a ``SingleFlight`` creates
    gets a ``WaiterCountingEvent`` in place of its plain event, so a
    test waits until N callers are parked on one fetch instead of
    sleeping. The product keeps no seam for this and its entry class
    stays private; ``monkeypatch`` undoes the patch after the test.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        wait_timeout: Seconds a caller may stay parked on a fetch.

    Returns:
        Every created entry's event, in creation order.

    Raises:
        ValueError: The timeout could not end.
    """
    bound = _check_timeout(wait_timeout)
    # Imported here, not at module level: the other helpers serve
    # tests that never touch an adapter.
    from dataprune.adapters import prefetch

    waiters = SingleFlightWaiters()
    original_init = prefetch._SingleFlightEntry.__init__

    def counting_init(entry: Any) -> None:
        original_init(entry)
        event = WaiterCountingEvent(timeout=bound, what="a single-flight fetch to finish")
        entry.event = event
        waiters._record(event)

    monkeypatch.setattr(prefetch._SingleFlightEntry, "__init__", counting_init)
    return waiters


@contextmanager
def interrupt_main_when(
    event: threading.Event, *, timeout: float = DEFAULT_TIMEOUT, what: str = "the event to be set"
) -> Iterator[threading.Thread]:
    """Interrupt the main thread once ``event`` is set, bounding the block.

    A background thread waits for ``event`` and calls
    ``_thread.interrupt_main(signal.SIGINT)`` once, so the interrupt
    lands in the main thread at a point the test chose: a signal sent
    to the process could be delivered to another thread and deferred
    past the code under test. The done flag and the interrupt run
    under one lock, so no interrupt can land after the block. An
    inherited handler that would swallow SIGINT (ignored at launch)
    or kill the worker (the default, left by a command that restored
    it after a Ctrl-C) is replaced by the interrupting handler for
    the block, and a real itimer bounds the whole block, so a stuck
    test fails instead of hanging. A block that finishes with no
    interrupt fails too: it never tested one. ``interrupt_main``
    does not wake a long blocking wait, so the block must come back
    to Python regularly, as a sliced wait or a poll loop does; the
    itimer is what bounds a block that never does. A block waiting
    for the interrupt itself should park in sleep slices, because
    CPython can raise it between a condition's release and its
    re-acquire, which surfaces as ``RuntimeError: release unlocked
    lock`` instead of the interrupt. POSIX only, like
    the itimer, and the main thread only, like every signal handler.

    Args:
        event: Set by the code under test, or a fake inside it, at
            the point the interrupt should land.
        timeout: Seconds for the event to be set and the block to
            finish.
        what: What the event stands for, named when the block fails.

    Yields:
        The interrupter thread, joined before the block returns.

    Raises:
        ValueError: The timeout could not end.
        RuntimeError: Entered off the main thread, or a real itimer
            is already armed and would be clobbered.
        AssertionError: The block finished without an interrupt, or
            the interrupter did not finish.
    """
    bound = _check_timeout(timeout)
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("interrupt_main_when must be entered on the main thread")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("interrupt_main_when needs the real itimer, which is already armed")

    done = threading.Event()
    lock = threading.Lock()
    deadline = 0.0
    fired = False

    def send_interrupt() -> None:
        nonlocal fired
        # Slices, because the caller's event and the done flag cannot
        # be waited on together and setting the caller's event to
        # stop this thread would change the test's own state.
        while not done.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if event.wait(timeout=min(_INTERRUPTER_SLICE_SECONDS, remaining)):
                with lock:
                    if not done.is_set():
                        fired = True
                        _thread.interrupt_main(signal.SIGINT)
                return

    def timed_out(signum: int, frame: FrameType | None) -> None:
        # pytest.fail, not an exception the code under test could
        # catch: the bound can land inside a broad handler, and a
        # swallowed bound would leave the test hanging.
        pytest.fail(f"the interrupted block did not finish within {bound:g} s (waiting for {what})")

    thread = threading.Thread(target=send_interrupt, name="interrupt-main-when", daemon=True)
    previous_sigint = signal.getsignal(signal.SIGINT)
    replaced_sigint = previous_sigint in (signal.SIG_IGN, signal.SIG_DFL)
    previous_sigalrm = signal.getsignal(signal.SIGALRM)
    try:
        if replaced_sigint:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGALRM, timed_out)
        deadline = time.monotonic() + bound
        signal.setitimer(signal.ITIMER_REAL, bound)
        thread.start()
        yield thread
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            with lock:
                done.set()
            if thread.ident is not None:
                _join(thread, "the interrupter thread")
        finally:
            signal.signal(signal.SIGALRM, previous_sigalrm)
            if replaced_sigint:
                signal.signal(signal.SIGINT, previous_sigint)
    if not fired:
        raise AssertionError(f"the block finished without an interrupt (waiting for {what})")


def blocked_until(
    event: threading.Event, *, timeout: float = DEFAULT_TIMEOUT, what: str = "the event to be set"
) -> Callable[[], None]:
    """Return a callable that blocks until ``event`` is set, for a fake.

    The fake stays in flight exactly as long as the test needs it
    there, instead of sleeping for a guessed duration: the test sets
    the event once it has observed what it came to observe.

    Args:
        event: Set by the test to let the fake return.
        timeout: Seconds each call may stay blocked.
        what: What the event stands for, named when a call expires.

    Returns:
        A no-argument callable that returns once the event is set.

    Raises:
        ValueError: The timeout could not end.
        AssertionError: From the callable, when the event was not set
            within ``timeout``.
    """
    bound = _check_timeout(timeout)

    def block() -> None:
        if not event.wait(timeout=bound):
            raise AssertionError(f"timed out after {bound:g} s waiting for {what}")

    return block

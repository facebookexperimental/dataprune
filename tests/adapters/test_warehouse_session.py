# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the shared warehouse session.

No adapter, no driver: open, setup, and the closer are fakes. The
contention test proves concurrent callers share one open without
timing asserts; the interrupt test uses the real signal path.
"""

from __future__ import annotations

import _thread
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from dataprune.adapters._session import WarehouseSession


class _SessionError(Exception):
    """The adapter error type the session remembers."""


def _make_session(**overrides: Any) -> WarehouseSession:
    """A session with recording fakes, customized per test."""
    closers: list[Any] = overrides.pop("closers", None)
    if closers is not None:
        overrides.setdefault("closer", closers.append)
    else:
        overrides.setdefault("closer", lambda conn: None)
    return WarehouseSession(
        injected=None,
        error_type=_SessionError,
        name="test",
        **overrides,  # type: ignore[arg-type]
    )


def test_connect_opens_once_and_shares() -> None:
    """Concurrent callers share one open: one open, one setup, one connection."""
    opens: list[int] = []
    setups: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)
    session = _make_session()
    conn = object()

    def open_fn() -> object:
        with lock:
            opens.append(1)
        time.sleep(0.2)
        return conn

    def setup_fn(_conn: object) -> None:
        with lock:
            setups.append(1)

    results: list[object] = []
    errors: list[BaseException] = []

    def caller() -> None:
        try:
            barrier.wait(timeout=10)
            results.append(session.connect(open_fn, setup_fn))
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            errors.append(exc)

    threads = [threading.Thread(target=caller, daemon=True) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert results == [conn] * 8
    assert len(opens) == 1
    assert len(setups) == 1
    assert session.connection is conn
    assert session.owned is True
    session.close()


def test_setup_fn_may_read_session_state_without_hanging() -> None:
    """Reads never take the lock: setup_fn can read state while connect holds it.

    With locking reads, ``setup_fn`` would deadlock on the
    non-reentrant lock ``connect`` holds; the join timeout turns
    that into a failure instead of hanging the suite. Nothing is
    published yet during setup, so the reads see None/False.
    """
    session = _make_session()
    conn = object()
    seen: dict[str, object] = {}

    def setup_fn(_conn: object) -> None:
        seen["connection"] = session.connection
        seen["owned"] = session.owned

    results: list[object] = []
    errors: list[BaseException] = []

    def caller() -> None:
        try:
            results.append(session.connect(lambda: conn, setup_fn))
        except BaseException as exc:  # noqa: BLE001 - the test asserts on the outcome
            errors.append(exc)

    thread = threading.Thread(target=caller, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "connect() hung: a read blocked on the connect lock"
    assert errors == []
    assert results == [conn]
    assert seen == {"connection": None, "owned": False}
    session.close()


def test_connect_returns_published_connection() -> None:
    """A second connect returns the published connection without reopening."""
    opens: list[int] = []
    session = _make_session()
    conn = object()

    def open_fn() -> object:
        opens.append(1)
        return conn

    assert session.connect(open_fn, lambda _conn: None) is conn
    assert session.connect(open_fn, lambda _conn: None) is conn
    assert len(opens) == 1
    session.close()


def test_error_type_failure_is_sticky() -> None:
    """An error_type failure re-raises the same error without reopening."""
    opens: list[int] = []
    session = _make_session()

    def open_fn() -> object:
        opens.append(1)
        raise _SessionError("warehouse down")

    with pytest.raises(_SessionError, match="warehouse down") as first:
        session.connect(open_fn, lambda _conn: None)
    with pytest.raises(_SessionError, match="warehouse down") as second:
        session.connect(open_fn, lambda _conn: None)
    assert second.value is first.value
    assert len(opens) == 1
    assert session.connection is None


def test_close_clears_sticky_failure() -> None:
    """After close(), the next connect retries instead of replaying."""
    opens: list[int] = []
    session = _make_session()
    conn = object()

    def open_fn() -> object:
        opens.append(1)
        if len(opens) == 1:
            raise _SessionError("warehouse down")
        return conn

    with pytest.raises(_SessionError, match="warehouse down"):
        session.connect(open_fn, lambda _conn: None)
    session.close()
    assert session.connect(open_fn, lambda _conn: None) is conn
    assert len(opens) == 2
    session.close()


def test_reset_failure_clears() -> None:
    """reset_failure() clears the sticky failure without closing."""
    opens: list[int] = []
    session = _make_session()
    conn = object()

    def open_fn() -> object:
        opens.append(1)
        if len(opens) == 1:
            raise _SessionError("warehouse down")
        return conn

    with pytest.raises(_SessionError, match="warehouse down"):
        session.connect(open_fn, lambda _conn: None)
    session.reset_failure()
    assert session.connect(open_fn, lambda _conn: None) is conn
    assert len(opens) == 2
    session.close()


def test_non_error_type_exception_is_not_stored() -> None:
    """A non-error_type exception propagates raw, and the next connect retries."""
    opens: list[int] = []
    session = _make_session()

    def open_fn() -> object:
        opens.append(1)
        raise ValueError("not an adapter error")

    with pytest.raises(ValueError, match="not an adapter error"):
        session.connect(open_fn, lambda _conn: None)
    with pytest.raises(ValueError, match="not an adapter error"):
        session.connect(open_fn, lambda _conn: None)
    assert len(opens) == 2
    assert session.failure is None


def test_keyboard_interrupt_in_open_is_not_stored() -> None:
    """A KeyboardInterrupt from open propagates, and the next connect retries."""
    opens: list[int] = []
    session = _make_session()

    def open_fn() -> object:
        opens.append(1)
        raise KeyboardInterrupt("interrupted")

    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        session.connect(open_fn, lambda _conn: None)
    with pytest.raises(KeyboardInterrupt, match="interrupted"):
        session.connect(open_fn, lambda _conn: None)
    assert len(opens) == 2
    assert session.failure is None


def test_setup_base_exception_closes_local_and_publishes_nothing() -> None:
    """A setup BaseException closes the local connection; nothing is published or stored."""
    opens: list[int] = []
    closed: list[object] = []
    session = _make_session(closers=closed)
    conn = object()

    def open_fn() -> object:
        opens.append(1)
        return conn

    def setup_fn(_conn: object) -> None:
        raise KeyboardInterrupt("interrupted in setup")

    with pytest.raises(KeyboardInterrupt, match="interrupted in setup"):
        session.connect(open_fn, setup_fn)
    assert closed == [conn]
    assert session.connection is None
    assert session.owned is False
    assert session.failure is None
    # Not sticky: the next connect retries the open.
    with pytest.raises(KeyboardInterrupt, match="interrupted in setup"):
        session.connect(open_fn, setup_fn)
    assert len(opens) == 2
    assert closed == [conn, conn]


def test_setup_error_type_failure_is_sticky_and_closes_local() -> None:
    """A setup error_type failure closes the local connection and is remembered."""
    opens: list[int] = []
    closed: list[object] = []
    session = _make_session(closers=closed)
    conn = object()

    def open_fn() -> object:
        opens.append(1)
        return conn

    def setup_fn(_conn: object) -> None:
        raise _SessionError("setup failed")

    with pytest.raises(_SessionError, match="setup failed") as first:
        session.connect(open_fn, setup_fn)
    assert closed == [conn]
    assert session.connection is None
    with pytest.raises(_SessionError, match="setup failed") as second:
        session.connect(open_fn, setup_fn)
    assert second.value is first.value
    assert len(opens) == 1


def test_injected_connection_is_never_closed_and_survives_close() -> None:
    """An injected connection skips setup, is never closed, and stays usable."""
    calls: list[str] = []
    closed: list[object] = []
    conn = object()
    session = WarehouseSession(
        injected=conn,
        error_type=_SessionError,
        closer=closed.append,
        name="test",
    )

    def open_fn() -> object:
        calls.append("open")
        raise AssertionError("must not open")

    def setup_fn(_conn: object) -> None:
        calls.append("setup")
        raise AssertionError("must not set up")

    assert session.connect(open_fn, setup_fn) is conn
    assert session.owned is False
    session.close()
    assert closed == []
    assert session.connection is conn
    assert session.owned is False
    assert session.connect(open_fn, setup_fn) is conn
    assert calls == []


def test_close_is_bounded() -> None:
    """A wedged closer returns from close() in under 7 s, with the fields cleared."""
    session = _make_session()
    conn = object()
    session.connect(lambda: conn, lambda _conn: None)
    release = threading.Event()
    closers: list[threading.Thread] = []

    def slow_closer(_conn: object) -> None:
        closers.append(threading.current_thread())
        # Wedged until the test lets it go, after the deadline has
        # passed; the bound only keeps a failing test from parking it.
        release.wait(timeout=30)

    session._closer = slow_closer
    try:
        started_at = time.monotonic()
        session.close()
        assert time.monotonic() - started_at < 7
        assert session.connection is None
        assert session.owned is False
    finally:
        # The product abandons the closer at its deadline; the test
        # owns stopping it.
        release.set()
    assert len(closers) == 1
    closers[0].join(timeout=10)
    assert not closers[0].is_alive()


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

    def _interrupted_close_timed_out(signum: int, frame: object) -> None:
        pytest.fail("the interrupted close() did not settle within 30 s")

    previous_sigalrm = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _interrupted_close_timed_out)
    signal.alarm(alarm_seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_sigalrm)
        if previous_sigint in (signal.SIG_IGN, signal.SIG_DFL):
            signal.signal(signal.SIGINT, previous_sigint)


def test_interrupt_during_close_keeps_fields_set() -> None:
    """An interrupt in the close join propagates with the fields set; a retry closes again."""
    gate = threading.Event()
    calls: list[object] = []
    session = _make_session()
    conn = object()
    session.connect(lambda: conn, lambda _conn: None)

    def gated_closer(_conn: object) -> None:
        calls.append(_conn)
        assert gate.wait(timeout=10)

    session._closer = gated_closer
    with _real_interrupt_guard():
        timer = threading.Timer(0.3, _thread.interrupt_main)
        timer.daemon = True
        timer.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                session.close()
        finally:
            timer.cancel()
            timer.join(timeout=10)
            assert not timer.is_alive()
    assert session.connection is conn
    assert session.owned is True
    gate.set()
    session.close()
    assert calls == [conn, conn]
    assert session.connection is None
    assert session.owned is False


def test_interrupt_between_open_and_setup_closes_connection() -> None:
    """A KeyboardInterrupt right after open_fn returns still closes the connection.

    The interrupt lands before any setup step runs (a setup_fn whose
    first action raises): open and setup share one try, so the local
    connection is closed and nothing is remembered. A pin, passing on
    base too; the Snowflake sign-in-notice test is the fail-first
    proof for the real window.
    """
    opened: list[object] = []
    closed: list[object] = []
    session = _make_session(closers=closed)
    conn = object()

    def open_fn() -> object:
        opened.append(conn)
        return conn

    def setup_fn(_conn: object) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        session.connect(open_fn, setup_fn)
    assert opened == [conn]
    assert closed == [conn]
    assert session.connection is None
    assert session.failure is None

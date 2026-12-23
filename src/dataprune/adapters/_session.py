# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared warehouse connection session, held by composition.

One connect-once, close-once connection with a sticky failure. The
adapter supplies the pieces (open, setup, closer, error type); the
session supplies the rules:

* ``connect`` opens and sets up a local connection under one lock,
  publishing last. Concurrent callers share one open.
* An ``error_type`` failure from open or setup is stored and
  re-raised by every later ``connect`` until ``close()`` or
  ``reset_failure()``. Anything else — a non-``error_type``
  exception, or a non-``Exception`` such as KeyboardInterrupt — is
  re-raised raw and never stored.
* A setup failure closes the local connection before anything is
  published, so a failed setup never leaks a half-open connection.
* An injected connection is never closed or forgotten: it stays
  usable after ``close()``.
* ``close()`` runs the closer on a daemon thread, bounded by a
  deadline, and clears the fields only after the closer returned or
  the deadline passed. An interrupt in the join propagates with the
  fields still set, so the exit backstop's retry closes again.
* Reads (``connection``, ``owned``, ``failure``) never take the
  lock; only mutations do.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# Join slice for the bounded close: short enough that an interrupt
# landing on another thread is noticed promptly.
_CLOSE_JOIN_SLICE_SECONDS = 0.1


class WarehouseSession:
    """One connection with a sticky failure, shared across threads."""

    def __init__(
        self,
        *,
        injected: Any | None,
        error_type: type[BaseException],
        closer: Callable[[Any], None],
        close_deadline: float = 5.0,
        name: str,
    ) -> None:
        """Hold (not open) a connection.

        ``injected`` is the connection from the start, never owned:
        ``connect`` returns it without setup, and ``close()`` neither
        closes nor forgets it. ``error_type`` is the adapter error
        remembered between calls. ``closer`` closes an owned
        connection. ``close_deadline`` bounds the close in seconds.
        ``name`` identifies the adapter in debug lines.
        """
        self._connection = injected
        self._owned = False
        self._failure: BaseException | None = None
        self._error_type = error_type
        self._closer = closer
        self._close_deadline = close_deadline
        self._name = name
        self._lock = threading.Lock()

    @property
    def connection(self) -> Any | None:
        """The live connection, owned or injected, or None.

        Lock-free: a single attribute read is atomic, and ``open_fn``
        or ``setup_fn`` may read state while ``connect`` holds the
        (non-reentrant) lock.
        """
        return self._connection

    @property
    def owned(self) -> bool:
        """Whether the session opened the connection (and must close it).

        Lock-free, like ``connection``.
        """
        return self._owned

    @property
    def failure(self) -> BaseException | None:
        """The remembered failure, re-raised by ``connect`` until cleared.

        Lock-free, like ``connection``.
        """
        return self._failure

    def connect(self, open_fn: Callable[[], Any], setup_fn: Callable[[Any], None]) -> Any:
        """Open, set up, and return the shared connection.

        A set connection (opened or injected) returns at once; a
        stored failure re-raises at once. Otherwise open and set up a
        local connection under one lock, publishing last, so
        concurrent callers share one open. Open and setup share one
        ``try`` starting from ``None``, so an interrupt between the
        open returning and the setup starting still closes the local
        connection: ``None`` means the open itself failed and there
        is nothing to close. A setup failure of any kind closes the
        local connection first, so nothing half-open is ever
        published. An ``error_type`` failure from open or setup is
        stored and re-raised by every later call until ``close()`` or
        ``reset_failure()``; anything else is re-raised raw and never
        stored.
        """
        conn = self._connection
        if conn is not None:
            return conn
        failure = self._failure
        if failure is not None:
            raise failure
        with self._lock:
            if self._connection is not None:
                return self._connection
            if self._failure is not None:
                raise self._failure
            conn = None
            try:
                conn = open_fn()
                setup_fn(conn)
            except BaseException as exc:
                if conn is not None:
                    self._run_closer(conn)
                if isinstance(exc, self._error_type):
                    self._failure = exc
                raise
            self._connection = conn
            self._owned = True
            return conn

    def close(self) -> None:
        """Close the owned connection; an injected one stays usable.

        Clears the stored failure, then runs the closer on a daemon
        thread, bounded by the deadline (past it the thread is
        abandoned). The fields clear only after the closer returned
        or the deadline passed: an interrupt in the join propagates
        with the fields still set, so a retry closes again. A closer
        exception is logged at debug, never raised. Idempotent.
        """
        with self._lock:
            self._failure = None
            if not self._owned or self._connection is None:
                return
            conn = self._connection
        self._run_closer(conn)
        with self._lock:
            self._connection = None
            self._owned = False

    def reset_failure(self) -> None:
        """Clear the stored failure, so the next ``connect`` retries."""
        with self._lock:
            self._failure = None

    def _run_closer(self, conn: Any) -> None:
        """Run the closer on a daemon thread, bounded by the deadline.

        Shared by ``close()`` and setup-failure cleanup. A closer
        exception is logged at debug; a non-``Exception`` from the
        closer propagates to the caller. Past the deadline the thread
        is abandoned with one debug line naming the deadline. An
        interrupt while joining propagates, leaving the fields to
        the caller.
        """
        errors: list[BaseException] = []

        def _run() -> None:
            try:
                self._closer(conn)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=_run, name=f"{self._name}-close", daemon=True)
        thread.start()
        deadline = time.monotonic() + self._close_deadline
        while thread.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.debug(
                    "%s: close exceeded the %.1f s deadline; abandoning",
                    self._name,
                    self._close_deadline,
                )
                return
            thread.join(timeout=min(_CLOSE_JOIN_SLICE_SECONDS, remaining))
        for exc in errors:
            if isinstance(exc, Exception):
                logger.debug("%s: closer failed: %s", self._name, exc)
            else:
                raise exc

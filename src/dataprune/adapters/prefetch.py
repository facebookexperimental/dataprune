# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bounded prefetch queue for adapter reads.

Adapter-agnostic: no adapter names, SQL, or driver imports. The adapter
owns connections and supplies the callables; this helper only schedules
them, stores their results by exact key, and re-raises a worker's
exception at the consumption point.

Contract:

* ``submit(key, fn, *, retain=False)`` schedules ``fn`` in a bounded
  worker pool. A key submitted twice runs once (exact-key dedupe).
  ``fn`` is never called at submit time: workers only execute and
  fetch, and every decision stays on the caller's thread.
* ``get(key)`` returns the result, or re-raises the worker's exception
  AT THE CONSUMPTION POINT. A missing key raises ``KeyError``. By
  default ``get`` consumes (pops) the entry: a later ``get`` for the
  same key raises ``KeyError`` and the caller re-executes, exactly as
  serial code would. Keys submitted with ``retain=True`` stay cached
  until ``close()`` or ``discard()`` (for cross-table keys, e.g. one
  database's view listing); a second ``get`` returns the same result.
  Failures are never retained, retained or not: ``get`` evicts a
  failed entry and re-raises, so the next consumer retries. A
  worker's ``BaseException`` evicts the same way, and an
  interrupt while the future is still pending cancels it and
  evicts the entry, so ``close()`` cannot orphan it into a
  post-close run; a running future cannot be cancelled and its
  result is dropped.
* ``contains(key)`` reports whether the key is currently stored
  (pending, running, or retained-done).
* ``discard(keys)`` cancels pending work for the given keys and drops
  them, so their results can never be consumed (e.g. a finished
  table's unconsumed speculative reads). Running work for a
  discarded key finishes in the background and its result is dropped.
* ``close(wait=True, timeout=None)`` cancels pending work, clears
  the store, and is idempotent. With ``wait=True`` it drains running
  work (up to ``timeout`` seconds when given, then returns with any
  still-running work orphaned); with ``wait=False`` it returns at
  once. Submit after close raises ``RuntimeError``. A ``get()``
  racing ``close()`` from another thread can observe
  ``CancelledError`` for an entry close() cancelled.
* ``max_workers`` must be at least 2. Callers that offer a kill
  switch (an adapter option or env var) bypass the queue entirely
  at concurrency 1, so serial mode runs with no threads and no
  retained results; there is no inline mode.
* Memory is bounded by what the caller submits and keeps: entries
  are evicted on consumption (unless retained), a finished table's
  leftovers are discarded, and ``close()`` clears everything.
  Callers prefetch a bounded window (the current item plus a small
  lookahead), never an unbounded scan.
* Workers are daemon threads, so abandoned work never blocks
  process exit: after ``close()`` they die with the process
  (``ThreadPoolExecutor`` would join them at exit, even daemon
  ones, so the pool is hand-rolled). Callers cancel running
  reads server-side first on interrupt paths, so abandonment is
  a backstop for wedged workers, not the normal path.
* Workers block SIGINT (POSIX), so the kernel never delivers
  Ctrl-C to a worker; ``get()`` waits in 0.25 s slices, so a pending
  interrupt is raised promptly even if another thread took the
  signal. Callables must not expect SIGINT; threads and
  processes they start inherit the blocked mask.

``SingleFlight`` shares one in-flight fetch per key across concurrent
callers: the first caller runs the fetch, the rest wait and share its
result, or its error. A failed fetch is not retained.
"""

from __future__ import annotations

import queue
import signal
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from typing import Any, Generic, TypeVar, cast

# One wait slice for PrefetchQueue.get: short enough that a pending
# interrupt is noticed promptly, long enough not to spin.
_RESULT_SLICE_SECONDS = 0.25

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")


class PrefetchMiss:
    """What ``PrefetchQueue.take`` returns for a key it does not hold."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "PREFETCH_MISS"


#: The one ``PrefetchMiss`` value: compare with ``is`` or ``isinstance``.
PREFETCH_MISS = PrefetchMiss()


class _DaemonPool:
    """Bounded pool of daemon worker threads.

    ``ThreadPoolExecutor`` registers its threads for a join at
    interpreter exit, so even a daemon override would still block
    exit on a wedged worker. These plain daemon threads do not:
    abandoning them is safe because every item's result is only
    consumed via its Future, and ``close()`` cancels pending items
    (callers cancel running reads server-side first on interrupt
    paths).
    """

    def __init__(self, max_workers: int) -> None:
        self._max_workers = max_workers
        self._queue: queue.Queue[Any] = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._started = False
        self._start_lock = threading.Lock()

    def _ensure_started(self) -> None:
        """Start the workers on first submit, like the executor did."""
        if self._started:
            return
        with self._start_lock:
            if self._started:
                return
            for index in range(self._max_workers):
                thread = threading.Thread(
                    target=self._worker, name=f"prefetch-{index}", daemon=True
                )
                thread.start()
                self._threads.append(thread)
            self._started = True

    def _worker(self) -> None:
        if hasattr(signal, "pthread_sigmask"):
            # Block SIGINT here so the kernel never delivers it to a
            # worker: a signal landing on a worker is consumed
            # without waking the consumer's wait.
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        while True:
            item = self._queue.get()
            if item is None:
                return
            fn, future = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn())
            except BaseException as exc:
                future.set_exception(exc)

    def submit(self, fn: Callable[[], _Value]) -> Future[_Value]:
        self._ensure_started()
        future: Future[_Value] = Future()
        self._queue.put((fn, future))
        return future

    def shutdown(self, *, wait: bool, timeout: float | None) -> None:
        if not self._started:
            return
        for _ in self._threads:
            self._queue.put(None)
        if not wait:
            return
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in self._threads:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
            if deadline is not None and time.monotonic() >= deadline:
                return


class PrefetchQueue(Generic[_Key, _Value]):
    """Deferred, exact-key execution of zero-argument callables."""

    def __init__(self, max_workers: int = 8) -> None:
        """Create the queue.

        ``max_workers`` must be an int >= 2. Concurrency 1 is not an
        inline mode: callers that offer a kill switch bypass the
        queue entirely at 1.
        """
        if type(max_workers) is not int or max_workers < 2:
            raise ValueError(f"max_workers must be an int >= 2, got {max_workers!r}")
        self.max_workers = max_workers
        self._lock = threading.RLock()
        self._closed = False
        self._futures: dict[_Key, Future[_Value]] = {}
        self._retained: set[_Key] = set()
        self._pool = _DaemonPool(max_workers)

    def submit(self, key: _Key, fn: Callable[[], _Value], *, retain: bool = False) -> None:
        """Schedule ``fn`` under ``key``; a repeat submit is a no-op.

        ``retain=True`` keeps the result cached after ``get()`` (for
        cross-table keys); failures are never retained.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("PrefetchQueue is closed")
            if key in self._futures:
                return
            self._futures[key] = self._pool.submit(fn)
            if retain:
                self._retained.add(key)

    def contains(self, key: _Key) -> bool:
        """True when ``key`` is currently stored (pending, running, or retained-done)."""
        with self._lock:
            return key in self._futures

    def get(self, key: _Key) -> _Value:
        """Result for ``key``, or the worker's exception at this point.

        Exactly ``take``, except that a key the queue does not hold
        raises ``KeyError`` instead of returning ``PREFETCH_MISS``.
        """
        result = self.take(key)
        if isinstance(result, PrefetchMiss):
            raise KeyError(key)
        return result

    def take(self, key: _Key) -> _Value | PrefetchMiss:
        """Result for ``key`` if the queue holds it, else ``PREFETCH_MISS``.

        One atomic check-and-consume: a caller never asks
        ``contains`` and then ``get``s, because a concurrent consumer
        can take the entry in between and turn a miss into a
        ``KeyError``. Consumes the entry unless it was submitted with
        ``retain=True``. A failed entry is evicted, then its
        exception re-raised, so the next consumer retries; a
        worker's ``BaseException`` evicts the same way. An
        interrupt while the future is still pending cancels it
        first, so the read never outlives its consumer: a
        running future cannot be cancelled and its result is
        dropped. A key that was never submitted (or was already
        consumed, discarded, or closed) is a miss. Waits in timed
        slices, so a pending interrupt is raised promptly even if
        the signal was delivered to another thread.
        """
        with self._lock:
            future = self._futures.get(key)
            if future is None:
                return PREFETCH_MISS
            retained = key in self._retained
            if not retained:
                # Pop before waiting: a concurrent take() for the same
                # key misses instead of receiving a second delivery.
                del self._futures[key]
        # Wait outside the lock so other threads can submit, consume,
        # and discard while this call blocks on its worker.
        # In short timed slices: an untimed wait never wakes for a
        # SIGINT that landed on another thread, so the consumer would
        # sit until the worker finishes. Each slice expiry returns to
        # this thread, where a pending interrupt is raised promptly.
        try:
            while True:
                try:
                    return future.result(timeout=_RESULT_SLICE_SECONDS)
                except TimeoutError:
                    # Slice expired, or the worker itself raised
                    # TimeoutError. Only the slice case retries; a done
                    # future's own result (value or worker exception)
                    # returns now.
                    if future.done():
                        return future.result()
                    continue
        except BaseException:
            # Never retain failures, retained or not: the next
            # consumer misses and re-executes, exactly as serial does.
            # A done future holds the worker's outcome (any
            # BaseException), which evicts exactly as an Exception
            # always did. Otherwise the consumer was interrupted
            # mid-wait: cancel the pending future first, so close()
            # cannot orphan it into a run after close. A running
            # future cannot be cancelled; it finishes in the
            # background and its result is dropped.
            if not future.done():
                future.cancel()
            with self._lock:
                if self._futures.get(key) is future:
                    del self._futures[key]
                    # Only the consumer that owns the current entry
                    # clears its retain flag: the key may have been
                    # resubmitted (retained) under a new future since.
                    self._retained.discard(key)
            raise

    def discard(self, keys: Iterable[_Key]) -> None:
        """Cancel pending work for ``keys`` and drop them.

        Running work for a discarded key finishes in the background
        and its result is dropped; resubmitting the key starts fresh.
        """
        with self._lock:
            for key in keys:
                future = self._futures.pop(key, None)
                self._retained.discard(key)
                if future is not None:
                    future.cancel()

    def close(self, *, wait: bool = True, timeout: float | None = None) -> None:
        """Cancel pending work, clear the store, optionally drain running work.

        Idempotent. A worker's exception never surfaces here: only
        ``get`` raises it, at the consumption point. With ``wait``
        and no ``timeout``, drains until every running worker
        finishes; with a ``timeout``, returns after that many seconds
        with any still-running work orphaned (daemon threads: it
        dies with the process, its result dropped). Use
        ``wait=False`` on paths that must not block, e.g. interrupts
        after cancelling the running work server-side.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            futures = list(self._futures.values())
            self._futures.clear()
            self._retained.clear()
        for future in futures:
            future.cancel()
        self._pool.shutdown(wait=wait, timeout=timeout)

    def __len__(self) -> int:
        """Stored keys (pending, running, or retained-done)."""
        with self._lock:
            return len(self._futures)

    def __enter__(self) -> PrefetchQueue[_Key, _Value]:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _SingleFlightEntry(Generic[_Value]):
    """One in-flight fetch: the outcome plus the wake-up event."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self.succeeded = False


class SingleFlightError(RuntimeError):
    """A single-flight fetch ended without publishing a result."""


class SingleFlight(Generic[_Key, _Value]):
    """Share one in-flight fetch per key across concurrent callers.

    The first caller for a key runs ``fn``; concurrent callers for
    the same key wait and share its result, or its error, so a
    cache miss under contention issues one fetch instead of one
    per caller. The lock guards only the in-flight table, never
    the fetch: fetches for different keys run in parallel, and a
    slow fetch never blocks an unrelated key. A failed fetch is
    not retained: once it settles, the next caller fetches fresh,
    exactly as a serial caller would retry. A leader that ends
    without publishing a result (interrupted) leaves waiters with
    a clear error, never an unfinished result: waiters check an
    explicit success flag, not the absence of an error.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[_Key, _SingleFlightEntry[_Value]] = {}

    def run(self, key: _Key, fn: Callable[[], _Value]) -> _Value:
        """Run ``fn`` once per key, sharing the outcome with waiters."""
        # One try/finally covers registration through publish, so an
        # interrupt at any point in that window still wakes the
        # waiters and frees the key. The leader flag is set before
        # registration: an interrupt after it publishes (finally),
        # and an interrupt before it leaves nothing registered.
        entry: _SingleFlightEntry[_Value] | None = None
        leader = False
        try:
            with self._lock:
                entry = self._inflight.get(key)
                if entry is None:
                    entry = _SingleFlightEntry[_Value]()
                    leader = True
                    self._inflight[key] = entry
            if not leader:
                entry.event.wait()
                error = entry.error
                if error is not None:
                    raise error
                # The flag is the guard, not the absent error: a leader
                # that ends without publishing (interrupted, so its
                # exception escapes the Exception handler below) must
                # never leave a waiter reading the unset result.
                if not entry.succeeded:
                    raise SingleFlightError(
                        "single-flight leader ended without a result; the fetch did not complete"
                    )
                return cast(_Value, entry.result)
            try:
                result = fn()
            except Exception as exc:
                entry.error = exc
                raise
            else:
                entry.result = result
                entry.succeeded = True
                return result
        finally:
            # Interrupt-safe publish: removal still precedes the wake,
            # so a caller arriving after removal starts fresh, never
            # joins a settled entry, and waiters never see a set event
            # with an unpublished outcome. An interrupt landing in the
            # locked removal still wakes the waiters (inner finally)
            # and frees the key (identity-checked fallback: remove
            # only if the entry is still this leader's, so a new
            # entry from another caller survives and is not fetched
            # twice), and still propagates (re-raised) instead of
            # being swallowed.
            if leader and entry is not None:
                try:
                    with self._lock:
                        if self._inflight.get(key) is entry:
                            del self._inflight[key]
                except BaseException:
                    if self._inflight.get(key) is entry:
                        del self._inflight[key]
                    raise
                finally:
                    entry.event.set()

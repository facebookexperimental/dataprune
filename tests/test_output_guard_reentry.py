# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A stdout wrapper that forwards to the installed guard must not recurse.

A plugin may wrap ``sys.stdout`` in a tee that forwards to the stream
it replaced, which is the installed guard. The guard follows the
swap, so without re-entry tracking the two call each other until
``RecursionError``. A wrapper holding the guard's bound ``write``
or ``flush`` is detected before the first write; a wrapper holding
only the guard object, or holding it in a closure, falls back to
the re-entry pin.
"""

from __future__ import annotations

import io
import sys
import threading

import click

from dataprune.cli.output import (
    _GuardedStream,
    console,
    install_output_guard,
)


class _Tee:
    """A plugin-style tee: forwards to the wrapped stream, copies to a list."""

    def __init__(self, wrapped, second: list[str]) -> None:
        self.wrapped = wrapped
        self.second = second

    def write(self, text: str) -> int:
        self.second.append(text)
        return self.wrapped.write(text)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self.wrapped.flush()


class _BufferWrapper:
    """A wrapper whose ``.buffer`` forwards to the guard's buffer."""

    def __init__(self, guard: _GuardedStream) -> None:
        self._guard = guard

    @property
    def buffer(self):
        return self._guard.buffer

    def write(self, text: str) -> int:
        return self._guard.write(text)

    def flush(self) -> None:
        self._guard.flush()


class _WriteMethodWrapper:
    """Holds the guard's bound write method as an attribute, plus its own sink."""

    def __init__(self, guard, second: list[str]) -> None:
        self.back = guard.write
        self.second = second

    def write(self, text: str) -> int:
        self.second.append(text)
        return self.back(text)

    def flush(self) -> None:
        pass


class _BoundTee:
    """Holds the guard's bound write and flush: forwarding is visible up front."""

    def __init__(self, guard, second: list[str]) -> None:
        self.back_write = guard.write
        self.back_flush = guard.flush
        self.second = second

    def write(self, text: str) -> int:
        self.second.append(text)
        return self.back_write(text)

    def flush(self) -> None:
        self.back_flush()


class _BufferWriteWrapper:
    """Holds the buffer view's bound write: forwarding is visible up front."""

    def __init__(self, guard, second: list[str]) -> None:
        self.back = guard.buffer.write
        self.second = second

    def write(self, text: str) -> int:
        self.second.append(text)
        return self.back(text.encode("utf-8"))

    def flush(self) -> None:
        pass


class _Silencer:
    """Keeps the guarded stream only to restore it; swallows writes meanwhile."""

    def __init__(self, saved) -> None:
        self.saved = saved
        self.swallowed: list[str] = []

    def write(self, text: str) -> int:
        self.swallowed.append(text)
        return len(text)

    def flush(self) -> None:
        pass


class _ClosureWrapper:
    """Holds the guard only in a closure: the up-front check cannot see it."""

    def __init__(self, guard, second: list[str]) -> None:
        def write(text: str) -> int:
            second.append(text)
            return guard.write(text)

        def flush() -> None:
            guard.flush()

        self.write = write
        self.flush = flush


class _PoisonedAttr:
    """An attribute whose introspection raises, like a lazy proxy."""

    def __getattr__(self, name: str):
        raise RuntimeError("lazy proxy not initialized")


class _PoisonedStream(io.StringIO):
    """A replacement stream holding a poisoned value in its __dict__."""

    def __init__(self) -> None:
        super().__init__()
        self.lazy = _PoisonedAttr()


class _SlowStream(io.StringIO):
    """A followed stream whose first write blocks until released."""

    def __init__(self) -> None:
        super().__init__()
        self.writes: list[str] = []
        self.entered = threading.Event()
        self.release = threading.Event()

    def write(self, text: str) -> int:
        self.writes.append(text)
        super().write(text)
        if not self.entered.is_set():
            self.entered.set()
            self.release.wait(timeout=60)
        return len(text)


def _install_tee_over_guard(monkeypatch, wrapper=_Tee):
    """Install the guard over a string sink and wrap it.

    Called in the test body: call-phase capture starts after
    fixture setup and would replace a fixture-installed swap.
    """
    real = io.StringIO()
    monkeypatch.setattr(sys, "stdout", real)
    install_output_guard()
    guard = sys.stdout
    assert isinstance(guard, _GuardedStream)
    second: list[str] = []
    monkeypatch.setattr(sys, "stdout", wrapper(guard, second))
    return real, guard, second


def test_print_through_tee_over_guard_writes_once(monkeypatch):
    real, _guard, _second = _install_tee_over_guard(monkeypatch)
    print("hello through a plugin tee")
    sys.stdout.flush()
    assert real.getvalue() == "hello through a plugin tee\n"


def test_click_echo_through_tee_over_guard_writes_once(monkeypatch):
    real, _guard, _second = _install_tee_over_guard(monkeypatch)
    click.echo("hello through click")
    sys.stdout.flush()
    assert real.getvalue() == "hello through click\n"


def test_rich_console_line_through_tee_over_guard_writes_once(monkeypatch):
    real, _guard, _second = _install_tee_over_guard(monkeypatch)
    console.print("hello through rich")
    assert real.getvalue() == "hello through rich\n"


def test_tee_second_sink_sees_each_write_once(monkeypatch):
    real, _guard, second = _install_tee_over_guard(monkeypatch, _BoundTee)
    sys.stdout.write("first\n")
    sys.stdout.write("second \x1b[2K\n")
    sys.stdout.flush()
    assert second == ["first\n", "second \x1b[2K\n"]
    assert real.getvalue() == "first\nsecond \\u001b[2K\n"


def test_tee_holding_guard_object_falls_back_to_reentry_pin(monkeypatch):
    """A tee holding only the guard object falls back to the re-entry pin.

    Known residual: the tee's own sink can see the first write
    twice, since the first write reaches the tee before the
    callback pins it.
    """
    real, _guard, _second = _install_tee_over_guard(monkeypatch)
    sys.stdout.write("first\n")
    sys.stdout.write("second \x1b[2K\n")
    sys.stdout.flush()
    assert real.getvalue() == "first\nsecond \\u001b[2K\n"


def test_silencer_holding_guard_still_swallows_captured_writes(monkeypatch):
    real = io.StringIO()
    monkeypatch.setattr(sys, "stdout", real)
    install_output_guard()
    guard = sys.stdout
    assert isinstance(guard, _GuardedStream)
    silencer = _Silencer(guard)
    monkeypatch.setattr(sys, "stdout", silencer)
    guard.write("write to a captured guard while silenced\n")
    guard.flush()
    assert silencer.swallowed == ["write to a captured guard while silenced\n"]
    assert real.getvalue() == ""


def test_wrapper_holding_guard_write_method_is_pinned_first(monkeypatch):
    real, _guard, second = _install_tee_over_guard(monkeypatch, _WriteMethodWrapper)
    sys.stdout.write("one\n")
    sys.stdout.write("two\n")
    sys.stdout.flush()
    assert second == ["one\n", "two\n"]
    assert real.getvalue() == "one\ntwo\n"


def test_indirect_wrapper_falls_back_to_reentry_pin(monkeypatch):
    """A closure-held guard falls back to the re-entry pin: no recursion.

    Like a wrapper holding only the guard object, a closure-held
    guard is invisible to the up-front check. Known residual: the
    wrapper's own sink may see the first write twice, since the
    first write reaches the wrapper before the callback pins it.
    """
    real, _guard, _second = _install_tee_over_guard(monkeypatch, _ClosureWrapper)
    sys.stdout.write("first\n")
    sys.stdout.write("second\n")
    sys.stdout.flush()
    assert real.getvalue() == "first\nsecond\n"


def test_wrapper_holding_buffer_write_is_pinned_first(monkeypatch):
    raw = io.BytesIO()
    real = io.TextIOWrapper(raw, encoding="utf-8")
    guard = _GuardedStream("stdout", real, follow=True)
    second: list[str] = []
    monkeypatch.setattr(sys, "stdout", _BufferWriteWrapper(guard, second))
    sys.stdout.write("one\n")
    sys.stdout.write("two\n")
    sys.stdout.flush()
    real.flush()
    assert second == ["one\n", "two\n"]
    assert raw.getvalue() == b"one\ntwo\n"


def test_reference_check_failure_counts_as_no_reference(monkeypatch):
    real = io.StringIO()
    guard = _GuardedStream("stdout", real, follow=True)
    followed = _PoisonedStream()
    monkeypatch.setattr(sys, "stdout", followed)
    guard.write("still here\n")
    guard.flush()
    assert followed.getvalue() == "still here\n"
    assert real.getvalue() == ""


def test_buffer_forwarding_wrapper_does_not_recurse(monkeypatch):
    raw = io.BytesIO()
    real = io.TextIOWrapper(raw, encoding="utf-8")
    guard = _GuardedStream("stdout", real, follow=True)
    monkeypatch.setattr(sys, "stdout", _BufferWrapper(guard))
    sys.stdout.buffer.write(b"hello bytes\n")
    sys.stdout.buffer.flush()
    real.flush()
    assert raw.getvalue() == b"hello bytes\n"


def test_write_from_another_thread_is_not_reentry(monkeypatch):
    original = io.StringIO()
    guard = _GuardedStream("stdout", original, follow=True)
    followed = _SlowStream()
    monkeypatch.setattr(sys, "stdout", followed)
    first = threading.Thread(target=guard.write, args=("aaa",))
    first.start()
    assert followed.entered.wait(timeout=60)
    second = threading.Thread(target=guard.write, args=("bbb",))
    second.start()
    second.join(timeout=60)
    assert not second.is_alive()
    assert followed.writes == ["aaa", "bbb"]
    assert original.getvalue() == ""
    followed.release.set()
    first.join(timeout=60)
    assert not first.is_alive()
    assert followed.getvalue() == "aaabbb"
    assert original.getvalue() == ""


def test_following_resumes_once_wrapper_removed(monkeypatch):
    real = io.StringIO()
    monkeypatch.setattr(sys, "stdout", real)
    install_output_guard()
    guard = sys.stdout
    assert isinstance(guard, _GuardedStream)
    monkeypatch.setattr(sys, "stdout", _Tee(guard, []))
    sys.stdout.write("pinned\n")
    runner_stream = io.StringIO()
    monkeypatch.setattr(sys, "stdout", runner_stream)
    guard.write("followed again\n")
    guard.flush()
    assert runner_stream.getvalue() == "followed again\n"
    assert real.getvalue() == "pinned\n"

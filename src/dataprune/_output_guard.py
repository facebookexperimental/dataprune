# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The output guard: terminal-active and hidden characters never reach a stream raw.

Owns no imports from ``dataprune.cli``: the entry point installs it
before ``dataprune.cli.app`` is imported, so import-time code is
covered too. The command layer re-exports it through
``dataprune.cli.output``.
"""

from __future__ import annotations

import codecs
import contextlib
import io
import os
import re
import stat
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from typing import IO, Any, TypeVar

from dataprune.core.text import (
    _HIDDEN,
    _escape_code_point,
    _flag_sequence_end,
    _is_flag_tag,
    _is_refuse_code_point,
)

_SAFE_ASCII_RE = re.compile(r"^[\x20-\x7e\n\t]*$")


def _escape_chunk(text: str, *, final: bool = False) -> tuple[str, str]:
    """Escape one chunk for a guarded stream, keeping a split tail pending.

    Line breaks and tabs pass through; a CRLF passes through, and a
    bare carriage return escapes. A registry subdivision flag
    passes unchanged; anything else terminal-active or hidden
    escapes visibly. When ``final`` is False, a trailing carriage
    return or flag-sequence prefix is held as the pending tail for
    the next chunk instead of being escaped mid-sequence.

    Returns (escaped text, pending tail).
    """
    if _SAFE_ASCII_RE.match(text):
        return text, ""
    out: list[str] = []
    index = 0
    end = len(text)
    while index < end:
        ch = text[index]
        if ch == "\r":
            if index == end - 1 and not final:
                return "".join(out), "\r"
            if index + 1 < end and text[index + 1] == "\n":
                out.append("\r\n")
                index += 2
                continue
            out.append("\\r")
            index += 1
            continue
        if ch in ("\n", "\t"):
            out.append(ch)
            index += 1
            continue
        flag_end = _flag_sequence_end(text, index)
        if flag_end is not None:
            out.append(text[index:flag_end])
            index = flag_end
            continue
        if (
            not final
            and ord(ch) == 0x1F3F4
            # A flag prefix at the chunk end: hold it whole until
            # the next chunk decides whether a cancel tag follows.
            # Only a prefix that could still become a registry flag
            # holds: flag tags only, at most five of them.
            and all(_is_flag_tag(ord(c)) for c in text[index + 1 :])
            and sum(1 for c in text[index + 1 :] if _is_flag_tag(ord(c))) <= 5
        ):
            return "".join(out), text[index:]
        code_point = ord(ch)
        if _is_refuse_code_point(code_point) or code_point in _HIDDEN:
            out.append(_escape_code_point(code_point))
        else:
            out.append(ch)
        index += 1
    return "".join(out), ""


class _WriteState(threading.local):
    """Per-thread write depth for one guard: callbacks nest, threads do not."""

    value: int

    def __init__(self) -> None:
        self.value = 0


class _Payload:
    """One validated window's payload and how far a wrapper has used it."""

    __slots__ = ("closed", "remaining", "started")

    def __init__(self, data: bytes) -> None:
        self.remaining = bytearray(data)
        self.started = False
        self.closed = False


class _RawState(threading.local):
    """Per-thread validated payloads: what a wrapper may forward back raw."""

    payloads: list[_Payload]

    def __init__(self) -> None:
        self.payloads = []


_raw_state = _RawState()


@contextlib.contextmanager
def raw_writes(payload: str | bytes) -> Iterator[None]:
    """Mark ``payload`` as validated while the enclosed writes run.

    Exact lines and Rich output run inside here with the bytes
    they are about to write. A write that reaches the guard while
    a payload is open means a wrapper forwarded it back: only the
    bytes that continue the payload, in order and without a gap,
    pass to the original stream unescaped. Everything else the
    wrapper adds (text it buffered earlier, reordered or altered
    bytes) is escaped as usual, in its place. Once the payload
    has started passing, the first other byte ends raw passage
    for the window, so nothing can be spliced between two raw
    pieces; and a raw piece never ends inside an escape sequence.
    Nestable; per thread.
    """
    data = payload if isinstance(payload, bytes) else payload.encode("utf-8", "surrogatepass")
    _raw_state.payloads.append(_Payload(data))
    try:
        yield
    finally:
        _raw_state.payloads.pop()


def _raw_active() -> bool:
    """Whether a validated payload window is open on this thread."""
    return bool(_raw_state.payloads)


def _find_continuation(chunk: bytes, expected: bytes) -> tuple[int, int]:
    """Earliest ``(start, length)`` where the chunk continues ``expected``.

    Either the whole of ``expected`` appears at ``start``, or the
    chunk from ``start`` to its end is a prefix of ``expected``
    (the rest may follow in a later write). ``(len(chunk), 0)``
    when neither occurs.
    """
    if not expected:
        return len(chunk), 0
    whole = chunk.find(expected)
    if whole != -1:
        return whole, len(expected)
    for start in range(max(0, len(chunk) - len(expected) + 1), len(chunk)):
        if expected.startswith(chunk[start:]):
            return start, len(chunk) - start
    return len(chunk), 0


_STRING_SEQUENCES = frozenset(b"]PX^_")


def _unfinished_sequence_start(data: bytes) -> int | None:
    """Offset of an escape sequence left unfinished at the end of ``data``.

    A raw piece cut there could be finished by whatever bytes
    come next. Scans from the start: CSI ends at its final byte,
    a string sequence (OSC, DCS, SOS, PM, APC) at BEL or ST,
    any other escape at its final byte. ``None`` when the data
    ends outside a sequence.
    """
    state = "ground"
    begun = 0
    for index, byte in enumerate(data):
        if state == "ground":
            if byte == 0x1B:
                state, begun = "escape", index
        elif state == "escape":
            if byte == ord("["):
                state = "csi"
            elif byte in _STRING_SEQUENCES:
                state = "string"
            elif 0x20 <= byte <= 0x2F:
                state = "intermediate"
            elif byte == 0x1B:
                begun = index
            else:
                state = "ground"
        elif state in ("csi", "intermediate"):
            final = range(0x40, 0x7F) if state == "csi" else range(0x30, 0x7F)
            if byte == 0x1B:
                state, begun = "escape", index
            elif byte in final:
                state = "ground"
        elif state == "string":
            if byte == 0x07:
                state = "ground"
            elif byte == 0x1B:
                state = "string-escape"
        elif state == "string-escape":
            state = "ground" if byte == ord("\\") else "string"
    return None if state == "ground" else begun


def _validated_runs(chunk: bytes) -> list[tuple[bool, bytes]]:
    """Split a forwarded chunk into validated and other runs, in order.

    The open payload is consumed as it matches, so a byte passes
    as validated at most once, in the payload's order, and the
    validated bytes form one unbroken prefix of the payload: once
    passage has started, the first other byte closes the window.
    A piece that would end inside an escape sequence passes only
    up to that sequence, and the window closes there.
    """
    payload = _raw_state.payloads[-1]
    runs: list[tuple[bool, bytes]] = []
    rest = chunk
    while rest:
        if payload.closed or not payload.remaining:
            runs.append((False, rest))
            break
        expected = bytes(payload.remaining)
        start, length = _find_continuation(rest, expected)
        if length == 0 or (start and payload.started):
            # Nothing continues the payload here, or other bytes
            # sit between two raw pieces: raw passage ends.
            payload.closed = payload.started or payload.closed
            runs.append((False, rest))
            break
        if start:
            runs.append((False, rest[:start]))
        piece = rest[start : start + length]
        if length < len(expected):
            cut = _unfinished_sequence_start(piece)
            if cut is not None:
                # The piece stops inside an escape sequence: pass
                # what precedes it, escape the rest, and close.
                if cut:
                    runs.append((True, piece[:cut]))
                runs.append((False, rest[start + cut :]))
                payload.closed = True
                break
        runs.append((True, piece))
        payload.started = True
        del payload.remaining[:length]
        rest = rest[start + length :]
    return runs


def _write_inner_tolerant(inner: Any, text: str) -> None:
    """Write text to the inner stream, surviving a misconfigured encoding.

    A stream opened ASCII-strict (``PYTHONIOENCODING=ascii``) raises
    ``UnicodeEncodeError`` on non-ASCII text. The wrapper encodes
    before it writes anything, so on failure nothing was duplicated:
    flush, then write UTF-8 bytes to its buffer, or
    backslash-escaped text when there is no buffer.
    """
    try:
        inner.write(text)
    except UnicodeEncodeError:
        inner.flush()
        buffer = getattr(inner, "buffer", None)
        if buffer is not None:
            buffer.write(text.encode("utf-8"))
        else:
            enc = getattr(inner, "encoding", None) or "ascii"
            inner.write(text.encode(enc, "backslashreplace").decode(enc))
        inner.flush()


def _silence_broken_stream(stream: IO, *, force: bool = False) -> None:
    """Point a broken stream's fd at devnull, best-effort."""
    try:
        fd = stream.fileno()
        if not force and not stat.S_ISFIFO(os.fstat(fd).st_mode):
            return
        devnull = os.open(os.devnull, os.O_WRONLY)
    except (AttributeError, OSError, ValueError):
        return
    try:
        os.dup2(devnull, fd)
    except OSError:
        pass
    finally:
        os.close(devnull)


class _CutState(threading.local):
    """Per-thread best-effort depth and first latched cut per stream."""

    depth: int
    stdout_error: OSError | None
    stderr_error: OSError | None

    def __init__(self) -> None:
        self.depth = 0
        self.stdout_error = None
        self.stderr_error = None


_cut_state = _CutState()

_T = TypeVar("_T")


@contextlib.contextmanager
def best_effort_stdout() -> Iterator[None]:
    """Treat the standard streams as best-effort sinks while active.

    Nestable. While active, an ``OSError`` from a standard
    stream's own write or flush latches once per stream, the fd
    is silenced best-effort when it is really fd 1 or 2, and
    every later write to that stream in the context is dropped
    and reports success. Outside the context nothing changes:
    every error propagates exactly as today.
    """
    _cut_state.depth += 1
    try:
        yield
    finally:
        _cut_state.depth -= 1
        if _cut_state.depth == 0:
            _cut_state.stdout_error = None
            _cut_state.stderr_error = None


def stdout_cut_error() -> OSError | None:
    """First stdout error latched by the active best-effort context, if any."""
    return _cut_state.stdout_error


def stderr_cut_error() -> OSError | None:
    """First stderr error latched by the active best-effort context, if any."""
    return _cut_state.stderr_error


def reset_stdout_cut() -> None:
    """Clear latched cuts so the next failure latches again.

    The CLI group callback calls this per invocation, so
    in-process runs never leak a cut into the next one.
    """
    _cut_state.stdout_error = None
    _cut_state.stderr_error = None


def _best_effort_write(action: Callable[[], _T], dropped: _T, *, stream: str) -> _T:
    """Run a standard-stream write or flush, latching ``OSError`` while active.

    Outside the context the action runs as-is and every error
    propagates. Inside, the first ``OSError`` latches for that
    stream, and when the stream is really fd 1 or 2 it is
    silenced best-effort so later writes and the shutdown flush
    succeed; the call reports the dropped value, and later calls
    drop without running, even for streams with no fd. The two
    streams latch independently. Only ``OSError`` latches:
    ``ValueError`` and anything else propagate.
    """
    state = _cut_state
    if state.depth == 0:
        return action()
    if stream == "stdout":
        if state.stdout_error is not None:
            return dropped
        target, want = sys.stdout, 1
    else:
        if state.stderr_error is not None:
            return dropped
        target, want = sys.stderr, 2
    try:
        return action()
    except OSError as exc:
        if stream == "stdout":
            if state.stdout_error is None:
                state.stdout_error = exc
        elif state.stderr_error is None:
            state.stderr_error = exc
        try:
            fd = target.fileno()
        except (AttributeError, OSError, ValueError):
            fd = None
        if fd == want:
            _silence_broken_stream(target, force=True)
        return dropped


class _ClosedStreamSink:
    """Sink under the guard for a stream closed at process start.

    With fd 1 or 2 closed, the interpreter leaves the stream as
    None, and writers that resolve it (older click versions,
    usage-error printing, logging, warnings) write to None and
    raise. The guard stands over this sink instead, so every
    writer drops its output the same way.
    """

    encoding = "utf-8"
    errors = "backslashreplace"
    closed = True

    def write(self, text: str | bytes) -> int:
        return len(text)

    def writelines(self, lines: Iterable[str | bytes]) -> None:
        for _line in lines:
            pass

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        raise io.UnsupportedOperation("closed stream has no file descriptor")

    @property
    def buffer(self) -> _ClosedStreamSink:
        return self

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def close(self) -> None:
        return None


class _GuardedBuffer:
    """Binary view of a guarded stream: bytes filter through the escape."""

    def __init__(self, guard: _GuardedStream) -> None:
        self._guard = guard
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="surrogateescape")
        self._pending = ""

    def _raw(self):
        inner = self._guard.inner
        buffer = getattr(inner, "buffer", None)
        return buffer if buffer is not None else inner

    def write(self, data) -> int:
        raw = bytes(data)

        def _write() -> int:
            if _raw_active():
                return self._write_raw(raw)
            with self._guard._entry() as reentrant:
                if reentrant:
                    return self._write_reentrant(raw)
                return self._write_outer(raw)

        return _best_effort_write(_write, len(raw), stream=self._guard._which)

    def _write_outer(self, raw: bytes) -> int:
        text = self._decoder.decode(raw)
        escaped, self._pending = _escape_chunk(self._pending + text)
        stream = self._raw()
        if stream is None:
            return len(raw)
        if escaped:
            stream.write(escaped.encode("utf-8"))
        return len(raw)

    def _write_reentrant(self, raw: bytes) -> int:
        """Serve a callback from a wrapper: straight to the original's buffer.

        Records the wrapper so later writes skip it, and escapes
        statelessly, leaving the outer call's decoder and pending
        tail alone.
        """
        guard = self._guard
        guard._pin_current()
        text = raw.decode("utf-8", errors="surrogateescape")
        escaped, _tail = _escape_chunk(text, final=True)
        target = guard._unwrapped_original()
        if target is None:
            return len(raw)
        stream = getattr(target, "buffer", None)
        if stream is None:
            stream = target
        if escaped:
            stream.write(escaped.encode("utf-8"))
        return len(raw)

    def _write_raw(self, raw: bytes) -> int:
        """Serve bytes a wrapper forwarded inside a validated window.

        Only the bytes that continue the open payload pass to the
        original unescaped; anything else the wrapper adds is
        escaped statelessly, in its place. Pins the wrapper; the
        decoder and pending tail are untouched (the caller
        flushed first).
        """
        guard = self._guard
        guard._pin_current()
        target = guard._unwrapped_original()
        if target is None:
            return len(raw)
        stream = getattr(target, "buffer", None)
        if stream is None:
            stream = target
        for validated, run in _validated_runs(raw):
            if validated:
                out = run
            else:
                text = run.decode("utf-8", errors="surrogateescape")
                escaped, _tail = _escape_chunk(text, final=True)
                out = escaped.encode("utf-8")
            if out:
                stream.write(out)
        return len(raw)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        def _flush() -> None:
            if _raw_active():
                self._flush_reentrant()
                return
            with self._guard._entry() as reentrant:
                if reentrant:
                    self._flush_reentrant()
                else:
                    self._flush_outer()

        _best_effort_write(_flush, None, stream=self._guard._which)

    def _flush_outer(self) -> None:
        escaped, self._pending = _escape_chunk(self._pending, final=True)
        stream = self._raw()
        if stream is None:
            return
        if escaped:
            stream.write(escaped.encode("utf-8"))
        stream.flush()

    def _flush_reentrant(self) -> None:
        """Serve a callback flush from a wrapper: flush the original's buffer."""
        guard = self._guard
        guard._pin_current()
        target = guard._unwrapped_original()
        if target is None:
            return
        stream = getattr(target, "buffer", None)
        if stream is None:
            stream = target
        stream.flush()

    def _raw_original(self):
        """The original stream's buffer when present, else the original itself."""
        target = self._guard._unwrapped_original()
        buffer = getattr(target, "buffer", None)
        return buffer if buffer is not None else target

    def isatty(self) -> bool:
        try:
            with self._guard._entry() as reentrant:
                if reentrant:
                    self._guard._pin_current()
                    return bool(self._raw_original().isatty())
                return bool(self._raw().isatty())
        except (AttributeError, OSError, ValueError):
            return False

    def fileno(self):
        with self._guard._entry() as reentrant:
            if reentrant:
                self._guard._pin_current()
                return self._raw_original().fileno()
            return self._raw().fileno()

    @property
    def encoding(self) -> str:
        return "utf-8"

    @property
    def errors(self) -> str:
        return "surrogateescape"

    def close(self) -> None:
        self.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.flush()


class _GuardedStream:
    """Text stream escaping terminal-active and hidden characters on write.

    Wraps ``sys.stdout`` or ``sys.stderr``: every write escapes
    REFUSE and HIDDEN characters, keeping line breaks, tabs and
    CRLF, with no buffering beyond a split-sequence tail. The
    inner stream resolves lazily on every write, so a runner
    that swaps the streams (CliRunner) is followed. Rich writes
    through the inner stream, never through here: its own SGR
    must pass untouched. A wrapper that forwards to the guard
    is served straight from the original stream once detected,
    so the two never recurse.
    """

    def __init__(self, which: str, original: Any, *, follow: bool = False) -> None:
        self._which = which
        self._original = original
        self._follow = follow
        self._pending = ""
        self._buffer: _GuardedBuffer | None = None
        self._state = _WriteState()
        self._pinned_against: Any = None
        self._checked_current: Any = None
        self._checked_refers = False

    @property
    def inner(self) -> Any:
        """The stream under the guard, resolved lazily.

        An installed guard follows stream swaps (a runner
        replacing the streams mid-invocation); a directly
        constructed guard always writes to its given stream.
        A wrapper holding the guard's bound ``write`` or
        ``flush`` is pinned up front, so the first write
        already skips it: a held bound method shows the
        wrapper forwards to the guard. Holding the stream
        itself proves nothing, since a silencer keeps it only
        to restore it later; such a wrapper, and one the check
        cannot see, is pinned on its first callback instead.
        While a pinned wrapper stays installed, the original
        stays pinned and the wrapper is skipped; once it is
        gone, following resumes.
        """
        if not self._follow:
            return self._unwrapped_original()
        current = getattr(sys, self._which)
        if current is self or isinstance(current, _GuardedStream):
            return self._unwrapped_original()
        pinned = self._pinned_against
        if pinned is not None and current is pinned:
            return self._unwrapped_original()
        if self._refers_to_guard(current):
            self._pinned_against = current
            return self._unwrapped_original()
        return current

    def _refers_to_guard(self, current: Any) -> bool:
        """Whether a followed stream forwards to this guard.

        True when any value in the stream's ``__dict__`` is a
        bound ``write`` or ``flush`` method of the guard or its
        buffer view. Holding the stream itself proves nothing:
        a silencer keeps it only to restore it later. Any
        failure during the scan counts as no reference: the
        stream is followed, and the re-entry pin stays as the
        fallback. The check is cached by the stream's identity,
        so repeated writes cost one identity comparison.
        """
        if current is self._checked_current:
            return self._checked_refers
        refers = False
        try:
            values = vars(current).values()
            buffer = self._buffer
            for value in values:
                if getattr(value, "__name__", None) not in ("write", "flush"):
                    continue
                owner = getattr(value, "__self__", None)
                if owner is self or (buffer is not None and owner is buffer):
                    refers = True
                    break
        except Exception:
            refers = False
        self._checked_current = current
        self._checked_refers = refers
        return refers

    def _unwrapped_original(self) -> Any:
        """The given stream with any stacked guards peeled off."""
        inner = self._original
        while isinstance(inner, _GuardedStream):
            inner = inner._original
        return inner

    def _pin_current(self) -> None:
        """Pin the current stream as a wrapper forwarding to this guard."""
        self._pinned_against = getattr(sys, self._which)

    @contextlib.contextmanager
    def _entry(self) -> Iterator[bool]:
        """Track one guarded call; report a callback into an outer call.

        The depth is per thread, shared with the guard's binary
        view: a wrapper calling back nests, while a second
        thread's write starts its own outer call.
        """
        depth = getattr(self._state, "value", 0)
        self._state.value = depth + 1
        try:
            yield depth > 0
        finally:
            self._state.value = depth

    def __getattr__(self, name: str) -> Any:
        """Anything else the wrapped stream offers, from the inner stream.

        Callers read ``.name``, ``.line_buffering`` or ``.mode``, or
        call ``.reconfigure``: raising ``AttributeError`` for those
        would break code running under the guarded CLI. Dunder
        lookups still raise, so introspection stays honest.
        """
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            object.__getattribute__(self, "_state")
        except AttributeError:
            # Not set up yet (a copy or an unpickle in progress):
            # there is no stream to delegate to, and following
            # one would look this lookup up again, recursing.
            raise AttributeError(name) from None
        with self._entry() as reentrant:
            if reentrant:
                self._pin_current()
                inner = self._unwrapped_original()
            else:
                try:
                    inner = object.__getattribute__(self, "inner")
                except AttributeError:
                    raise AttributeError(name) from None
            return getattr(inner, name)

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        if not text:
            return 0

        def _write() -> int:
            if _raw_active():
                return self._write_raw(text)
            with self._entry() as reentrant:
                if reentrant:
                    return self._write_reentrant(text)
                return self._write_outer(text)

        return _best_effort_write(_write, len(text), stream=self._which)

    def _write_outer(self, text: str) -> int:
        inner = self.inner
        if inner is None:
            self._pending = ""
            return len(text)
        escaped, self._pending = _escape_chunk(self._pending + text)
        if escaped:
            _write_inner_tolerant(inner, escaped)
        return len(text)

    def _write_reentrant(self, text: str) -> int:
        """Serve a callback from a wrapper: straight to the original stream.

        Records the wrapper so later writes skip it, and escapes
        statelessly, leaving the outer call's pending tail alone.
        """
        self._pin_current()
        escaped, _tail = _escape_chunk(text, final=True)
        inner = self._unwrapped_original()
        if inner is not None and escaped:
            _write_inner_tolerant(inner, escaped)
        return len(text)

    def _write_raw(self, text: str) -> int:
        """Serve text a wrapper forwarded inside a validated window.

        Only the text that continues the open payload (exact
        lines, Rich output) passes to the original unescaped;
        anything else the wrapper adds is escaped statelessly, in
        its place. Pins the wrapper; the pending tail is
        untouched (the caller flushed first).
        """
        self._pin_current()
        inner = self._unwrapped_original()
        if inner is None:
            return len(text)
        for validated, run in _validated_runs(text.encode("utf-8", "surrogatepass")):
            piece = run.decode("utf-8", "surrogatepass")
            if not validated:
                piece, _tail = _escape_chunk(piece, final=True)
            if piece:
                _write_inner_tolerant(inner, piece)
        return len(text)

    def writelines(self, lines: Iterable[str]) -> None:
        text = "".join(lines)
        if not text:
            return

        def _write() -> None:
            if _raw_active():
                self._write_raw(text)
                return
            with self._entry() as reentrant:
                if reentrant:
                    self._write_reentrant(text)
                else:
                    self._write_outer(text)

        _best_effort_write(_write, None, stream=self._which)

    def flush(self) -> None:
        def _flush() -> None:
            if _raw_active():
                self._flush_reentrant()
                return
            with self._entry() as reentrant:
                if reentrant:
                    self._flush_reentrant()
                else:
                    self._flush_outer()

        _best_effort_write(_flush, None, stream=self._which)

    def _flush_outer(self) -> None:
        inner = self.inner
        if inner is None:
            self._pending = ""
            return
        escaped, self._pending = _escape_chunk(self._pending, final=True)
        if escaped:
            _write_inner_tolerant(inner, escaped)
        inner.flush()

    def _flush_reentrant(self) -> None:
        """Serve a callback flush from a wrapper: flush the original stream."""
        self._pin_current()
        inner = self._unwrapped_original()
        if inner is not None:
            inner.flush()

    def close(self) -> None:
        self.flush()

    def isatty(self) -> bool:
        try:
            with self._entry() as reentrant:
                if reentrant:
                    self._pin_current()
                    return bool(self._unwrapped_original().isatty())
                return bool(self.inner.isatty())
        except (AttributeError, OSError, ValueError):
            return False

    def fileno(self):
        with self._entry() as reentrant:
            if reentrant:
                self._pin_current()
                return self._unwrapped_original().fileno()
            return self.inner.fileno()

    @property
    def encoding(self) -> str:
        with self._entry() as reentrant:
            if reentrant:
                self._pin_current()
                return getattr(self._unwrapped_original(), "encoding", None) or "utf-8"
            return getattr(self.inner, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        with self._entry() as reentrant:
            if reentrant:
                self._pin_current()
                return getattr(self._unwrapped_original(), "errors", None) or "backslashreplace"
            return getattr(self.inner, "errors", None) or "backslashreplace"

    @property
    def buffer(self) -> _GuardedBuffer:
        if self._buffer is None:
            self._buffer = _GuardedBuffer(self)
        return self._buffer

    @property
    def closed(self) -> bool:
        return False

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.flush()


class GuardInstall:
    """Token restoring exactly the streams one install call wrapped.

    Args:
        stdout_guard: Guard the call put on stdout, or None when it
            wrapped nothing.
        stdout_replaced: Stream the call replaced on stdout: None
            when stdout was closed at install, ignored when no
            guard was created.
        stderr_guard: Guard the call put on stderr, or None when it
            wrapped nothing.
        stderr_replaced: Stream the call replaced on stderr: None
            when stderr was closed at install, ignored when no
            guard was created.
    """

    def __init__(
        self,
        stdout_guard: _GuardedStream | None = None,
        stdout_replaced: Any = None,
        stderr_guard: _GuardedStream | None = None,
        stderr_replaced: Any = None,
    ) -> None:
        self._stdout_guard = stdout_guard
        self._stdout_replaced = stdout_replaced
        self._stderr_guard = stderr_guard
        self._stderr_replaced = stderr_replaced
        self._restored = False

    def restore(self) -> None:
        """Flush the created guards and put back the replaced streams.

        Each stream goes back only while it is still this call's
        guard; a stream swapped since is left alone. Idempotent:
        a second call does nothing.
        """
        if self._restored:
            return
        self._restored = True
        for guard in (self._stdout_guard, self._stderr_guard):
            if guard is not None:
                guard.flush()
        if self._stdout_guard is not None:
            _forget_recorded_guard("stdout", self._stdout_guard)
        if self._stderr_guard is not None:
            _forget_recorded_guard("stderr", self._stderr_guard)
        if self._stdout_guard is not None and sys.stdout is self._stdout_guard:
            sys.stdout = self._stdout_replaced
        if self._stderr_guard is not None and sys.stderr is self._stderr_guard:
            sys.stderr = self._stderr_replaced


def install_output_guard() -> GuardInstall:
    """Wrap stdout and stderr in the output guard, idempotently.

    Installed before the CLI parses (the entry point) and in the
    group callback (CliRunner never runs the entry point), so
    every write through ``sys.stdout``/``sys.stderr`` is escaped,
    including logging, warnings and tracebacks, which resolve
    the streams at call time. A stream closed at start is None:
    the guard stands over a sink that drops output, so no writer
    ever meets the None.

    Returns:
        Token restoring exactly the streams this call wrapped.
        A call that wrapped nothing returns a no-op token, so
        callers that want a permanent install can ignore it.
    """
    stdout_guard: _GuardedStream | None = None
    stdout_replaced: Any = None
    stderr_guard: _GuardedStream | None = None
    stderr_replaced: Any = None
    for which in ("stdout", "stderr"):
        current = getattr(sys, which)
        if isinstance(current, _GuardedStream):
            continue
        guard = _GuardedStream(
            which, _ClosedStreamSink() if current is None else current, follow=True
        )
        setattr(sys, which, guard)
        _recorded_guards[which].append(guard)
        if which == "stdout":
            stdout_guard, stdout_replaced = guard, current
        else:
            stderr_guard, stderr_replaced = guard, current
    return GuardInstall(
        stdout_guard=stdout_guard,
        stdout_replaced=stdout_replaced,
        stderr_guard=stderr_guard,
        stderr_replaced=stderr_replaced,
    )


_recorded_guards: dict[str, list[_GuardedStream]] = {"stdout": [], "stderr": []}


def _recorded_guard(which: str) -> _GuardedStream | None:
    """The most recent recorded guard for a stream that is still installed.

    A wrapper over the guard (a plugin tee) hides it from
    ``_installed_guard``; the recorded guard still flushes its
    pending tail first, so ordering holds. Restoring a guard
    pops it, and a permanent install stays at the bottom.
    """
    stack = _recorded_guards.get(which)
    if not stack:
        return None
    return stack[-1]


def _forget_recorded_guard(which: str, guard: _GuardedStream) -> None:
    """Drop a restored guard from the recorded stack, by identity."""
    stack = _recorded_guards.get(which, [])
    _recorded_guards[which] = [known for known in stack if known is not guard]


def _installed_guard() -> _GuardedStream | None:
    """The stdout guard, or None when the guard is not installed."""
    stream = sys.stdout
    return stream if isinstance(stream, _GuardedStream) else None


def _guard_inner() -> Any:
    """The stream under the stdout guard, or stdout itself."""
    guard = _installed_guard()
    return guard.inner if guard is not None else sys.stdout


def exact(lines: list[str]) -> None:
    """Write validated exact lines, bypassing the guard's escape.

    The guard flushes first, so guarded output never lands after
    exact bytes. Lines go to the inner stream as UTF-8 bytes, so
    a non-UTF-8 locale cannot re-encode them and CliRunner
    captures the exact bytes.
    """

    def _write() -> None:
        guard = _installed_guard() or _recorded_guard("stdout")
        if guard is not None:
            guard.flush()
        data = "".join(lines).encode("utf-8")
        with raw_writes(data):
            inner = _guard_inner()
            if inner is None:
                return
            buffer = getattr(inner, "buffer", None)
            if buffer is not None:
                buffer.write(data)
                buffer.flush()
            else:
                inner.write(data.decode("utf-8"))
                inner.flush()

    _best_effort_write(_write, None, stream="stdout")

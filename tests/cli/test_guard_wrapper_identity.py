# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The output guard under a wrapper: accessors, raw writes, ordering."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from outcomes import assert_ok
from store_harness import SqliteStore

from dataprune.cli import app as cli_app
from dataprune.cli.app import cli
from dataprune.cli.output import (
    _GuardedStream,
    _InnerStream,
    _SanitizingConsole,
    exact,
    install_output_guard,
)


class _TeeBase:
    """A plugin tee: holds the guard itself and forwards writes to it."""

    def __init__(self, target):
        self._target = target
        self.log: list[str] = []

    def write(self, text):
        self.log.append(text)
        return self._target.write(text)

    def flush(self):
        return self._target.flush()

    def isatty(self):
        return self._target.isatty()

    @property
    def encoding(self):
        return self._target.encoding

    @property
    def errors(self):
        return self._target.errors


class _ForwardingTee(_TeeBase):
    """A tee forwarding every accessor, including fileno and the buffer."""

    def fileno(self):
        return self._target.fileno()

    def __getattr__(self, name):
        return getattr(self._target, name)


class _CallbackTee(_TeeBase):
    """A tee installed during the group callback, without an fd of its own.

    Log-only wrappers often implement no ``fileno``; the guard's
    ``__getattr__`` would otherwise forward it and the usability
    check treats a missing one as usable. Fileno forwarding itself
    is covered by the accessor tests below.
    """

    def __getattr__(self, name):
        if name == "fileno":
            raise AttributeError(name)
        return getattr(self._target, name)


class _ConcreteTee(_TeeBase):
    """A tee with concrete accessors: only writes reach the guard."""

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    @property
    def errors(self):
        return "strict"


def _text_stream() -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(), encoding="utf-8", write_through=True)


def _bytes_of(stream: io.TextIOWrapper) -> bytes:
    stream.flush()
    raw = stream.buffer
    assert isinstance(raw, io.BytesIO)
    return raw.getvalue()


class _InstalledTee:
    """An installed guard with a tee over it, restored on exit.

    Use inline in the test body, never from a fixture: the
    runner re-installs its capture between phases, which would
    clobber the replaced streams before the test runs.
    """

    def __init__(self, monkeypatch, tee_cls=_ForwardingTee):
        self._monkeypatch = monkeypatch
        self._tee_cls = tee_cls
        self.stdout = _text_stream()
        self.stderr = _text_stream()
        self.token = None
        self.guard: _GuardedStream | None = None
        self.tee = None

    def __enter__(self):
        self._monkeypatch.setattr(sys, "stdout", self.stdout)
        self._monkeypatch.setattr(sys, "stderr", self.stderr)
        self.token = install_output_guard()
        self.guard = sys.stdout
        assert isinstance(self.guard, _GuardedStream)
        self.tee = self._tee_cls(self.guard)
        sys.stdout = self.tee
        return self

    def __exit__(self, *exc):
        assert self.token is not None
        self.token.restore()
        return False


def test_wrapper_callback_isatty_comes_from_original(monkeypatch) -> None:
    with _InstalledTee(monkeypatch) as installed:
        assert installed.guard.isatty() is False
        assert installed.guard._pinned_against is installed.tee


def test_wrapper_callback_encoding_comes_from_original(monkeypatch) -> None:
    with _InstalledTee(monkeypatch) as installed:
        assert installed.guard.encoding == "utf-8"
        assert installed.guard._pinned_against is installed.tee


def test_wrapper_callback_errors_comes_from_original(monkeypatch) -> None:
    with _InstalledTee(monkeypatch) as installed:
        assert installed.guard.errors == "strict"
        assert installed.guard._pinned_against is installed.tee


def test_wrapper_callback_fileno_without_fd_raises_original_error(monkeypatch) -> None:
    """The original has no fd, so its own error surfaces, without recursing."""
    with _InstalledTee(monkeypatch) as installed:
        with pytest.raises(io.UnsupportedOperation):
            installed.guard.fileno()
        assert installed.guard._pinned_against is installed.tee


def test_wrapper_callback_fileno_with_fd_returns_fd(monkeypatch, tmp_path: Path) -> None:
    """The original's fd answers, once the tee is pinned by the callback."""
    target = tmp_path / "out.txt"
    with open(target, "w", encoding="utf-8") as original:
        monkeypatch.setattr(sys, "stdout", original)
        monkeypatch.setattr(sys, "stderr", _text_stream())
        token = install_output_guard()
        try:
            guard = sys.stdout
            assert isinstance(guard, _GuardedStream)
            tee = _ForwardingTee(guard)
            sys.stdout = tee
            assert guard.name == str(target)
            assert guard.mode == "w"
            assert guard.fileno() == original.fileno()
            assert guard._pinned_against is tee
        finally:
            token.restore()


def test_wrapper_callback_buffer_accessors_come_from_original(monkeypatch) -> None:
    with _InstalledTee(monkeypatch) as installed:
        with pytest.raises(io.UnsupportedOperation):
            installed.guard.buffer.fileno()
        assert installed.guard.buffer.isatty() is False
        assert installed.guard._pinned_against is installed.tee


def test_wrapper_callback_buffer_accessor_without_original_buffer(monkeypatch) -> None:
    """A buffer view over a buffer-less original answers from the original."""
    original = io.StringIO()
    monkeypatch.setattr(sys, "stdout", original)
    monkeypatch.setattr(sys, "stderr", _text_stream())
    token = install_output_guard()
    try:
        guard = sys.stdout
        assert isinstance(guard, _GuardedStream)
        tee = _ForwardingTee(guard)
        sys.stdout = tee
        assert guard.buffer.isatty() is False
        with pytest.raises(io.UnsupportedOperation):
            guard.buffer.fileno()
        assert guard._pinned_against is tee
    finally:
        token.restore()


def test_wrapper_callback_isatty_failure_answers_false(monkeypatch) -> None:
    """A raising original still answers isatty as False through a wrapper."""

    class _ClosedOriginal:
        def __init__(self):
            self.buffer = io.BytesIO()
            self.buffer.close()

        def write(self, text):
            return len(text)

        def flush(self):
            pass

        def isatty(self):
            raise ValueError("closed")

    monkeypatch.setattr(sys, "stdout", _ClosedOriginal())
    monkeypatch.setattr(sys, "stderr", _text_stream())
    token = install_output_guard()
    try:
        guard = sys.stdout
        assert isinstance(guard, _GuardedStream)
        tee = _ForwardingTee(guard)
        sys.stdout = tee
        assert guard.buffer.isatty() is False
        assert guard.isatty() is False
        assert guard._pinned_against is tee
    finally:
        token.restore()


def test_exact_lines_pass_a_wrapper_unescaped(monkeypatch) -> None:
    """Exact lines reach the original byte-identical, and the tee saw them."""
    lines = ["col \u202e hidden\n", "esc \x1b[2K done\n"]
    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        exact(lines)
        assert _bytes_of(installed.stdout) == "".join(lines).encode("utf-8")
        assert "".join(installed.tee.log) == "".join(lines)


def test_exact_bytes_pass_a_buffer_forwarding_wrapper_unescaped(monkeypatch) -> None:
    """Exact lines stay byte-identical when the tee forwards the buffer view."""
    lines = ["col \u202e hidden\n", "esc \x1b[2K done\n"]
    with _InstalledTee(monkeypatch) as installed:
        exact(lines)
        assert _bytes_of(installed.stdout) == "".join(lines).encode("utf-8")
        before = _bytes_of(installed.stdout)
        exact([""])
        assert _bytes_of(installed.stdout) == before


def test_wrapper_writelines_pass_raw(monkeypatch) -> None:
    """A wrapper forwarding writelines passes validated bytes unescaped."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch) as installed:
        with raw_writes("a\u202eb"):
            installed.tee.writelines(["a\u202e", "b"])
        assert _bytes_of(installed.stdout) == "a\u202eb".encode("utf-8")
        assert installed.guard._pinned_against is installed.tee


def test_coloured_output_passes_a_wrapper_unescaped(monkeypatch) -> None:
    """Styled Rich output keeps its SGR bytes through a wrapper."""
    # Rich turns colour off whenever NO_COLOR is set, even on a
    # forced terminal: clear it so the styled bytes are produced.
    monkeypatch.delenv("NO_COLOR", raising=False)
    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        from rich.text import Text

        console = _SanitizingConsole(
            emoji=False,
            markup=False,
            highlight=False,
            file=_InnerStream(),  # type: ignore[arg-type]
            force_terminal=True,
            color_system="standard",
            width=100,
        )
        console.print(Text("styled", style="red"))
        data = _bytes_of(installed.stdout)
        assert b"\x1b[31m" in data
        assert "\\u001b" not in data.decode("utf-8")
        assert "\x1b[31m" in "".join(installed.tee.log)


def test_exact_after_wrapper_write_flushes_pending_tail_first(monkeypatch) -> None:
    """A split-escape tail lands before exact bytes written under a tee."""
    with _InstalledTee(monkeypatch) as installed:
        installed.tee.write("a\r")
        exact(["X"])
        installed.token.restore()
        assert _bytes_of(installed.stdout) == b"a\\rX"


def test_guarded_print_through_wrapper_stays_escaped(monkeypatch) -> None:
    """Guard: an ordinary print through the tee is still escaped."""
    with _InstalledTee(monkeypatch) as installed:
        print("evil\u202e")
        installed.tee.writelines(["x\u202e\n"])
        installed.guard.flush()
        assert _bytes_of(installed.stdout) == b"evil\\u202e\nx\\u202e\n"
        assert installed.tee.log[0] == "evil\u202e"


def _seed_hidden_column_store(tmp_path: Path) -> Path:
    """A store with one approved column holding a hidden character."""
    store_path = tmp_path / "store.db"
    record = make_run_record(
        ["col\u200bb"],
        table="t",
        adapter="duckdb",
        run_id="run1",
        recorded_at="2026-09-10T00:00:00+00:00",
    )
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "col\u200bb", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "col\u200bb", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def test_emit_ddl_under_callback_tee_prints_exact_bytes(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """End to end: DDL with a hidden-character column stays exact under a tee.

    The tee goes on during the group callback, where plugin
    discovery would install it, over the installed guard.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    store_path = _seed_hidden_column_store(tmp_path)
    register = cli_app._register_discovered_adapters

    def _register_and_tee() -> None:
        register()
        sys.stdout = _CallbackTee(sys.stdout)

    monkeypatch.setattr(cli_app, "_register_discovered_adapters", _register_and_tee)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert_ok(result)
    assert result.stderr == ""
    assert 'DROP COLUMN "col\u200bb"' in result.stdout
    assert 'DROP COLUMN "col\\u200bb"' not in result.stdout


def test_recorded_guards_pop_by_identity_on_restore(monkeypatch) -> None:
    """Restoring out of order pops only the restored install's guard."""
    from dataprune._output_guard import _recorded_guard, _recorded_guards

    first, second = _text_stream(), _text_stream()
    monkeypatch.setattr(sys, "stdout", first)
    monkeypatch.setattr(sys, "stderr", _text_stream())
    first_token = install_output_guard()
    first_guard = sys.stdout
    sys.stdout = second
    second_token = install_output_guard()
    second_guard = sys.stdout
    try:
        assert _recorded_guard("stdout") is second_guard
        first_token.restore()
        assert _recorded_guard("stdout") is second_guard
    finally:
        second_token.restore()
    assert first_guard not in _recorded_guards["stdout"]
    assert second_guard not in _recorded_guards["stdout"]


def test_exact_without_install_writes_to_plain_stdout(monkeypatch) -> None:
    """With no guard recorded, exact and Rich writes go straight through."""
    import dataprune._output_guard as guard_module
    from dataprune._output_guard import _recorded_guard

    monkeypatch.setattr(guard_module, "_recorded_guards", {"stdout": [], "stderr": []})
    original = _text_stream()
    monkeypatch.setattr(sys, "stdout", original)
    assert _recorded_guard("stdout") is None
    exact(["hi\n"])
    _InnerStream().write("yo\n")
    assert _bytes_of(original) == b"hi\nyo\n"


def test_attribute_read_on_a_guard_not_yet_set_up_raises_attribute_error():
    """A guard mid-copy or mid-unpickle has no stream: a read raises, never recurses."""
    from dataprune._output_guard import _GuardedStream

    bare = _GuardedStream.__new__(_GuardedStream)
    with pytest.raises(AttributeError):
        _ = bare.name


_HOSTILE = "evil2\x1b]8;;http://x\x07L\x1b]8;;\x07"


def _escaped(text: str) -> bytes:
    from dataprune._output_guard import _escape_chunk

    return _escape_chunk(text, final=True)[0].encode("utf-8")


class _LineBufferingTee(_ConcreteTee):
    """A tee holding a partial line, forwarding complete lines to the guard in one write.

    Its flush keeps the held partial line, as a line-buffered log
    does, so text printed earlier can ride along with the next
    validated write.
    """

    def __init__(self, target):
        super().__init__(target)
        self._held = ""

    def write(self, text):
        self.log.append(text)
        self._held += text
        cut = self._held.rfind("\n")
        if cut != -1:
            ready, self._held = self._held[: cut + 1], self._held[cut + 1 :]
            self._target.write(ready)
        return len(text)

    def flush(self):
        return self._target.flush()


class _ByteBufferingView:
    """A tee's binary view holding a partial line of bytes."""

    def __init__(self, target):
        self._target = target
        self._held = b""

    def write(self, data):
        self._held += bytes(data)
        cut = self._held.rfind(b"\n")
        if cut != -1:
            ready, self._held = self._held[: cut + 1], self._held[cut + 1 :]
            self._target.write(ready)
        return len(data)

    def flush(self):
        return self._target.flush()


class _ByteBufferingTee(_LineBufferingTee):
    """A line-buffering tee with a binary view over the guard's own buffer."""

    def __init__(self, target):
        super().__init__(target)
        self.buffer = _ByteBufferingView(target.buffer)


def test_buffered_hostile_text_before_rich_output_stays_escaped(monkeypatch) -> None:
    """Text a tee held before a Rich print is escaped; only Rich's own bytes pass raw."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    with _InstalledTee(monkeypatch, _LineBufferingTee) as installed:
        from rich.text import Text

        print(_HOSTILE, end="")
        console = _SanitizingConsole(
            emoji=False,
            markup=False,
            highlight=False,
            file=_InnerStream(),  # type: ignore[arg-type]
            force_terminal=True,
            color_system="standard",
            width=100,
        )
        console.print(Text("ok-line", style="red"))
        data = _bytes_of(installed.stdout)
    assert data.startswith(_escaped(_HOSTILE)), data
    assert data[len(_escaped(_HOSTILE)) :].startswith(b"\x1b[31mok-line"), data
    assert b"\x1b]8" not in data
    assert b"\x07" not in data


def test_buffered_hostile_text_before_exact_lines_stays_escaped(monkeypatch) -> None:
    """Text a tee held before exact lines is escaped; the exact lines pass byte-identical."""
    line = "col \u202e hidden\n"
    with _InstalledTee(monkeypatch, _LineBufferingTee) as installed:
        print(_HOSTILE, end="")
        exact([line])
        data = _bytes_of(installed.stdout)
    assert data == _escaped(_HOSTILE) + line.encode("utf-8")


def test_buffered_hostile_bytes_before_exact_bytes_stay_escaped(monkeypatch) -> None:
    """On the binary path too: held bytes are escaped, the exact bytes pass raw, in order."""
    line = "col \u202e hidden\n"
    with _InstalledTee(monkeypatch, _ByteBufferingTee) as installed:
        installed.tee.buffer.write(_HOSTILE.encode("utf-8"))
        exact([line])
        data = _bytes_of(installed.stdout)
    assert data == _escaped(_HOSTILE) + line.encode("utf-8")


def test_bytes_after_the_validated_payload_are_escaped(monkeypatch) -> None:
    """Once the payload is used up, nothing more passes raw inside the window."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        with raw_writes("ok\n"):
            installed.tee.write("ok\n\x1b[2J")
        data = _bytes_of(installed.stdout)
    assert data == b"ok\n" + _escaped("\x1b[2J")


def test_altered_validated_bytes_are_escaped(monkeypatch) -> None:
    """Bytes that do not continue the payload in order are escaped, never passed raw."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        with raw_writes("\x1b[31mA\n"):
            installed.tee.write("\x1b[31mB\n")
        data = _bytes_of(installed.stdout)
    assert data == _escaped("\x1b[31mB\n")


def test_validated_payload_may_arrive_in_pieces(monkeypatch) -> None:
    """A payload forwarded in several writes passes raw piece by piece, in order."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        with raw_writes("\x1b[31mred\x1b[0m\n"):
            installed.tee.write("\x1b[31mre")
            installed.tee.write("d\x1b[0m\n")
        data = _bytes_of(installed.stdout)
    assert data == b"\x1b[31mred\x1b[0m\n"


def test_flush_inside_a_validated_window_writes_nothing(monkeypatch) -> None:
    """A flush carries no payload: inside a window it writes no bytes."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        with raw_writes("\x1b[2J"):
            installed.guard.flush()
        data = _bytes_of(installed.stdout)
    assert data == b""


def test_bytes_spliced_between_payload_pieces_never_form_a_raw_escape(monkeypatch) -> None:
    """A forwarder splicing bytes into the payload cannot build an escape from its pieces."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        with raw_writes("\x1b[1mBold\x1b[0m\n"):
            installed.tee.write("\x1b[")
            installed.tee.write("2J")
            installed.tee.write("1mBold\x1b[0m\n")
        data = _bytes_of(installed.stdout)
    assert b"\x1b" not in data, data
    assert data == _escaped("\x1b[") + b"2J" + _escaped("1mBold\x1b[0m\n")


def test_bytes_spliced_after_a_complete_piece_end_raw_passage(monkeypatch) -> None:
    """After a raw piece, the first spliced byte closes the window: the rest is escaped."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        with raw_writes("\x1b[31mred\x1b[0m\n"):
            installed.tee.write("\x1b[31mre")
            installed.tee.write("\x1b[2J")
            installed.tee.write("d\x1b[0m\n")
        data = _bytes_of(installed.stdout)
    assert data == b"\x1b[31mre" + _escaped("\x1b[2J") + _escaped("d\x1b[0m\n")


def test_payload_piece_cut_inside_an_escape_passes_only_before_it(monkeypatch) -> None:
    """A piece cut mid-sequence passes raw only up to the sequence; the rest is escaped."""
    from dataprune._output_guard import raw_writes

    with _InstalledTee(monkeypatch, _ConcreteTee) as installed:
        with raw_writes("ab\x1b[31mc\n"):
            installed.tee.write("ab\x1b[3")
            installed.tee.write("1mc\n")
        data = _bytes_of(installed.stdout)
    assert data == b"ab" + _escaped("\x1b[3") + b"1mc\n"

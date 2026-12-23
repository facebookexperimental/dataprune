# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A cut scan stdout never ends the scan: every table still saves.

Subprocess pipe tests (closed at start, a mid-render cut, two
tables, the breaker, --output, store-less) plus in-process latch
units and guards. The mid-render cut shrinks the pipe to 4 KiB so
the 40+ KiB scan output cannot fit: the child must block and meet
the closed reader, and EPIPE is certain.
"""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
import yaml
from outcomes import SubprocessResult, assert_ok, assert_refused
from output_safety_harness import decode, run_subprocess, subprocess_env

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX
    fcntl = None  # type: ignore[assignment]

_F_SETPIPE_SZ = getattr(fcntl, "F_SETPIPE_SZ", None)
_F_GETPIPE_SZ = getattr(fcntl, "F_GETPIPE_SZ", None)

_CUT_PREFIX = "Could not write scan output to stdout: [Errno 32] Broken pipe. "


def _write_config(tmp_path: Path, tables: list[str]) -> Path:
    path = tmp_path / "cfg.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "duckdb"},
                "tables": [{"name": name} for name in tables],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
        encoding="utf-8",
    )
    return path


def _run_with_closed_stdout(
    args: list[str], cwd: Path, tmp_path: Path, *, stderr_name: str = "stderr.txt"
) -> SubprocessResult:
    """Run the CLI with stdout as a pipe whose reader is already gone."""
    read_end, write_end = os.pipe()
    os.close(read_end)
    stderr_path = tmp_path / stderr_name
    with open(stderr_path, "wb") as stderr_sink:
        proc = subprocess.Popen(
            [sys.executable, "-m", "dataprune", *args],
            stdout=write_end,
            stderr=stderr_sink,
            cwd=cwd,
            env=subprocess_env(),
        )
        os.close(write_end)
        code = proc.wait(timeout=60)
    return SubprocessResult(code, "", decode(stderr_path.read_bytes()))


def _run_with_mid_cut(
    args: list[str], cwd: Path, tmp_path: Path, *, take: int = 200
) -> tuple[SubprocessResult, bytes]:
    """Run the CLI, take about ``take`` bytes of stdout, then close.

    The pipe holds 4 KiB, far less than the scan output, so the
    child must block and meet the closed reader: EPIPE lands
    mid-render, deterministically.
    """
    assert _F_SETPIPE_SZ is not None and _F_GETPIPE_SZ is not None
    read_end, write_end = os.pipe()
    fcntl.fcntl(write_end, _F_SETPIPE_SZ, 4096)
    assert fcntl.fcntl(write_end, _F_GETPIPE_SZ) == 4096
    stderr_path = tmp_path / "stderr.txt"
    with open(stderr_path, "wb") as stderr_sink:
        proc = subprocess.Popen(
            [sys.executable, "-m", "dataprune", *args],
            stdout=write_end,
            stderr=stderr_sink,
            cwd=cwd,
            env=subprocess_env(),
        )
        os.close(write_end)
        taken = b""
        while len(taken) < take:
            chunk = os.read(read_end, take - len(taken))
            if not chunk:
                break
            taken += chunk
        os.close(read_end)
        code = proc.wait(timeout=60)
    return SubprocessResult(code, "", decode(stderr_path.read_bytes())), taken


def _runs_list_shows(cwd: Path, store: str, *markers: str) -> None:
    result = run_subprocess(["runs", "list", "--store", store], cwd)
    assert_ok(result)
    for marker in markers:
        assert marker in result.out, result.out


def test_scan_closed_stdout_saves_run_and_names_cut(tmp_path: Path) -> None:
    """A pipe with no reader: exit 1, the cut line, the run and its proposals saved."""
    config = _write_config(tmp_path, ["synthetic_wide_table"])
    result = _run_with_closed_stdout(
        ["scan", "--config", str(config), "--no-notify", "--store", "s.db"],
        tmp_path,
        tmp_path,
    )
    assert_refused(
        result,
        message=_CUT_PREFIX + "The scan ran to the end: 1 of 1 table(s) saved to s.db.",
    )
    _runs_list_shows(tmp_path, "s.db", "synthetic_wide_table", "recommendations=saved")


@pytest.mark.skipif(_F_SETPIPE_SZ is None, reason="needs a shrinkable pipe")
def test_scan_mid_render_cut_saves_run(tmp_path: Path) -> None:
    """A reader that takes ~200 bytes then closes: the cut lands mid-render."""
    config = _write_config(tmp_path, ["synthetic_wide_table"])
    result, taken = _run_with_mid_cut(
        ["scan", "--config", str(config), "--no-notify", "--store", "s.db"],
        tmp_path,
        tmp_path,
    )
    assert taken
    assert_refused(
        result,
        message=_CUT_PREFIX + "The scan ran to the end: 1 of 1 table(s) saved to s.db.",
    )
    _runs_list_shows(tmp_path, "s.db", "synthetic_wide_table", "recommendations=saved")


def test_scan_cut_two_tables_saves_both(tmp_path: Path) -> None:
    """A cut during the first table still saves both tables."""
    config = _write_config(tmp_path, ["synthetic_wide_table", "second_table"])
    result = _run_with_closed_stdout(
        ["scan", "--config", str(config), "--no-notify", "--store", "s.db"],
        tmp_path,
        tmp_path,
    )
    assert_refused(
        result,
        message=_CUT_PREFIX + "The scan ran to the end: 2 of 2 table(s) saved to s.db.",
    )
    _runs_list_shows(
        tmp_path, "s.db", "synthetic_wide_table", "second_table", "recommendations=saved"
    )


def test_scan_cut_keeps_breaker_exit_4(tmp_path: Path) -> None:
    """A cut plus a breaker trip: exit 4 is kept and the cut line is printed."""
    result = _run_with_closed_stdout(
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0",
            "--store",
            "s.db",
        ],
        tmp_path,
        tmp_path,
    )
    assert_refused(
        result,
        code=4,
        message=_CUT_PREFIX + "The scan ran to the end: 1 of 1 table(s) saved to s.db.",
    )


def test_scan_cut_with_output_writes_report(tmp_path: Path) -> None:
    """A cut pipe still writes the --output report completely; the cut line names the save."""
    config = _write_config(tmp_path, ["synthetic_wide_table"])
    # The report renders column ages, and an in-process clock pin
    # cannot reach either child: a midnight inside one scan ages its
    # cards by a day against the other report. So the pair runs again
    # in a fresh directory when the local day changed under it, and
    # the byte comparison below only ever sees a same-day pair.
    work = tmp_path
    for attempt in range(3):
        work = tmp_path / f"attempt-{attempt}"
        work.mkdir()
        started = date.today()
        control = run_subprocess(
            [
                "scan",
                "--config",
                str(config),
                "--no-notify",
                "--store",
                "ctl.db",
                "--output",
                "control.md",
            ],
            work,
        )
        result = _run_with_closed_stdout(
            ["scan", "--config", str(config), "--no-notify", "--store", "s.db", "--output", "r.md"],
            work,
            work,
        )
        assert_ok(control)
        assert_refused(
            result,
            message=_CUT_PREFIX + "The scan ran to the end: 1 of 1 table(s) saved to s.db.",
        )
        if date.today() == started:
            break
    assert (work / "r.md").read_bytes() == (work / "control.md").read_bytes()


def test_scan_cut_without_store(tmp_path: Path) -> None:
    """A store-less scan with a cut pipe exits 1 with the store-less line."""
    config = _write_config(tmp_path, ["synthetic_wide_table"])
    result = _run_with_closed_stdout(
        ["scan", "--config", str(config), "--no-notify"], tmp_path, tmp_path
    )
    assert_refused(
        result,
        message=(
            _CUT_PREFIX + "The scan ran to the end; no store was given, so nothing was recorded."
        ),
    )


def test_scan_shared_closed_pipe_saves_run(tmp_path: Path) -> None:
    """Stdout and stderr on the same closed pipe: the run still saves, exit stays 1.

    Both streams are unobservable by design; the run on disk and
    the exit code prove the scan finished instead of dying.
    """
    config = _write_config(tmp_path, ["synthetic_wide_table"])
    read_end, write_end = os.pipe()
    os.close(read_end)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dataprune",
            "scan",
            "--config",
            str(config),
            "--no-notify",
            "--store",
            "s.db",
        ],
        stdout=write_end,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        env=subprocess_env(),
    )
    os.close(write_end)
    assert proc.wait(timeout=60) == 1
    _runs_list_shows(tmp_path, "s.db", "synthetic_wide_table", "recommendations=saved")


def test_scan_full_pipe_exits_ok_without_cut_line(tmp_path: Path) -> None:
    """Guard: a fully read stdout exits 0 with no cut line."""
    config = _write_config(tmp_path, ["synthetic_wide_table"])
    result = run_subprocess(
        ["scan", "--config", str(config), "--no-notify", "--store", "s.db"], tmp_path
    )
    assert_ok(result)
    assert "Could not write scan output" not in result.err


def test_evidence_cut_pipe_behaves_as_base(tmp_path: Path) -> None:
    """Guard: evidence with a cut pipe keeps base behaviour (exit 1, silent)."""
    config = _write_config(tmp_path, ["synthetic_wide_table"])
    seed = run_subprocess(
        ["scan", "--config", str(config), "--no-notify", "--store", "s.db"], tmp_path
    )
    assert_ok(seed)
    before = (tmp_path / "s.db").read_bytes()
    result = _run_with_closed_stdout(
        ["evidence", "--table", "synthetic_wide_table", "--config", str(config), "--store", "s.db"],
        tmp_path,
        tmp_path,
    )
    assert result.code == 1
    assert result.err == ""
    assert (tmp_path / "s.db").read_bytes() == before


class _FailingStream:
    """A stdout stand-in whose write and flush always hit EPIPE."""

    def __init__(self) -> None:
        self.calls = 0

    def write(self, data: object) -> int:
        self.calls += 1
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    def flush(self) -> None:
        self.calls += 1
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")


def test_stdout_cut_latches_once_and_drops_later_writes() -> None:
    """Inside the context, EPIPE latches once; later writes never reach inner."""
    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stdout_cut_error,
    )

    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    with best_effort_stdout():
        assert guard.write("first") == len("first")
        assert guard.write("second") == len("second")
        cut = stdout_cut_error()
    assert inner.calls == 1
    assert isinstance(cut, BrokenPipeError)


def test_stdout_cut_flush_latches() -> None:
    """A failing stdout flush latches inside the context."""
    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stdout_cut_error,
    )

    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    with best_effort_stdout():
        guard.flush()
        assert isinstance(stdout_cut_error(), BrokenPipeError)
    assert inner.calls == 1


def test_stdout_cut_buffer_view_drops() -> None:
    """The stdout buffer view latches EPIPE inside the context."""
    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stdout_cut_error,
    )

    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    with best_effort_stdout():
        assert guard.buffer.write(b"bytes") == len(b"bytes")
        assert isinstance(stdout_cut_error(), BrokenPipeError)
    assert inner.calls == 1


def test_stdout_cut_outside_context_raises() -> None:
    """Guard: outside the context, the same failure raises."""
    from dataprune._output_guard import _GuardedStream, stdout_cut_error

    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    with pytest.raises(BrokenPipeError):
        guard.write("x")
    assert stdout_cut_error() is None


def test_stderr_cut_latches_and_drops_later_writes() -> None:
    """Inside the context, a stderr EPIPE latches; later writes never reach inner."""
    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stderr_cut_error,
        stdout_cut_error,
    )

    inner = _FailingStream()
    guard = _GuardedStream("stderr", inner)
    with best_effort_stdout():
        assert guard.write("first") == len("first")
        assert guard.write("second") == len("second")
        cut = stderr_cut_error()
    assert inner.calls == 1
    assert isinstance(cut, BrokenPipeError)
    assert stdout_cut_error() is None


def test_stderr_cut_outside_context_raises() -> None:
    """Guard: outside the context, a stderr failure raises."""
    from dataprune._output_guard import _GuardedStream, stderr_cut_error

    inner = _FailingStream()
    guard = _GuardedStream("stderr", inner)
    with pytest.raises(BrokenPipeError):
        guard.write("x")
    assert stderr_cut_error() is None


def test_stdout_cut_leaves_working_stderr_alone() -> None:
    """Guard: a stdout cut doesn't drop stderr writes while stderr still works."""

    class _RecordingStream:
        def __init__(self) -> None:
            self.writes: list[str] = []

        def write(self, data: str) -> int:
            self.writes.append(data)
            return len(data)

        def flush(self) -> None:
            return None

    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stderr_cut_error,
        stdout_cut_error,
    )

    out_guard = _GuardedStream("stdout", _FailingStream())
    err_lines = _RecordingStream()
    err_guard = _GuardedStream("stderr", err_lines)
    with best_effort_stdout():
        out_guard.write("x")
        err_guard.write("y")
        assert stdout_cut_error() is not None
        assert stderr_cut_error() is None
    assert err_lines.writes == ["y"]


def test_stdout_cut_never_latches_value_error() -> None:
    """A ValueError from a stdout write propagates; it is never latched."""

    class _ClosedStream:
        def write(self, data: object) -> int:
            raise ValueError("closed")

        def flush(self) -> None:
            raise ValueError("closed")

    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stdout_cut_error,
    )

    guard = _GuardedStream("stdout", _ClosedStream())
    with best_effort_stdout():
        with pytest.raises(ValueError, match="closed"):
            guard.write("x")
        assert stdout_cut_error() is None


def test_inner_stream_cut_latches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rich's file latches EPIPE inside the context; Rich never sees it."""
    import dataprune.cli.output as cli_output
    from dataprune._output_guard import best_effort_stdout, stdout_cut_error

    inner = _FailingStream()
    monkeypatch.setattr(cli_output, "_guard_inner", lambda: inner)
    stream = cli_output._InnerStream()
    with best_effort_stdout():
        assert stream.write("x") == 1
        assert stream.write("y") == 1
        assert isinstance(stdout_cut_error(), BrokenPipeError)
    assert inner.calls == 1


def test_inner_stream_writelines_and_flush_latch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rich's file latches EPIPE on writelines and flush too."""
    import dataprune.cli.output as cli_output
    from dataprune._output_guard import best_effort_stdout, stdout_cut_error

    for call in (lambda s: s.writelines(["a"]), lambda s: s.flush()):
        inner = _FailingStream()
        monkeypatch.setattr(cli_output, "_guard_inner", lambda _inner=inner: _inner)
        stream = cli_output._InnerStream()
        with best_effort_stdout():
            call(stream)
            assert isinstance(stdout_cut_error(), BrokenPipeError)
        assert inner.calls == 1


def test_stdout_cut_skips_silence_without_fd(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cut latches without silencing when stdout has no fd at all."""
    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stdout_cut_error,
    )

    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    monkeypatch.setattr(sys, "stdout", _FailingStream())
    with best_effort_stdout():
        guard.write("x")
        assert isinstance(stdout_cut_error(), BrokenPipeError)
    assert inner.calls == 1


def test_stdout_cut_silences_real_fd_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cut silences fd 1 through the shared silencer."""

    class _FdOneStream(_FailingStream):
        def fileno(self) -> int:
            return 1

    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stdout_cut_error,
    )

    silenced: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        "dataprune._output_guard._silence_broken_stream",
        lambda stream, *, force: silenced.append((stream, force)),
    )
    stdout = _FdOneStream()
    monkeypatch.setattr(sys, "stdout", stdout)
    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    with best_effort_stdout():
        guard.write("x")
        assert isinstance(stdout_cut_error(), BrokenPipeError)
    assert silenced == [(stdout, True)]


def test_exact_cut_latches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact stdout bytes latch EPIPE inside the context."""
    from dataprune._output_guard import best_effort_stdout, exact, stdout_cut_error

    inner = _FailingStream()
    monkeypatch.setattr("dataprune._output_guard._guard_inner", lambda: inner)
    with best_effort_stdout():
        exact(["hello\n"])
        assert isinstance(stdout_cut_error(), BrokenPipeError)
        exact(["again\n"])
    assert inner.calls == 1


def test_stdout_cut_reset_rearms() -> None:
    """Resetting clears the latch; the next failure latches again."""
    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        reset_stdout_cut,
        stdout_cut_error,
    )

    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    with best_effort_stdout():
        guard.write("a")
        assert stdout_cut_error() is not None
        reset_stdout_cut()
        assert stdout_cut_error() is None
        guard.write("b")
        assert stdout_cut_error() is not None
    assert inner.calls == 2


def test_stdout_cut_nests() -> None:
    """The latch is nestable: an inner exit keeps the error."""
    from dataprune._output_guard import (
        _GuardedStream,
        best_effort_stdout,
        stdout_cut_error,
    )

    inner = _FailingStream()
    guard = _GuardedStream("stdout", inner)
    with best_effort_stdout():
        with best_effort_stdout():
            guard.write("a")
        assert stdout_cut_error() is not None
    assert inner.calls == 1

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit output rollback: a failed line never deletes bytes emit did not write."""

from __future__ import annotations

import errno
import os
import sys
from pathlib import Path

import pytest

from dataprune.cli.commands.emit import _write_emit_output_lines


def _stdout_on_file(monkeypatch: pytest.MonkeyPatch, path: Path, flags: int, offset: int = 0):
    """Point sys.stdout at path opened with flags, at offset; returns the stream."""
    fd = os.open(path, flags, 0o644)
    if offset:
        os.lseek(fd, offset, os.SEEK_SET)
    stream = os.fdopen(fd, "w")
    monkeypatch.setattr(sys, "stdout", stream)
    return stream


def _fail_after_short_write(
    monkeypatch: pytest.MonkeyPatch, fd: int, *, allow: int, short: int
) -> None:
    """Let allow bytes land on fd, short-write short more, then raise ENOSPC."""
    real_write = os.write
    landed = 0

    def flaky(write_fd: int, data) -> int:
        nonlocal landed
        if write_fd != fd:
            return real_write(write_fd, data)
        if landed >= allow + short:
            raise OSError(errno.ENOSPC, "No space left on device")
        if landed >= allow:
            written = real_write(write_fd, bytes(data[:short]))
            landed += written
            return written
        written = real_write(write_fd, data)
        landed += written
        return written

    monkeypatch.setattr(os, "write", flaky)


def test_failed_line_mid_file_keeps_existing_bytes_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A line starting inside a file rolls nothing back: later bytes are the user's.

    Stdout redirected read-write (`1<>plan.sql`) starts at an offset
    inside an existing file. The partial line overwrites its own
    bytes, but a failed write must not truncate the file at the
    line's start and delete everything after it.
    """
    path = tmp_path / "plan.sql"
    original = b"HEADER-LINE\n" + b"K" * 200 + b"\nTAIL\n"
    path.write_bytes(original)
    stream = _stdout_on_file(monkeypatch, path, os.O_RDWR, offset=5)
    try:
        _fail_after_short_write(monkeypatch, stream.fileno(), allow=0, short=4)
        with pytest.raises(OSError):
            _write_emit_output_lines(["DROP TABLE x;\n"])
    finally:
        stream.close()
    content = path.read_bytes()
    assert len(content) == len(original)
    assert content[:5] == original[:5]
    assert content[5:9] == b"DROP"
    assert content[9:] == original[9:]


def test_failed_line_at_end_of_file_rolls_back_partial_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A line appended at end of file rolls back: no partial statement remains.

    The normal `>` redirect case: the file holds only emit's own
    bytes, so truncating the partial line loses nothing of the
    user's.
    """
    path = tmp_path / "plan.sql"
    stream = _stdout_on_file(monkeypatch, path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        _fail_after_short_write(monkeypatch, stream.fileno(), allow=0, short=4)
        with pytest.raises(OSError):
            _write_emit_output_lines(["DROP TABLE x;\n"])
    finally:
        stream.close()
    assert path.read_bytes() == b""


def test_failed_second_line_rolls_back_only_its_own_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later line that started at end of file rolls back alone; earlier lines stand."""
    path = tmp_path / "plan.sql"
    stream = _stdout_on_file(monkeypatch, path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        _fail_after_short_write(monkeypatch, stream.fileno(), allow=4, short=2)
        with pytest.raises(OSError):
            _write_emit_output_lines(["one\n", "two two two\n"])
    finally:
        stream.close()
    assert path.read_bytes() == b"one\n"


def test_emit_into_read_write_file_keeps_bytes_after_failed_line(tmp_path: Path) -> None:
    """Emit with stdout redirected read-write into a file keeps the file's later bytes.

    The shell opens `1<>plan.sql` over existing content and emit
    starts at offset 0. A short write then a disk-full failure on
    the DROP line must leave every byte past the partial line in
    place instead of truncating the file at the line's start.
    """
    import shlex
    import subprocess

    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    rec = make_run_record(["x"], table="events_wide", adapter="duckdb", run_id="run_rw_file")
    store = tmp_path / "rec.db"
    seed_run(store, rec)
    holder = SqliteStore(store)
    try:
        holder.propose("duckdb", "events_wide", "x", schema_fingerprint="fp", run_id="run_rw_file")
        holder.decide(
            "duckdb", "events_wide", "x", actor="tester", action="approve", reason="remove"
        )
    finally:
        holder.close()
    src = Path(__file__).resolve().parents[3] / "src"
    inject = tmp_path / "inject_short_write.py"
    inject.write_text(
        "import errno\n"
        "import os\n"
        "real_write = os.write\n"
        "state = {'short_written': False}\n"
        "def failing_write(fd, data):\n"
        "    if state['short_written']:\n"
        "        raise OSError(errno.ENOSPC, 'No space left on device')\n"
        "    if b'DROP COLUMN' in bytes(data):\n"
        "        part = bytes(data)[: len(data) // 2]\n"
        "        written = real_write(fd, part)\n"
        "        state['short_written'] = True\n"
        "        return written\n"
        "    return real_write(fd, data)\n"
        "os.write = failing_write\n"
        "from dataprune.cli.app import cli\n"
        "cli()\n",
        encoding="utf-8",
    )
    out = tmp_path / "plan.sql"
    filler = b"-- existing plan\n" + b"K" * 400 + b"\n-- tail\n"
    out.write_bytes(filler)
    script = (
        f"{shlex.quote(sys.executable)} {shlex.quote(str(inject))} emit --format ddl "
        f"--store {shlex.quote(str(store))} 1<>{shlex.quote(str(out))}"
    )
    proc = subprocess.run(
        ["sh", "-c", script],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(src)),
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "Emission recorded" in proc.stderr, proc.stderr
    content = out.read_bytes()
    # Bytes past the partial DROP line are the file's own and stand:
    # the tail marker and the filler after the overwritten header
    # region survive, and the file keeps its full length.
    assert len(content) == len(filler)
    assert content.endswith(b"-- tail\n")
    assert content[200:300] == filler[200:300]

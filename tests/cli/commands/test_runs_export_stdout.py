# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Runs export through the real entry point: stdout stays pure JSONL.

An --output naming this process's stdout writes through the open
fd, so shell appends and compound redirects keep their bytes and
order; the status line goes to stderr. A closed stdout refuses
instead of reporting success with no data.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from helpers import TESTS_DIR, make_run_record, seed_run
from moved_clock import requires_no_libfaketime

_TABLE = "events_wide"
_RUN_ID = "run_export_stdout"

pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="needs sh")


def _seed_store(tmp_path: Path) -> Path:
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(["ok_col"], table=_TABLE, run_id=_RUN_ID, discovered=3))
    return store


def _seed_large_export(tmp_path: Path) -> tuple[Path, int]:
    """Seed an export over a megabyte; returns (store, export size)."""
    store = tmp_path / "store.db"
    columns = [f"col_{index:03d}_" + "x" * 600 for index in range(150)]
    records = [
        make_run_record(columns, table=_TABLE, run_id=f"run_{index:03d}", discovered=3)
        for index in range(12)
    ]
    export_size = sum(
        len(json.dumps(record.to_dict(), sort_keys=True, default=str)) + 1 for record in records
    )
    assert export_size >= 1_000_000, export_size
    for record in records:
        seed_run(store, record)
    return store, export_size


def _env() -> dict[str, str]:
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("COLUMNS", None)
    return env


def _export_args(store: Path, *extra: str) -> list[str]:
    return ["runs", "export", "--store", str(store), "--latest", *extra]


def _run_export(
    tmp_path: Path, store: Path, *extra: str, close_stdout: bool = False, stdin=None
) -> tuple[int, bytes, bytes]:
    """Run runs export in a child; returns (exit code, stdout, stderr)."""
    argv = [sys.executable, "-m", "dataprune", *_export_args(store, *extra)]
    if close_stdout:
        argv = ["sh", "-c", 'exec "$@" >&-', "sh", *argv]
    proc = subprocess.run(
        argv, capture_output=True, cwd=tmp_path, env=_env(), timeout=60, stdin=stdin
    )
    return proc.returncode, proc.stdout, proc.stderr


def _jsonl_run_ids(lines: list[str]) -> list[str]:
    return [json.loads(line)["run_id"] for line in lines]


def test_export_to_stdout_append_keeps_earlier_lines(tmp_path: Path):
    """--output /dev/stdout with stdout appended: earlier lines survive."""
    store = _seed_store(tmp_path)
    history = tmp_path / "history.jsonl"
    history.write_text("OLD LINE 1\nOLD LINE 2\n", encoding="utf-8")
    with open(history, "a", encoding="utf-8") as sink:
        proc = subprocess.run(
            [sys.executable, "-m", "dataprune", *_export_args(store, "--output", "/dev/stdout")],
            stdout=sink,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=_env(),
            timeout=60,
        )
    returncode, stderr = proc.returncode, proc.stderr
    assert returncode == 0, stderr
    lines = history.read_text(encoding="utf-8").splitlines()
    assert lines[:2] == ["OLD LINE 1", "OLD LINE 2"]
    assert _jsonl_run_ids(lines[2:]) == [_RUN_ID]
    assert b"Exported 1 run(s) to /dev/stdout" in stderr


def test_export_to_stdout_in_compound_redirect_keeps_order(tmp_path: Path):
    """HEADER, export, FOOTER in one redirect stay in order; stdout is JSONL only."""
    store = _seed_store(tmp_path)
    out = tmp_path / "combined.txt"
    command = shlex.join([sys.executable, "-m", "dataprune", *_export_args(store)])
    script = f'{{ echo HEADER; {command} --output /dev/stdout; echo FOOTER; }} > "$1"'
    proc = subprocess.run(
        ["sh", "-c", script, "sh", str(out)],
        capture_output=True,
        cwd=tmp_path,
        env=_env(),
        timeout=60,
    )
    returncode, stderr = proc.returncode, proc.stderr
    assert returncode == 0, stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "HEADER"
    assert lines[-1] == "FOOTER"
    assert _jsonl_run_ids(lines[1:-1]) == [_RUN_ID]
    assert b"Exported 1 run(s) to /dev/stdout" in stderr


def test_export_planted_output_link_leaves_victim_intact(tmp_path: Path):
    """A link planted at --output is replaced; the victim keeps its bytes."""
    store = _seed_store(tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("VICTIM DATA\n", encoding="utf-8")
    output = tmp_path / "runs.jsonl"
    output.symlink_to(victim)
    returncode, stdout, stderr = _run_export(tmp_path, store, "--output", str(output))
    assert returncode == 0, stderr
    assert stdout == b""
    assert b"Exported 1 run(s) to" in stderr
    assert victim.read_text(encoding="utf-8") == "VICTIM DATA\n"
    assert not output.is_symlink()
    assert _jsonl_run_ids(output.read_text(encoding="utf-8").splitlines()) == [_RUN_ID]


@requires_no_libfaketime
def test_export_to_closed_stdout_refuses(tmp_path: Path):
    """runs export with fd 1 closed exits 1 with one refusal line."""
    store = _seed_store(tmp_path)
    returncode, _stdout, stderr = _run_export(tmp_path, store, close_stdout=True)
    assert returncode == 1, stderr
    refusals = [line for line in stderr.splitlines() if line.startswith(b"Refusing:")]
    assert refusals == [
        b"Refusing: stdout is closed or not writable, so the export cannot "
        b"be written; pass --output FILE"
    ]


@requires_no_libfaketime
def test_export_to_stdout_alias_with_closed_stdout_refuses(tmp_path: Path):
    """--output /dev/stdout with fd 1 closed exits 1 the same way."""
    store = _seed_store(tmp_path)
    returncode, _stdout, stderr = _run_export(
        tmp_path, store, "--output", "/dev/stdout", close_stdout=True
    )
    assert returncode == 1, stderr
    assert b"Refusing: stdout is closed or not writable" in stderr


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
def test_export_to_stdout_alias_on_full_device_fails_cleanly(tmp_path: Path):
    """--output /dev/stdout to /dev/full: exit 1, one error line, no traceback."""
    store = _seed_store(tmp_path)
    with open("/dev/full", "wb") as sink:
        proc = subprocess.run(
            [sys.executable, "-m", "dataprune", *_export_args(store, "--output", "/dev/stdout")],
            stdout=sink,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=_env(),
            timeout=60,
        )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr.count(b"Could not write export") == 1, proc.stderr
    assert b"Traceback" not in proc.stderr


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
def test_export_to_full_device_fails_cleanly(tmp_path: Path):
    """Plain export to /dev/full: exit 1, one error line, no traceback."""
    store = _seed_store(tmp_path)
    with open("/dev/full", "wb") as sink:
        proc = subprocess.run(
            [sys.executable, "-m", "dataprune", *_export_args(store)],
            stdout=sink,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=_env(),
            timeout=60,
        )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr.count(b"Could not write export") == 1, proc.stderr
    assert b"to stdout" in proc.stderr
    assert b"Traceback" not in proc.stderr


def test_export_to_broken_pipe_fails_cleanly(tmp_path: Path):
    """A stdout pipe with no reader: exit 1, not 120, no traceback.

    The read end closes before the child starts, so the first
    JSONL write always hits EPIPE; nothing races the reader.
    """
    store = _seed_store(tmp_path)
    read_end, write_end = os.pipe()
    os.close(read_end)
    stderr_path = tmp_path / "stderr.txt"
    with open(stderr_path, "wb") as stderr_sink:
        proc = subprocess.Popen(
            [sys.executable, "-m", "dataprune", "runs", "export", "--store", str(store)],
            stdout=write_end,
            stderr=stderr_sink,
            cwd=tmp_path,
            env=_env(),
        )
        os.close(write_end)
        returncode = proc.wait(timeout=60)
    stderr = stderr_path.read_bytes()
    assert returncode == 1, stderr
    assert stderr.count(b"Could not write export") == 1, stderr
    assert b"Traceback" not in stderr


def test_export_to_broken_pipe_with_stderr_in_same_pipe_fails_cleanly(tmp_path: Path):
    """Stdout and stderr on one broken pipe: exit 1, not 120.

    The parent reads one byte at a time up to the end of the
    Store line, so it never reads ahead, then closes the read
    end. The export is far larger than any pipe buffer, so the
    child must block on a full buffer or meet the closed
    reader: EPIPE is certain, and the error line then hits the
    same closed pipe. Silencing stderr keeps the shutdown
    flush from failing again.
    """
    store, _export_size = _seed_large_export(tmp_path)
    read_end, write_end = os.pipe()
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", "runs", "export", "--store", str(store)],
        stdout=write_end,
        stderr=write_end,
        cwd=tmp_path,
        env=_env(),
    )
    os.close(write_end)
    # One byte at a time: a buffered read would drain kilobytes
    # past the Store line and reopen the race this test closes.
    while True:
        byte = os.read(read_end, 1)
        if byte in (b"\n", b""):
            break
    os.close(read_end)
    returncode = proc.wait(timeout=60)
    assert returncode == 1


def test_export_shared_socket_with_late_stderr_break_fails_cleanly(tmp_path: Path):
    """Stdout and stderr on one socket, broken after the Store line: exit 1.

    The parent reads one byte at a time up to the end of the
    Store line, so it never reads ahead, then closes its end.
    The export is far larger than the socket buffer, so the
    child must block on a full buffer or meet the closed
    reader: the export write fails, and the error line then
    hits the same closed socket. Silencing stderr keeps the
    shutdown flush from failing again.
    """
    store, export_size = _seed_large_export(tmp_path)
    parent, child = socket.socketpair()
    send_buffer = child.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
    assert export_size >= 4 * send_buffer, (export_size, send_buffer)
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", "runs", "export", "--store", str(store)],
        stdout=child,
        stderr=child,
        cwd=tmp_path,
        env=_env(),
    )
    child.close()
    # One byte at a time: a buffered read would drain kilobytes
    # past the Store line and reopen the race this test closes.
    while True:
        byte = parent.recv(1)
        if byte in (b"\n", b""):
            break
    parent.close()
    returncode = proc.wait(timeout=60)
    assert returncode == 1


def test_export_stdout_pipe_stderr_socket_with_late_break_fails_cleanly(tmp_path: Path):
    """Stdout a pipe, stderr a socket, both broken after the Store line: exit 1.

    The parent reads the Store line from the socket one byte at
    a time, closes its socket end, then closes the pipe's read
    end. The child is still blocked on stdout and gets EPIPE;
    its error line then hits the closed socket. Silencing
    stderr keeps the shutdown flush from failing again.
    """
    store, _export_size = _seed_large_export(tmp_path)
    out_read, out_write = os.pipe()
    parent, child = socket.socketpair()
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", "runs", "export", "--store", str(store)],
        stdout=out_write,
        stderr=child,
        cwd=tmp_path,
        env=_env(),
    )
    os.close(out_write)
    child.close()
    # One byte at a time: a buffered read would drain kilobytes
    # past the Store line and reopen the race this test closes.
    while True:
        byte = parent.recv(1)
        if byte in (b"\n", b""):
            break
    parent.close()
    os.close(out_read)
    returncode = proc.wait(timeout=60)
    assert returncode == 1


def test_export_stdout_socket_stderr_pipe_with_late_break_fails_cleanly(tmp_path: Path):
    """Stdout a socket, stderr a pipe, both broken after the Store line: exit 1.

    The parent reads the Store line from the pipe one byte at a
    time, closes the pipe's read end, then closes its socket
    end. The child is still blocked on stdout and its export
    write fails; the error line then hits the closed pipe.
    Silencing both streams keeps the shutdown flush from
    failing again.
    """
    store, export_size = _seed_large_export(tmp_path)
    parent, child = socket.socketpair()
    send_buffer = child.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
    assert export_size >= 4 * send_buffer, (export_size, send_buffer)
    err_read, err_write = os.pipe()
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", "runs", "export", "--store", str(store)],
        stdout=child,
        stderr=err_write,
        cwd=tmp_path,
        env=_env(),
    )
    child.close()
    os.close(err_write)
    # One byte at a time: a buffered read would drain kilobytes
    # past the Store line and reopen the race this test closes.
    while True:
        byte = os.read(err_read, 1)
        if byte in (b"\n", b""):
            break
    os.close(err_read)
    parent.close()
    returncode = proc.wait(timeout=60)
    assert returncode == 1


def test_export_to_readonly_stdout_refuses(tmp_path: Path):
    """runs export with fd 1 opened read-only exits 1 naming it not writable."""
    store = _seed_store(tmp_path)
    proc = subprocess.run(
        [
            "sh",
            "-c",
            'exec "$@" 1</dev/null',
            "sh",
            sys.executable,
            "-m",
            "dataprune",
            *_export_args(store),
        ],
        capture_output=True,
        cwd=tmp_path,
        env=_env(),
        timeout=60,
    )
    assert proc.returncode == 1, proc.stderr
    assert b"Refusing: stdout is closed or not writable" in proc.stderr
    assert b"Traceback" not in proc.stderr


def test_export_to_stdout_spelled_with_doubled_slash_streams(tmp_path: Path):
    """--output /dev//stdout is the stdout spelling: the JSONL streams to stdout."""
    store = _seed_store(tmp_path)
    returncode, stdout, stderr = _run_export(tmp_path, store, "--output", "/dev//stdout")
    assert returncode == 0, stderr
    assert _jsonl_run_ids(stdout.decode("utf-8").splitlines()) == [_RUN_ID]
    assert b"Permission denied" not in stderr


def test_export_to_stdin_alias_refuses_and_leaves_the_device_directory(tmp_path: Path):
    """--output /dev/stdin names fd 0: read-only, so it refuses with no temp file attempted."""
    store = _seed_store(tmp_path)
    # A read-only stdin, whatever the runner's own fd 0 is (a
    # terminal opens it read-write).
    with open(os.devnull, "rb") as stdin:
        returncode, stdout, stderr = _run_export(
            tmp_path, store, "--output", "/dev/stdin", stdin=stdin
        )
    assert returncode == 1, stderr
    assert stdout == b""
    assert b"Refusing: /dev/stdin is closed or not writable" in stderr
    assert b"/dev/.stdin." not in stderr
    assert os.path.islink("/dev/stdin")


def _stand_in_device_directory(tmp_path: Path, monkeypatch) -> Path:
    """A stand-in for the device directory, so the command never touches the real one."""
    import dataprune.core.file_output as file_output

    devices = tmp_path / "stand-in-dev"
    devices.mkdir()
    monkeypatch.setattr(file_output, "_DEVICE_DIRECTORY", str(devices))
    monkeypatch.setattr(file_output, "_KERNEL_TREES", ())
    monkeypatch.setattr(file_output, "_ORDINARY_DIRECTORIES", ())
    monkeypatch.setattr(file_output, "_system_filesystems", set)
    return devices


def _drain_fifo(fifo: Path, sink: list[bytes]) -> threading.Thread:
    """Read a FIFO to EOF in the background."""

    def run() -> None:
        with open(fifo, "rb") as handle:
            sink.append(handle.read())

    reader = threading.Thread(target=run, daemon=True)
    reader.start()
    return reader


def test_export_to_a_system_fifo_refuses(tmp_path: Path, cli_runner, monkeypatch):
    """--output naming a FIFO the system owns refuses, naming its class."""
    from dataprune.cli.app import cli

    store = _seed_store(tmp_path)
    devices = _stand_in_device_directory(tmp_path, monkeypatch)
    control = devices / "initctl"
    os.mkfifo(control)
    reader = os.open(control, os.O_RDONLY | os.O_NONBLOCK)
    try:
        result = cli_runner.invoke(cli, _export_args(store, "--output", str(control)))
    finally:
        os.close(reader)
    assert result.exit_code == 1, result.stderr
    assert "refusing to write to a FIFO or socket in a system directory" in result.stderr


def test_export_to_a_user_fifo_writes(tmp_path: Path, cli_runner):
    """--output naming the user's own FIFO streams the export to its reader."""
    from dataprune.cli.app import cli

    store = _seed_store(tmp_path)
    fifo = tmp_path / "export.fifo"
    os.mkfifo(fifo)
    received: list[bytes] = []
    reader = _drain_fifo(fifo, received)
    result = cli_runner.invoke(cli, _export_args(store, "--output", str(fifo)))
    reader.join(timeout=30)
    assert result.exit_code == 0, result.stderr
    assert _jsonl_run_ids(b"".join(received).decode("utf-8").splitlines()) == [_RUN_ID]

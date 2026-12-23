# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Commands survive a stdout or stderr closed at process start.

With fd 1 or 2 closed, the interpreter sets the stream to None.
A scan still finishes cleanly, and an emit that cannot print its
instructions refuses before recording anything.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import TESTS_DIR, make_run_record, seed_run
from moved_clock import requires_no_libfaketime
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState

_TABLE = "events_wide"
_COLUMN = "ok_col"
_RUN_ID = "run_closed"

pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="needs sh")


def _seed_approved(store_path: Path) -> None:
    """Seed one approved column for the emit tests."""
    record = make_run_record([_COLUMN], table=_TABLE, run_id=_RUN_ID, discovered=3)
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", _TABLE, _COLUMN, schema_fingerprint="fp", run_id=_RUN_ID)
        store.decide("duckdb", _TABLE, _COLUMN, actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _state(store_path: Path) -> RecommendationState | None:
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", _TABLE, _COLUMN)
    finally:
        store.close()
    return rec.state if rec is not None else None


def _run_with_closed_fd(
    args: list[str], *, close_fd: int, cwd: Path, timeout: int = 120
) -> tuple[int, bytes, bytes]:
    """Run the entry point in a child whose fd 1 or 2 is closed.

    Returns (exit code, stdout, stderr).
    """
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("COLUMNS", None)
    redirect = ">&-" if close_fd == 1 else "2>&-"
    proc = subprocess.run(
        ["sh", "-c", f'exec "$@" {redirect}', "sh", sys.executable, "-m", "dataprune", *args],
        capture_output=True,
        cwd=cwd,
        env=env,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _scan_args() -> list[str]:
    return [
        "scan",
        "--adapter",
        "duckdb",
        "--config",
        str(TESTS_DIR.parent / "dataprune.yml.example"),
        "--no-notify",
    ]


def _emit_args(store_path: Path) -> list[str]:
    return ["emit", "--format", "ddl", "--store", str(store_path)]


@requires_no_libfaketime
def test_scan_with_stdout_closed_exits_cleanly(tmp_path: Path):
    """A scan with fd 1 closed exits 0 with no traceback on stderr."""
    returncode, _stdout, stderr = _run_with_closed_fd(_scan_args(), close_fd=1, cwd=tmp_path)
    assert returncode == 0, stderr
    assert b"Traceback" not in stderr


@requires_no_libfaketime
def test_scan_with_stderr_closed_still_prints_funnel(tmp_path: Path):
    """A scan with fd 2 closed exits 0 and the funnel reaches stdout."""
    returncode, stdout, _stderr = _run_with_closed_fd(_scan_args(), close_fd=2, cwd=tmp_path)
    assert returncode == 0, stdout
    assert b"Funnel Report" in stdout


@requires_no_libfaketime
def test_emit_with_stdout_closed_refuses_and_records_nothing(tmp_path: Path):
    """Emit with fd 1 closed refuses before recording: the column stays approved."""
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    returncode, _stdout, stderr = _run_with_closed_fd(
        _emit_args(store_path), close_fd=1, cwd=tmp_path, timeout=60
    )
    assert returncode == 1, stderr
    assert stderr.count(b"Refusing:") == 1, stderr
    assert b"stdout is closed" in stderr
    assert b"Traceback" not in stderr
    assert _state(store_path) == RecommendationState.APPROVED


@requires_no_libfaketime
def test_emit_with_stderr_closed_prints_ddl_and_records(tmp_path: Path):
    """Emit with fd 2 closed prints the DDL on stdout and records the emission."""
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    returncode, stdout, _stderr = _run_with_closed_fd(
        _emit_args(store_path), close_fd=2, cwd=tmp_path, timeout=60
    )
    assert returncode == 0, stdout
    assert f'DROP COLUMN "{_COLUMN}"'.encode() in stdout
    assert _state(store_path) == RecommendationState.EMITTED


def test_emit_with_readonly_stdout_refuses_and_records_nothing(tmp_path: Path):
    """Emit with fd 1 opened read-only refuses before recording."""
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("COLUMNS", None)
    proc = subprocess.run(
        [
            "sh",
            "-c",
            'exec "$@" 1</dev/null',
            "sh",
            sys.executable,
            "-m",
            "dataprune",
            *_emit_args(store_path),
        ],
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 1, proc.stderr
    refusals = [line for line in proc.stderr.splitlines() if line.startswith(b"Refusing:")]
    assert len(refusals) == 1, proc.stderr
    assert b"closed or not writable" in refusals[0]
    assert b"Traceback" not in proc.stderr
    assert _state(store_path) == RecommendationState.APPROVED


@pytest.mark.parametrize(
    "stderr_kind",
    [
        "pipe",
        "socket",
        pytest.param(
            "full",
            marks=pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full"),
        ),
    ],
)
def test_emit_print_failure_with_broken_stderr_exits_1(tmp_path: Path, stderr_kind: str):
    """A broken stderr at print time exits 1; the emission stands recorded.

    Stdout is a pipe whose reader is gone before start, so the
    first DDL write gets EPIPE after recording. The recovery
    line then hits the broken stderr: silencing it keeps the
    shutdown flush from turning exit 1 into exit 120. EMITTED
    proves the run reached the print step.
    """
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("COLUMNS", None)
    out_read, out_write = os.pipe()
    os.close(out_read)
    closers: list[socket.socket | object] = []
    if stderr_kind == "pipe":
        err_read, err_write = os.pipe()
        os.close(err_read)
        stderr_target: int | socket.socket | object = err_write
        closers = [err_write]
    elif stderr_kind == "socket":
        parent, child = socket.socketpair()
        parent.close()
        stderr_target = child
        closers = [child]
    else:
        err_full = os.open("/dev/full", os.O_WRONLY)
        stderr_target = err_full
        closers = [err_full]
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", *_emit_args(store_path)],
        stdout=out_write,
        stderr=stderr_target,
        cwd=tmp_path,
        env=env,
    )
    os.close(out_write)
    for closer in closers:
        if isinstance(closer, int):
            os.close(closer)
        else:
            closer.close()
    returncode = proc.wait(timeout=60)
    assert returncode == 1
    assert _state(store_path) == RecommendationState.EMITTED


def test_emit_print_value_error_reports_recorded_emission(tmp_path: Path, monkeypatch, cli_runner):
    """A closed-file error while printing exits 1 with the recovery line.

    The emission is already recorded when the stdout line writer
    raises, so the column stands emitted and stderr tells the
    operator how to print the statements again.
    """
    import dataprune.cli.commands.emit as emit_module

    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)

    def closed_writer(lines):
        raise ValueError("I/O operation on closed file.")

    monkeypatch.setattr(emit_module, "_write_emit_output_lines", closed_writer)
    result = cli_runner.invoke(cli, _emit_args(store_path))
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert result.exit_code == 1, result.output
    assert "Emission recorded" in result.stderr
    assert "--include-emitted" in result.stderr
    assert "Traceback" not in result.stderr
    assert _state(store_path) == RecommendationState.EMITTED

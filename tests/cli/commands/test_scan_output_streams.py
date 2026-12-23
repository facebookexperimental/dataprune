# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan --output to a stream writes through the shell's descriptor.

A stream spelling is written through the open descriptor, never
reopened: a redirected stdin is never written (its file keeps its
bytes), and an appended stdout keeps the lines before the report.
A link that leads to a stream alias refuses instead of resolving
to the file at its end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import TESTS_DIR

_TABLE = "orders"
_UID = "model.test.orders"
_INPUT = b"precious input the shell redirected\n"


def _write_manifest(tmp_path: Path) -> Path:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            _UID: {
                "unique_id": _UID,
                "name": _TABLE,
                "resource_type": "model",
                "relation_name": "db.sch.orders",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": _TABLE,
                "columns": {"ok": {"name": "ok", "data_type": "INT"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _env() -> dict[str, str]:
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("COLUMNS", None)
    return env


def _scan(tmp_path: Path, output: str, *, stdin, stdout) -> tuple[int, bytes]:
    """Run scan in a child; returns (exit code, stderr)."""
    _write_manifest(tmp_path)
    argv = [
        sys.executable,
        "-m",
        "dataprune",
        "scan",
        "--adapter",
        "dbt",
        "--table",
        _TABLE,
        "--adapter-option",
        f"manifest={tmp_path / 'manifest.json'}",
        "--no-notify",
        "--store",
        str(tmp_path / "store.db"),
        "--output",
        output,
    ]
    proc = subprocess.run(
        argv,
        stdin=stdin,
        stdout=stdout,
        stderr=subprocess.PIPE,
        cwd=tmp_path,
        env=_env(),
        timeout=120,
    )
    return proc.returncode, proc.stderr


@pytest.mark.parametrize("spelling", ["/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"])
def test_scan_to_redirected_stdin_never_writes_the_input_file(tmp_path: Path, spelling: str):
    """--output naming stdin, redirected from a file: the scan fails and the file keeps its bytes."""
    if spelling.startswith("/proc/") and not Path("/proc/self/fd").is_dir():
        pytest.skip("needs /proc/self/fd")
    source = tmp_path / "input.txt"
    source.write_bytes(_INPUT)
    with open(source, "rb") as stdin:
        returncode, stderr = _scan(tmp_path, spelling, stdin=stdin, stdout=subprocess.PIPE)
    assert source.read_bytes() == _INPUT
    assert returncode != 0, stderr
    assert b"not open for writing" in stderr, stderr
    assert b"Traceback" not in stderr


def test_scan_to_appended_stdout_keeps_earlier_lines(tmp_path: Path):
    """--output /dev/stdout with stdout appended: the lines before the report survive."""
    log = tmp_path / "scan.log"
    log.write_bytes(b"EARLIER LINE 1\nEARLIER LINE 2\n")
    with open(log, "ab") as sink:
        returncode, stderr = _scan(tmp_path, "/dev/stdout", stdin=subprocess.DEVNULL, stdout=sink)
    assert returncode == 0, stderr
    data = log.read_bytes()
    assert data.startswith(b"EARLIER LINE 1\nEARLIER LINE 2\n"), data[:200]
    assert b"DataPrune Report" in data


def test_scan_through_a_link_to_stdin_refuses(tmp_path: Path):
    """A user's link to /dev/stdin refuses instead of reaching the redirected file."""
    source = tmp_path / "input.txt"
    source.write_bytes(_INPUT)
    link = tmp_path / "report.md"
    link.symlink_to("/dev/stdin")
    with open(source, "rb") as stdin:
        returncode, stderr = _scan(tmp_path, str(link), stdin=stdin, stdout=subprocess.PIPE)
    assert source.read_bytes() == _INPUT
    assert returncode != 0, stderr
    assert b"stream alias" in stderr, stderr
    assert link.is_symlink()


@pytest.mark.skipif(not Path("/dev/null").exists(), reason="needs /dev/null")
def test_scan_to_dev_null_writes(tmp_path: Path):
    """--output /dev/null is a device the writer accepts: the scan succeeds."""
    returncode, stderr = _scan(
        tmp_path, "/dev/null", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
    )
    assert returncode == 0, stderr
    assert b"system directory" not in stderr


@pytest.mark.skipif(not Path("/dev/null").exists(), reason="needs /dev/null")
def test_scan_through_a_link_to_dev_null_writes(tmp_path: Path):
    """A report path linked to /dev/null writes there, as before, and keeps the link."""
    link = tmp_path / "report.md"
    link.symlink_to("/dev/null")
    returncode, stderr = _scan(
        tmp_path, str(link), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
    )
    assert returncode == 0, stderr
    assert link.is_symlink()


def test_scan_to_its_own_terminal_writes(tmp_path: Path):
    """--output naming the pty that is the scan's stdout writes the report there."""
    import threading

    master, slave = os.openpty()
    chunks: list[bytes] = []

    def drain() -> None:
        while True:
            try:
                data = os.read(master, 65536)
            except OSError:
                return
            if not data:
                return
            chunks.append(data)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        terminal = os.ttyname(slave)
        returncode, stderr = _scan(tmp_path, terminal, stdin=subprocess.DEVNULL, stdout=slave)
    finally:
        os.close(slave)
        reader.join(timeout=10)
        os.close(master)
    assert returncode == 0, stderr
    assert b"DataPrune Report" in b"".join(chunks)


@pytest.mark.skipif(not Path("/dev/mem").exists(), reason="needs /dev/mem")
def test_scan_to_a_memory_device_refuses(tmp_path: Path):
    """--output /dev/mem refuses by device class, before the device is opened."""
    returncode, stderr = _scan(
        tmp_path, "/dev/mem", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
    )
    assert returncode != 0, stderr
    assert b"character device that is not a terminal" in stderr, stderr


def _scan_in_process_args(tmp_path: Path, output: str) -> list[str]:
    _write_manifest(tmp_path)
    return [
        "scan",
        "--adapter",
        "dbt",
        "--table",
        _TABLE,
        "--adapter-option",
        f"manifest={tmp_path / 'manifest.json'}",
        "--no-notify",
        "--store",
        str(tmp_path / "store.db"),
        "--output",
        output,
    ]


def test_scan_to_a_system_fifo_refuses(tmp_path: Path, cli_runner, monkeypatch):
    """--output naming a FIFO the system owns refuses, the same way runs export does."""
    import dataprune.core.file_output as file_output
    from dataprune.cli.app import cli

    devices = tmp_path / "stand-in-dev"
    devices.mkdir()
    monkeypatch.setattr(file_output, "_DEVICE_DIRECTORY", str(devices))
    monkeypatch.setattr(file_output, "_KERNEL_TREES", ())
    monkeypatch.setattr(file_output, "_ORDINARY_DIRECTORIES", ())
    monkeypatch.setattr(file_output, "_system_filesystems", set)
    control = devices / "initctl"
    os.mkfifo(control)
    reader = os.open(control, os.O_RDONLY | os.O_NONBLOCK)
    try:
        result = cli_runner.invoke(cli, _scan_in_process_args(tmp_path, str(control)))
    finally:
        os.close(reader)
    assert result.exit_code != 0, result.stderr
    assert "refusing to write to a FIFO or socket in a system directory" in result.stderr


def test_scan_to_a_user_fifo_writes(tmp_path: Path, cli_runner):
    """--output naming the user's own FIFO streams the report to its reader."""
    import threading

    from dataprune.cli.app import cli

    fifo = tmp_path / "report.fifo"
    os.mkfifo(fifo)
    received: list[bytes] = []

    def drain() -> None:
        with open(fifo, "rb") as handle:
            received.append(handle.read())

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    result = cli_runner.invoke(cli, _scan_in_process_args(tmp_path, str(fifo)))
    reader.join(timeout=30)
    assert result.exit_code == 0, result.stderr
    assert b"DataPrune Report" in b"".join(received)

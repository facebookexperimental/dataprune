# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`runs export --output` writes through open descriptors, never replacing them.

A descriptor spelling (`/dev/stderr`, `/dev/fd/N`, `/proc/self/fd/N`)
streams the JSONL through the open fd: nothing is opened, truncated
or replaced. A closed or read-only descriptor refuses before the
store is read.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

from helpers import TESTS_DIR, make_run_record, seed_run
from moved_clock import requires_no_libfaketime


def _env() -> dict[str, str]:
    env = dict(os.environ)
    root = str(TESTS_DIR.parent)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(root, "src"), root])
    return env


def _argv(store: Path, *extra: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "dataprune",
        "runs",
        "export",
        "--store",
        str(store),
        *extra,
    ]


def _seed_store(tmp_path: Path) -> Path:
    store = tmp_path / "rec.db"
    seed_run(
        store,
        make_run_record(["old_a"], table="t", run_id="run-first", discovered=1),
    )
    seed_run(
        store,
        make_run_record(["old_b"], table="t", run_id="run-second", discovered=1),
    )
    return store


def _expected_jsonl(store: Path, tmp_path: Path) -> bytes:
    """Export the store to a file; returns the exact expected stream bytes."""
    target = tmp_path / "expected.jsonl"
    proc = subprocess.run(
        _argv(store, "--output", str(target)),
        capture_output=True,
        cwd=tmp_path,
        env=_env(),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return target.read_bytes()


@contextlib.contextmanager
def _fd_numbered(fd: int, number: int):
    """Dup an open fd onto a fixed number, restoring the old occupant after."""
    saved = None
    with contextlib.suppress(OSError):
        saved = os.dup(number)
    os.dup2(fd, number)
    try:
        yield number
    finally:
        if saved is not None:
            os.dup2(saved, number)
            os.close(saved)
        else:
            os.close(number)


def test_output_dev_stderr_streams_jsonl_without_status(tmp_path: Path) -> None:
    """`--output /dev/stderr` and `--output /dev/fd/2` stream pure JSONL there."""
    store = _seed_store(tmp_path)
    expected = _expected_jsonl(store, tmp_path)
    assert expected.count(b"\n") == 2
    for spelling in ("/dev/stderr", "/dev/fd/2"):
        proc = subprocess.run(
            _argv(store, "--output", spelling),
            capture_output=True,
            cwd=tmp_path,
            env=_env(),
            timeout=60,
        )
        code, out, err = proc.returncode, proc.stdout, proc.stderr
        assert code == 0, err
        assert out == b"", (out, err)
        assert err == expected, (out, err)
        assert b"Exported" not in err, (out, err)


def test_output_fd3_appends_without_truncating(tmp_path: Path) -> None:
    """`--output /dev/fd/3` appends the JSONL after earlier content."""
    store = _seed_store(tmp_path)
    expected = _expected_jsonl(store, tmp_path)
    target = tmp_path / "out.jsonl"
    target.write_bytes(b'{"earlier": true}\n')
    with open(target, "ab") as sink, _fd_numbered(sink.fileno(), 3):
        proc = subprocess.run(
            _argv(store, "--output", "/dev/fd/3"),
            capture_output=True,
            cwd=tmp_path,
            env=_env(),
            pass_fds=(3,),
            timeout=60,
        )
    code, out, err = proc.returncode, proc.stdout, proc.stderr
    assert code == 0, err
    assert out == b"", (out, err)
    assert target.read_bytes() == b'{"earlier": true}\n' + expected
    assert b"Exported 2 run(s) to /dev/fd/3" in err, (out, err)


def test_output_proc_self_fd3_appends(tmp_path: Path) -> None:
    """`--output /proc/self/fd/3` behaves like `/dev/fd/3`."""
    store = _seed_store(tmp_path)
    expected = _expected_jsonl(store, tmp_path)
    target = tmp_path / "out.jsonl"
    target.write_bytes(b'{"earlier": true}\n')
    with open(target, "ab") as sink, _fd_numbered(sink.fileno(), 3):
        proc = subprocess.run(
            _argv(store, "--output", "/proc/self/fd/3"),
            capture_output=True,
            cwd=tmp_path,
            env=_env(),
            pass_fds=(3,),
            timeout=60,
        )
    code, out, err = proc.returncode, proc.stdout, proc.stderr
    assert code == 0, err
    assert out == b"", (out, err)
    assert target.read_bytes() == b'{"earlier": true}\n' + expected
    assert b"Exported 2 run(s) to /proc/self/fd/3" in err, (out, err)


@requires_no_libfaketime
def test_output_closed_fd_refuses_before_reading(tmp_path: Path) -> None:
    """A closed descriptor refuses with exit 1 and no output."""
    store = _seed_store(tmp_path)
    proc = subprocess.run(
        _argv(store, "--output", "/dev/fd/3"),
        capture_output=True,
        cwd=tmp_path,
        env=_env(),
        timeout=60,
    )
    code, out, err = proc.returncode, proc.stdout, proc.stderr
    assert code == 1, (out, err)
    assert out == b"", (out, err)
    assert b"/dev/fd/3 is closed or not writable" in err, (out, err)
    assert b"pass --output FILE" in err, (out, err)


def test_output_read_only_fd_refuses(tmp_path: Path) -> None:
    """A read-only descriptor refuses rather than failing mid-write."""
    store = _seed_store(tmp_path)
    target = tmp_path / "out.jsonl"
    target.write_bytes(b'{"earlier": true}\n')
    with open(target, "rb") as source, _fd_numbered(source.fileno(), 3):
        proc = subprocess.run(
            _argv(store, "--output", "/dev/fd/3"),
            capture_output=True,
            cwd=tmp_path,
            env=_env(),
            pass_fds=(3,),
            timeout=60,
        )
    code, out, err = proc.returncode, proc.stdout, proc.stderr
    assert code == 1, (out, err)
    assert out == b"", (out, err)
    assert target.read_bytes() == b'{"earlier": true}\n'
    assert b"/dev/fd/3 is closed or not writable" in err, (out, err)


def test_expected_stream_is_valid_jsonl(tmp_path: Path) -> None:
    """The stream the descriptor tests compare against parses as two runs."""
    store = _seed_store(tmp_path)
    expected = _expected_jsonl(store, tmp_path)
    rows = [json.loads(line) for line in expected.decode("utf-8").splitlines()]
    assert [row["run_id"] for row in rows] == ["run-first", "run-second"]

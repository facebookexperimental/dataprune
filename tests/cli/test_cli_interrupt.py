# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Ctrl-C exits 130 with no traceback, mid-scan and during startup.

Both tests drive the real entry point (`dataprune._entry:main`) in a
subprocess. Each is deterministic: the child signals readiness the
moment the signal can only land where the entry point handles it, and
the test sends SIGINT only after seeing that marker (with a generous
timeout), so a slow import on a loaded CI machine can never make the
signal land during startup instead of in the window under test.
"""

from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from helpers import TESTS_DIR

ROOT = TESTS_DIR.parent
_MARKER = b"SLOW_PROVIDER_READY"
_STARTUP_MARKER = b"STARTUP_ENTRY_READY"
_PRELOADED_MARKER = b"CLI_PRELOADED"
_READY_TIMEOUT = 120.0
_EXIT_TIMEOUT = 180.0
_KILL_TIMEOUT = 60.0
_JOIN_TIMEOUT = 60.0


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env.pop("PYTHONWARNINGS", None)
    return env


def _reset_sigint() -> None:
    """Reset SIGINT to its default disposition in the child (POSIX).

    A test runner started as a background job inherits SIG_IGN for
    SIGINT, and Python keeps the ignored disposition — the child
    would then never raise KeyboardInterrupt. Resetting in the
    child makes the test independent of how the runner was started.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _assert_clean_interrupt(proc: subprocess.Popen, out: bytes) -> None:
    assert proc.returncode in (130, -signal.SIGINT), (
        f"exit {proc.returncode}: {out.decode(errors='replace')}"
    )
    assert b"Traceback" not in out
    assert b"Aborted!" not in out
    assert b"KeyboardInterrupt" not in out


def _write_slow_plugin(plugin_dir: Path) -> None:
    """A `slowtest` adapter plugin: its provider signals readiness,
    then sleeps, so the test interrupts inside the provider."""
    package = plugin_dir / "slowtest_dp"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import atexit\n"
        "import os\n"
        "import signal\n"
        "import time\n"
        "from dataprune.adapters.duckdb_adapter import DuckDBAdapter\n"
        "\n"
        "\n"
        "if os.environ.get('SLOWTEST_EXIT_SIGINT') == '1':\n"
        "    def _exit_sigint():\n"
        "        # A Ctrl-C arriving after sys.exit(130) begins: with\n"
        "        # SIGINT reset to SIG_DFL the process dies by the\n"
        "        # signal at once; with the Python handler still\n"
        "        # installed it raises here, and Python prints\n"
        "        # 'Exception ignored in atexit callback'.\n"
        "        os.kill(os.getpid(), signal.SIGINT)\n"
        "        time.sleep(0.2)\n"
        "        print('AFTER_EXIT_SIGINT', flush=True)\n"
        "\n"
        "    atexit.register(_exit_sigint)\n"
        "\n"
        "\n"
        "class Slow(DuckDBAdapter):\n"
        "    def get_column_usage(self, table, window_days):\n"
        '        print("SLOW_PROVIDER_READY", flush=True)\n'
        "        time.sleep(30)\n"
        "        return super().get_column_usage(table, window_days)\n",
        encoding="utf-8",
    )
    dist_info = plugin_dir / "slowtest_dp-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: slowtest-dp\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[dataprune.adapters]\nslowtest = slowtest_dp:Slow\n",
        encoding="utf-8",
    )
    (dist_info / "top_level.txt").write_text("slowtest_dp\n", encoding="utf-8")


def _spawn_reader(proc: subprocess.Popen) -> tuple[queue.Queue[bytes], threading.Thread]:
    lines: queue.Queue[bytes] = queue.Queue()

    def _read() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                lines.put(line)
        finally:
            # The reader owns the pipe once it starts: closing it here
            # leaves no unclosed stream when the child is gone.
            proc.stdout.close()

    thread = threading.Thread(target=_read, daemon=True)
    thread.start()
    return lines, thread


def _wait_for_marker(
    lines: queue.Queue[bytes], marker: bytes, timeout: float
) -> tuple[list[bytes], bool]:
    out: list[bytes] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return out, False
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty:
            return out, False
        out.append(line)
        if marker in line:
            return out, True


def _drain(lines: queue.Queue[bytes]) -> list[bytes]:
    out: list[bytes] = []
    while True:
        try:
            out.append(lines.get_nowait())
        except queue.Empty:
            return out


def _wait_for_exit(proc: subprocess.Popen, timeout: float, *, what: str) -> None:
    """Wait for the child to exit, polling in slices.

    Polling, not one fixed wait: a scheduling delay that pushes the
    test process past the deadline still sees an exit that already
    happened, instead of failing a child that exited on time. Only
    a final poll showing the child still alive fails it.
    """
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        try:
            proc.wait(timeout=max(0.0, min(1.0, remaining)))
            return
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                if proc.poll() is not None:
                    return
                proc.kill()
                pytest.fail(f"child did not exit after {what}")


def test_ctrl_c_mid_scan_exits_130(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    _write_slow_plugin(plugin_dir)
    env = _env()
    env["PYTHONPATH"] = os.pathsep.join([str(plugin_dir), str(ROOT / "src"), str(ROOT)])
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", "scan", "--adapter", "slowtest", "--no-notify"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        env=env,
        preexec_fn=_reset_sigint if os.name == "posix" else None,
    )
    assert proc.stdout is not None
    lines, thread = _spawn_reader(proc)
    out, found = _wait_for_marker(lines, _MARKER, _READY_TIMEOUT)
    if not found:
        proc.kill()
        _wait_for_exit(proc, _KILL_TIMEOUT, what="SIGKILL")
        thread.join(timeout=_JOIN_TIMEOUT)
        out += _drain(lines)
        pytest.fail(
            "slow provider never signaled readiness within "
            f"{_READY_TIMEOUT}s; output so far: {b''.join(out)!r}"
        )
    proc.send_signal(signal.SIGINT)
    _wait_for_exit(proc, _EXIT_TIMEOUT, what="SIGINT")
    thread.join(timeout=_JOIN_TIMEOUT)
    out += _drain(lines)
    _assert_clean_interrupt(proc, b"".join(out))


def test_ctrl_c_during_exit_prints_no_traceback(tmp_path: Path) -> None:
    """A Ctrl-C arriving after the 130 exit begins prints no traceback.

    The slow fake registers an atexit callback that signals its own
    process once the first Ctrl-C has driven the CLI to ``sys.exit(130)``.
    With SIGINT reset to the default disposition the process dies by the
    signal at once (-SIGINT) and the callback's marker never prints.
    With the Python handler still installed the signal raises inside the
    atexit callback and Python prints "Exception ignored in atexit
    callback" with a traceback. With SIG_IGN instead of SIG_DFL the
    signal would be ignored, the callback would run to completion and
    print the marker, and the exit would be 130 — so the marker's
    absence and the -SIGINT exit together lock in SIG_DFL.
    """
    plugin_dir = tmp_path / "plugin"
    _write_slow_plugin(plugin_dir)
    env = _env()
    env["PYTHONPATH"] = os.pathsep.join([str(plugin_dir), str(ROOT / "src"), str(ROOT)])
    env["SLOWTEST_EXIT_SIGINT"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "dataprune", "scan", "--adapter", "slowtest", "--no-notify"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        env=env,
        preexec_fn=_reset_sigint if os.name == "posix" else None,
    )
    assert proc.stdout is not None
    lines, thread = _spawn_reader(proc)
    out, found = _wait_for_marker(lines, _MARKER, _READY_TIMEOUT)
    if not found:
        proc.kill()
        _wait_for_exit(proc, _KILL_TIMEOUT, what="SIGKILL")
        thread.join(timeout=_JOIN_TIMEOUT)
        out += _drain(lines)
        pytest.fail(
            "slow provider never signaled readiness within "
            f"{_READY_TIMEOUT}s; output so far: {b''.join(out)!r}"
        )
    proc.send_signal(signal.SIGINT)
    _wait_for_exit(proc, _EXIT_TIMEOUT, what="SIGINT")
    thread.join(timeout=_JOIN_TIMEOUT)
    out += _drain(lines)
    data = b"".join(out)
    _assert_clean_interrupt(proc, data)
    assert b"AFTER_EXIT_SIGINT" not in data, "atexit callback ran to completion (SIG_IGN?)"
    assert proc.returncode == -signal.SIGINT, (
        f"expected death by SIGINT (-SIGINT), got exit {proc.returncode}"
    )


def _wait_for_startup_outcome(lines: queue.Queue[bytes], timeout: float) -> tuple[list[bytes], str]:
    """Wait for the startup harness's verdict: ready, preloaded, or timeout."""
    out: list[bytes] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return out, "timeout"
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty:
            return out, "timeout"
        out.append(line)
        if _STARTUP_MARKER in line:
            return out, "ready"
        if _PRELOADED_MARKER in line:
            return out, "preloaded"


def _traceback_is_harness_only(out: bytes) -> bool:
    """True when a traceback's frames are all from the -c harness.

    The harness prints the ready marker after every pre-main import,
    so a SIGINT sent after the marker can only land in the sliver
    between the marker and main() — whose frames are ``<string>`` —
    or inside main(), whose frames name product files. The first is
    a missed window (retry); anything else is a real failure.
    """
    text = out.decode(errors="replace")
    if "Traceback (most recent call last):" not in text:
        return False
    files = re.findall(r'File "([^"]+)"', text)
    return bool(files) and all(frame == "<string>" for frame in files)


def test_ctrl_c_during_startup_exits_130(tmp_path: Path) -> None:
    # An interrupt landing in the CLI import must exit 130 without a
    # traceback. No handler exists before main(): a SIGINT during the
    # interpreter's import of dataprune/__init__ or dataprune/_entry
    # prints the interpreter's own traceback and exits 1, and that
    # window is not the product's to judge. So the child prints a
    # marker once those imports are done, the test sends SIGINT only
    # after the marker, and only runs where the signal landed inside
    # main() are judged. The harness also proves the CLI import is
    # deferred to main(): if dataprune.cli is already in sys.modules
    # when the entry point loads, the slow import is already over
    # and a later SIGINT would land in the help path — that fails
    # immediately instead of passing vacuously. A traceback confined
    # to the -c harness means the signal landed in the sliver between
    # the marker and main(); an exit of 0 means help already printed
    # before the signal. Both are retried, never failed.
    script = textwrap.dedent(
        """
        import sys
        sys.argv = ["dataprune", "--help"]
        from dataprune._entry import main
        print("CLI_PRELOADED" if "dataprune.cli.app" in sys.modules else "STARTUP_ENTRY_READY", flush=True)
        main()
        """
    )
    for _ in range(8):
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=tmp_path,
            env=_env(),
            preexec_fn=_reset_sigint if os.name == "posix" else None,
        )
        assert proc.stdout is not None
        lines, thread = _spawn_reader(proc)
        out, outcome = _wait_for_startup_outcome(lines, _READY_TIMEOUT)
        if outcome == "preloaded":
            proc.kill()
            _wait_for_exit(proc, _KILL_TIMEOUT, what="SIGKILL")
            thread.join(timeout=_JOIN_TIMEOUT)
            pytest.fail(
                "dataprune.cli.app was already imported when the entry point "
                "loaded: the CLI import is not deferred to main()"
            )
        if outcome == "timeout":
            proc.kill()
            _wait_for_exit(proc, _KILL_TIMEOUT, what="SIGKILL")
            thread.join(timeout=_JOIN_TIMEOUT)
            out += _drain(lines)
            pytest.fail(f"child never reached the entry point; output so far: {b''.join(out)!r}")
        proc.send_signal(signal.SIGINT)
        _wait_for_exit(proc, _EXIT_TIMEOUT, what="SIGINT")
        thread.join(timeout=_JOIN_TIMEOUT)
        out += _drain(lines)
        data = b"".join(out)
        if proc.returncode == 0:
            continue  # help printed before the signal: missed window
        if b"Traceback" in data and _traceback_is_harness_only(data):
            continue  # landed in the sliver between marker and main()
        _assert_clean_interrupt(proc, data)
        return
    pytest.skip(
        "every SIGINT missed the CLI entry point's handling in 8 attempts "
        "(landed before main() started or after it exited)"
    )


def test_console_script_entry_point_is_lazy() -> None:
    """The console script must point at the lazy _entry, not dataprune.cli.app.

    The startup test's harness calls _entry.main; if the installed
    script pointed at dataprune.cli.app:main instead, the real command
    would import the CLI eagerly at script startup (the previous
    shape) and the harness would not catch it.
    """
    import tomllib

    with (ROOT / "pyproject.toml").open("rb") as handle:
        scripts = tomllib.load(handle)["project"]["scripts"]
    assert scripts["dataprune"] == "dataprune._entry:main"

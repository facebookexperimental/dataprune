# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Ctrl-C with in-flight Snowflake workers exits 130 promptly, with no traceback.

Drives the real entry point (``dataprune._entry:main``) in a
subprocess against a plugin Snowflake adapter whose fake connection
blocks every read until cancelled by request id (the real connector
shape: a running query has a request id but no query id yet, and
connection close does not abort it). The tests signal readiness
the moment a worker blocks. One test sends a single SIGINT and
asserts a prompt exit at 130, no traceback, no statement starting
after the signal, and a cancel issued for the in-flight reads; a
second SIGINT would interrupt the drain and mask a broken cancel,
so the prompt-exit test sends exactly one. Another test sends
three SIGINTs and asserts the same clean exit. A further test has
a worker thread signal itself, simulating kernel delivery of
SIGINT to a worker thread. Another has a cancel thread signal
itself during a hung cancel.

Promptness finer than "exits instead of hanging" is proved by the
statement log, not by exit wall time: the log's CANCEL stamps and
the CONNECTION_CLOSE marker (connection close runs after the cancel
round) measure the cancel round inside the child, excluding
interpreter shutdown and runner load.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from helpers import TESTS_DIR

ROOT = TESTS_DIR.parent
_MARKER = b"SLOW_SF_READY"
_READY_TIMEOUT = 60.0
_EXIT_TIMEOUT = 30.0
# Exit bound for "exits instead of hanging": well under the 60 s a
# hung cancel would block, far above the 2 s cancel deadline plus
# interpreter shutdown under load. Promptness finer than this is
# proved by the statement log (see _cancel_round_seconds), not by
# this wall-time bound, so load cannot flake it.
_NOT_HUNG_SECONDS = 15.0


def _env(plugin_dir: Path, tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(plugin_dir), str(ROOT / "src"), str(ROOT)])
    env.pop("PYTHONWARNINGS", None)
    env["SNOWFLAKE_ACCOUNT"] = "acct"
    env["SNOWFLAKE_USER"] = "user"
    env["SNOWFLAKE_PASSWORD"] = "pass"
    env["SNOWFLAKE_DATABASE"] = "DATAPRUNE_DEMO"
    env["SNOWFLAKE_SCHEMA"] = "DEMO"
    env["SLOW_SF_LOG"] = str(tmp_path / "statements.log")
    return env


def _write_slow_plugin(plugin_dir: Path) -> None:
    """A ``slowsf`` adapter plugin: its fake connection blocks reads until cancelled."""
    package = plugin_dir / "slowsf_plugin"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import datetime\n"
        "import os\n"
        "import signal\n"
        "import threading\n"
        "import time\n"
        "import uuid\n"
        "\n"
        "from dataprune.adapters.snowflake import SnowflakeAdapter\n"
        "\n"
        "_READY = threading.Event()\n"
        "_LOG = os.environ.get('SLOW_SF_LOG', '')\n"
        "_HANG_CANCEL = os.environ.get('SLOW_SF_CANCEL_HANG') == '1'\n"
        "_SELF_SIGINT = os.environ.get('SLOW_SF_SELF_SIGINT') == '1'\n"
        "_CANCEL_SELF_SIGINT = os.environ.get('SLOW_SF_CANCEL_SELF_SIGINT') == '1'\n"
        "_CANCEL_SIGNAL_STATE = {'sent': False}\n"
        "_CANCEL_SIGNAL_LOCK = threading.Lock()\n"
        "\n"
        "\n"
        "def _log(sql):\n"
        "    if _LOG:\n"
        "        with open(_LOG, 'a', encoding='utf-8') as fh:\n"
        "            fh.write(f'{time.monotonic():.6f} {sql}\\n')\n"
        "\n"
        "\n"
        "def _format_param(value):\n"
        "    if value is None:\n"
        "        return 'NULL'\n"
        "    if isinstance(value, bool):\n"
        "        return 'TRUE' if value else 'FALSE'\n"
        "    if isinstance(value, (int, float)):\n"
        "        return repr(value)\n"
        "    if isinstance(value, datetime.datetime):\n"
        "        return \"'\" + value.strftime('%Y-%m-%d %H:%M:%S') + \"'\"\n"
        "    if isinstance(value, datetime.date):\n"
        '        return "\'" + value.isoformat() + "\'"\n'
        "    return \"'\" + str(value).replace('\\\\', '\\\\\\\\').replace(\"'\", \"\\\\'\") + \"'\"\n"
        "\n"
        "\n"
        "def _interpolate(sql, params):\n"
        "    # Client-side pyformat interpolation, as the real\n"
        "    # connector does it: the server (and a strict cancel)\n"
        "    # sees this text, never the %s template.\n"
        "    if not params:\n"
        "        return sql\n"
        "    parts = sql.split('%s')\n"
        "    out = [parts[0]]\n"
        "    for i, value in enumerate(params):\n"
        "        out.append(_format_param(value))\n"
        "        out.append(parts[i + 1])\n"
        "    return ''.join(out)\n"
        "\n"
        "\n"
        "class _Cursor:\n"
        "    # Real connector shape (snowflake/connector/cursor.py):\n"
        "    # _request_id is assigned at execute start, before the\n"
        "    # request is sent; _sfqid only after execute returns.\n"
        "    # So a running query has a request id but no query id.\n"
        "    def __init__(self, conn):\n"
        "        self._conn = conn\n"
        "        self.description = []\n"
        "        self._sfqid = None\n"
        "        self._request_id = None\n"
        "        self._event = threading.Event()\n"
        "        self._clocked = False\n"
        "\n"
        "    @property\n"
        "    def sfqid(self):\n"
        "        return self._sfqid\n"
        "\n"
        "    def _preprocess_pyformat_query(self, sql, params=None):\n"
        "        return _interpolate(sql, params)\n"
        "\n"
        "    def execute(self, sql, params=None):\n"
        "        if sql == 'SELECT CURRENT_TIMESTAMP()':\n"
        "            # The warehouse clock check is a trivial\n"
        "            # round-trip: only the slow reads block (and\n"
        "            # only they set READY and log).\n"
        "            self._clocked = True\n"
        "            return self\n"
        "        # The server sees the interpolated text, so the\n"
        "        # log and the cancel registry record it, not the\n"
        "        # %s template.\n"
        "        sent = self._preprocess_pyformat_query(sql, params)\n"
        "        _log(sent)\n"
        "        self._request_id = uuid.uuid4()\n"
        "        self._conn._register(self, sent, self._request_id)\n"
        "        try:\n"
        "            if not _READY.is_set():\n"
        "                _READY.set()\n"
        "                # Unbuffered, lock-free write: this runs on a\n"
        "                # daemon worker, and a buffered print here can\n"
        "                # abort the child at shutdown if the worker\n"
        "                # still holds the stdout buffer lock.\n"
        "                os.write(1, b'SLOW_SF_READY\\n')\n"
        "                if _SELF_SIGINT:\n"
        "                    # Simulate kernel delivery to a worker\n"
        "                    # thread: give the main thread time to\n"
        "                    # block in its wait first, then unblock\n"
        "                    # SIGINT on this worker (the product\n"
        "                    # masks it) and signal this thread. A\n"
        "                    # signal landing before the wait would\n"
        "                    # raise immediately and pass on a broken\n"
        "                    # build. The main thread must still\n"
        "                    # notice via its timed wait slices.\n"
        "                    time.sleep(0.3)\n"
        "                    signal.pthread_sigmask(\n"
        "                        signal.SIG_UNBLOCK, {signal.SIGINT}\n"
        "                    )\n"
        "                    _log('SELF_SIGINT')\n"
        "                    signal.pthread_kill(\n"
        "                        threading.get_ident(), signal.SIGINT\n"
        "                    )\n"
        "            # 60 s: the fake statement must outlive the test's\n"
        "            # signal latency under load — a shorter wait lets\n"
        "            # the worker time out before a starved parent's\n"
        "            # SIGINT, so no cancel ever runs.\n"
        "            if not self._event.wait(timeout=60):\n"
        "                raise TimeoutError('no cancel arrived')\n"
        "            raise RuntimeError('query cancelled')\n"
        "        finally:\n"
        "            self._conn._unregister(self._request_id)\n"
        "            # Only a normally-returning execute assigns the\n"
        "            # query id; cancelled/timeout raises leave None.\n"
        "            # (Unreachable here: every blocked read raises.)\n"
        "\n"
        "    def fetchall(self):\n"
        "        if self._clocked:\n"
        "            return [(datetime.datetime.now(datetime.timezone.utc),)]\n"
        "        return []\n"
        "\n"
        "    def close(self):\n"
        "        pass\n"
        "\n"
        "\n"
        "class _Connection:\n"
        "    # Real connector shape (connection.py:_cancel_query):\n"
        "    # cancel by the exact SQL the server saw (interpolated)\n"
        "    # plus request id; a template sqlText matches nothing.\n"
        "    # Connection close does NOT abort running queries. The\n"
        "    # default paramstyle is pyformat.\n"
        "    is_pyformat = True\n"
        "\n"
        "    def __init__(self):\n"
        "        self._lock = threading.Lock()\n"
        "        self._inflight = {}\n"
        "\n"
        "    def cursor(self):\n"
        "        return _Cursor(self)\n"
        "\n"
        "    def _register(self, cursor, sql, request_id):\n"
        "        with self._lock:\n"
        "            self._inflight[request_id] = (cursor, sql, cursor._event)\n"
        "\n"
        "    def _unregister(self, request_id):\n"
        "        with self._lock:\n"
        "            self._inflight.pop(request_id, None)\n"
        "\n"
        "    def _cancel_query(self, sql, request_id):\n"
        "        with self._lock:\n"
        "            entry = self._inflight.get(request_id)\n"
        "        if entry is None or entry[1] != sql:\n"
        "            return {'success': False}\n"
        "        _log(f'CANCEL {request_id}')\n"
        "        if _CANCEL_SELF_SIGINT:\n"
        "            # Simulate kernel delivery to a cancel thread:\n"
        "            # let the main thread enter the join first, then\n"
        "            # make sure SIGINT is unblocked on this thread\n"
        "            # and signal it. Without the pause the signal\n"
        "            # could land before the join starts, and the\n"
        "            # test would pass on a broken build. The main\n"
        "            # thread's sliced join must still notice promptly.\n"
        "            # Only the first cancel thread signals: a second\n"
        "            # signal straddling the main thread's consumption\n"
        "            # of the first would surface as a second\n"
        "            # KeyboardInterrupt during shutdown.\n"
        "            with _CANCEL_SIGNAL_LOCK:\n"
        "                _send = not _CANCEL_SIGNAL_STATE['sent']\n"
        "                _CANCEL_SIGNAL_STATE['sent'] = True\n"
        "            if _send:\n"
        "                time.sleep(0.5)\n"
        "                signal.pthread_sigmask(\n"
        "                    signal.SIG_UNBLOCK, {signal.SIGINT}\n"
        "                )\n"
        "                _log('CANCEL_SELF_SIGINT')\n"
        "                signal.pthread_kill(\n"
        "                    threading.get_ident(), signal.SIGINT\n"
        "                )\n"
        "        if _HANG_CANCEL:\n"
        "            time.sleep(60)\n"
        "        entry[2].set()\n"
        "        return {'success': True}\n"
        "\n"
        "    def close(self):\n"
        "        # Test-only marker: adapter close() calls this after the\n"
        "        # cancel round, so its stamp marks the round's end.\n"
        "        _log('CONNECTION_CLOSE')\n"
        "\n"
        "\n"
        "class Slow(SnowflakeAdapter):\n"
        "    @classmethod\n"
        "    def driver_available(cls):\n"
        "        return True\n"
        "\n"
        "    def _connect(self):\n"
        "        return self._session.connect(lambda: _Connection(), lambda conn: None)\n",
        encoding="utf-8",
    )
    dist_info = plugin_dir / "slowsf_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: slowsf-plugin\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[dataprune.adapters]\nslowsf = slowsf_plugin:Slow\n",
        encoding="utf-8",
    )
    (dist_info / "top_level.txt").write_text("slowsf_plugin\n", encoding="utf-8")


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


def _reset_sigint() -> None:
    """Reset SIGINT to its default disposition in the child (POSIX).

    A test runner started as a background job inherits SIG_IGN for
    SIGINT, and Python keeps the ignored disposition — the child
    would then never raise KeyboardInterrupt. Resetting in the
    child makes the test independent of how the runner was started.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _start_child(
    tmp_path: Path,
    *,
    hang_cancel: bool = False,
    self_sigint: bool = False,
    cancel_self_sigint: bool = False,
) -> tuple[subprocess.Popen, queue.Queue[bytes], threading.Thread, float]:
    """Start the slow scan; return (proc, lines, reader, ready_time)."""
    plugin_dir = tmp_path / "plugin"
    _write_slow_plugin(plugin_dir)
    env = _env(plugin_dir, tmp_path)
    if hang_cancel:
        env["SLOW_SF_CANCEL_HANG"] = "1"
    if self_sigint:
        env["SLOW_SF_SELF_SIGINT"] = "1"
    if cancel_self_sigint:
        env["SLOW_SF_CANCEL_SELF_SIGINT"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dataprune",
            "scan",
            "--adapter",
            "slowsf",
            "--table",
            "WIDE_EVENTS",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        env=env,
        preexec_fn=_reset_sigint if os.name == "posix" else None,
    )
    lines, thread = _spawn_reader(proc)
    out, found = _wait_for_marker(lines, _MARKER, _READY_TIMEOUT)
    if not found:
        proc.kill()
        proc.wait(timeout=10)
        thread.join(timeout=10)
        out += _drain(lines)
        pytest.fail(
            "slow Snowflake worker never signaled readiness within "
            f"{_READY_TIMEOUT}s; output so far: {b''.join(out)!r}"
        )
    return proc, lines, thread, time.monotonic()


def _assert_clean_exit(
    proc: subprocess.Popen,
    lines: queue.Queue[bytes],
    thread: threading.Thread,
    sigint_at: float,
    max_latency: float,
) -> bytes:
    try:
        proc.wait(timeout=_EXIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("child did not exit after SIGINT")
    thread.join(timeout=10)
    out = _drain(lines)
    blob = b"".join(out)
    assert proc.returncode in (130, -signal.SIGINT), f"exit {proc.returncode}: {blob!r}"
    assert b"Traceback" not in blob
    assert b"Aborted!" not in blob
    assert b"KeyboardInterrupt" not in blob
    assert time.monotonic() - sigint_at < max_latency, "exit after SIGINT took too long"
    return blob


def _assert_no_statements_after(tmp_path: Path, sigint_at: float) -> list[str]:
    """Statements that started after the cancel round began, excluding markers.

    The first CANCEL stamp marks the round start: any later non-marker
    statement started during cleanup. No grace window is needed — the
    log's in-child timestamps mark the round start. Without a
    CANCEL (round never started), fall back to the signal plus 1 s.
    """
    entries = _log_entries(tmp_path)
    cancels = [stamp for stamp, sql in entries if sql.startswith("CANCEL ")]
    cutoff = cancels[0] if cancels else sigint_at + 1.0
    return [
        sql
        for stamp, sql in entries
        if stamp > cutoff
        and not sql.startswith("CANCEL ")
        and sql not in ("CONNECTION_CLOSE", "SELF_SIGINT", "CANCEL_SELF_SIGINT")
    ]


def _log_entries(tmp_path: Path) -> list[tuple[float, str]]:
    """(monotonic stamp, text) per statement-log line."""
    entries = []
    for line in (tmp_path / "statements.log").read_text(encoding="utf-8").splitlines():
        stamp, _, sql = line.partition(" ")
        entries.append((float(stamp), sql))
    return entries


def _wait_for_log_stamp(tmp_path: Path, prefix: str, timeout: float = 10.0) -> float:
    """Stamp of the first statement-log line starting with ``prefix``."""
    deadline = time.monotonic() + timeout
    log_path = tmp_path / "statements.log"
    while time.monotonic() < deadline:
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                stamp, _, sql = line.partition(" ")
                if sql.startswith(prefix):
                    return float(stamp)
        time.sleep(0.01)
    pytest.fail(f"no {prefix!r} line in statement log within {timeout}s")
    raise AssertionError("unreachable")


def _cancel_request_ids(entries: list[tuple[float, str]]) -> list[str]:
    return [sql.split(" ", 1)[1] for _, sql in entries if sql.startswith("CANCEL ")]


def _assert_single_cancel_per_request(entries: list[tuple[float, str]]) -> None:
    """Each in-flight request is cancelled at most once.

    The cancel round clears the registry when it starts, so a
    re-entrant or exit-backstop close finds it empty and issues no
    second CANCEL. A duplicate CANCEL for one request id is the
    structural proof that the backstop re-entered the wait.
    """
    seen: set[str] = set()
    for request_id in _cancel_request_ids(entries):
        assert request_id not in seen, f"request {request_id} cancelled twice"
        seen.add(request_id)


def _connection_close_stamp(entries: list[tuple[float, str]]) -> float:
    """Stamp of the CONNECTION_CLOSE marker (close runs after the cancel round)."""
    for stamp, sql in entries:
        if sql == "CONNECTION_CLOSE":
            return stamp
    raise AssertionError("no CONNECTION_CLOSE in statement log")


def _cancel_round_seconds(entries: list[tuple[float, str]]) -> float:
    """In-child span of the cancel round: first CANCEL to connection close.

    Measured inside the child, so interpreter shutdown and runner
    load after exit are excluded. A round whose cancels succeed is
    milliseconds; one that waits the full 2 s deadline measures ~2 s.
    """
    cancels = [stamp for stamp, sql in entries if sql.startswith("CANCEL ")]
    assert cancels, "no CANCEL in statement log"
    return _connection_close_stamp(entries) - cancels[0]


def test_ctrl_c_with_inflight_workers_exits_promptly(tmp_path: Path) -> None:
    """One Ctrl-C exits promptly because the in-flight reads are cancelled by request id.

    A single SIGINT is essential here: a second one would interrupt
    the drain and mask a broken cancel (the process would still exit
    via the entry point's handler). The cancel itself is proved by
    the CANCEL lines in the statement log. That the round ends well
    before the 2 s deadline is proved by the in-child span from
    the first CANCEL to connection close, not by exit latency.
    """
    proc, lines, thread, _ready_at = _start_child(tmp_path)
    sigint_at = time.monotonic()
    proc.send_signal(signal.SIGINT)
    _assert_clean_exit(proc, lines, thread, sigint_at, max_latency=_NOT_HUNG_SECONDS)
    assert _assert_no_statements_after(tmp_path, sigint_at) == []
    entries = _log_entries(tmp_path)
    _assert_single_cancel_per_request(entries)
    # The cancels succeed immediately, so the round must end well
    # before the 2 s deadline: a close that waited the full
    # deadline would measure ~2 s here.
    assert _cancel_round_seconds(entries) < 1.5, "cancel round waited out the deadline"


def test_sigint_to_worker_thread_starts_cancel_round(tmp_path: Path) -> None:
    """SIGINT delivered to a worker thread still starts the cancel round within 1 s.

    The kernel may deliver a process-directed SIGINT to any thread.
    If it lands on a prefetch worker, the scan's main thread — blocked
    in its in-flight read — must still notice it via its timed wait
    slices, unwind, and start the cancel round. The fake worker sends
    the signal to itself; the parent sends none. Promptness is proved
    by log timestamps (cancel span under 1 s), not by exit latency.
    """
    proc, lines, thread, _ready_at = _start_child(tmp_path, self_sigint=True)
    sigint_at = _wait_for_log_stamp(tmp_path, "SELF_SIGINT")
    _assert_clean_exit(proc, lines, thread, sigint_at, max_latency=_NOT_HUNG_SECONDS)
    assert _assert_no_statements_after(tmp_path, sigint_at) == []
    entries = _log_entries(tmp_path)
    cancels = [stamp for stamp, sql in entries if sql.startswith("CANCEL ")]
    assert cancels, "no CANCEL in statement log"
    assert cancels[0] - sigint_at < 1.0, "cancel round did not start within 1 s of the signal"


def test_sigint_to_cancel_thread_cuts_join_short(tmp_path: Path) -> None:
    """SIGINT delivered to a cancel thread still cuts the cancel-round join short.

    The cancel round joins its cancel threads; a single join up to the
    2 s deadline would only notice an interrupt that landed on another
    thread when the deadline expired. The fake's cancel threads signal
    themselves during a hung cancel; the main thread's sliced join must
    notice within one slice, so connection close follows the
    self-signal by under 1 s. The parent sends one SIGINT to start the
    round; the self-signal is the interrupt the join must notice.
    """
    proc, lines, thread, _ready_at = _start_child(
        tmp_path, hang_cancel=True, cancel_self_sigint=True
    )
    sigint_at = time.monotonic()
    proc.send_signal(signal.SIGINT)
    _assert_clean_exit(proc, lines, thread, sigint_at, max_latency=_NOT_HUNG_SECONDS)
    assert _assert_no_statements_after(tmp_path, sigint_at) == []
    entries = _log_entries(tmp_path)
    markers = [stamp for stamp, sql in entries if sql == "CANCEL_SELF_SIGINT"]
    assert markers, "no CANCEL_SELF_SIGINT in statement log"
    assert _connection_close_stamp(entries) - markers[0] < 1.0, (
        "cancel-round join did not notice the interrupt"
    )


def test_triple_ctrl_c_with_hung_cancel_exits_cleanly(tmp_path: Path) -> None:
    """Three Ctrl-C with a hung cancel endpoint exit 130 with no traceback.

    The first interrupt starts the cancel round; the second stops
    the wait; the exit backstop must not re-enter the wait — the
    first round cleared the registry when it started. Without
    that, the third interrupt lands in the exit-backstop join and
    prints an atexit traceback. Non-re-entry is proved
    structurally (no request is cancelled twice), and the
    second interrupt cutting the wait short is proved by
    connection close following it promptly, measured from the
    second signal's own send time.
    """
    proc, lines, thread, _ready_at = _start_child(tmp_path, hang_cancel=True)
    sigint_at = time.monotonic()
    proc.send_signal(signal.SIGINT)
    time.sleep(0.5)
    second_at = time.monotonic()
    with contextlib.suppress(ProcessLookupError):
        # Already gone: cleanup was faster than the next signal.
        proc.send_signal(signal.SIGINT)
    time.sleep(0.5)
    third_at = time.monotonic()
    with contextlib.suppress(ProcessLookupError):
        proc.send_signal(signal.SIGINT)
    _assert_clean_exit(proc, lines, thread, sigint_at, max_latency=_NOT_HUNG_SECONDS)
    assert _assert_no_statements_after(tmp_path, sigint_at) == []
    entries = _log_entries(tmp_path)
    assert _cancel_request_ids(entries), "no CANCEL in statement log"
    _assert_single_cancel_per_request(entries)
    # A close that swallowed the second interrupt and waited out
    # the 2 s deadline would close ~1.5 s after it, not promptly.
    assert _connection_close_stamp(entries) - second_at < 1.0, (
        "second interrupt did not cut the cancel wait short"
    )
    # The close must precede the third signal: otherwise the third
    # signal, not the second, ended the wait.
    assert _connection_close_stamp(entries) < third_at, "close did not precede the third signal"


def test_repeated_ctrl_c_exits_cleanly(tmp_path: Path) -> None:
    """Second and third Ctrl-C during exit also exit 130 with no traceback."""
    proc, lines, thread, _ready_at = _start_child(tmp_path)
    sigint_at = time.monotonic()
    proc.send_signal(signal.SIGINT)
    # Send the repeats as soon as the connection closes: fixed
    # sleeps would arrive after the process already exited (no-op
    # signals), so they would not test repeated Ctrl-C at all.
    # The close marker puts them during exit, while the process is
    # still live. Prompt-exit already guards the full-deadline wait.
    _wait_for_log_stamp(tmp_path, "CONNECTION_CLOSE")
    with contextlib.suppress(ProcessLookupError):
        proc.send_signal(signal.SIGINT)
    with contextlib.suppress(ProcessLookupError):
        proc.send_signal(signal.SIGINT)
    _assert_clean_exit(proc, lines, thread, sigint_at, max_latency=_NOT_HUNG_SECONDS)
    assert _assert_no_statements_after(tmp_path, sigint_at) == []
    entries = _log_entries(tmp_path)
    _assert_single_cancel_per_request(entries)
    # The cancels succeed immediately, so the round must end well
    # before the 2 s deadline even with two more interrupts landing
    # during cleanup.
    assert _cancel_round_seconds(entries) < 1.5, "cancel round waited out the deadline"


def _scanend_scenario() -> dict:
    """One table, every column used but too young for recency: lineage never evaluates, so the dependents read stays in flight at scan end.

    Recency keeps the columns (created 1 day ago, threshold 90),
    so they never reach the lineage guard, while the adapter
    still submits the lineage reads at recency entry.
    """
    return {
        "tables": {
            "DATAPRUNE_DEMO\x1fDEMO\x1fWIDE_EVENTS": {
                "type": "BASE TABLE",
                "columns": [["A", "TEXT"], ["B", "NUMBER"]],
                "created_days_ago": 1,
            },
        },
        "access_history": [
            {
                "days_ago": 5.0,
                "query_id": "q1",
                "base": [
                    {
                        "objectDomain": "TABLE",
                        "objectId": 7,
                        "objectName": "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS",
                        "columns": [
                            {"columnName": "A", "columnId": 1},
                            {"columnName": "B", "columnId": 2},
                        ],
                    },
                ],
            },
        ],
        "dependencies": [],
        "views": {"DATAPRUNE_DEMO": []},
    }


def _write_scanend_plugin(plugin_dir: Path) -> None:
    """A ``scanend`` adapter plugin: semantic-fake answers, dependents read blocks until cancelled."""
    package = plugin_dir / "scanend_plugin"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os\n"
        "import threading\n"
        "import time\n"
        "import uuid\n"
        "\n"
        "import snowflake_semantic_fake\n"
        "from dataprune.adapters.snowflake import SnowflakeAdapter\n"
        "\n"
        "_LOG = os.environ.get('SLOW_SF_LOG', '')\n"
        "\n"
        "\n"
        "def _log(sql):\n"
        "    if _LOG:\n"
        "        with open(_LOG, 'a', encoding='utf-8') as fh:\n"
        "            fh.write(f'{time.monotonic():.6f} {sql}\\n')\n"
        "\n"
        "\n"
        "class _Cursor:\n"
        "    # The semantic fake answers every read; only\n"
        "    # OBJECT_DEPENDENCIES blocks until cancelled, like a\n"
        "    # slow lineage read behind a scan that already kept\n"
        "    # every column.\n"
        "    def __init__(self, wrapped, owner):\n"
        "        self._wrapped = wrapped\n"
        "        self._owner = owner\n"
        "        self._request_id = None\n"
        "        self._event = threading.Event()\n"
        "\n"
        "    @property\n"
        "    def description(self):\n"
        "        return self._wrapped.description\n"
        "\n"
        "    def _preprocess_pyformat_query(self, sql, params=None):\n"
        "        return self._wrapped._preprocess_pyformat_query(sql, params)\n"
        "\n"
        "    def execute(self, sql, params=None):\n"
        "        sent = self._preprocess_pyformat_query(sql, params)\n"
        "        _log(sent)\n"
        "        if 'OBJECT_DEPENDENCIES' in sql:\n"
        "            self._request_id = uuid.uuid4()\n"
        "            self._owner._register(self, sent, self._request_id, self._event)\n"
        "            try:\n"
        "                if not self._event.wait(timeout=30):\n"
        "                    raise TimeoutError('no cancel arrived')\n"
        "                raise RuntimeError('query cancelled')\n"
        "            finally:\n"
        "                self._owner._unregister(self._request_id)\n"
        "        return self._wrapped.execute(sql, params)\n"
        "\n"
        "    def fetchall(self):\n"
        "        return self._wrapped.fetchall()\n"
        "\n"
        "    def close(self):\n"
        "        self._wrapped.close()\n"
        "\n"
        "\n"
        "class _Connection:\n"
        "    # Real connector shape: cancel by the exact SQL the\n"
        "    # server saw (interpolated) plus request id; connection\n"
        "    # close does NOT abort running queries. The default\n"
        "    # paramstyle is pyformat. The cancel endpoint hangs.\n"
        "    is_pyformat = True\n"
        "\n"
        "    def __init__(self, wrapped):\n"
        "        self._wrapped = wrapped\n"
        "        self._lock = threading.Lock()\n"
        "        self._inflight = {}\n"
        "\n"
        "    def cursor(self):\n"
        "        return _Cursor(self._wrapped.cursor(), self)\n"
        "\n"
        "    def _register(self, cursor, sql, request_id, event):\n"
        "        with self._lock:\n"
        "            self._inflight[request_id] = (cursor, sql, event)\n"
        "\n"
        "    def _unregister(self, request_id):\n"
        "        with self._lock:\n"
        "            self._inflight.pop(request_id, None)\n"
        "\n"
        "    def _cancel_query(self, sql, request_id):\n"
        "        with self._lock:\n"
        "            entry = self._inflight.get(request_id)\n"
        "        if entry is None or entry[1] != sql:\n"
        "            return {'success': False}\n"
        "        _log(f'CANCEL {request_id}')\n"
        "        time.sleep(60)\n"
        "        entry[2].set()\n"
        "        return {'success': True}\n"
        "\n"
        "    def close(self):\n"
        "        # Test-only marker: adapter close() calls this after the\n"
        "        # cancel round, so its stamp marks the round's end.\n"
        "        _log('CONNECTION_CLOSE')\n"
        "        self._wrapped.close()\n"
        "\n"
        "\n"
        "class Slow(SnowflakeAdapter):\n"
        "    @classmethod\n"
        "    def driver_available(cls):\n"
        "        return True\n"
        "\n"
        "    def _connect(self):\n"
        "        return self._session.connect(\n"
        "            lambda: _Connection(snowflake_semantic_fake.connect()), lambda conn: None\n"
        "        )\n",
        encoding="utf-8",
    )
    dist_info = plugin_dir / "scanend_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: scanend-plugin\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[dataprune.adapters]\nscanend = scanend_plugin:Slow\n",
        encoding="utf-8",
    )
    (dist_info / "top_level.txt").write_text("scanend_plugin\n", encoding="utf-8")


def _start_scanend_child(
    tmp_path: Path,
) -> tuple[subprocess.Popen, queue.Queue[bytes], threading.Thread]:
    """Start the scan-end scan; return (proc, lines, reader)."""
    plugin_dir = tmp_path / "plugin"
    _write_scanend_plugin(plugin_dir)
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(_scanend_scenario()), encoding="utf-8")
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text("lineage_guard:\n  enabled: true\n", encoding="utf-8")
    env = _env(plugin_dir, tmp_path)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "tests"), env["PYTHONPATH"]])
    env["FAKE_SF_SCENARIO"] = str(scenario_path)
    env["FAKE_SF_LOG"] = str(tmp_path / "fake.log")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dataprune",
            "scan",
            "--adapter",
            "scanend",
            "--table",
            "WIDE_EVENTS",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--config",
            str(config_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        env=env,
        preexec_fn=_reset_sigint if os.name == "posix" else None,
    )
    lines, thread = _spawn_reader(proc)
    return proc, lines, thread


def _wait_for_cancel_log(tmp_path: Path, timeout: float = 30.0) -> None:
    """Wait until the statements log shows a CANCEL line: close's cancel round has started."""
    deadline = time.monotonic() + timeout
    log_path = tmp_path / "statements.log"
    while time.monotonic() < deadline:
        if log_path.exists() and "CANCEL " in log_path.read_text(encoding="utf-8"):
            return
        time.sleep(0.01)
    pytest.fail(f"close() never started a cancel round within {timeout}s")


def test_scan_end_first_ctrl_c_exits_130(tmp_path: Path) -> None:
    """One Ctrl-C during the scan-end cancel wait exits 130, not 0.

    The scan completes with lineage enabled but recency keeping
    every column, so the dependents read is still in flight when
    close() runs; the cancel endpoint hangs. The interrupt
    arrives during close()'s cancel wait, with no scan exception
    propagating, so it is the first Ctrl-C: swallowing it would
    exit 0. The funnel marker proves the scan completed; the
    CANCEL line proves the wait began; connection close following
    the interrupt promptly proves the wait was cut short.
    """
    proc, lines, thread = _start_scanend_child(tmp_path)
    _funnel, found = _wait_for_marker(lines, b"DataPrune Scan Results", _READY_TIMEOUT)
    if not found:
        proc.kill()
        proc.wait(timeout=10)
        thread.join(timeout=10)
        pytest.fail("scan never rendered its funnel")
    _wait_for_cancel_log(tmp_path)
    sigint_at = time.monotonic()
    proc.send_signal(signal.SIGINT)
    blob = _assert_clean_exit(proc, lines, thread, sigint_at, max_latency=_NOT_HUNG_SECONDS)
    assert b"Pipeline failed" not in blob
    assert _assert_no_statements_after(tmp_path, sigint_at) == []
    entries = _log_entries(tmp_path)
    _assert_single_cancel_per_request(entries)
    # The interrupt must cut the hung cancel wait short: connection
    # close follows it promptly, measured from the signal's own send
    # time. Waiting out the 2 s deadline would close ~2 s after it.
    assert _connection_close_stamp(entries) - sigint_at < 1.0, (
        "interrupt did not cut the cancel wait short"
    )

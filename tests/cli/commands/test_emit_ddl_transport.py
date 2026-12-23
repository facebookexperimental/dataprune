# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DDL transport: sockets refuse, files end with a completion line.

A DDL statement cut mid-line can form a valid DROP of a different
column, so a socket (whose writes can be cut) refuses before
anything is recorded, and every complete DDL document on a file or
terminal ends with a completion line: a file without that exact
last line was cut short. Pipes keep atomic whole lines, and
captured streams stay byte-identical.
"""

from __future__ import annotations

import errno
import io
import os
import socket
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.emit.ddl import _ddl_for_column
from dataprune.core.recommendations import DecisionAction, RecommendationState

TABLE = "events_wide"
RUN_ID = "run_transport"
COMPLETION_TWO = b"-- End of DataPrune DDL output: 2 statements.\n"
COMPLETION_ONE = b"-- End of DataPrune DDL output: 1 statement.\n"
COMPLETION_ZERO = b"-- End of DataPrune DDL output: 0 statements.\n"

# Pinned base output for two approved duckdb columns: header comments
# plus one DROP line each. Pipes and captured streams must keep these
# exact bytes, with no completion line.
BASE_TWO_COL_DDL = (
    b"-- SYNTHETIC demo data \xe2\x80\x94 generated in memory, not read from any "
    b"database; do not apply it to a real table.\n"
    b"-- Run: run_transport, recorded_at: 2026-09-10T00:00:00+00:00\n"
    b'ALTER TABLE "events_wide" DROP COLUMN "a";\n'
    b'ALTER TABLE "events_wide" DROP COLUMN "b";\n'
)


def _emit_env() -> dict[str, str]:
    """Subprocess environment: clean locale, worktree import path."""
    env = dict(os.environ)
    for key in ("PYTHONIOENCODING", "LANG", "LC_ALL", "COLUMNS", "PYTHONUTF8"):
        env.pop(key, None)
    root = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(root)])
    return env


def _approved_store(tmp_path: Path, table: str, columns: list[str], run_id: str = RUN_ID) -> Path:
    """A store with one run proposing every column, all approved."""
    store_path = tmp_path / "rec.db"
    seed_run(
        store_path,
        make_run_record(columns, run_id=run_id, table=table, discovered=len(columns)),
    )
    store = SqliteStore(store_path)
    try:
        for name in columns:
            store.propose("duckdb", table, name, schema_fingerprint="fp", run_id=run_id)
            store.decide("duckdb", table, name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _emit_events(store_path: Path, table: str, column: str) -> list:
    """EMIT events recorded for one column."""
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", table, column)
        assert rec is not None
        return [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def _column_state(store_path: Path, table: str, column: str):
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", table, column)
        assert rec is not None
        return rec.state
    finally:
        store.close()


def test_ddl_socket_stdout_refuses_before_recording(tmp_path: Path) -> None:
    """DDL to a socket refuses: exit 1, still APPROVED, no DROP on the socket."""
    store_path = _approved_store(tmp_path, TABLE, ["a", "b"])
    parent, child = socket.socketpair()
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dataprune",
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
            ],
            stdout=child,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=_emit_env(),
        )
        child.close()
        _, err = proc.communicate(timeout=60)
        received = b""
        while True:
            chunk = parent.recv(65536)
            if not chunk:
                break
            received += chunk
    finally:
        parent.close()
    assert proc.returncode == 1
    assert b"DROP" not in received
    assert received == b""
    assert b"pipe" in err
    assert b"> file" in err
    assert _column_state(store_path, TABLE, "a") == RecommendationState.APPROVED
    assert _emit_events(store_path, TABLE, "a") == []


def _emit_to_file(tmp_path: Path, store_path: Path, plan: Path, *extra: str) -> bytes:
    """Emit DDL with stdout redirected to a file; return stderr."""
    with open(plan, "wb") as out:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "dataprune",
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
                *extra,
            ],
            stdout=out,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=_emit_env(),
            timeout=60,
        )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    return proc.stderr


def test_ddl_file_stdout_ends_with_completion_line(tmp_path: Path) -> None:
    """A two-statement file ends with exactly the 2-statement line."""
    store_path = _approved_store(tmp_path, TABLE, ["a", "b"])
    plan = tmp_path / "plan.sql"
    _emit_to_file(tmp_path, store_path, plan)
    content = plan.read_bytes()
    assert content == BASE_TWO_COL_DDL + COMPLETION_TWO


def test_ddl_file_stdout_uses_singular_completion_line(tmp_path: Path) -> None:
    """A one-statement file ends with `1 statement.`."""
    store_path = _approved_store(tmp_path, TABLE, ["a"])
    plan = tmp_path / "plan.sql"
    _emit_to_file(tmp_path, store_path, plan)
    content = plan.read_bytes()
    assert content.endswith(COMPLETION_ONE)
    assert content.count(b"ALTER TABLE") == 1


def test_ddl_zero_statement_file_is_just_the_completion_line(tmp_path: Path) -> None:
    """Every approved column refused: exit 1, stdout is only the 0-statement line."""
    name = "user_id\x1b[0m"
    store_path = _approved_store(tmp_path, TABLE, [name])
    plan = tmp_path / "plan.sql"
    with open(plan, "wb") as out:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "dataprune",
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
            ],
            stdout=out,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=_emit_env(),
            timeout=60,
        )
    assert proc.returncode == 1
    assert b"Refusing to emit a DROP" in proc.stderr
    assert plan.read_bytes() == COMPLETION_ZERO


def test_ddl_two_tables_append_one_completion_line_each(tmp_path: Path) -> None:
    """Two sequential table emits append; each ends with its own line."""
    store_path = tmp_path / "rec.db"
    seed_run(store_path, make_run_record(["a", "b"], run_id="run_t1", table="t1", discovered=2))
    seed_run(store_path, make_run_record(["c"], run_id="run_t2", table="t2", discovered=1))
    store = SqliteStore(store_path)
    try:
        for table, name, run_id in (
            ("t1", "a", "run_t1"),
            ("t1", "b", "run_t1"),
            ("t2", "c", "run_t2"),
        ):
            store.propose("duckdb", table, name, schema_fingerprint="fp", run_id=run_id)
            store.decide("duckdb", table, name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    plan = tmp_path / "plan.sql"
    for table in ("t1", "t2"):
        with open(plan, "ab") as out:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "dataprune",
                    "emit",
                    "--format",
                    "ddl",
                    "--store",
                    str(store_path),
                    "--table",
                    table,
                ],
                stdout=out,
                stderr=subprocess.PIPE,
                cwd=tmp_path,
                env=_emit_env(),
                timeout=60,
            )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    content = plan.read_bytes()
    assert content.count(COMPLETION_TWO) == 1
    first, second = content.split(COMPLETION_TWO)
    assert second.endswith(COMPLETION_ONE)
    assert first.count(b"ALTER TABLE") == 2
    assert second.count(b"ALTER TABLE") == 1


def test_cut_prefix_never_ends_with_completion_line(tmp_path: Path) -> None:
    """No proper byte prefix of complete file output ends with the line."""
    store_path = _approved_store(tmp_path, TABLE, ["a", "b"])
    plan = tmp_path / "plan.sql"
    _emit_to_file(tmp_path, store_path, plan)
    content = plan.read_bytes()
    line = COMPLETION_TWO.removesuffix(b"\n")
    assert content.split(b"\n")[-2] == line
    assert content[:-1].split(b"\n")[-1] == line
    for k in range(len(content) - 1):
        assert content[:k].split(b"\n")[-1] != line, k


def test_ddl_pipe_stdout_has_no_completion_line(tmp_path: Path) -> None:
    """Guard: pipe output stays byte-identical, with no completion line."""
    store_path = _approved_store(tmp_path, TABLE, ["a", "b"])
    proc = subprocess.run(
        [sys.executable, "-m", "dataprune", "emit", "--format", "ddl", "--store", str(store_path)],
        capture_output=True,
        cwd=tmp_path,
        env=_emit_env(),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert proc.stdout == BASE_TWO_COL_DDL
    assert b"End of DataPrune" not in proc.stdout


def test_ddl_captured_stdout_has_no_completion_line(tmp_path: Path, cli_runner) -> None:
    """Guard: captured (CliRunner) output stays byte-identical."""
    store_path = _approved_store(tmp_path, TABLE, ["a", "b"])
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert result.stdout == BASE_TWO_COL_DDL.decode("utf-8")


def test_duckdb_cut_inside_column_keyword_drops_another_column() -> None:
    """Justification: a cut inside DROP COLUMN drops a different column.

    Guard: this tests DuckDB's own behaviour, so it passes before
    and after the fix. It pins why the completion line exists: no
    quoting can make the content cut-safe.
    """
    rendered = _ddl_for_column("t", "target", "duckdb")
    start = rendered.index("DROP COLUMN")
    for cut_end in ("DROP C", "DROP CO", "DROP COL", "DROP COLU", "DROP COLUM"):
        cut = rendered[: start + len(cut_end)]
        conn = duckdb.connect()
        try:
            conn.execute(
                "CREATE TABLE t (target INTEGER, c INTEGER, co INTEGER,"
                " col INTEGER, colu INTEGER, colum INTEGER)"
            )
            conn.execute(cut)
            remaining = {row[1] for row in conn.execute("PRAGMA table_info('t')").fetchall()}
        finally:
            conn.close()
        dropped = cut_end.split()[-1].lower()
        assert dropped not in remaining, cut
        assert {"target", "c", "co", "col", "colu", "colum"} - {dropped} <= remaining, cut


def _stdout_on_file(monkeypatch: pytest.MonkeyPatch, path: Path) -> int:
    """Point sys.stdout at a fresh file; return its fd."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    monkeypatch.setattr(sys, "stdout", os.fdopen(fd, "w"))
    return fd


def _fail_nth_fd_write(
    monkeypatch: pytest.MonkeyPatch, fd: int, n: int, error: BaseException
) -> None:
    """Raise error on the nth os.write to fd; other writes pass through."""
    real_write = os.write
    calls = 0

    def flaky(write_fd: int, data) -> int:
        nonlocal calls
        if write_fd != fd:
            return real_write(write_fd, data)
        calls += 1
        if calls == n:
            raise error
        return real_write(write_fd, data)

    monkeypatch.setattr(os, "write", flaky)


def _three_statements() -> list[str]:
    return [
        'ALTER TABLE "t" DROP COLUMN "a";\n',
        'ALTER TABLE "t" DROP COLUMN "b";\n',
        'ALTER TABLE "t" DROP COLUMN "c";\n',
    ]


def test_failed_statement_write_leaves_no_completion_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard: ENOSPC on the 2nd write: exit 1, first line stands, no completion line."""
    from dataprune.cli.commands.emit import _print_emit_output

    path = tmp_path / "plan.sql"
    fd = _stdout_on_file(monkeypatch, path)
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    _fail_nth_fd_write(monkeypatch, fd, 2, OSError(errno.ENOSPC, "No space left on device"))
    try:
        with pytest.raises(SystemExit) as exc_info:
            _print_emit_output(
                output_format="ddl",
                output="",
                kept_on_request_for_snippet=None,
                kept_on_request={},
                lines=_three_statements(),
            )
    finally:
        sys.stdout.close()
    assert exc_info.value.code == 1
    assert "Emission recorded, but the output could not be printed" in err.getvalue()
    assert "--include-emitted" in err.getvalue()
    content = path.read_bytes()
    assert content == b'ALTER TABLE "t" DROP COLUMN "a";\n'
    assert b"End of DataPrune" not in content


def test_interrupted_print_leaves_no_completion_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard: KeyboardInterrupt on the 2nd write: exit 130, no completion line."""
    from dataprune.cli.commands.emit import _print_emit_output

    path = tmp_path / "plan.sql"
    fd = _stdout_on_file(monkeypatch, path)
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    _fail_nth_fd_write(monkeypatch, fd, 2, KeyboardInterrupt())
    try:
        with pytest.raises(SystemExit) as exc_info:
            _print_emit_output(
                output_format="ddl",
                output="",
                kept_on_request_for_snippet=None,
                kept_on_request={},
                lines=_three_statements(),
            )
    finally:
        sys.stdout.close()
    assert exc_info.value.code == 130
    assert "Emission recorded, but the output could not be printed" in err.getvalue()
    assert b"End of DataPrune" not in path.read_bytes()

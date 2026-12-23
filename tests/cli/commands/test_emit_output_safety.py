# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit output must survive redirection byte-for-byte: no markup, no wrap."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from cleanup_list_fake import FLAT_CLEANUP_ADAPTER, register_flat_cleanup_list_adapter
from helpers import TESTS_DIR, make_run_record
from sqlglot import exp, parse, parse_one
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.runs import RunRecord


def _record(prunable: list[str], **kwargs) -> RunRecord:
    kwargs.setdefault("run_id", "run_safety")
    kwargs.setdefault("table", "events_wide")
    kwargs.setdefault("discovered", 3)
    return make_run_record(prunable, **kwargs)


def _approved_store(tmp_path: Path, columns: list[str], rec: RunRecord) -> Path:
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the approvals must come after.
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    try:
        for name in columns:
            store.propose(
                "duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_safety"
            )
            store.decide("duckdb", "events_wide", name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _parse_ddl(output: str) -> list[str]:
    names = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("--"):
            continue
        parsed = parse_one(line, read="duckdb")
        names.extend(node.name for node in parsed.find_all(exp.Identifier))
    return names


def test_bracketed_column_name_round_trips_exactly(tmp_path: Path, cli_runner):
    store_path = _approved_store(tmp_path, ["m[region]", "plain"], _record(["m[region]", "plain"]))
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    # Stdout only: stderr may carry warnings that must never land in redirected DDL.
    assert 'DROP COLUMN "m[region]"' in result.stdout
    assert 'DROP COLUMN "m"' not in result.stdout
    assert _parse_ddl(result.stdout) == ["events_wide", "m[region]", "events_wide", "plain"]


def test_long_withheld_comment_stays_one_comment_line(tmp_path: Path, cli_runner):
    blocked = [f"very_long_column_name_{i:02d}" for i in range(15)]
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["approved_col", *blocked]))
    store = SqliteStore(store_path)
    try:
        for name in ["approved_col", *blocked]:
            store.propose(
                "duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_safety"
            )
        store.decide(
            "duckdb", "events_wide", "approved_col", actor="u", action="approve", reason="ok"
        )
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert any("15 column(s)" in line for line in lines)
    for line in lines:
        assert line.startswith("ALTER TABLE") or line.startswith("-- "), line
    assert 'DROP COLUMN "approved_col"' in result.stdout


def test_cleanup_list_output_parses_and_header_lines_stay_commented(tmp_path: Path, cli_runner):
    store_path = _approved_store(tmp_path, ["m[region]"], _record(["m[region]"]))
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.count("\n") >= 2
    data = json.loads(result.stdout[result.stdout.find("{") :])
    assert data["index"] == ["m[region]"]
    for line in result.stdout[: result.stdout.find("{")].splitlines():
        assert line.startswith("#"), line


def test_ansi_column_name_is_refused(tmp_path: Path, cli_runner):
    name = "user_id\x1b[0m"
    store_path = _approved_store(tmp_path, [name], _record([name]))
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert name not in result.stdout
    assert "Refusing to emit a DROP" in result.stderr
    assert _parse_ddl(result.stdout) == []


def test_record_emission_error_goes_to_stderr_plain(tmp_path: Path, monkeypatch, cli_runner):
    from helpers import seed_run

    from dataprune.core.recommendations import DecisionAction, RecommendationNotFoundError

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["m[region]"]))
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", "events_wide", "m[region]", schema_fingerprint="fp", run_id="run_safety"
        )
        store.decide("duckdb", "events_wide", "m[region]", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    from dataprune.services.recommendations import RecommendationService

    original_record_decision = RecommendationService.record_decision
    fired = []

    def failing_record_decision(self, adapter, table, column, *, actor, action, reason, **kwargs):
        if action == DecisionAction.EMIT:
            fired.append(action)
            raise RecommendationNotFoundError("simulated concurrent mutation")
        return original_record_decision(
            self, adapter, table, column, actor=actor, action=action, reason=reason, **kwargs
        )

    monkeypatch.setattr(RecommendationService, "record_decision", failing_record_decision)
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    assert 'DROP COLUMN "m[region]"' not in result.stdout
    assert "Warning" not in result.stdout and "could not record" not in result.stdout
    assert "m[region]" in result.stderr
    assert "could not record emission" in result.stderr
    assert fired == [DecisionAction.EMIT]


def test_record_emission_error_escapes_hostile_name(tmp_path: Path, monkeypatch, cli_runner):
    import dataprune.cli.commands.emit as emit_module

    hostile = "evil\n\x1b[31mred"
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record([hostile]))
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", "events_wide", hostile, schema_fingerprint="fp", run_id="run_safety"
        )
        store.decide("duckdb", "events_wide", hostile, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    # A terminal-active name is refused before any recording is
    # attempted, so the concurrent reopen below never fires: the
    # recording-error path is never reached for such a name.
    real_resolve_actor = emit_module.resolve_actor
    called: list[bool] = []

    def reopening_actor(explicit=None):
        called.append(True)
        other = SqliteStore(store_path)
        try:
            other.decide(
                "duckdb",
                "events_wide",
                hostile,
                actor="other",
                action="reopen",
                reason="pull back",
            )
        finally:
            other.close()
        return real_resolve_actor(explicit)

    monkeypatch.setattr(emit_module, "resolve_actor", reopening_actor)
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    assert result.stdout == ""
    assert called == []
    assert hostile not in result.stdout + result.stderr
    assert "Refusing to emit a DROP" in result.stderr


def test_emit_hold_read_lock_reports_clean_error(tmp_path: Path, monkeypatch):
    # The holder never releases: a 30 s busy timeout would make this test
    # wait the full 30 s, so it runs with a short timeout instead.
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "1")
    from helpers import seed_run

    import dataprune.cli.commands._emit_context as emit_context_mod

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["m[region]"]))
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", "events_wide", "m[region]", schema_fingerprint="fp", run_id="run_safety"
        )
        store.decide("duckdb", "events_wide", "m[region]", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    holder = sqlite3.connect(store_path)
    real_emitted_info = emit_context_mod._emitted_info

    def locking_emitted_info(store, adapter, table):
        info = real_emitted_info(store, adapter, table)
        holder.execute("BEGIN EXCLUSIVE")
        return info

    monkeypatch.setattr(emit_context_mod, "_emitted_info", locking_emitted_info)
    try:
        result = StrictCliRunner().invoke(
            cli,
            [
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
            ],
        )
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert result.exit_code == 1, result.output
    assert "Could not read recommendations" in result.output


def test_emit_approved_read_lock_reports_clean_error(tmp_path: Path, monkeypatch):
    # The holder never releases: a 30 s busy timeout would make this test
    # wait the full 30 s, so it runs with a short timeout instead.
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "1")
    from helpers import seed_run

    import dataprune.cli.commands._emit_context as emit_context_mod

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["m[region]"]))
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", "events_wide", "m[region]", schema_fingerprint="fp", run_id="run_safety"
        )
        store.decide("duckdb", "events_wide", "m[region]", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    holder = sqlite3.connect(store_path)
    real_open_services = emit_context_mod.open_services_or_exit

    def locking_open(path, **kwargs):
        opened = real_open_services(path, **kwargs)
        holder.execute("BEGIN EXCLUSIVE")
        return opened

    monkeypatch.setattr(emit_context_mod, "open_services_or_exit", locking_open)
    try:
        result = StrictCliRunner().invoke(
            cli,
            [
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
            ],
        )
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert result.exit_code == 1, result.output
    # Run selection reads the store first, so the lock trips there
    # with the store-busy message rather than the approval read.
    assert "could not read the store: store is busy" in result.output


def test_store_not_found_error_goes_to_stderr(tmp_path: Path, cli_runner):
    missing = tmp_path / "missing.db"
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(missing),
        ],
    )
    assert emitted.exit_code != 0
    assert "not found" not in emitted.stdout.lower()
    assert "not found" in emitted.stderr.lower()
    shown = cli_runner.invoke(cli, ["checklist", "--store", str(missing)])
    assert shown.exit_code != 0
    assert "not found" not in shown.stdout.lower()
    assert "not found" in shown.stderr.lower()


INJECTION = "evil\nDROP TABLE users; --"


def _injected_record(field: str) -> RunRecord:
    kwargs: dict = {
        "table": "events_wide",
        "prunable": ["ok_col"],
        "funnel": {"discovered": 2, "final_prunable": 2},
        "not_applicable": [],
        "needs_review": [],
    }
    if field == "column":
        kwargs["prunable"] = ["ok_col", INJECTION]
    elif field == "guard":
        kwargs["not_applicable"] = [INJECTION]
    elif field == "table":
        kwargs["table"] = INJECTION
    elif field == "run_id":
        kwargs["run_id"] = INJECTION
    elif field == "cleanup_path":
        kwargs["cleanup_list_path"] = INJECTION
        # A named list needs the adapter's snippet hook.
        kwargs["adapter"] = FLAT_CLEANUP_ADAPTER
    elif field == "warning":
        kwargs["not_evaluated"] = ["lineage"]
        kwargs["warnings"] = {"note": INJECTION}
    else:
        raise AssertionError(f"unknown field {field}")
    return make_run_record(**kwargs)


def _assert_no_injected_statement(output: str, fmt: str) -> None:
    if fmt == "ddl":
        statements = [st for st in parse(output, read="duckdb") if st is not None]
        for statement in statements:
            assert isinstance(statement, (exp.Alter, exp.Semicolon)), output
    elif fmt == "cleanup_list":
        if "{" in output:
            for line in output.split("{", 1)[0].splitlines():
                assert line.startswith("#"), line
            json.loads(output[output.find("{") :])
        else:
            assert "Cannot emit" in output
            assert not any(line.startswith("DROP TABLE") for line in output.splitlines()), output
    else:
        assert not any(line.startswith("DROP TABLE") for line in output.splitlines()), output


@pytest.mark.parametrize("field", ["column", "guard", "table", "run_id", "cleanup_path", "warning"])
@pytest.mark.parametrize("fmt", ["ddl", "cleanup-list", "markdown"])
def test_injected_newline_never_breaks_output(field: str, fmt: str, monkeypatch):
    from dataprune.core.emit import emit

    register_flat_cleanup_list_adapter(monkeypatch)

    rec = _injected_record(field)
    output = emit(rec, rec.to_dict(), fmt, approved_columns=["ok_col"])
    _assert_no_injected_statement(output, fmt)
    if (field, fmt) not in {
        ("cleanup_path", "ddl"),
        ("cleanup_path", "markdown"),
        ("table", "ddl"),
        ("run_id", "ddl"),
    }:
        if (field, fmt) == ("column", "markdown"):
            assert "`evil\\nDROP TABLE users; --`" in output, output
        elif fmt == "markdown":
            assert "evil\\\\nDROP TABLE users; --" in output, output
        else:
            assert "evil\\nDROP TABLE users; --" in output, output


def test_newline_in_withheld_name_cannot_break_comment():
    from dataprune.core.emit import emit_cleanup_list, emit_ddl, emit_markdown

    evil = "evil\nDROP TABLE users; --"
    rec = RunRecord(
        run_id="run_safety",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
        funnel={"discovered": 2, "final_prunable": 2},
        prunable=["ok_col", evil],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )
    raw = rec.to_dict()
    ddl = emit_ddl(rec, raw, approved_columns=["ok_col"])
    assert "evil\\nDROP TABLE users; --" in ddl
    for line in ddl.splitlines():
        if line.strip():
            assert line.startswith("ALTER TABLE") or line.startswith("-- "), line
    assert _parse_ddl(ddl) == ["events_wide", "ok_col"]
    cfg = emit_cleanup_list(rec, raw, approved_columns=["ok_col"])
    data = json.loads(cfg[cfg.find("{") :])
    assert data["index"] == ["ok_col"]
    for line in cfg.split("{", 1)[0].splitlines():
        assert line.startswith("#"), line
    blocked_only = emit_ddl(rec, raw, approved_columns=[])
    for line in blocked_only.splitlines():
        if line.strip():
            assert line.startswith("-- "), line
    md = emit_markdown(rec, raw, approved_columns=["ok_col"])
    assert not any(line.startswith("DROP TABLE") for line in md.splitlines())
    assert "evil\\nDROP TABLE users; --" in md


def test_non_ascii_column_prints_under_ascii_stdout_encoding(tmp_path: Path):
    import os
    import subprocess
    import sys

    from dataprune.core.recommendations import RecommendationState

    name = "größe"
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record([name]))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_safety")
        store.decide("duckdb", "events_wide", name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    env = dict(
        os.environ,
        PYTHONIOENCODING="ascii",
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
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
        capture_output=True,
        cwd=tmp_path,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert name.encode("utf-8") in proc.stdout
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "events_wide", name)
        assert rec is not None and rec.state == RecommendationState.EMITTED
    finally:
        store.close()


def _seed_approved_ok_col(store_path: Path) -> None:
    """Seed an approved column for the failed-print tests."""
    from helpers import seed_run

    seed_run(store_path, _record(["ok_col"]))
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", "events_wide", "ok_col", schema_fingerprint="fp", run_id="run_safety"
        )
        store.decide("duckdb", "events_wide", "ok_col", actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _emit_events(store_path: Path) -> list:
    """EMIT events for the approved column."""
    from dataprune.core.recommendations import DecisionAction

    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "events_wide", "ok_col")
        assert rec is not None
        return [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def _failing_echo(monkeypatch, click_module):
    """Fail stdout writes; stderr writes pass through.

    Both output layers fail: click.echo for the plain-text paths
    and exact() for the validated-lines path, which bypasses the
    guard and writes straight to the inner stream.
    """
    import dataprune.cli.commands.emit as emit_module

    original_echo = click_module.echo
    original_exact = emit_module.exact

    def failing_echo(*args, **kwargs):
        if not kwargs.get("err"):
            raise OSError("simulated write failure")
        return original_echo(*args, **kwargs)

    def failing_exact(lines):
        raise OSError("simulated write failure")

    monkeypatch.setattr(click_module, "echo", failing_echo)
    monkeypatch.setattr(emit_module, "exact", failing_exact)
    return original_echo, original_exact


def test_failed_write_records_no_emit(tmp_path: Path, monkeypatch, cli_runner):
    """A print failure after commit: recorded, exit non-zero, one stderr line.

    Old contract (print first): a failed print left the column
    APPROVED with no EMIT event. New contract (record first): the
    EMIT event is committed, emit exits non-zero, and one stderr
    line says the emission was recorded and re-running emit with
    --include-emitted prints the statements again.
    """
    import click as click_module

    from dataprune.core.recommendations import RecommendationState

    store_path = tmp_path / "rec.db"
    _seed_approved_ok_col(store_path)
    _failing_echo(monkeypatch, click_module)
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    assert "Emission recorded" in result.stderr
    assert "--include-emitted" in result.stderr
    assert result.stderr.count("Emission recorded") == 1
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "events_wide", "ok_col")
        assert rec is not None and rec.state == RecommendationState.EMITTED
    finally:
        store.close()
    assert len(_emit_events(store_path)) == 1


def test_print_failure_reemit_includes_emitted(tmp_path: Path, monkeypatch, cli_runner):
    """After a failed print, re-running emit with --include-emitted prints the DROP."""
    import click as click_module

    import dataprune.cli.commands.emit as emit_module

    store_path = tmp_path / "rec.db"
    _seed_approved_ok_col(store_path)
    original_echo, original_exact = _failing_echo(monkeypatch, click_module)
    failed = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert failed.exit_code != 0
    assert 'DROP COLUMN "ok_col"' not in failed.stdout
    monkeypatch.setattr(click_module, "echo", original_echo)
    monkeypatch.setattr(emit_module, "exact", original_exact)
    reprinted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--include-emitted",
        ],
    )
    assert reprinted.exit_code == 0, reprinted.output
    assert 'DROP COLUMN "ok_col"' in reprinted.stdout
    assert len(_emit_events(store_path)) == 1


def test_stdout_full_device_exits_1_not_120(tmp_path: Path):
    """ENOSPC on stdout: exit 1 with one stderr line, not 120.

    With buffered stdout, the failed flush leaves data behind and
    the shutdown flush fails again ("Exception ignored"), turning
    exit 1 into 120 unless stdout is pointed at devnull first — the
    same treatment as a broken pipe. PYTHONUNBUFFERED must be off:
    with it on, every write raises in-process and the shutdown path
    never runs.
    """
    import os
    import subprocess
    import sys

    if not Path("/dev/full").exists():
        pytest.skip("/dev/full is not available on this platform")
    store_path = tmp_path / "rec.db"
    _seed_approved_ok_col(store_path)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)]),
    )
    env.pop("PYTHONUNBUFFERED", None)
    with Path("/dev/full").open("wb") as full:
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
            stdout=full,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=env,
        )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr.count(b"Emission recorded") == 1, proc.stderr
    assert b"Exception ignored" not in proc.stderr, proc.stderr


def test_checklist_keeps_bracketed_column_name(tmp_path: Path):
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["m[region]"]))
    result = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert "`m[region]`" in result.output


def test_withheld_comment_escapes_bidi_name(tmp_path: Path, cli_runner):
    from helpers import seed_run

    hostile = "evil\u202ecol"
    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["approved_col", hostile]))
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb",
            "events_wide",
            "approved_col",
            schema_fingerprint="fp",
            run_id="run_safety",
        )
        store.decide(
            "duckdb", "events_wide", "approved_col", actor="u", action="approve", reason="ok"
        )
    finally:
        store.close()
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert hostile not in result.stdout
    assert "Withheld pending approval: evil\\u202ecol" in result.stdout


def test_rejected_comment_escapes_bidi_name(tmp_path: Path, cli_runner):
    from helpers import seed_run

    hostile = "x\u2066y"
    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["approved_col", hostile]))
    store = SqliteStore(store_path)
    try:
        for name in ("approved_col", hostile):
            store.propose(
                "duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_safety"
            )
        store.decide(
            "duckdb", "events_wide", "approved_col", actor="u", action="approve", reason="ok"
        )
        store.decide("duckdb", "events_wide", hostile, actor="u", action="reject", reason="never")
    finally:
        store.close()
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert hostile not in result.stdout
    assert "Rejected (permanent): x\\u2066y" in result.stdout


def test_cleanup_list_header_escapes_bidi_table_name(tmp_path: Path, cli_runner):
    from helpers import seed_run

    table = "t\u202ex"
    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(["plain"], table=table))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", table, "plain", schema_fingerprint="fp", run_id="run_safety")
        store.decide("duckdb", table, "plain", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    result = cli_runner.invoke(
        cli, ["emit", "--format", "cleanup-list", "--store", str(store_path)]
    )
    assert result.exit_code == 0, result.output
    assert table not in result.stdout
    assert "t\\u202ex" in result.stdout


def _pre_emitted_store(tmp_path: Path, columns: list[str], table: str = "events_wide") -> Path:
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(columns, table=table))
    store = SqliteStore(store_path)
    try:
        for name in columns:
            store.propose("duckdb", table, name, schema_fingerprint="fp", run_id="run_safety")
            store.decide("duckdb", table, name, actor="u", action="approve", reason="ok")
            store.decide("duckdb", table, name, actor="u", action="emit", reason="ddl")
    finally:
        store.close()
    return store_path


def test_emit_plain_ignores_already_emitted_refused_column(tmp_path: Path, cli_runner):
    hostile = "tab\tcol"
    store_path = tmp_path / "rec.db"
    from helpers import seed_run

    seed_run(store_path, _record(["plain", hostile]))
    store = SqliteStore(store_path)
    try:
        for name in ("plain", hostile):
            store.propose(
                "duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_safety"
            )
            store.decide("duckdb", "events_wide", name, actor="u", action="approve", reason="ok")
        store.decide("duckdb", "events_wide", hostile, actor="u", action="emit", reason="ddl")
    finally:
        store.close()
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert "Refusing to emit a DROP" not in result.stdout
    assert hostile not in result.stdout
    assert "Already emitted" in result.stdout
    assert "tab\\tcol" in result.stdout
    assert 'DROP COLUMN "plain"' in result.stdout


def test_emit_include_emitted_refuses_already_emitted_column(tmp_path: Path, cli_runner):
    hostile = "tab\tcol"
    store_path = tmp_path / "rec.db"
    from helpers import seed_run

    seed_run(store_path, _record(["plain", hostile]))
    store = SqliteStore(store_path)
    try:
        for name in ("plain", hostile):
            store.propose(
                "duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_safety"
            )
            store.decide("duckdb", "events_wide", name, actor="u", action="approve", reason="ok")
        store.decide("duckdb", "events_wide", hostile, actor="u", action="emit", reason="ddl")
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store_path), "--include-emitted"],
    )
    assert result.exit_code == 1, result.output
    assert hostile not in result.stdout
    assert "already emitted earlier and needs no action" in result.stderr
    assert 'DROP COLUMN "plain"' in result.stdout


def test_emit_plain_ignores_already_emitted_refused_table(tmp_path: Path, cli_runner):
    store_path = _pre_emitted_store(tmp_path, ["plain"], table="ord\x1bers")
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert "Refusing to emit a DROP" not in result.stdout
    assert "ord\x1bers" not in result.stdout


def test_emit_include_emitted_refuses_already_emitted_table(tmp_path: Path, cli_runner):
    store_path = _pre_emitted_store(tmp_path, ["plain"], table="ord\x1bers")
    result = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store_path), "--include-emitted"],
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "ord\x1bers" not in result.stdout
    assert "Refusing to emit a DROP for table" in result.stderr
    assert "already emitted earlier and needs no action" in result.stderr


def test_checklist_lists_refused_column_under_cannot_be_emitted(tmp_path: Path):
    hostile = "evil\u202ecol"
    store_path = _approved_store(tmp_path, ["plain", hostile], _record(["plain", hostile]))
    result = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert "## Cannot Be Emitted" in result.output
    assert hostile not in result.output
    assert "evil\\u202ecol" in result.output
    assert "- [ ] `evil\\u202ecol`" not in result.output
    assert "- [ ] `plain`" in result.output

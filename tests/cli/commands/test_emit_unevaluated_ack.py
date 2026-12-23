# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit acknowledgement for unevaluated lineage (decision B).

Without the flag, a record whose only unevaluated guard is lineage refuses
exactly as today. With ``--acknowledge-unevaluated lineage --reason ...`` emit
proceeds, the acknowledgement is recorded in the store, and
the emitted output carries a sanitized comment header. Any other
unevaluated guard still blocks, and evaluated-but-UNKNOWN lineage (a KEEP
verdict) is not overridable by the flag.
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from helpers import make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.cli.commands.checklist import _stored_acknowledgements_for_record
from dataprune.core.emit import (
    acknowledgement_covers,
    emit_cleanup_list,
    emit_ddl,
    emit_markdown,
    refusal_explanation,
)
from dataprune.core.recommendations import DecisionAction, UnevaluatedAcknowledgement
from dataprune.core.runs import RunRecord
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import StoreBusyError, StoreUnreadableError

REASON = "lineage log unavailable for this table; owner confirmed no consumers"


def _record(not_evaluated: list[str], **overrides) -> RunRecord:
    fields: dict = {
        "prunable": ["col_a"],
        "run_id": "run_ack_1",
        "recorded_at": "2026-09-10T00:00:00+00:00",
        "table": "events_wide",
        "adapter": "duckdb",
        "not_evaluated": list(not_evaluated),
    }
    fields.update(overrides)
    return make_run_record(**fields)


def _ack(reason: str = REASON) -> UnevaluatedAcknowledgement:
    return UnevaluatedAcknowledgement(
        guard="lineage",
        reason=reason,
        actor="tester",
        run_id="run_ack_1",
        adapter="duckdb",
        table="events_wide",
        columns=["col_a"],
    )


# --- unit: gate behaviour ---


def test_no_flag_lineage_only_still_refuses():
    rec = _record(["lineage"])
    assert refusal_explanation(rec, rec.to_dict(), approved_columns=["col_a"]) is not None
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "DROP COLUMN" not in out.upper()
    assert "lineage" in out.lower()


def test_ack_waives_lineage_only_gate():
    rec = _record(["lineage"])
    assert (
        refusal_explanation(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack())
        is None
    )
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack())
    assert 'DROP COLUMN "col_a"' in out
    assert "Acknowledged unevaluated lineage" in out
    assert REASON in out


def test_ack_does_not_waive_other_guard():
    rec = _record(["lineage", "usage"])
    assert (
        refusal_explanation(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack())
        is not None
    )
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack())
    assert "DROP COLUMN" not in out.upper()
    assert "usage" in out.lower()


def test_no_ack_needed_means_no_header():
    rec = _record([])
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack())
    assert 'DROP COLUMN "col_a"' in out
    assert "Acknowledged" not in out


# --- unit: sanitization ---


@pytest.mark.parametrize(
    "reason",
    [
        "ok\n DROP TABLE x; --",
        "ok\r\n DROP TABLE x; --",
        "close */ DROP TABLE x; /* open",
        "*/",
        "/*",
        "back`tick` and 'quotes' and \"dquotes\"",
        "tab\tand\x01control",
    ],
)
def test_hostile_reason_sanitized_in_ddl(reason: str):
    rec = _record(["lineage"])
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack(reason))
    for line in out.splitlines():
        assert line.startswith("ALTER TABLE") or line.startswith("-- "), line
    assert "*/" not in out
    assert "/*" not in out
    # No raw newline survives inside the header: the reason stays one line,
    # inside a comment, so hostile SQL text can never execute.
    header = [line for line in out.splitlines() if "Acknowledged" in line]
    assert len(header) == 1
    assert header[0].startswith("-- ")
    assert "\n" not in header[0]


@pytest.mark.parametrize("reason", ["ok\n DROP TABLE x; --", "*/", "back`tick`"])
def test_hostile_reason_sanitized_in_cleanup_list(reason: str):
    rec = _record(["lineage"])
    out = emit_cleanup_list(
        rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack(reason)
    )
    assert "*/" not in out
    assert "/*" not in out
    for line in out.splitlines():
        stripped = line.strip()
        assert (
            stripped.startswith("#")
            or stripped.startswith("{")
            or stripped.startswith('"')
            or stripped.startswith("}")
            or stripped.startswith("[")
            or stripped == "]"
        ), line
    # The JSON snippet still parses: header lines are comments, not JSON.
    snippet = "\n".join(line for line in out.splitlines() if not line.startswith("#"))
    assert json.loads(snippet) == {"index": ["col_a"]}


# --- store ---


def test_store_records_and_lists_acknowledgement(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        stored = store.record_unevaluated_acknowledgement(_ack())
        assert stored.recorded_at
        assert stored.reason == REASON
        assert stored.actor == "tester"
        assert stored.run_id == "run_ack_1"
        assert stored.columns == ["col_a"]
        rows = store.unevaluated_acknowledgements(table="events_wide")
        assert len(rows) == 1
        assert rows[0].reason == REASON
        assert rows[0].columns == ["col_a"]
        assert rows[0].adapter == "duckdb"
        assert store.unevaluated_acknowledgements(table="other") == []
    finally:
        store.close()
    # Persists across reopen, including stores created before this feature
    # (the table is created on open).
    store = SqliteStore(store_path)
    try:
        assert len(store.unevaluated_acknowledgements()) == 1
    finally:
        store.close()


def test_store_rejects_empty_ack_fields(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        with pytest.raises(ValueError):
            store.record_unevaluated_acknowledgement(_ack(reason="  "))
        ack = _ack()
        ack.columns = []
        with pytest.raises(ValueError):
            store.record_unevaluated_acknowledgement(ack)
    finally:
        store.close()


# --- CLI ---


def _write_record(tmp_path: Path, rec: RunRecord) -> Path:
    """Seed ``rec`` into the run store (emit/checklist read the store)."""
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, rec)
    return store_path


def _approved_store(tmp_path: Path, adapter: str, table: str, columns, **propose_kwargs) -> Path:
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        for name in columns:
            store.propose(
                adapter, table, name, schema_fingerprint="fp", run_id="run_ack_1", **propose_kwargs
            )
            store.decide(adapter, table, name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _cli_emit(tmp_path: Path, fmt: str, extra: list[str]):
    return StrictCliRunner().invoke(
        cli,
        ["emit", "--format", fmt, *extra],
    )


def test_cli_no_flag_refuses_and_records_nothing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    rec = _record(["lineage"])
    _write_record(tmp_path, rec)
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = _cli_emit(tmp_path, "ddl", ["--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert "DROP COLUMN" not in result.output.upper()
    store = SqliteStore(store_path)
    try:
        assert store.unevaluated_acknowledgements() == []
    finally:
        store.close()


def test_busy_after_ack_names_acknowledgement(tmp_path: Path, monkeypatch, cli_runner):
    """A busy failure at index 0 after the ack names the acknowledgement.

    The acknowledgement commits before the EMIT loop, so even the
    first blocked column must not claim "nothing was recorded": the
    ack stands, the column stays APPROVED, and the next emit
    reprints it.
    """
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    rec = _record(["lineage"])
    _write_record(tmp_path, rec)
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])

    def flaky(self, *args, **kwargs):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy write.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(RecommendationService, "record_emit_once", flaky)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert (
        "Already recorded in this emit: unevaluated-lineage acknowledgement "
        "for run run_ack_1" in out.stderr
    )
    assert "nothing was recorded" not in out.stderr
    assert "col_a" in out.stderr
    assert "stay APPROVED" in out.stderr
    store = SqliteStore(store_path)
    try:
        rows = store.unevaluated_acknowledgements()
        assert len(rows) == 1
        assert rows[0].reason == REASON
        rec = store.get("duckdb", "events_wide", "col_a")
        assert rec is not None and rec.state.value == "approved"
    finally:
        store.close()


def test_unexpected_error_after_ack_names_acknowledgement(tmp_path: Path, monkeypatch, cli_runner):
    """An unexpected error on the first column after the ack names it.

    The acknowledgement commits before the EMIT loop, so it counts
    as recorded: the error must name it with the recovery line,
    not hide it behind a bare error.
    """
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    rec = _record(["lineage"])
    _write_record(tmp_path, rec)
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])

    def flaky(self, *args, **kwargs):
        raise RuntimeError("record boom")

    monkeypatch.setattr(RecommendationService, "record_emit_once", flaky)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert out.stdout == ""
    assert "could not record emission for col_a: RuntimeError: record boom" in out.stderr
    assert (
        "Already recorded in this emit: unevaluated-lineage acknowledgement "
        "for run run_ack_1" in out.stderr
    )
    assert "--include-emitted" in out.stderr
    assert "Traceback" not in out.stderr
    store = SqliteStore(store_path)
    try:
        assert len(store.unevaluated_acknowledgements()) == 1
        stored = store.get("duckdb", "events_wide", "col_a")
        assert stored is not None and stored.state.value == "approved"
        assert not [e for e in stored.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_cli_emit_records_ack_under_normalized_adapter(tmp_path: Path, monkeypatch):
    """Emit records its acknowledgement under the normalized adapter."""
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    rec = _record(["lineage"], adapter="DuckDB")
    _write_record(tmp_path, rec)
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = _cli_emit(
        tmp_path,
        "ddl",
        [
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'DROP COLUMN "col_a"' in result.output
    store = SqliteStore(store_path)
    try:
        assert len(store.unevaluated_acknowledgements(adapter="DuckDB")) == 1
        assert len(store.unevaluated_acknowledgements(adapter="duckdb")) == 1
    finally:
        store.close()


def test_cli_flag_emits_records_ack_and_prints_header(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    rec = _record(["lineage"])
    _write_record(tmp_path, rec)
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = _cli_emit(
        tmp_path,
        "ddl",
        [
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'DROP COLUMN "col_a"' in result.output
    assert "Acknowledged unevaluated lineage" in result.output
    assert REASON in result.output
    store = SqliteStore(store_path)
    try:
        rows = store.unevaluated_acknowledgements()
        assert len(rows) == 1
        assert rows[0].reason == REASON
        assert rows[0].actor == "tester"
        assert rows[0].run_id == "run_ack_1"
        assert rows[0].table == "events_wide"
        assert rows[0].columns == ["col_a"]
        assert rows[0].recorded_at
    finally:
        store.close()


def test_cli_flag_cleanup_list_acknowledges_unevaluated(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    rec = _record(["lineage"], adapter="duckdb")
    _write_record(tmp_path, rec)
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"col_a"' in result.stdout
    assert "Acknowledged unevaluated lineage" in result.stdout
    assert result.stdout.splitlines()[0].startswith("# ")


def test_cli_flag_without_reason_is_usage_error(tmp_path: Path):
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    for extra in (
        ["--store", str(store_path), "--acknowledge-unevaluated", "lineage"],
        [
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            "",
        ],
        [
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            "   ",
        ],
        ["--store", str(store_path), "--reason", REASON],
    ):
        result = _cli_emit(tmp_path, "ddl", extra)
        assert result.exit_code == 2, result.output


def test_cli_unknown_guard_is_usage_error(tmp_path: Path):
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    for guard in ("usage", "not_applicable", "not-applicable", "LINEAGE"):
        result = _cli_emit(
            tmp_path,
            "ddl",
            [
                "--store",
                str(store_path),
                "--acknowledge-unevaluated",
                guard,
                "--reason",
                REASON,
            ],
        )
        assert result.exit_code == 2, (guard, result.output)


def test_cli_other_guard_still_blocks_with_flag(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage", "usage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = _cli_emit(
        tmp_path,
        "ddl",
        [
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert result.exit_code == 1, result.output
    assert "DROP COLUMN" not in result.output.upper()
    assert "usage" in result.output.lower()
    store = SqliteStore(store_path)
    try:
        assert store.unevaluated_acknowledgements() == []
    finally:
        store.close()


def test_cli_unknown_lineage_keep_verdict_not_overridable(tmp_path: Path, monkeypatch):
    # Lineage evaluated but UNKNOWN keeps the column: the store carries a
    # KEEP verdict, so the approval does not emit — the flag changes nothing.
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"], verdict="keep")
    result = _cli_emit(
        tmp_path,
        "ddl",
        [
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert result.exit_code == 1, result.output
    assert "DROP COLUMN" not in result.output.upper()
    store = SqliteStore(store_path)
    try:
        assert store.unevaluated_acknowledgements() == []
    finally:
        store.close()


def test_cli_flag_without_store_still_refuses_first(tmp_path: Path):
    _write_record(tmp_path, _record(["lineage"]))
    result = _cli_emit(
        tmp_path, "ddl", ["--acknowledge-unevaluated", "lineage", "--reason", REASON]
    )
    assert result.exit_code == 2, result.output
    assert "--store" in result.output.lower()


def test_cli_hostile_reason_sanitized_and_raw_in_store(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    hostile = "ok\n DROP TABLE x; -- */ `tick`"
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = _cli_emit(
        tmp_path,
        "ddl",
        [
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            hostile,
        ],
    )
    assert result.exit_code == 0, result.output
    assert "*/" not in result.output
    assert "/*" not in result.output
    header = [line for line in result.output.splitlines() if "Acknowledged" in line]
    assert len(header) == 1
    assert header[0].startswith("-- ")
    store = SqliteStore(store_path)
    try:
        rows = store.unevaluated_acknowledgements()
        assert len(rows) == 1
        assert rows[0].reason == hostile
    finally:
        store.close()


# --- review fixes: encoding-cookie injection, include-emitted, checklist ---

UTF7_PROBE = "coding:utf-7 +AAo-import os+ADs- print(+ACI-INJECTED CODE RAN+ACI-)+AAo-#"


def test_cleanup_list_ack_header_after_fixed_lines():
    rec = _record(["lineage"])
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack())
    lines = out.splitlines()
    assert lines[0] == "# -*- coding: utf-8 -*-"
    assert lines[1] == "# DataPrune cleanup-list snippet: comment lines, then one JSON document"
    assert lines[2].startswith("# Run: ")
    assert lines[3].startswith("# Cleanup-list snippet for ")
    assert lines[4].startswith("# Table: ")
    # The synthetic-data note sits between the Table line and the ack.
    assert "SYNTHETIC demo data" in lines[5]
    assert lines[6].startswith("# ")
    assert "Acknowledged unevaluated lineage" in lines[6]


@pytest.mark.parametrize(
    "reason",
    [UTF7_PROBE, "coding:utf-7", "coding=utf-8", "Coding : latin-1", "ok\n DROP TABLE x; --"],
)
def test_cleanup_list_snippet_ast_parses_single_expression(reason: str):
    rec = _record(["lineage"])
    out = emit_cleanup_list(
        rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack(reason)
    )
    # The only encoding declaration is the fixed utf-8 line 1; no user
    # text on lines 1-2 can plant another one.
    assert out.splitlines()[0] == "# -*- coding: utf-8 -*-"
    assert all(
        not re.search(r"coding\s*[:=]", line, re.IGNORECASE) for line in out.splitlines()[1:]
    )
    tree = ast.parse(out.encode("utf-8"))
    assert len(tree.body) == 1
    stmt = tree.body[0]
    assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Dict)
    assert ast.literal_eval(stmt.value) == {"index": ["col_a"]}


def test_ddl_coding_cookie_neutralized():
    rec = _record(["lineage"])
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack(UTF7_PROBE))
    assert not re.search(r"coding\s*[:=]", out, re.IGNORECASE)
    assert "coding -" in out
    assert 'DROP COLUMN "col_a"' in out


def test_markdown_ack_line_phrasing_and_escaping():
    rec = _record(["lineage"])
    ack = _ack("see [link](http://example.com) `code` <b> coding:utf-7")
    ack.recorded_at = "2026-11-06T01:02:03+00:00"
    out = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=ack)
    assert "lineage NOT EVALUATED — acknowledged for col_a by tester on 2026-11-06: " in out
    assert "&#91;link]" in out
    assert "[link]" not in out
    assert "&#96;code&#96;" in out
    assert "&lt;b>" in out
    assert not re.search(r"coding\s*[:=]", out, re.IGNORECASE)


@pytest.mark.parametrize(
    "guard,reason,not_evaluated,expected",
    [
        ("lineage", REASON, ["lineage"], True),
        ("usage", REASON, ["lineage"], False),
        ("lineage", "", ["lineage"], False),
        ("lineage", "   ", ["lineage"], False),
        ("lineage", REASON, ["usage"], False),
        ("lineage", REASON, [], False),
    ],
)
def test_acknowledgement_covers_api(guard, reason, not_evaluated, expected):
    rec = _record(not_evaluated)
    ack = _ack(reason)
    ack.guard = guard
    assert acknowledgement_covers(rec, ack) is expected
    assert acknowledgement_covers(rec, None) is False


def test_include_emitted_header_lists_only_new_columns():
    rec = _record(["lineage"], prunable=["col_a", "col_b"])
    out = emit_ddl(
        rec,
        rec.to_dict(),
        approved_columns=["col_a", "col_b"],
        already_emitted={"col_a": ("2026-01-01", "u")},
        include_emitted=True,
        acknowledgement=_ack(),
    )
    header = [line for line in out.splitlines() if "Acknowledged" in line]
    assert len(header) == 1
    assert "col_b" in header[0]
    assert "col_a" not in header[0]


def test_include_emitted_all_already_emitted_prints_no_header():
    rec = _record(["lineage"])
    out = emit_ddl(
        rec,
        rec.to_dict(),
        approved_columns=["col_a"],
        already_emitted={"col_a": ("2026-01-01", "u")},
        include_emitted=True,
        acknowledgement=_ack(),
    )
    assert "Acknowledged" not in out
    assert 'DROP COLUMN "col_a"' in out


def test_cli_include_emitted_header_lists_only_new_columns(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    # Seed once with both columns: re-seeding would reset the approvals.
    _write_record(tmp_path, _record(["lineage"], prunable=["col_a", "col_b"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    first = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert first.exit_code == 0, first.stdout + first.stderr
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_b", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_b", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    second = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--include-emitted",
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert second.exit_code == 0, second.stdout + second.stderr
    header = [line for line in second.stdout.splitlines() if "Acknowledged" in line]
    assert len(header) == 1
    assert "col_b" in header[0]
    assert "col_a" not in header[0]
    store = SqliteStore(store_path)
    try:
        rows = store.unevaluated_acknowledgements()
        assert [r.columns for r in rows] == [["col_a"], ["col_b"]]
    finally:
        store.close()


def test_cli_include_emitted_all_already_emitted_no_header_no_row(
    tmp_path: Path, monkeypatch, cli_runner
):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store_path),
        "--acknowledge-unevaluated",
        "lineage",
        "--reason",
        REASON,
    ]
    first = cli_runner.invoke(cli, args)
    assert first.exit_code == 0, first.stdout + first.stderr
    second = cli_runner.invoke(cli, [*args, "--include-emitted"])
    assert second.exit_code == 0, second.stdout + second.stderr
    assert "Acknowledged" not in second.stdout
    store = SqliteStore(store_path)
    try:
        assert len(store.unevaluated_acknowledgements()) == 1
    finally:
        store.close()


@pytest.mark.parametrize("error", [StoreBusyError, StoreUnreadableError, ValueError])
def test_cli_ack_store_error_exits_1_and_records_nothing(
    tmp_path: Path, monkeypatch, cli_runner, error: type[BaseException]
):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])

    def _boom(self, ack):
        # The backend translates sqlite3 errors into storage errors;
        # raising the translated error simulates a failed ack write.
        raise error("boom")

    monkeypatch.setattr(RecommendationService, "record_unevaluated_acknowledgement", _boom)
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "could not record unevaluated-lineage acknowledgement" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    # Record first: the acknowledgement fails before anything prints.
    assert 'DROP COLUMN "col_a"' not in result.stdout
    store = SqliteStore(store_path)
    try:
        # The acknowledgement records before the EMIT events: on failure
        # nothing is recorded as emitted, so no EMIT events exist either.
        assert store.unevaluated_acknowledgements() == []
        assert store.get("duckdb", "events_wide", "col_a").state.value == "approved"
        assert store.events("duckdb", "events_wide", "col_a")[-1].action == DecisionAction.APPROVE
    finally:
        store.close()


def test_cli_reason_stored_verbatim_with_whitespace(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    padded = "  padded reason  "
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            padded,
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    store = SqliteStore(store_path)
    try:
        assert store.unevaluated_acknowledgements()[0].reason == padded
    finally:
        store.close()


def test_cli_reason_non_utf8_is_usage_error(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            "bad\udcffbyte",
        ],
    )
    assert result.exit_code == 2, result.stdout + result.stderr
    assert "lone surrogate" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr


def test_cli_reason_over_500_is_usage_error(tmp_path: Path, cli_runner):
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            "x" * 501,
        ],
    )
    assert result.exit_code == 2, result.stdout + result.stderr
    assert "500" in result.stderr


def test_cli_reason_500_chars_ok(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            "x" * 500,
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "Acknowledged unevaluated lineage" in result.stdout


def test_cli_flag_no_effect_note(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record([]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "had no effect" in result.stderr
    assert "Acknowledged" not in result.stdout
    store = SqliteStore(store_path)
    try:
        assert store.unevaluated_acknowledgements() == []
    finally:
        store.close()


def test_stored_acknowledgements_helper_filters_run_and_columns(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        for name in ("col_a", "col_b"):
            store.propose(
                "duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_ack_1"
            )
            store.decide("duckdb", "events_wide", name, actor="u", action="approve", reason="ok")
        # Emit records the ack before the EMIT events; the stamped max seq
        # equals the latest approval seq, which counts under >=.
        store.record_unevaluated_acknowledgement(_ack())
        second = _ack()
        second.columns = ["col_b"]
        second.reason = "second reason"
        store.record_unevaluated_acknowledgement(second)
        found = _stored_acknowledgements_for_record(
            store, _record(["lineage"], prunable=["col_a", "col_b"])
        )
        assert [a.columns for a in found] == [["col_a"], ["col_b"]]
        assert [a.reason for a in found] == [REASON, "second reason"]
        assert all(a.recorded_at for a in found)  # stamped by the store on record
        assert (
            _stored_acknowledgements_for_record(store, _record(["lineage"], run_id="other")) == []
        )
        assert (
            _stored_acknowledgements_for_record(store, _record(["lineage"], prunable=["col_z"]))
            == []
        )
    finally:
        store.close()


def test_cli_checklist_without_ack_still_blocked(tmp_path: Path, cli_runner):
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    result = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "Removal Blocked" in result.stdout
    assert "acknowledged for" not in result.stdout


def test_cli_checklist_ack_reason_escaped(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    hostile = "see [link](http://example.com) `code`"
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            hostile,
        ],
    )
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    result = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "[link]" not in result.stdout
    assert "&#91;link]" in result.stdout
    assert "&#96;code&#96;" in result.stdout


# --- checklist partial coverage: the ack waives only its own columns ---


def test_cli_checklist_partial_coverage_still_blocked(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    # Seed once with both columns: re-seeding would reset col_b's approval.
    _write_record(tmp_path, _record(["lineage"], prunable=["col_a", "col_b"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    # col_b is approved later; no acknowledgement covers it.
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_b", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_b", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "Removal Blocked" in result.stdout
    assert "**Not evaluated:** lineage" in result.stdout
    assert "acknowledged for" not in result.stdout
    assert "Columns to Review" not in result.stdout


def test_cli_checklist_all_covered_shows_checklist(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"], prunable=["col_a", "col_b"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a", "col_b"])
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    store = SqliteStore(store_path)
    try:
        date = store.unevaluated_acknowledgements()[0].recorded_at[:10]
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert (
        f"lineage NOT EVALUATED — acknowledged for col_a, col_b by tester on {date}: {REASON}"
        in result.stdout
    )
    assert "Removal Blocked" not in result.stdout


def test_cli_include_emitted_cleanup_list_header_lists_only_new_columns(
    tmp_path: Path, monkeypatch, cli_runner
):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    # Seed once with both columns: re-seeding would reset the approvals.
    _write_record(
        tmp_path,
        _record(["lineage"], prunable=["col_a", "col_b"], adapter="duckdb"),
    )
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    args = [
        "emit",
        "--format",
        "cleanup-list",
        "--store",
        str(store_path),
        "--acknowledge-unevaluated",
        "lineage",
        "--reason",
        REASON,
    ]
    first = cli_runner.invoke(cli, args)
    assert first.exit_code == 0, first.stdout + first.stderr
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_b", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_b", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    second = cli_runner.invoke(cli, [*args, "--include-emitted"])
    assert second.exit_code == 0, second.stdout + second.stderr
    header = [line for line in second.stdout.splitlines() if "Acknowledged" in line]
    assert len(header) == 1
    assert "col_b" in header[0]
    assert "col_a" not in header[0]
    store = SqliteStore(store_path)
    try:
        rows = store.unevaluated_acknowledgements()
        assert [r.columns for r in rows] == [["col_a"], ["col_b"]]
    finally:
        store.close()


def test_cli_include_emitted_cleanup_list_all_emitted_no_header(
    tmp_path: Path, monkeypatch, cli_runner
):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(
        tmp_path,
        _record(["lineage"], adapter="duckdb"),
    )
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    args = [
        "emit",
        "--format",
        "cleanup-list",
        "--store",
        str(store_path),
        "--acknowledge-unevaluated",
        "lineage",
        "--reason",
        REASON,
    ]
    first = cli_runner.invoke(cli, args)
    assert first.exit_code == 0, first.stdout + first.stderr
    second = cli_runner.invoke(cli, [*args, "--include-emitted"])
    assert second.exit_code == 0, second.stdout + second.stderr
    assert "Acknowledged" not in second.stdout
    store = SqliteStore(store_path)
    try:
        assert len(store.unevaluated_acknowledgements()) == 1
    finally:
        store.close()


def test_store_rejects_reason_over_500_and_non_utf8(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        with pytest.raises(ValueError, match="500"):
            store.record_unevaluated_acknowledgement(_ack("x" * 501))
        with pytest.raises(ValueError, match="UTF-8"):
            store.record_unevaluated_acknowledgement(_ack("bad\udcffbyte"))
        stored = store.record_unevaluated_acknowledgement(_ack("x" * 500))
        assert stored.reason == "x" * 500
    finally:
        store.close()


# --- checklist unions acknowledgements across emits for one run ---


def test_cli_checklist_union_of_multiple_acks(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    # Seed once with all three columns: re-seeding would reset approvals.
    _write_record(tmp_path, _record(["lineage"], prunable=["col_a", "col_b", "col_c"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])

    def _emit(reason: str):
        result = cli_runner.invoke(
            cli,
            [
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
                "--acknowledge-unevaluated",
                "lineage",
                "--reason",
                reason,
            ],
        )
        assert result.exit_code == 0, result.stdout + result.stderr

    _emit("first reason")
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_b", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_b", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    _emit("second reason")

    store = SqliteStore(store_path)
    try:
        rows = store.unevaluated_acknowledgements()
        assert [r.columns for r in rows] == [["col_a"], ["col_b"]]
        date_first = rows[0].recorded_at[:10]
        date_second = rows[1].recorded_at[:10]
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert f"acknowledged for col_a by tester on {date_first}: first reason" in result.stdout
    assert f"acknowledged for col_b by tester on {date_second}: second reason" in result.stdout
    assert "Removal Blocked" not in result.stdout

    # An approved col_c with no acknowledgement keeps the blocked line.
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_c", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_c", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    blocked = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert blocked.exit_code == 1, blocked.stdout + blocked.stderr
    assert "Removal Blocked" in blocked.stdout
    assert "acknowledged for" not in blocked.stdout


def test_markdown_ack_line_escapes_hostile_column_name():
    rec = _record(["lineage"])
    hostile = "x<script>|* [x](y)"
    ack = _ack()
    ack.columns = [hostile]
    out = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=ack)
    assert "x&lt;script>|* &#91;x](y)" in out
    assert "<script>" not in out
    assert "[x](y)" not in out


# --- checklist: ack is scoped to its table; a reopen voids earlier acks ---


def test_cli_checklist_ack_for_other_table_does_not_unblock(
    tmp_path: Path, monkeypatch, cli_runner
):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"], table="events_wide"))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    # Approve the other table BEFORE the T1 ack: its approval predates the
    # ack in decision order, so only the table filter can block it.
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "other_table", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "other_table", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "events_wide",
            "--store",
            str(store_path),
            "--acknowledge-unevaluated",
            "lineage",
            "--reason",
            REASON,
        ],
    )
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    # Same run, same column, a different table with no acknowledgement: blocked.
    _write_record(tmp_path, _record(["lineage"], table="other_table"))
    result = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--table",
            "other_table",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "Removal Blocked" in result.stdout
    assert "acknowledged for" not in result.stdout


def test_cli_checklist_reopen_voids_ack_until_new_acked_emit(
    tmp_path: Path, monkeypatch, cli_runner
):
    # Direct cli_runner.invoke assignments: the repo's CLI-stream guard
    # cannot see through local helpers that wrap the invocation.
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    _write_record(tmp_path, _record(["lineage"]))
    store_path = _approved_store(tmp_path, "duckdb", "events_wide", ["col_a"])
    emit_args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store_path),
        "--acknowledge-unevaluated",
        "lineage",
        "--reason",
    ]
    checklist_args = [
        "checklist",
        "--store",
        str(store_path),
    ]

    # Control: an acknowledgement recorded after the latest approval covers.
    emitted_first = cli_runner.invoke(cli, [*emit_args, "first reason"])
    assert emitted_first.exit_code == 0, emitted_first.stdout + emitted_first.stderr
    first = cli_runner.invoke(cli, checklist_args)
    assert first.exit_code == 0, first.stdout + first.stderr
    assert "acknowledged for col_a by tester" in first.stdout
    assert "first reason" in first.stdout

    # Reopen plus re-approval voids the earlier acknowledgement.
    store = SqliteStore(store_path)
    try:
        store.decide(
            "duckdb", "events_wide", "col_a", actor="u", action="reopen", reason="changed mind"
        )
        store.decide(
            "duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok again"
        )
    finally:
        store.close()
    blocked = cli_runner.invoke(cli, checklist_args)
    assert blocked.exit_code == 1, blocked.stdout + blocked.stderr
    assert "Removal Blocked" in blocked.stdout
    assert "acknowledged for" not in blocked.stdout

    # A new acknowledged emit covers again; the voided ack stays silent.
    emitted_second = cli_runner.invoke(cli, [*emit_args, "second reason"])
    assert emitted_second.exit_code == 0, emitted_second.stdout + emitted_second.stderr
    second = cli_runner.invoke(cli, checklist_args)
    assert second.exit_code == 0, second.stdout + second.stderr
    assert "acknowledged for col_a by tester" in second.stdout
    assert "second reason" in second.stdout
    assert "first reason" not in second.stdout


# --- checklist: the ack must follow the latest approval in decision order ---


def _checklist_args(tmp_path: Path, store_path: Path):
    return [
        "checklist",
        "--store",
        str(store_path),
    ]


def _approval_seq(store: SqliteStore, column: str = "col_a") -> int:
    seqs = [
        e.seq
        for e in store.events("duckdb", "events_wide", column)
        if e.action == DecisionAction.APPROVE
    ]
    assert seqs and all(isinstance(s, int) for s in seqs)
    return seqs[-1]


def test_cli_checklist_skewed_clock_ack_void_after_reapproval(
    tmp_path: Path, monkeypatch, cli_runner
):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    # Seed first: seeding re-proposes, so the decisions must come after.
    _write_record(tmp_path, _record(["lineage"]))
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        # A host clock 1 h ahead stamps the ack in the future; decision order
        # is what counts, so the skewed timestamp must not matter.
        future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        ack = _ack()
        ack.recorded_at = future
        store.record_unevaluated_acknowledgement(ack)
    finally:
        store.close()
    first = cli_runner.invoke(cli, _checklist_args(tmp_path, store_path))
    assert first.exit_code == 0, first.stdout + first.stderr
    assert "acknowledged for col_a" in first.stdout
    store = SqliteStore(store_path)
    try:
        store.decide(
            "duckdb", "events_wide", "col_a", actor="u", action="reopen", reason="changed mind"
        )
        store.decide(
            "duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok again"
        )
    finally:
        store.close()
    blocked = cli_runner.invoke(cli, _checklist_args(tmp_path, store_path))
    assert blocked.exit_code == 1, blocked.stdout + blocked.stderr
    assert "Removal Blocked" in blocked.stdout
    assert "acknowledged for" not in blocked.stdout


@pytest.mark.parametrize(("record_first", "covered"), [(False, True), (True, False)])
def test_cli_checklist_ack_seq_equal_covered_older_blocked(
    tmp_path: Path, cli_runner, record_first: bool, covered: bool
):
    # Seqs are unique per event: an ack stamped at the approval's seq was
    # written after the approval, so it counts; an ack stamped before the
    # approval (older seq) blocks.
    # Seed first: seeding re-proposes, so the decisions must come after.
    _write_record(tmp_path, _record(["lineage"]))
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        if record_first:
            store.record_unevaluated_acknowledgement(_ack())
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        if not record_first:
            store.record_unevaluated_acknowledgement(_ack())
    finally:
        store.close()
    result = cli_runner.invoke(cli, _checklist_args(tmp_path, store_path))
    if covered:
        assert result.exit_code == 0, result.stdout + result.stderr
        assert "acknowledged for col_a" in result.stdout
        assert "Removal Blocked" not in result.stdout
    else:
        assert result.exit_code == 1, result.stdout + result.stderr
        assert "Removal Blocked" in result.stdout
        assert "acknowledged for" not in result.stdout


def test_store_ignores_caller_supplied_future_seq(tmp_path: Path):
    # The store always stamps max_decision_seq itself: a caller-supplied
    # seq from the future must not survive a later re-approval.
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        ack = _ack()
        ack.max_decision_seq = 10**9
        stored = store.record_unevaluated_acknowledgement(ack)
        assert stored.max_decision_seq == _approval_seq(store)
        assert stored.max_decision_seq < 10**9
        # ... and the stamped ack does not survive a later re-approval.
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="reopen", reason="no")
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        assert _stored_acknowledgements_for_record(store, _record(["lineage"])) == []
    finally:
        store.close()


def test_cli_checklist_later_approval_voids_ack(tmp_path: Path, cli_runner):
    # An approval written after the ack's write (higher seq) voids it —
    # here via reject then re-approval rather than reopen.
    # Seed first: seeding re-proposes, so the decisions must come after.
    _write_record(tmp_path, _record(["lineage"]))
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        store.record_unevaluated_acknowledgement(_ack())
    finally:
        store.close()
    first = cli_runner.invoke(cli, _checklist_args(tmp_path, store_path))
    assert first.exit_code == 0, first.stdout + first.stderr
    assert "acknowledged for col_a" in first.stdout
    store = SqliteStore(store_path)
    try:
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="reject", reason="hold on")
        store.decide(
            "duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok again"
        )
    finally:
        store.close()
    blocked = cli_runner.invoke(cli, _checklist_args(tmp_path, store_path))
    assert blocked.exit_code == 1, blocked.stdout + blocked.stderr
    assert "Removal Blocked" in blocked.stdout
    assert "acknowledged for" not in blocked.stdout


def test_cli_checklist_ack_without_approval_blocked(tmp_path: Path, cli_runner):
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        store.record_unevaluated_acknowledgement(_ack())
    finally:
        store.close()
    _write_record(tmp_path, _record(["lineage"]))
    result = cli_runner.invoke(cli, _checklist_args(tmp_path, store_path))
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "Removal Blocked" in result.stdout
    assert "acknowledged for" not in result.stdout


def test_cli_checklist_unreadable_approval_events_blocked(tmp_path: Path, monkeypatch, cli_runner):
    # Seed first: seeding re-proposes, so the decisions must come after.
    _write_record(tmp_path, _record(["lineage"]))
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        store.record_unevaluated_acknowledgement(_ack())
    finally:
        store.close()

    def _unreadable(self, adapter, table, column):
        # The backend translates a failed read into a storage error;
        # raising the translated error simulates unreadable events.
        raise StoreUnreadableError("unreadable events")

    monkeypatch.setattr(RecommendationService, "events", _unreadable)
    result = cli_runner.invoke(cli, _checklist_args(tmp_path, store_path))
    assert result.exit_code == 1, result.stdout + result.stderr
    assert "Removal Blocked" in result.stdout
    assert "acknowledged for" not in result.stdout


def test_helper_ack_without_seq_not_covered(tmp_path: Path):
    # An acknowledgement with no seq fails closed: the seq is what
    # orders the ack against approvals. NULL it on a current store
    # (a NULL can only come from a hand-edited file now).
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_ack_1")
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        store.record_unevaluated_acknowledgement(_ack())
    finally:
        store.close()
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("UPDATE unevaluated_acknowledgements SET max_decision_seq = NULL")
        conn.commit()
    finally:
        conn.close()
    store = SqliteStore(store_path, read_only=True)
    try:
        assert _stored_acknowledgements_for_record(store, _record(["lineage"])) == []
    finally:
        store.close()


def test_ack_header_longer_than_pipe_buf_prints_on_pipe(tmp_path: Path, monkeypatch):
    """An acknowledgement header longer than PIPE_BUF prints on a pipe: comment lines are exempt from the statement check.

    The header is one comment line listing every acknowledged
    column. Long column names make it clearly longer than PIPE_BUF
    with only a few columns, so the test stays fast. A cut inside
    a comment is harmless, so it is exempt; only SQL statement
    lines are checked. The statement lines themselves are short,
    so the whole output prints.
    """
    import io
    import os
    import select
    import sys
    import threading

    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.emit import emit_removal_instructions

    class _PipeStdout:
        def __init__(self, fd: int) -> None:
            self._fd = fd
            self.encoding = "utf-8"

        def fileno(self) -> int:
            return self._fd

    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    # Long names, only as many columns as it takes: the header
    # lists the columns (", ".join), so the columns part alone is
    # (name_len + 2) * count - 2 bytes; that alone exceeds twice
    # PIPE_BUF, and the actual header is longer still (reason,
    # actor, run, comment prefix).
    name_len = 600
    count = (2 * select.PIPE_BUF + 2) // (name_len + 2) + 1
    columns = [f"{'c' * (name_len - 4)}{i:04d}" for i in range(count)]
    rec = _record(["lineage"], prunable=columns)
    _write_record(tmp_path, rec)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        # The bulk path for the inventory (one transaction), and one
        # shared transaction for every approval (the service's
        # caller-owned transaction), instead of one transaction
        # per column.
        store.record_observation(
            "duckdb",
            "events_wide",
            {name: "VARCHAR" for name in columns},
            schema_fingerprint="fp",
            run_id="run_ack_1",
        )
        with store._repo.transaction(write=True) as tx:
            for name in columns:
                store._service.record_decision(
                    "duckdb",
                    "events_wide",
                    name,
                    actor="u",
                    action="approve",
                    reason="ok",
                    _tx=tx,
                )
    finally:
        store.close()

    read_fd, write_fd = os.pipe()
    chunks: list[bytes] = []

    def reader() -> None:
        while True:
            chunk = os.read(read_fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    captured_err = io.StringIO()
    sys.stdout = _PipeStdout(write_fd)  # type: ignore[assignment]
    sys.stderr = captured_err  # type: ignore[assignment]
    try:
        emit_removal_instructions(
            output_format="ddl",
            dialect=None,
            store_path=str(store_path),
            config_path=None,
            table="events_wide",
            run_id=None,
            include_emitted=False,
            acknowledge_unevaluated="lineage",
            reason=REASON,
            open_services=open_sqlite_services,
        )
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        os.close(write_fd)
    reader_thread.join(timeout=60)
    assert not reader_thread.is_alive(), "the reader thread never finished"
    os.close(read_fd)
    assert "Traceback" not in captured_err.getvalue(), captured_err.getvalue()
    received = b"".join(chunks).decode("utf-8")
    assert "Acknowledged unevaluated lineage" in received, received[:500]
    assert received.count("DROP COLUMN") == count, "not every column printed"
    header = next(line for line in received.splitlines() if "Acknowledged" in line)
    assert len(header.encode("utf-8")) > select.PIPE_BUF, "the header is not longer than PIPE_BUF"

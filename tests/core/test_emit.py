# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Removal emitter tests.

Covers:
- name needing quoting (Client Org/Team, 2XOO) — DDL quotes per dialect and round-trips
- halted result — emits nothing but clear explanation
- record with non-empty not_evaluated — emits nothing and says why, naming guards
- clean record — emits DDL, cleanup-list, markdown
"""

from __future__ import annotations

import json

from sqlglot import exp, parse_one

from dataprune.core.emit import emit, emit_cleanup_list, emit_ddl, emit_markdown
from dataprune.core.runs import RunRecord


def _make_clean_record(
    table: str = "events_wide",
    prunable: list[str] | None = None,
    adapter: str = "duckdb",
) -> RunRecord:
    if prunable is None:
        prunable = ["col_a", "col_b"]
    return RunRecord(
        run_id="run_clean_123",
        recorded_at="2026-08-20T00:00:00+00:00",
        table=table,
        adapter=adapter,
        funnel={"discovered": 10, "usage_passed": 5, "final_prunable": len(prunable)},
        prunable=prunable,
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )


def _make_halted_record() -> RunRecord:
    return RunRecord(
        run_id="run_halted",
        recorded_at="2026-08-20T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
        funnel={"discovered": 100, "circuit_breaker_tripped": 0},
        prunable=["col_a", "col_b"],
        halted=True,
        halt_reason="circuit breaker tripped: 60% would be pruned",
        warnings={},
        not_evaluated=[],
    )


def _make_not_evaluated_record() -> RunRecord:
    return RunRecord(
        run_id="run_not_eval",
        recorded_at="2026-08-20T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
        funnel={"discovered": 100, "usage_passed": 50, "final_prunable": 2},
        prunable=["col_a", "col_b"],
        halted=False,
        halt_reason=None,
        warnings={
            "lineage": "lineage guard disabled — no real lineage source; lineage NOT EVALUATED",
            "column_kind": "column_kind not evaluated",
            "cleanup_list": "cleanup_list not evaluated",
        },
        not_evaluated=["column_kind", "cleanup_list", "lineage"],
    )


def _make_quoting_record() -> RunRecord:
    return RunRecord(
        run_id="run_quote",
        recorded_at="2026-08-20T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
        funnel={"discovered": 10, "final_prunable": 2},
        prunable=["Client Org/Team", "2XOO"],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )


def _raw_from_record(rec: RunRecord) -> dict:
    return rec.to_dict()


# --- quoting ---


def test_emit_ddl_quotes_special_names_per_dialect():
    rec = _make_quoting_record()
    raw = _raw_from_record(rec)

    for dialect in ["duckdb", "presto", "mysql", "bigquery"]:
        ddl = emit_ddl(rec, raw, dialect=dialect, approved_columns=rec.prunable)
        # Must contain quoted identifiers, not unquoted bare names that would be invalid
        assert "Client Org/Team" in ddl
        assert "2XOO" in ddl
        # Must not contain unquoted DROP without quoting? Check that statement contains DROP COLUMN
        assert "DROP COLUMN" in ddl.upper()

        # Every generated statement parses back, in its own dialect,
        # as an ALTER: a line no parser accepts is a failure here,
        # not a line to skip.
        lines = [
            line.strip()
            for line in ddl.splitlines()
            if line.strip() and not line.strip().startswith("--")
        ]
        assert len(lines) == len(rec.prunable)
        for line in lines:
            parsed = parse_one(line, read=dialect)
            assert isinstance(parsed, exp.Alter), (dialect, line, parsed)
            assert "Client Org/Team" in line or "2XOO" in line

    # Specifically, duckdb uses double quotes, mysql uses backticks
    ddl_duck = emit_ddl(rec, raw, dialect="duckdb", approved_columns=rec.prunable)
    assert '"Client Org/Team"' in ddl_duck
    assert '"2XOO"' in ddl_duck

    ddl_mysql = emit_ddl(rec, raw, dialect="mysql", approved_columns=rec.prunable)
    assert "`Client Org/Team`" in ddl_mysql
    assert "`2XOO`" in ddl_mysql


def test_emit_ddl_quotes_round_trip_via_sqlglot():
    """Columns needing quoting must survive parse → generate → parse."""
    rec = _make_quoting_record()
    raw = _raw_from_record(rec)
    from sqlglot import exp

    for dialect in ["duckdb", "presto"]:
        ddl = emit_ddl(rec, raw, dialect=dialect, approved_columns=rec.prunable)
        lines = [ln for ln in ddl.splitlines() if ln.strip() and not ln.strip().startswith("--")]
        assert len(lines) == len(rec.prunable)
        for line, expected in zip(lines, sorted(rec.prunable)):
            parsed = parse_one(line, read=dialect)
            # parsed should be Alter with a DROP COLUMN action
            assert isinstance(parsed, exp.Alter)
            drop = parsed.args["actions"][0]
            assert isinstance(drop, exp.Drop)
            assert drop.args.get("kind") == "COLUMN"
            # The dropped target moved storage keys across sqlglot versions
            # (Drop.this held it in 26.7.0, Drop.tables holds it in 30.18),
            # so locate it by AST type rather than by storage key.
            idents = [node.name for node in drop.find_all(exp.Identifier)]
            assert expected in idents
            # Regenerating from the parsed AST must preserve quoting.
            assert f'"{expected}"' in parsed.sql(dialect=dialect)


# --- halted ---


def test_halted_emits_nothing_but_explanation():
    rec = _make_halted_record()
    raw = _raw_from_record(rec)

    for fmt in ["ddl", "cleanup-list", "markdown"]:
        out = emit(rec, raw, fmt=fmt, approved_columns=rec.prunable)
        # Must not contain DROP COLUMN nor index entries as removal instruction
        assert "DROP COLUMN" not in out.upper() or "Halted" in out or "halted" in out.lower()
        # Must contain clear explanation
        assert "halted" in out.lower() or "circuit breaker" in out.lower()
        # Must mention halt reason or that prunable is not a recommendation
        assert "not a recommendation" in out.lower() or "circuit breaker" in out.lower()

    # DDL specifically should be comments, not DROP, when halted
    ddl = emit_ddl(rec, raw, dialect="duckdb", approved_columns=rec.prunable)
    assert (
        "DROP COLUMN" not in ddl or "--" in ddl
    )  # if DROP appears, it must be inside comment? safer: no DROP
    # Actually our implementation returns only comments when halted, so no DROP
    assert "DROP COLUMN" not in ddl.upper()


# --- not_evaluated ---


def test_not_evaluated_emits_nothing_and_names_guards():
    rec = _make_not_evaluated_record()
    raw = _raw_from_record(rec)

    for fmt in ["ddl", "cleanup-list", "markdown"]:
        out = emit(rec, raw, fmt=fmt, approved_columns=rec.prunable)
        assert "DROP COLUMN" not in out.upper()
        # Must name which guards did not run
        assert "column_kind" in out or "lineage" in out or "cleanup_list" in out
        assert (
            "not evaluated" in out.lower()
            or "not_evaluated" in out.lower()
            or "guards not evaluated" in out.lower()
        )

    # This record has column_kind, cleanup_list, lineage unevaluated -> emit nothing
    ddl = emit_ddl(rec, raw, dialect="duckdb", approved_columns=rec.prunable)
    assert "DROP COLUMN" not in ddl.upper()
    assert (
        "lineage" in ddl.lower()
        or "not_evaluated" in ddl.lower()
        or "guards not evaluated" in ddl.lower()
    )


# --- clean record ---


def test_clean_record_emits_all_formats():
    rec = _make_clean_record(prunable=["col_a", "col_b"])
    raw = _raw_from_record(rec)

    ddl = emit_ddl(rec, raw, dialect="duckdb", approved_columns=rec.prunable)
    assert "ALTER TABLE" in ddl.upper()
    assert "col_a" in ddl
    assert "col_b" in ddl
    assert "DROP COLUMN" in ddl.upper()

    cfg = emit_cleanup_list(rec, raw, approved_columns=rec.prunable)
    assert '"index"' in cfg
    assert "col_a" in cfg
    assert "col_b" in cfg
    # Should be valid JSON after header comment
    # Extract JSON part
    json_part = cfg[cfg.find("{") :]
    data = json.loads(json_part)
    assert sorted(data["index"]) == ["col_a", "col_b"]

    md = emit_markdown(rec, raw, approved_columns=rec.prunable)
    assert "col_a" in md
    assert "col_b" in md
    assert "- [ ]" in md
    assert "Removal Review Checklist" in md or "removal" in md.lower()


# --- ambiguous old record ---


def test_empty_funnel_refuses():
    raw = {
        "run_id": "run_empty_funnel",
        "recorded_at": "2026-08-20T00:00:00+00:00",
        "table": "events_wide",
        "adapter": "duckdb",
        "funnel": {},
        "prunable": [],
        "halted": False,
        "halt_reason": None,
        "warnings": {},
        "not_evaluated": [],
        "record_version": 1,
    }
    rec = RunRecord.from_dict(raw)
    out = emit(rec, raw, fmt="ddl", approved_columns=rec.prunable)
    assert "DROP COLUMN" not in out.upper()
    assert (
        "ambiguous" in out.lower()
        or "funnel" in out.lower()
        or "refusing" in out.lower()
        or "no evidence" in out.lower()
    )


def test_emit_via_cli(tmp_path):
    from helpers import seed_run

    rec = _make_clean_record(prunable=["Client Org/Team"])

    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    store_path = tmp_path / "recs.db"
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    store.propose(
        "duckdb",
        "events_wide",
        "Client Org/Team",
        schema_fingerprint="fp",
        run_id="run_clean_123",
    )
    store.decide(
        "duckdb", "events_wide", "Client Org/Team", actor="u", action="approve", reason="ok"
    )
    store.close()

    runner = StrictCliRunner()
    result = runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store_path)],
    )
    assert result.exit_code == 0, result.output
    assert "Client Org/Team" in result.output
    assert "DROP COLUMN" in result.output.upper()

    # Halted via CLI — refusal prints an explanation and exits non-zero
    rec_halted = _make_halted_record()
    seed_run(store_path, rec_halted)
    result_halted = runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert result_halted.exit_code != 0
    assert "halted" in result_halted.output.lower()
    assert "DROP COLUMN" not in result_halted.output.upper() or "--" in result_halted.output


def test_emit_refusal_exits_nonzero_and_derives_message_from_record(tmp_path):
    """Emit refusals exit nonzero: guards not evaluated, and nothing
    approved. The message names the run's actual not_evaluated set,
    not a hardcoded list. Checklist, by contrast, renders with
    nothing approved (tested below); only emit refuses on that."""
    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    runner = StrictCliRunner()

    from helpers import seed_run

    rec = _make_not_evaluated_record()
    rec.not_evaluated = ["column_kind", "cleanup_list"]
    emit_store = tmp_path / "emit.db"
    seed_run(emit_store, rec)
    result = runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(emit_store)],
    )
    assert result.exit_code != 0
    flat = result.output.replace("\n", "")
    assert "guards not evaluated: cleanup_list, column_kind" in flat
    assert "not_evaluated=column_kind, cleanup_list" in flat
    assert "every real run" not in result.output

    # No approved columns: checklist renders (exit 0), emit refuses.
    clean = _make_clean_record(prunable=["col_a"])
    store_path = tmp_path / "recs.db"
    seed_run(store_path, clean)
    store = SqliteStore(store_path)
    # The store must have seen this record's run: a recommendation from a
    # different run would make the checklist refuse (store never saw
    # the record), and this test is about the nothing-approved case.
    store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_clean_123")
    store.close()
    # Checklist renders the review checklist even with nothing approved
    # yet (that is when a reviewer needs it); emit still refuses.
    gated = runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert gated.exit_code == 0
    assert "## Withheld Pending Approval" in gated.output

    # Emit on the same record with nothing approved still refuses.
    emit_refused = runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert emit_refused.exit_code != 0
    assert "pending human approval" in emit_refused.output

    from dataprune.core.emit import refusal_explanation

    assert refusal_explanation(clean, clean.to_dict(), approved_columns=[]) is not None
    # None blocks like an empty selection; an approved selection renders.
    assert refusal_explanation(clean, clean.to_dict(), approved_columns=None) is not None
    assert refusal_explanation(clean, clean.to_dict(), approved_columns=clean.prunable) is None


def test_partition_blocked_keep_scheduled_overlap():
    from dataprune.core.emit.withheld import _partition_blocked

    pending, rejected, review, keep, scheduled = _partition_blocked(
        ["a", "b", "c", "d"],
        keep_verdict_columns=["a", "b"],
        scheduled_verdict_columns=["b", "c"],
    )
    assert pending == ["d"]
    assert rejected == []
    assert review == []
    assert keep == ["a", "b"]
    # Scheduled excludes keep: b is kept, not scheduled.
    assert scheduled == ["c"]


def test_unsafe_output_error_is_a_typed_internal_error() -> None:
    """An unsafe rendered line is an internal error, never ValueError."""
    from dataprune.core.emit.ddl import UnsafeOutputError
    from dataprune.errors import DataPruneError

    assert issubclass(UnsafeOutputError, DataPruneError)
    assert not issubclass(UnsafeOutputError, ValueError)

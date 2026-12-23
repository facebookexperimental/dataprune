# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit readiness service: refusal values, no Click, no store, no output."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from helpers import make_run_record

from dataprune.core.recommendations import (
    IllegalTransitionError,
    RecommendationNotFoundError,
    UnevaluatedAcknowledgement,
)
from dataprune.services.emit_readiness import (
    EmitLoaded,
    EmitRefusal,
    batch_busy,
    batch_refusal,
    check_old_spellings,
    recommendations_read_refusal,
    record_emit_events,
    stale_print_warning_message,
)
from dataprune.services.errors import (
    DecisionRecordedUnconfirmedError,
    DecisionTargetReadError,
    EmitRecheckRefusalError,
)
from dataprune.storage.contracts import StorageError, StoreBusyError, StoreUnavailableError

_MODULE = (
    Path(__file__).resolve().parents[2] / "src" / "dataprune" / "services" / "emit_readiness.py"
)


def _record(**overrides):
    return make_run_record(["col_a"], table="t", adapter="duckdb", **overrides)


def test_old_spellings_tag_check_wins_over_decision_check() -> None:
    called: list[str] = []

    def _decision() -> str | None:
        called.append("decision")
        return "decision refusal"

    refusal = check_old_spellings(
        tag_spelling_checks=[lambda: "tag refusal"],
        decision_spelling_check=_decision,
    )
    assert refusal is not None
    assert refusal.kind == "old_tag_spellings"
    assert refusal.message == "tag refusal"
    assert called == []


def test_old_spellings_decision_message_and_listing_failure() -> None:
    refusal = check_old_spellings(
        tag_spelling_checks=[lambda: None],
        decision_spelling_check=lambda: "decision refusal",
    )
    assert refusal is not None
    assert refusal.kind == "old_decision_rows"

    def _failing() -> str | None:
        raise DecisionTargetReadError("t", RuntimeError("boom"))

    refusal = check_old_spellings(tag_spelling_checks=[], decision_spelling_check=_failing)
    assert refusal is not None
    assert refusal.kind == "old_decision_rows"
    assert "could not read decisions for table 't'" in refusal.message
    assert "RuntimeError: boom" in refusal.message

    def _storage() -> str | None:
        raise StorageError("boom")

    with pytest.raises(StorageError):
        check_old_spellings(tag_spelling_checks=[], decision_spelling_check=_storage)


def test_emit_loaded_carries_the_load_fields() -> None:
    rec = _record()
    loaded = EmitLoaded(
        approved=["col_a"],
        keep=[],
        scheduled=[],
        states={"col_a": "approved"},
        emitted_info={},
        kept_on_request={},
        emit_rec=rec,
        rejected={},
        approved_keep=[],
        versions={"col_a": (1, None)},
    )
    assert loaded.emit_rec is rec
    assert loaded.approved == ["col_a"]


def test_service_imports_no_click_prints_nothing_and_never_exits() -> None:
    tree = ast.parse(_MODULE.read_text(encoding="utf-8"))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    assert not any(
        name == forbidden or name.startswith(f"{forbidden}.")
        for name in imports
        for forbidden in ("click", "rich", "sqlite3")
    )
    assert "sys" not in imports
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "print":
                raise AssertionError("service prints")
            if isinstance(func, ast.Attribute) and func.attr in {"exit", "print"}:
                raise AssertionError("service prints or exits")
            if isinstance(func, ast.Attribute) and func.attr == "_exit":
                raise AssertionError("service exits")


def test_emit_refusal_defaults_to_exit_1() -> None:
    assert EmitRefusal(kind="store_read", message="x").exit_code == 1


# --- record_emit_events ---


def _emit_kwargs(**overrides):
    rec = _record()
    kwargs: dict = {
        "emit_rec": rec,
        "raw": rec.to_dict(),
        "approved": ["col_a"],
        "emitted_info": None,
        "acknowledgement": None,
        "actor": "u",
        "output_format": "ddl",
        "record_ack": lambda _ack: None,
        "record_once": lambda _col, _actor: True,
        "busy_message": "busy wording",
        "recorded_message": "recorded wording",
    }
    kwargs.update(overrides)
    return kwargs


def test_record_emit_events_records_each_column() -> None:
    seen: list[str] = []
    outcome = record_emit_events(
        **_emit_kwargs(record_once=lambda col, _actor: seen.append(col) or True)
    )
    assert outcome.failure is None
    assert outcome.recorded_cols == ["col_a"]
    assert seen == ["col_a"]
    assert outcome.ack_recorded is False


def test_record_emit_events_records_exactly_the_planned_columns() -> None:
    """Planned columns record as given, without recomputing the gates."""
    seen: list[str] = []
    outcome = record_emit_events(
        **_emit_kwargs(
            approved=["col_a", "col_b"],
            planned_columns=["col_b"],
            record_once=lambda col, _actor: seen.append(col) or True,
        )
    )
    assert outcome.failure is None
    assert outcome.recorded_cols == ["col_b"]
    assert seen == ["col_b"]


def test_record_emit_events_empty_plan_records_nothing() -> None:
    """An empty plan records nothing and never resolves the actor."""
    outcome = record_emit_events(
        **_emit_kwargs(
            planned_columns=[],
            actor=None,
            actor_resolver=lambda explicit: (_ for _ in ()).throw(AssertionError("resolved")),
        )
    )
    assert outcome.failure is None
    assert outcome.recorded_cols == []


def test_record_emit_events_uses_injected_actor_resolver() -> None:
    seen: list[str] = []
    calls: list = []
    outcome = record_emit_events(
        **_emit_kwargs(
            actor=None,
            record_once=lambda col, actor: seen.append(actor) or True,
            actor_resolver=lambda explicit: calls.append(explicit) or "resolved",
        )
    )
    assert outcome.failure is None
    assert calls == [None]
    assert seen == ["resolved"]


def test_record_emit_events_does_not_resolve_actor_when_nothing_emitted() -> None:
    outcome = record_emit_events(
        **_emit_kwargs(
            approved=[],
            actor=None,
            actor_resolver=lambda explicit: (_ for _ in ()).throw(AssertionError("resolved")),
        )
    )
    assert outcome.failure is None
    assert outcome.recorded_cols == []


def test_record_emit_events_records_the_acknowledgement_first() -> None:
    calls: list = []
    rec = _record(not_evaluated=["lineage"])
    ack = UnevaluatedAcknowledgement(
        guard="lineage", reason="ok", actor="u", run_id="run1", adapter="duckdb", table="t"
    )
    outcome = record_emit_events(
        **_emit_kwargs(
            emit_rec=rec,
            raw=rec.to_dict(),
            acknowledgement=ack,
            record_ack=lambda stored: calls.append(stored),
        )
    )
    assert outcome.failure is None
    assert outcome.ack_recorded is True
    assert len(calls) == 1
    assert calls[0].columns == ["col_a"]
    assert calls[0].actor == "u"


def test_record_emit_events_ack_failure_records_nothing() -> None:
    rec = _record(not_evaluated=["lineage"])
    ack = UnevaluatedAcknowledgement(
        guard="lineage", reason="ok", actor="u", run_id="run1", adapter="duckdb", table="t"
    )

    def _fail(_stored) -> None:
        raise StoreBusyError("lock held")

    outcome = record_emit_events(
        **_emit_kwargs(emit_rec=rec, raw=rec.to_dict(), acknowledgement=ack, record_ack=_fail)
    )
    assert outcome.failure is not None
    assert outcome.failure.kind == "ack_failure"
    assert "busy wording" in outcome.failure.message
    assert outcome.recorded_cols == []
    assert outcome.ack_recorded is False


def test_record_emit_events_recheck_refusal_names_what_recorded() -> None:
    def _once(col: str, _actor: str) -> bool:
        if col == "col_b":
            raise EmitRecheckRefusalError("a hold landed")
        return True

    rec = make_run_record(["col_a", "col_b"], table="t", adapter="duckdb")
    outcome = record_emit_events(
        **_emit_kwargs(
            emit_rec=rec,
            raw=rec.to_dict(),
            approved=["col_a", "col_b"],
            record_once=_once,
        )
    )
    assert outcome.failure is not None
    assert outcome.failure.kind == "recheck_refusal"
    assert "cannot emit col_b: a hold landed" in outcome.failure.message
    assert "Already recorded in this emit: EMIT for col_a" in outcome.failure.message
    assert outcome.recorded_cols == ["col_a"]


def test_record_emit_events_unrecorded_columns_continue_and_fail() -> None:
    def _once(col: str, _actor: str) -> bool:
        if col == "col_a":
            raise RecommendationNotFoundError("gone")
        return True

    rec = make_run_record(["col_a", "col_b"], table="t", adapter="duckdb")
    outcome = record_emit_events(
        **_emit_kwargs(
            emit_rec=rec,
            raw=rec.to_dict(),
            approved=["col_a", "col_b"],
            record_once=_once,
        )
    )
    assert outcome.failure is not None
    assert outcome.failure.kind == "unrecorded"
    assert "EMIT for col_b" in outcome.failure.message
    assert len(outcome.unrecorded_messages) == 1
    assert "could not record emission for col_a" in outcome.unrecorded_messages[0]
    assert outcome.recorded_cols == ["col_b"]


def test_record_emit_events_illegal_transition_is_unrecorded() -> None:
    def _once(_col: str, _actor: str) -> bool:
        raise IllegalTransitionError("bad transition")

    outcome = record_emit_events(**_emit_kwargs(record_once=_once))
    assert outcome.failure is not None
    assert outcome.failure.kind == "unrecorded"
    assert outcome.failure.message == ""
    assert outcome.recorded_cols == []


def test_record_emit_events_unconfirmed_names_recorded_and_remainder() -> None:
    def _once(col: str, _actor: str) -> bool:
        if col == "col_a":
            raise DecisionRecordedUnconfirmedError()
        return True

    rec = make_run_record(["col_a", "col_b"], table="t", adapter="duckdb")
    outcome = record_emit_events(
        **_emit_kwargs(
            emit_rec=rec,
            raw=rec.to_dict(),
            approved=["col_a", "col_b"],
            record_once=_once,
        )
    )
    assert outcome.failure is not None
    assert outcome.failure.kind == "unconfirmed"
    assert "could not confirm EMIT for col_a: recorded wording" in outcome.failure.message
    assert "Columns not recorded: col_b" in outcome.failure.message
    assert outcome.recorded_cols == []


def test_record_emit_events_store_busy_stops_at_once() -> None:
    seen: list[str] = []

    def _once(col: str, _actor: str) -> bool:
        seen.append(col)
        raise StoreUnavailableError("disk full")

    rec = make_run_record(["col_a", "col_b"], table="t", adapter="duckdb")
    outcome = record_emit_events(
        **_emit_kwargs(
            emit_rec=rec,
            raw=rec.to_dict(),
            approved=["col_a", "col_b"],
            record_once=_once,
        )
    )
    assert outcome.failure is not None
    assert outcome.failure.kind == "store_unavailable"
    assert "disk full" in outcome.failure.message
    assert seen == ["col_a"]
    assert outcome.recorded_cols == []


def test_record_emit_events_busy_names_recorded_columns() -> None:
    def _once(col: str, _actor: str) -> bool:
        if col == "col_a":
            return True
        raise StoreBusyError("lock held")

    rec = make_run_record(["col_a", "col_b"], table="t", adapter="duckdb")
    outcome = record_emit_events(
        **_emit_kwargs(
            emit_rec=rec,
            raw=rec.to_dict(),
            approved=["col_a", "col_b"],
            record_once=_once,
        )
    )
    assert outcome.failure is not None
    assert "store is busy" in outcome.failure.message
    assert "EMIT for col_a" in outcome.failure.message
    assert outcome.recorded_cols == ["col_a"]


def test_record_emit_events_skips_refused_and_emitted_columns() -> None:
    seen: list[str] = []
    outcome = record_emit_events(
        **_emit_kwargs(
            emitted_info={"col_a": ("2026-09-10", "u")},
            record_once=lambda c, _actor: seen.append(c) or True,
        )
    )
    assert outcome.failure is None
    assert outcome.recorded_cols == []
    assert seen == []


# --- batch / after-print refusals ---


def test_batch_refusal_names_recorded_columns_and_recovery() -> None:
    refusal = batch_refusal(
        "hold landed",
        recorded_cols=["col_a"],
        acknowledgement=True,
        run_id="run1",
    )
    assert refusal.kind == "batch_refusal"
    assert refusal.exit_code == 1
    assert refusal.message == (
        "Refusing: hold landed. Already recorded in this emit: EMIT for col_a; "
        "unevaluated-lineage acknowledgement for run run1; nothing was printed — "
        "re-run emit with --include-emitted to print the recorded statements."
    )


def test_batch_refusal_reason_ending_in_a_period_is_not_doubled() -> None:
    refusal = batch_refusal(
        "holds or decisions under old spellings — each table has exactly one key.",
        recorded_cols=["col_a"],
        acknowledgement=False,
        run_id="run1",
    )
    assert ".." not in refusal.message
    assert refusal.message == (
        "Refusing: holds or decisions under old spellings — each table has exactly "
        "one key. Already recorded in this emit: EMIT for col_a; nothing was "
        "printed — re-run emit with --include-emitted to print the recorded "
        "statements."
    )


def test_batch_refusal_without_recorded_columns_is_bare() -> None:
    refusal = batch_refusal(
        "no stable read", recorded_cols=[], acknowledgement=False, run_id="run1"
    )
    assert refusal.message == "Refusing: no stable read"


def test_batch_busy_names_recorded_columns_and_recovery() -> None:
    refusal = batch_busy(recorded_cols=["col_a"], acknowledgement=False, run_id="run1")
    assert refusal.kind == "batch_busy"
    assert refusal.exit_code == 1
    assert refusal.message == (
        "Error: could not publish the emission: store is busy "
        "(another DataPrune process is writing to it). "
        "Already recorded in this emit: EMIT for col_a; nothing was printed — "
        "re-run emit with --include-emitted to print the recorded statements."
    )


def test_batch_busy_without_recorded_columns_still_carries_recovery() -> None:
    refusal = batch_busy(recorded_cols=[], acknowledgement=False, run_id="run1")
    assert refusal.message == (
        "Error: could not publish the emission: store is busy "
        "(another DataPrune process is writing to it); nothing was printed — "
        "re-run emit with --include-emitted to print the recorded statements."
    )


def test_recommendations_read_refusal_is_one_escaped_line() -> None:
    refusal = recommendations_read_refusal("boom")
    assert refusal.kind == "recommendations_read"
    assert refusal.exit_code == 1
    assert refusal.message == "Could not read recommendations: boom"
    hostile = recommendations_read_refusal("evil\n\x1b[31mred")
    assert "\n" not in hostile.message
    assert "\x1b" not in hostile.message
    assert "evil" in hostile.message


def test_stale_print_warning_names_hold_before_unapproved_sorted() -> None:
    message = stale_print_warning_message(
        [("b_col", "unapproved"), ("z_hold", "hold"), ("a_hold", "hold")],
        table="t",
        hint="--include-emitted",
    )
    assert message == (
        "Warning: the statements above were printed before a hold landed on "
        "`t.a_hold`, `t.z_hold` and `t.b_col` stopped being approved for emission; "
        "do not run them; re-run --include-emitted to check."
    )

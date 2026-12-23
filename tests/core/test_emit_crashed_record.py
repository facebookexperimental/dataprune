# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A crashed run record refuses in core.emit, never reads as clean."""

from __future__ import annotations

from dataprune.core.emit import (
    emit,
    emittable_columns,
    refusal_explanation,
    rendered_columns,
)
from dataprune.core.runs import RunRecord


def _crashed_record(*, funnel=None, failed_stage="usage") -> RunRecord:
    return RunRecord.from_failure(
        table="events_wide",
        adapter="duckdb",
        run_id="run_crashed",
        error="boom",
        failed_stage=failed_stage,
        funnel={"discovered": 5} if funnel is None else funnel,
        recorded_at="2026-08-20T00:00:00+00:00",
    )


def test_crashed_record_refuses_in_every_format() -> None:
    """Every format refuses a crash, names stage and error, never says clean."""
    rec = _crashed_record()
    raw = rec.to_dict()
    for fmt in ("ddl", "cleanup-list", "markdown"):
        out = emit(rec, raw, fmt=fmt, approved_columns=[])
        assert "DROP COLUMN" not in out.upper()
        assert "usage" in out
        assert "boom" in out
        assert "clean record" not in out.lower()


def test_crashed_record_refusal_names_stage_and_error() -> None:
    """The refusal query surface names the failed stage and the error."""
    rec = _crashed_record()
    raw = rec.to_dict()
    explanation = refusal_explanation(rec, raw, approved_columns=[])
    assert explanation is not None
    assert "usage" in explanation
    assert "boom" in explanation
    assert "clean record" not in explanation.lower()
    assert emittable_columns(rec, raw, []) == []
    assert rendered_columns(rec, [], {}, include_emitted=False) == []


def test_crashed_record_checklist_is_blocked_not_clean() -> None:
    """The checklist for a crash is Removal Blocked, not the clean page."""
    rec = _crashed_record()
    raw = rec.to_dict()
    out = emit(rec, raw, fmt="markdown", approved_columns=[])
    assert "Removal Blocked" in out
    assert "No prunable columns in this clean record" not in out


def test_crashed_record_with_prunable_columns_emits_no_drop() -> None:
    """A crash with an approved prunable column still emits no DROP."""
    raw = {
        "run_id": "run_crash_drop",
        "recorded_at": "2026-08-20T00:00:00+00:00",
        "table": "events_wide",
        "adapter": "duckdb",
        "funnel": {"discovered": 10, "final_prunable": 1},
        "prunable": ["c"],
        "halted": False,
        "halt_reason": None,
        "warnings": {},
        "not_evaluated": [],
        "record_version": 1,
        "error": "boom",
        "failed_stage": "evidence",
    }
    rec = RunRecord.from_dict(raw)
    out = emit(rec, raw, fmt="ddl", approved_columns=["c"])
    assert "DROP COLUMN" not in out.upper()
    assert "crashed" in out.lower()
    assert "evidence" in out
    assert "boom" in out
    assert emittable_columns(rec, raw, ["c"]) == []


def test_crashed_record_without_funnel_gets_crash_explanation() -> None:
    """Without a funnel or stage, the crash gate still wins over empty-funnel."""
    rec = _crashed_record(funnel={}, failed_stage=None)
    raw = rec.to_dict()
    out = emit(rec, raw, fmt="ddl", approved_columns=[])
    assert "DROP COLUMN" not in out.upper()
    assert "crashed" in out.lower()
    assert "boom" in out
    assert "Ambiguous record" not in out

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approval selection is required by the emit renderers.

A library caller that omits the selection used to get removal
statements for every PRUNE column. The selection is now a required
keyword argument; an empty selection emits nothing.
"""

from __future__ import annotations

import pytest

from dataprune.core.emit import (
    emit,
    emit_cleanup_list,
    emit_ddl,
    emit_markdown,
)
from dataprune.core.runs import RunRecord


def _record() -> tuple[RunRecord, dict]:
    rec = RunRecord(
        run_id="run_approval_required",
        recorded_at="2026-08-20T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
        funnel={"discovered": 10, "final_prunable": 2},
        prunable=["col_a", "col_b"],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )
    return rec, rec.to_dict()


def test_omitting_approval_selection_raises_type_error() -> None:
    rec, raw = _record()
    with pytest.raises(TypeError):
        emit_ddl(rec, raw)
    with pytest.raises(TypeError):
        emit_cleanup_list(rec, raw)
    with pytest.raises(TypeError):
        emit_markdown(rec, raw)
    with pytest.raises(TypeError):
        emit(rec, raw, "ddl")


def test_empty_approval_selection_emits_no_removal_statement() -> None:
    rec, raw = _record()
    ddl = emit_ddl(rec, raw, approved_columns=[])
    assert "DROP COLUMN" not in ddl
    assert "ALTER TABLE" not in ddl
    dispatched = emit(rec, raw, "ddl", approved_columns=[])
    assert "DROP COLUMN" not in dispatched
    assert "ALTER TABLE" not in dispatched


def test_none_approval_selection_blocks() -> None:
    """approved_columns=None blocks everything; an approved selection renders."""
    rec, raw = _record()
    blocked = emit_ddl(rec, raw, approved_columns=None)
    assert "DROP COLUMN" not in blocked
    assert "ALTER TABLE" not in blocked
    dispatched = emit(rec, raw, "ddl", approved_columns=None)
    assert "DROP COLUMN" not in dispatched
    assert "ALTER TABLE" not in dispatched
    approved = emit_ddl(rec, raw, approved_columns=rec.prunable)
    assert 'DROP COLUMN "col_a"' in approved
    assert 'DROP COLUMN "col_b"' in approved


def test_emit_dispatch_refuses_without_approvals() -> None:
    """emit() with no approval selection refuses in every format."""
    rec, raw = _record()
    ddl = emit(rec, raw, "ddl", approved_columns=None)
    assert "DROP COLUMN" not in ddl
    assert "ALTER TABLE" not in ddl
    snippet = emit(rec, raw, "cleanup-list", approved_columns=None)
    assert '"index"' not in snippet
    checklist = emit(rec, raw, "markdown", approved_columns=None)
    assert "**Approved columns:** 0" in checklist

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Old stored runs keep working after adapter-name normalization.

A run recorded before normalization under a mixed-case adapter name
(for example `DuckDB`) reads back normalized, so emit and checklist
accept it after approval instead of refusing it as uninstalled.
"""

from __future__ import annotations

from dataprune.core.emit import emit_ddl, emit_markdown
from dataprune.core.runs import RunRecord


def _old_record_dict() -> dict:
    return {
        "run_id": "run_old_mixed_case",
        "recorded_at": "2026-08-20T00:00:00+00:00",
        "table": "events_wide",
        "adapter": "DuckDB",
        "record_version": 1,
        "funnel": {"discovered": 10, "final_prunable": 1},
        "prunable": ["col_a"],
        "halted": False,
        "halt_reason": None,
        "warnings": {},
        "not_evaluated": [],
    }


def test_old_mixed_case_record_accepted_after_approval() -> None:
    record = RunRecord.from_dict(_old_record_dict())
    assert record.adapter == "duckdb"
    ddl = emit_ddl(record, record.to_dict(), approved_columns=["col_a"])
    assert 'DROP COLUMN "col_a"' in ddl
    checklist = emit_markdown(record, record.to_dict(), approved_columns=["col_a"])
    assert "Removal Blocked" not in checklist
    assert "Removal Review Checklist" in checklist

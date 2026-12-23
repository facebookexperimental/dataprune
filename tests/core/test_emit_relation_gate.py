# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DDL never guesses its target from the scan name when the relation is unknown.

An adapter that declares a relation lookup names the warehouse
relation in every run. When a run records none, DDL refuses; adapters
without the hook keep the scan name as the target.
"""

from __future__ import annotations

import pytest

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import Known
from dataprune.core.emit import (
    emit,
    emit_cleanup_list,
    emit_ddl,
    emit_markdown,
    refusal_explanation,
)
from dataprune.core.runs import RunRecord


def _record(*, relation_name: str | None) -> tuple[RunRecord, dict]:
    rec = RunRecord(
        run_id="run_relation_gate",
        recorded_at="2026-08-20T00:00:00+00:00",
        table="logical_orders",
        adapter="duckdb",
        funnel={"discovered": 10, "final_prunable": 1},
        prunable=["cold"],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
        relation_name=relation_name,
    )
    return rec, rec.to_dict()


@pytest.fixture
def declaring_adapter(monkeypatch):
    """DuckDBAdapter declaring a relation lookup, restored after the test."""
    monkeypatch.setattr(
        DuckDBAdapter,
        "get_relation_name",
        lambda self, table: Known("warehouse.physical_orders"),
        raising=False,
    )


def test_ddl_refuses_unknown_relation_for_declaring_adapter(declaring_adapter) -> None:
    rec, raw = _record(relation_name=None)
    ddl = emit_ddl(rec, raw, approved_columns=rec.prunable)
    assert "DROP COLUMN" not in ddl
    assert "ALTER TABLE" not in ddl
    assert "relation is unknown" in ddl
    dispatched = emit(rec, raw, "ddl", approved_columns=rec.prunable)
    assert "DROP COLUMN" not in dispatched
    assert refusal_explanation(rec, raw, approved_columns=rec.prunable, fmt="ddl") is not None


def test_ddl_refuses_blank_relation_for_declaring_adapter(declaring_adapter) -> None:
    rec, raw = _record(relation_name="   ")
    ddl = emit_ddl(rec, raw, approved_columns=rec.prunable)
    assert "DROP COLUMN" not in ddl
    assert "relation is unknown" in ddl


def test_ddl_uses_relation_name_when_known(declaring_adapter) -> None:
    rec, raw = _record(relation_name="warehouse.physical_orders")
    ddl = emit_ddl(rec, raw, approved_columns=rec.prunable)
    assert 'ALTER TABLE "warehouse"."physical_orders" DROP COLUMN "cold"' in ddl
    assert "logical_orders" not in ddl


def test_ddl_falls_back_to_scan_name_without_hook() -> None:
    rec, raw = _record(relation_name=None)
    ddl = emit_ddl(rec, raw, approved_columns=rec.prunable)
    assert 'ALTER TABLE "logical_orders" DROP COLUMN "cold"' in ddl
    assert refusal_explanation(rec, raw, approved_columns=rec.prunable, fmt="ddl") is None


def test_non_ddl_formats_keep_scan_name_label(declaring_adapter) -> None:
    rec, raw = _record(relation_name=None)
    snippet = emit_cleanup_list(rec, raw, approved_columns=rec.prunable)
    assert '"cold"' in snippet
    checklist = emit_markdown(rec, raw, approved_columns=rec.prunable)
    assert "logical_orders" in checklist
    assert "**Approved columns:** 1" in checklist

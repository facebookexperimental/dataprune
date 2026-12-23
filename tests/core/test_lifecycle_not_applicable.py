# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""NOT APPLICABLE distinct from NOT EVALUATED.

A guard whose capability is absent (no provider wired and none configured)
reports applicable=False: nothing to check, not a skipped check. Emit allows
N/A guards but warns visibly on every output; true NOT EVALUATED still
refuses. Unknown capability declarations fail closed.
"""

from __future__ import annotations

import pytest
from guard_contexts import make_guard_context

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.core.emit import emit_cleanup_list, emit_ddl, emit_markdown
from dataprune.core.emit.gating import not_applicable_warning
from dataprune.core.guards.base import KNOWN_ADAPTER_CAPABILITIES, validate_capability_declarations
from dataprune.core.runs import RunRecord


def _stub_adapter(columns):
    from datetime import date, timedelta

    class SimpleAdapter:
        def __init__(self, cols):
            self._cols = cols

        def get_all_columns(self, table: str):
            return [SchemaColumn(name=c) for c in self._cols]

        def get_column_usage(self, table: str, window_days: int):
            created = date.today() - timedelta(days=100)
            return [
                ColumnReport(
                    name=name,
                    table=table,
                    query_count=Known(0),
                    created_on=Known(created),
                    data_type=Known("VARCHAR"),
                )
                for name in self._cols
            ]

    return SimpleAdapter(columns)


def _na_record(**overrides):
    base = {
        "run_id": "run_na",
        "recorded_at": "2026-10-21T00:00:00+00:00",
        "table": "events_wide",
        "adapter": "duckdb",
        "funnel": {"discovered": 10, "usage_passed": 5, "final_prunable": 2},
        "prunable": ["col_a", "col_b"],
        "halted": False,
        "halt_reason": None,
        "warnings": {"column_kind": "duckdb adapter does not expose column kind"},
        "not_evaluated": [],
        "not_applicable": ["column_kind"],
    }
    base.update(overrides)
    return RunRecord(**base)


def test_known_capabilities_mirror_provider_roles():
    assert {
        "usage",
        "schema",
        "column_kind",
        "lineage",
        "owner",
        "keep_alive",
        "cleanup_list",
    } <= KNOWN_ADAPTER_CAPABILITIES


def test_unknown_capability_declaration_fails_closed():
    with pytest.raises(ValueError, match="unknown adapter capabilities"):
        validate_capability_declarations({"lineage": True, "mind_reading": True})
    assert validate_capability_declarations({"lineage": False}) == {"lineage": False}


def test_pipeline_unknown_declared_capability_fails_closed():
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = _stub_adapter(["col_a"])
    adapter.declared_capabilities = {"time_travel": True}
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=DataPruneConfig(table="t"),
    )
    with pytest.raises(ValueError, match="unknown adapter capabilities"):
        pipeline.run("t")


def _na_config():
    from dataprune.core.config import DataPruneConfig

    config = DataPruneConfig(table="t")
    config.column_kind_guard.enabled = True
    config.cleanup_list_guard.enabled = True
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    return config


def test_pipeline_declared_false_guards_land_in_not_applicable():
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = _stub_adapter(["col_a"])
    adapter.declared_capabilities = {
        "column_kind": False,
        "cleanup_list": False,
        "lineage": False,
    }
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=_na_config(),
    )
    result = pipeline.run("t")
    funnel_names = [s.name for s in result.funnel]
    assert "column_kind_not_applicable" in funnel_names
    assert "cleanup_list_not_applicable" in funnel_names
    assert "lineage_not_applicable" in funnel_names

    rec = RunRecord.from_result(result, run_id="r", adapter="stub")
    for guard in ("column_kind", "cleanup_list", "lineage"):
        assert guard in rec.not_applicable
        assert guard not in rec.not_evaluated


def test_pipeline_undeclared_guards_land_in_not_evaluated_except_column_kind():
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = _stub_adapter(["col_a"])
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=_na_config(),
    )
    result = pipeline.run("t")
    funnel_names = [s.name for s in result.funnel]
    # column_kind is evaluated (its None kind keeps the column
    # fail-closed); only the other undeclared guards are not evaluated.
    assert "column_kind_passed" in funnel_names
    assert "column_kind_not_evaluated" not in funnel_names
    assert "cleanup_list_not_evaluated" in funnel_names
    assert "lineage_not_evaluated" in funnel_names

    rec = RunRecord.from_result(result, run_id="r", adapter="stub")
    assert "column_kind" not in rec.not_evaluated
    assert "column_kind" not in rec.not_applicable
    for guard in ("cleanup_list", "lineage"):
        assert guard in rec.not_evaluated
        assert guard not in rec.not_applicable


def test_lineage_disabled_with_provider_stays_not_evaluated():
    from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
    from dataprune.core.models import ColumnMetadata

    cols = [
        ColumnMetadata(
            name="c",
            table="t",
            query_count=0,
            created_date="2026-01-01",
            data_type="VARCHAR",
        ),
    ]
    out = LineageGuard().run(
        cols,
        LineageGuardConfig(enabled=False),
        context=make_guard_context(lineage_provider=object()),
    )
    assert out.metadata["evaluated"] is False
    assert out.metadata.get("applicable", True) is not False


def test_lineage_declared_false_is_not_applicable():
    from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
    from dataprune.core.models import ColumnMetadata

    cols = [
        ColumnMetadata(
            name="c",
            table="t",
            query_count=0,
            created_date="2026-01-01",
            data_type="VARCHAR",
        ),
    ]
    out = LineageGuard().run(
        cols,
        LineageGuardConfig(enabled=False),
        context=make_guard_context(declared_capabilities={"lineage": False}),
    )
    assert out.metadata["evaluated"] is False
    assert out.metadata.get("applicable") is False


def test_lineage_enabled_without_provider_fails_closed_not_na():
    from dataprune.core.config import DataPruneConfig  # noqa: F401
    from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
    from dataprune.core.models import ColumnMetadata

    cols = [
        ColumnMetadata(
            name="c",
            table="t",
            query_count=0,
            created_date="2026-01-01",
            data_type="VARCHAR",
        ),
    ]
    out = LineageGuard().run(cols, LineageGuardConfig(enabled=True), context=make_guard_context())
    assert out.metadata["evaluated"] is False
    assert out.metadata.get("applicable", True) is not False
    assert out.passed == [] and [c.name for c in out.failed] == ["c"]


def test_cleanup_list_declared_false_is_not_applicable():
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
    from dataprune.core.models import ColumnMetadata

    cols = [
        ColumnMetadata(
            name="c",
            table="t",
            query_count=0,
            created_date="2026-01-01",
            data_type="VARCHAR",
        ),
    ]
    out = CleanupListGuard().run(
        cols,
        CleanupListGuardConfig(enabled=True),
        context=make_guard_context(declared_capabilities={"cleanup_list": False}),
    )
    assert out.metadata["evaluated"] is False
    assert out.metadata.get("applicable") is False


def test_cleanup_list_disabled_with_source_stays_not_evaluated():
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
    from dataprune.core.models import ColumnMetadata

    class _Provider:
        def is_on_cleanup_list(self, table, column):
            return False

        def get_cleanup_list_version(self, table, column):
            return None

    cols = [
        ColumnMetadata(
            name="c",
            table="t",
            query_count=0,
            created_date="2026-01-01",
            data_type="VARCHAR",
        ),
    ]
    out = CleanupListGuard().run(
        cols,
        CleanupListGuardConfig(enabled=False),
        context=make_guard_context(cleanup_list_provider=_Provider()),
    )
    assert out.metadata["evaluated"] is False
    assert out.metadata.get("applicable", True) is not False


def test_undeclared_lineage_off_refuses_emit_from_run_record():
    # Provider present, guard off, nothing declared (the lineage-off
    # shape): lineage lands in not_evaluated and emit refuses naming it.
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.adapter_values import KeepAliveView
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = DuckDBAdapter(table_name="t", num_columns=10, seed=7)
    config = DataPruneConfig(table="t")
    config.lineage_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run("t")
    assert result.data_source_failures == []
    rec = RunRecord.from_result(result, run_id="r", adapter="duckdb")
    assert "lineage" in rec.not_evaluated
    assert "lineage" not in rec.not_applicable
    ddl = emit_ddl(rec, rec.to_dict(), dialect="duckdb", approved_columns=rec.prunable)
    assert "DROP COLUMN" not in ddl.upper()
    assert "lineage" in ddl.lower()


def test_emit_allows_na_with_visible_warnings():
    rec = _na_record()
    raw = rec.to_dict()
    ddl = emit_ddl(rec, raw, dialect="duckdb", approved_columns=rec.prunable)
    assert "DROP COLUMN" in ddl.upper()
    assert "WARNING" in ddl and "column_kind" in ddl
    cfg = emit_cleanup_list(rec, raw, approved_columns=rec.prunable)
    assert '"index"' in cfg and "WARNING" in cfg and "column_kind" in cfg
    md = emit_markdown(rec, raw, approved_columns=rec.prunable)
    assert "col_a" in md and "WARNING" in md and "column_kind" in md


def test_emit_still_refuses_true_not_evaluated_alongside_na():
    rec = _na_record(not_evaluated=["lineage"], not_applicable=["column_kind"])
    raw = rec.to_dict()
    ddl = emit_ddl(rec, raw, dialect="duckdb", approved_columns=rec.prunable)
    assert "DROP COLUMN" not in ddl.upper()
    assert "lineage" in ddl.lower()


def test_record_missing_not_applicable_key_reads_clean():
    # Absent optional fields read back as empty: a record with no
    # not_applicable key has every guard evaluated, so emit allows it.
    rec = _na_record(not_applicable=[])
    raw = rec.to_dict()
    del raw["not_applicable"]
    loaded = RunRecord.from_dict(raw)
    assert loaded.not_applicable == []
    ddl = emit_ddl(loaded, raw, dialect="duckdb", approved_columns=loaded.prunable)
    assert "DROP COLUMN" in ddl.upper()


def test_not_applicable_round_trips():
    rec = _na_record(not_applicable=["column_kind", "lineage"])
    rec2 = RunRecord.from_dict(rec.to_dict())
    assert rec2.not_applicable == ["column_kind", "lineage"]
    assert not_applicable_warning(rec2) is not None
    assert (
        not_applicable_warning(RunRecord.from_dict({**rec.to_dict(), "not_applicable": []})) is None
    )

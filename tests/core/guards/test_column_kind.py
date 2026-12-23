# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Column-kind guard: only native columns are prune candidates.

A warehouse may list native and derived columns together, and a
listing without raw rows may hold derived columns only. Derived
columns are computed at query time, so removing one stops no logging
and frees no storage; treating kind as native can report one
prunable. The kind travels on ``SchemaColumn`` from
``get_all_columns`` into ``ColumnMetadata.column_kind``, the guard
fails closed on an unknown kind, and ``total_columns`` stays the true
schema count.
"""

from __future__ import annotations

from datetime import date, timedelta

from guard_contexts import make_guard_context

from dataprune.adapters.protocols import NOT_REPORTED, ColumnReport, Known, SchemaColumn
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.column_kind import ColumnKindGuard, ColumnKindGuardConfig
from dataprune.core.models import ColumnMetadata
from dataprune.core.pipeline import DataPrunePipeline


def _mk(name: str, kind: str | None) -> ColumnMetadata:
    return ColumnMetadata(
        name=name,
        table="events_wide",
        query_count=0,
        created_date="2020-01-01",
        column_kind=kind,
    )


def test_column_kind_docstring_points_to_shipped_docs():
    """Docstring must point at docs that ship in every copy."""
    import dataprune.core.guards.column_kind as m

    doc = m.__doc__ or ""
    assert "docs/configuration.md" in doc
    assert "column_kind_guard" in doc


def test_column_kind_guard_derived_rejected():
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cols = [_mk("derived_flag", "derived")]
    res = guard.run(cols, cfg, context=make_guard_context())
    assert len(res.failed) == 1
    assert res.failed[0].name == "derived_flag"
    assert "derived" in res.reasons["derived_flag"]
    assert res.metadata["derived"] == 1


def test_column_kind_declared_true_all_unknown_keeps_every_column():
    # An explicit True declaration means kinds exist but could
    # not be read: verdicts stay fail-closed (every column kept,
    # guard evaluated and applicable), only the warning changes —
    # it must never advise declaring the capability false.
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cols = [_mk("a", None), _mk("b", None)]
    result = guard.run(
        cols,
        cfg,
        context=make_guard_context(
            adapter_name="snowflake", declared_capabilities={"column_kind": True}
        ),
    )
    assert result.passed == []
    assert [c.name for c in result.failed] == ["a", "b"]
    assert result.metadata.get("evaluated") is True
    assert result.metadata.get("applicable") is not False
    warning = result.metadata.get("warning", "")
    assert "column_kind: False" not in warning
    assert "declares column kinds" in warning
    assert "every column was kept" in warning
    assert "the adapter's warnings give the reason" in warning
    assert "could not be read" not in warning


def test_column_kind_guard_native_accepted():
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cols = [_mk("user_id", "native")]
    res = guard.run(cols, cfg, context=make_guard_context())
    assert len(res.passed) == 1
    assert res.passed[0].name == "user_id"
    assert res.metadata["native"] == 1


def test_column_kind_guard_unrecognized_value_rejected():
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cols = [_mk("weird_col", "foobar")]
    res = guard.run(cols, cfg, context=make_guard_context())
    assert len(res.failed) == 1
    assert "unrecognised" in res.reasons["weird_col"]


def test_column_kind_guard_duckdb_path_unaffected():
    # DuckDB adapter has no native/derived concept and declares
    # `column_kind: False`, so the guard is not applicable and
    # allows all with a warning, preserving demo behaviour.
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cols = [_mk(f"col_{i}", None) for i in range(5)]
    res = guard.run(
        cols, cfg, context=make_guard_context(declared_capabilities={"column_kind": False})
    )
    assert len(res.passed) == 5
    assert len(res.failed) == 0
    assert "warning" in res.metadata


def test_schema_column_dataclass():
    sc = SchemaColumn(name="derived_flag", kind=Known("derived"))
    assert sc.name == "derived_flag"
    assert sc.kind == Known("derived")
    sc2 = SchemaColumn(name="plain")
    assert sc2.kind == NOT_REPORTED


def test_pipeline_with_kind_provider_shows_funnel_stage_and_keeps_derived():
    # Simulate a kind-provider path with 4 cols: 2 native, 1 derived, 1 unknown

    class FakeSchemaProvider:
        def get_all_columns(self, table):
            from dataprune.adapters.protocols import SchemaColumn

            return [
                SchemaColumn(name="native_col", kind=Known("native")),
                SchemaColumn(name="derived_col", kind=Known("derived")),
                SchemaColumn(name="unknown_col"),
                SchemaColumn(name="native2", kind=Known("native")),
            ]

    class FakeUsageProvider:
        def get_column_usage(self, table, window_days):
            old = date.today() - timedelta(days=200)
            return [
                ColumnReport(name=n, table=table, query_count=Known(0), created_on=Known(old))
                for n in ["native_col", "derived_col", "unknown_col", "native2"]
            ]

    cfg = DataPruneConfig()
    cfg.keep_alive_guard.enabled = False
    cfg.cleanup_list_guard.enabled = False
    cfg.usage_guard.max_queries = 2
    cfg.recency_guard.min_age_days = 90
    cfg.lineage_guard.enabled = False
    cfg.critical_guard.protected_columns = []
    cfg.critical_guard.protected_patterns = []
    cfg.pii_guard.enabled = False
    cfg.circuit_breaker.enabled = False

    pipeline = DataPrunePipeline(
        usage_provider=FakeUsageProvider(),
        schema_provider=FakeSchemaProvider(),
        config=cfg,
    )

    result = pipeline.run("events_wide")
    # total_columns must stay true schema (4) — do not touch circuit-breaker denominator
    assert result.total_columns == 4
    # Funnel must show column_kind stage
    funnel_names = [f.name for f in result.funnel]
    assert "column_kind_passed" in funnel_names
    # column_kind should filter derived + unknown
    ck_stage = next(f for f in result.funnel if f.name == "column_kind_passed")
    assert ck_stage.count == 2  # only natives pass
    # Derived rejected, unknown rejected (fail closed), natives prunable
    assert set(result.prunable) == {"native_col", "native2"}
    assert "derived_col" in result.kept
    assert "unknown_col" in result.kept


def test_column_kind_guard_all_none_keeps_all_columns():
    """All kinds None, no declaration: the guard keeps every column, once warned."""
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cols = [_mk(f"col_{i}", None) for i in range(3)]
    res = guard.run(cols, cfg, context=make_guard_context())
    # Fail closed: all failed
    assert len(res.failed) == 3
    assert len(res.passed) == 0
    assert res.metadata["evaluated"] is True
    # Must produce one warning: every column kept, declare the capability.
    assert "warning" in res.metadata
    assert "this adapter" in res.metadata["warning"]
    assert "every column was kept" in res.metadata["warning"]
    assert "column_kind: False" in res.metadata["warning"]


def test_column_kind_guard_partial_unknown_emits_warning():
    """Partial unknowns must warn with N of M phrasing."""
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cols = [
        _mk("native_col", "native"),
        _mk("unknown_col", None),
        _mk("derived_col", "derived"),
    ]
    res = guard.run(cols, cfg, context=make_guard_context())
    assert len(res.passed) == 1
    assert len(res.failed) == 2
    assert "warning" in res.metadata
    # Partial case distinguishes in text
    assert "kind unknown for 1 of 3 columns" in res.metadata["warning"]


def test_pipeline_no_kind_data_keeps_all_columns():
    """No kind data in the column list -> every column kept (fail closed), warning surfaced once.

    A None kind keeps its column; only an explicit `column_kind: False`
    declaration makes the guard not applicable.
    """

    class FakeSchemaProviderNoKinds:
        def get_all_columns(self, table):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name=c) for c in ("a", "b", "c")]

    class FakeUsageProvider:
        def get_column_usage(self, table, window_days):
            old = date.today() - timedelta(days=200)
            return [
                ColumnReport(name=n, table=table, query_count=Known(0), created_on=Known(old))
                for n in ["a", "b", "c"]
            ]

    cfg = DataPruneConfig()
    cfg.keep_alive_guard.enabled = False
    cfg.cleanup_list_guard.enabled = False
    cfg.usage_guard.max_queries = 2
    cfg.recency_guard.min_age_days = 90
    cfg.lineage_guard.enabled = False
    cfg.critical_guard.protected_columns = []
    cfg.critical_guard.protected_patterns = []
    cfg.pii_guard.enabled = False
    cfg.circuit_breaker.enabled = False

    pipeline = DataPrunePipeline(
        usage_provider=FakeUsageProvider(),
        schema_provider=FakeSchemaProviderNoKinds(),
        config=cfg,
    )

    result = pipeline.run("events_wide")
    assert result.total_columns == 3
    # No kind data -> the guard keeps every column, evaluated, with one warning.
    assert result.prunable == []
    assert result.kept == ["a", "b", "c"]
    assert "column_kind" in result.warnings
    warning = result.warnings["column_kind"]
    assert "every column was kept" in warning
    assert "column_kind: False" in warning
    assert warning.count("every column was kept") == 1
    assert result.guard_metadata["column_kind"]["evaluated"] is True


def test_pipeline_databricks_external_parquet_keeps_all_columns():
    """Databricks non-Delta (external Parquet) table: kinds all None, every column kept.

    The real adapter returns kind None for non-Delta tables; the
    kind guard must keep them fail-closed, not pass them on.
    """
    from databricks_canned import inventory_handler, make_adapter

    adapter, _connection = make_adapter(inventory_handler(table_row=("EXTERNAL", "PARQUET")))

    class FakeUsageProvider:
        def get_column_usage(self, table, window_days):
            old = date.today() - timedelta(days=200)
            return [
                ColumnReport(name=n, table=table, query_count=Known(0), created_on=Known(old))
                for n in ["user_id", "event_name", "Mixed_Case"]
            ]

    cfg = DataPruneConfig()
    cfg.keep_alive_guard.enabled = False
    cfg.cleanup_list_guard.enabled = False
    cfg.usage_guard.max_queries = 2
    cfg.recency_guard.min_age_days = 90
    cfg.lineage_guard.enabled = False
    cfg.critical_guard.protected_columns = []
    cfg.critical_guard.protected_patterns = []
    cfg.pii_guard.enabled = False
    cfg.circuit_breaker.enabled = False

    pipeline = DataPrunePipeline(
        usage_provider=FakeUsageProvider(),
        schema_provider=adapter,
        config=cfg,
    )
    result = pipeline.run("main.demo.wide_events")
    assert result.total_columns == 3
    assert result.prunable == []
    assert result.guard_metadata["column_kind"]["evaluated"] is True


def test_pipeline_duckdb_path_without_kind_still_works():
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=20, seed=1)
    cfg = DataPruneConfig()
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=cfg,
    )
    result = pipeline.run("synthetic_wide_table")
    # DuckDB demo must still pass — total_columns true schema
    assert result.total_columns == 20
    # Funnel contains column_kind stage but allows all (with warning).
    # DuckDB has no kind capability, so applicable=False -> _not_applicable
    # (nothing to check, not a skipped check).
    funnel_names = [f.name for f in result.funnel]
    assert "column_kind_not_applicable" in funnel_names


def test_column_kind_enabled_description_names_the_capability_declaration():
    """The published advice never tells a reader to disable the guard.

    An adapter without column kinds declares the capability false and
    the guard reads NOT APPLICABLE; disabling it leaves the check not
    evaluated, and emit refuses.
    """
    description = ColumnKindGuardConfig.model_fields["enabled"].description or ""
    assert '{"column_kind": False}' in description
    assert "NOT APPLICABLE" in description
    assert "disabling the guard" in description
    assert "emit refuse" in description
    assert "Disable only" not in description

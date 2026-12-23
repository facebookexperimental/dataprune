# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fail-closed recency/lineage stub tests plus the end-to-end pipeline proof."""

import re

import pytest
from databricks_canned import inventory_handler, make_adapter
from store_harness import SqliteStore

from dataprune.adapters.databricks import DatabricksAdapterError
from dataprune.adapters.protocols import Failed
from dataprune.core.adapter_values import checkpoint, usage_rows
from dataprune.core.config import DataPruneConfig
from dataprune.core.emit import emit_ddl, refusal_explanation
from dataprune.core.pipeline import DataPrunePipeline

TABLE = "main.demo.wide_events"
COLUMNS = ["user_id", "event_name", "Mixed_Case"]


def _usage(adapter, table, days):
    """This adapter's usage rows in the legacy shape, through core's mapper."""
    return usage_rows(adapter.get_column_usage(table, days), "databricks")


def _checkpoint(adapter, table, days):
    """This adapter's checkpoint in the legacy shape, through core's mapper."""
    return checkpoint(adapter.get_recency_checkpoint_columns(table, days), "databricks", table)


def test_usage_returns_explicit_zeros():
    adapter, _connection = make_adapter()
    result = _usage(adapter, TABLE, 7)
    assert [col.query_count for col in result] == [0, 0, 0]
    assert adapter.get_schema_warnings() == {}


def test_usage_rejects_bad_window():
    adapter, _connection = make_adapter()
    with pytest.raises(DatabricksAdapterError, match="window_days"):
        adapter.get_column_usage(TABLE, 0)


def test_usage_enforces_table_refusals():
    adapter, _connection = make_adapter(
        inventory_handler(table_row=("VIEW", None)),
    )
    with pytest.raises(DatabricksAdapterError, match="VIEW"):
        adapter.get_column_usage(TABLE, 7)


def test_recency_proof_replaces_stub():
    """Recency is proven now; the full proof lives in test_databricks_recency."""
    from databricks_canned import fixture_rows

    def on_sql(sql, _params):
        if "UNIX_TIMESTAMP" in sql.upper():
            return fixture_rows("recency-demo.json")
        return None

    adapter, _connection = make_adapter(inventory_handler(on_sql=on_sql))
    result = _checkpoint(adapter, TABLE, 3)
    assert result.status == "ok"
    assert result.columns == set(COLUMNS)


def test_lineage_converts_table_refusal():
    adapter, _connection = make_adapter(
        inventory_handler(table_row=("VIEW", None)),
    )
    result = adapter.get_downstream_consumers(TABLE, "user_id")
    assert isinstance(result, Failed)
    assert re.search("VIEW", result.error)


def test_pipeline_end_to_end_routes_every_column_to_review():
    from databricks_canned import fixture_rows

    from dataprune.adapters.databricks.statements import RECENCY_SQL

    def on_sql(sql, _params):
        # Exact template: a substring match would also catch the lineage
        # view queries, which share UNIX_TIMESTAMP.
        if sql == RECENCY_SQL:
            return fixture_rows("recency-demo.json")
        return None

    adapter, _connection = make_adapter(inventory_handler(on_sql=on_sql))
    config = DataPruneConfig(table=TABLE, adapter={"type": "databricks"})
    config.lineage_guard.enabled = True
    config.recency_guard.min_age_days = 3
    config.circuit_breaker.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)

    assert result.prunable == []
    assert sorted(result.needs_review) == sorted(COLUMNS)
    assert result.kept == []
    # Every column reads an explicit zero and passes usage and recency;
    # lineage proves no consumers, so every column routes to REVIEW.
    for card in result.evidence_cards:
        assert card.column.query_count == 0
        usage_checks = [c for c in card.checks if c.guard == "usage"]
        assert usage_checks and "low usage" in usage_checks[0].reason
    assert "unknown_usage_count" not in result.guard_metadata["usage"]
    assert "warning" not in result.guard_metadata["usage"]
    assert result.guard_metadata["recency"]["checkpoint_status"] == "ok"
    funnel_names = {stage.name for stage in result.funnel}
    assert "keep_alive_not_evaluated" in funnel_names


def test_emit_refuses_for_pipeline_record(tmp_path):
    adapter, _connection = make_adapter()
    config = DataPruneConfig(table=TABLE, adapter={"type": "databricks"})
    config.lineage_guard.enabled = True
    config.recency_guard.min_age_days = 90
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        config=config,
    )
    result = pipeline.run(TABLE)
    rec = pipeline.build_run_record(result)
    assert rec is not None
    assert "keep_alive" in rec.not_evaluated
    assert refusal_explanation(rec, rec.to_dict(), approved_columns=["user_id"]) is not None
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["user_id"])
    assert "DROP COLUMN" not in out.upper()


def test_cli_scan_records_latency_note_without_quality_warning(tmp_path, monkeypatch):
    import yaml
    from databricks_canned import fixture_rows
    from strict_cli_runner import StrictCliRunner

    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.adapters.databricks.statements import RECENCY_SQL
    from dataprune.cli.app import cli

    def on_sql(sql, _params):
        # Exact template: a substring match would also catch the lineage
        # view queries, which share UNIX_TIMESTAMP.
        if sql == RECENCY_SQL:
            return fixture_rows("recency-demo.json")
        return None

    adapter, _connection = make_adapter(inventory_handler(on_sql=on_sql))
    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", DatabricksAdapter)
    monkeypatch.setattr(DatabricksAdapter, "from_options", lambda options, table_name="": adapter)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(yaml.safe_dump({"adapter": {"type": "databricks"}, "tables": [{"name": TABLE}]}))
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(cfg), "--store", str(store_path)],
    )
    assert out.exit_code == 0, out.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", TABLE)
    finally:
        store.close()
    assert stored is not None
    warnings = stored.record.warnings
    assert "REVIEW" in warnings["usage_latency"]
    assert "databricks_usage_quality" not in warnings


def test_cli_scan_non_delta_table_keeps_columns_with_kind_warning(tmp_path, monkeypatch):
    # End to end: a non-Delta table keeps every column, the
    # type/format warning is shown, no message advises disabling
    # the kind guard, no data-source failure is recorded, and
    # the exit code stays 0.
    import yaml
    from databricks_canned import fixture_rows
    from strict_cli_runner import StrictCliRunner

    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.adapters.databricks.statements import RECENCY_SQL
    from dataprune.cli.app import cli

    def on_sql(sql, _params):
        if sql == RECENCY_SQL:
            return fixture_rows("recency-demo.json")
        return None

    adapter, _connection = make_adapter(
        inventory_handler(table_row=("MANAGED", "PARQUET"), on_sql=on_sql)
    )
    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", DatabricksAdapter)
    monkeypatch.setattr(DatabricksAdapter, "from_options", lambda options, table_name="": adapter)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(yaml.safe_dump({"adapter": {"type": "databricks"}, "tables": [{"name": TABLE}]}))
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(cfg), "--store", str(store_path)],
    )
    assert out.exit_code == 0, out.output
    assert "column_kind: False" not in out.output
    assert "the adapter's warnings give the reason" in out.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", TABLE)
    finally:
        store.close()
    assert stored is not None
    assert stored.record.prunable == []
    assert stored.record.data_source_failures == []
    warnings = stored.record.warnings
    joined = warnings["databricks_usage_quality"]
    assert "column kind unknown:" in joined
    assert "table type MANAGED" in joined
    assert "format PARQUET" in joined
    assert "Databricks usage is UNKNOWN for " in joined


def test_cli_scan_checkpoint_failed_status_exits_1(tmp_path, monkeypatch):
    import yaml
    from strict_cli_runner import StrictCliRunner

    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.cli.app import cli

    adapter, _connection = make_adapter()
    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", DatabricksAdapter)
    monkeypatch.setattr(DatabricksAdapter, "from_options", lambda options, table_name="": adapter)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(yaml.safe_dump({"adapter": {"type": "databricks"}, "tables": [{"name": TABLE}]}))
    store_path = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    out = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(cfg), "--store", str(store_path)],
    )
    # The uncanned checkpoint query returns a failed status, which is a
    # data-source failure: exit 1, with the cause in the summary.
    assert out.exit_code == 1, out.output
    assert "Data-source failures" in out.output
    assert "recency" in out.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", TABLE)
    finally:
        store.close()
    assert stored is not None
    assert any(f.check == "recency" for f in stored.record.data_source_failures)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Coverage for DuckDB adapter KeepAlive and Cleanup-list providers and helpers."""

import pytest
from duckdb_helpers import duckdb_connection

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import NOT_REPORTED, Failed, Known, Unknown
from dataprune.core.adapter_values import KeepAliveView, LineageView
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import Verdict
from dataprune.core.pipeline import DataPrunePipeline


def test_duckdb_adapter_sql_identifier_injection_rejected():
    """SQL identifier injection — table name must be validated and quoted."""
    # Valid identifier should work
    adapter = DuckDBAdapter(table_name="valid_table", num_columns=5, seed=1)
    cols = adapter.get_all_columns("valid_table")
    assert len(cols) == 5

    # Invalid identifiers must raise ValueError — injection attempt
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        bad = DuckDBAdapter(table_name="bad-table; DROP TABLE foo; --", num_columns=5, seed=1)
        bad.get_all_columns("bad-table; DROP TABLE foo; --")

    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        bad2 = DuckDBAdapter(table_name="123invalid", num_columns=5, seed=1)
        bad2.get_all_columns("123invalid")

    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        bad3 = DuckDBAdapter(table_name='evil"table', num_columns=5, seed=1)
        bad3.get_all_columns('evil"table')


def test_duckdb_adapter_keep_alive_injection():
    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=20,
        seed=42,
        keep_alive_columns={"user_id", "account_id"},
    )
    assert adapter.is_keep_alive("synthetic_wide_table", "user_id") == Known(True)
    assert adapter.is_keep_alive("synthetic_wide_table", "account_id") == Known(True)
    assert adapter.is_keep_alive("synthetic_wide_table", "other") == Known(False)
    tags = adapter.get_keep_alive_tags("synthetic_wide_table", "user_id")
    assert isinstance(tags, Known)
    assert len(tags.value) > 0
    assert adapter.get_keep_alive_tags("synthetic_wide_table", "other") == Known([])


def test_duckdb_cleanup_scoped_per_table_in_either_init_order():
    """Already-cleaned is per-table: a non-default table never borrows the default set."""
    first_default = DuckDBAdapter(
        table_name="t1", num_columns=5, seed=1, cleanup_list_columns={"c"}
    )
    assert first_default.is_on_cleanup_list("t1", "c") == Known(True)
    assert first_default.is_on_cleanup_list("t2", "c") == Known(False)

    first_other = DuckDBAdapter(table_name="t1", num_columns=5, seed=1, cleanup_list_columns={"c"})
    assert first_other.is_on_cleanup_list("t2", "c") == Known(False)
    assert first_other.is_on_cleanup_list("t1", "c") == Known(True)


def test_duckdb_adapter_cleanup_list_provider():
    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=20,
        seed=42,
        cleanup_list_columns={"legacy_col", "old_col"},
    )
    assert adapter.is_on_cleanup_list("synthetic_wide_table", "legacy_col") == Known(True)
    assert adapter.get_cleanup_list_version("synthetic_wide_table", "legacy_col") == Known("v1")
    assert adapter.is_on_cleanup_list("synthetic_wide_table", "not_cleaned") == Known(False)
    assert isinstance(
        adapter.get_cleanup_list_version("synthetic_wide_table", "not_cleaned"), Unknown
    )


def test_duckdb_connection_and_metadata_map_helpers():
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=10, seed=123)
    conn = duckdb_connection(adapter)
    assert conn is not None
    conn.execute("SELECT 1").fetchall()
    meta_map = adapter.get_metadata_map()
    assert len(meta_map) == 10


def test_duckdb_adapter_small_table():
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=5, seed=1)
    cols = adapter.get_all_columns("synthetic_wide_table")
    assert len(cols) == 5
    assert "user_id" in [c.name for c in cols]


def test_pipeline_with_duckdb_keepalive_and_cleanup_list_providers_integration():
    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=50,
        seed=42,
        keep_alive_columns={"user_id"},
        cleanup_list_columns={"mailing_address"},
    )
    config = DataPruneConfig(table="synthetic_wide_table")
    config.keep_alive_guard.enabled = True
    config.cleanup_list_guard.enabled = True
    config.cleanup_list_guard.columns = []
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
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
    result = pipeline.run("synthetic_wide_table")
    assert "user_id" in result.kept
    # On the cleanup list: scheduled for removal, not kept.
    assert "mailing_address" in result.already_scheduled
    assert "mailing_address" not in result.kept
    keep_card = next(c for c in result.evidence_cards if c.column.name == "user_id")
    assert any("keep-alive" in chk.reason for chk in keep_card.checks)
    scheduled_card = next(c for c in result.evidence_cards if c.column.name == "mailing_address")
    assert scheduled_card.verdict is Verdict.ALREADY_SCHEDULED


def test_duckdb_lineage_fails_closed_on_unknown_column():
    """Unknown column must fail, never return Known([]).

    An empty list means "checked, found no consumers" and marks a column prunable.
    Returning it for a column we know nothing about is how a live column gets
    recommended for deletion — the failure mode LineageUnavailableError exists to
    prevent. The lineage tests for other providers cover their provider;
    this covers the DuckDB one.
    """
    from dataprune.adapters._contract import LineageUnavailableError

    adapter = DuckDBAdapter(table_name="t", num_columns=20, seed=5)
    known = adapter.get_all_columns("t")

    consumers = adapter.get_downstream_consumers("t", known[0].name)
    assert isinstance(consumers, Known)
    assert isinstance(consumers.value, list)
    failed = adapter.get_downstream_consumers("t", "column_that_does_not_exist")
    assert isinstance(failed, Failed)
    assert "unknown column" in failed.error
    with pytest.raises(LineageUnavailableError):
        LineageView(adapter, "duckdb").get_downstream_consumers("t", "column_that_does_not_exist")


def test_duckdb_accepts_schema_qualified_table_name():
    """`main.foo` must work — it did before identifier validation was added."""
    adapter = DuckDBAdapter(table_name="main.foo", num_columns=5, seed=1)
    assert len(adapter.get_all_columns("main.foo")) == 5


@pytest.mark.parametrize(
    "bad_name",
    ['main.foo"; DROP TABLE x; --', "main..foo", ".foo", "123.foo", "main.foo bar"],
)
def test_duckdb_rejects_bad_table_name_at_construction(bad_name):
    """Validation happens in __init__, not lazily mid-pipeline.

    Callers such as cli/app.py guard adapter construction with `except TypeError`, so a
    ValueError raised later from _ensure_initialized() surfaces as a raw traceback.
    """
    with pytest.raises(ValueError, match="Invalid table name"):
        DuckDBAdapter(table_name=bad_name, num_columns=3, seed=1)


def test_duckdb_typed_encodings():
    """Each converted DuckDB encoding arrives as its source value."""
    from datetime import date

    from dataprune.adapters.protocols import ColumnReport

    adapter = DuckDBAdapter(table_name="t", num_columns=5, seed=1)
    assert all(column.kind == NOT_REPORTED for column in adapter.get_all_columns("t"))
    row = adapter.get_column_usage("t", 30)[0]
    assert isinstance(row, ColumnReport)
    assert isinstance(row.query_count, Known)
    assert isinstance(row.created_on, Known) and type(row.created_on.value) is date
    assert isinstance(row.data_type, Known)
    name = row.name
    assert isinstance(adapter.resolve_owner("t", name), Known)
    assert isinstance(adapter.resolve_owner("t", "nope"), Unknown)
    assert isinstance(adapter.get_downstream_consumers("t", name), Known)

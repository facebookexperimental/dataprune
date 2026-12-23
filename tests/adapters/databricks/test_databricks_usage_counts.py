# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage counts from column lineage: matching, gates 4-7, malformed rows."""

from datetime import UTC, datetime

import pytest
from databricks_canned import (
    executed_sql,
    fixture_rows,
    inventory_handler,
    make_adapter,
)

from dataprune.adapters.databricks import DatabricksAdapterError
from dataprune.adapters.databricks.connection import allowlist_refusal
from dataprune.adapters.databricks.statements import USAGE_READ_EVENTS_SQL, USAGE_READS_SQL
from dataprune.adapters.databricks.usage import USAGE_REVIEW_REASON
from dataprune.adapters.protocols import Known, SourceValue
from dataprune.core.adapter_values import usage_rows
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline

TABLE = "main.demo.wide_events"


def _counts(adapter, table: str = TABLE, window: int = 7):
    rows = usage_rows(adapter.get_column_usage(table, window), "databricks")
    return {col.name: col.query_count for col in rows}


def _warning(adapter, table: str = TABLE) -> str:
    return adapter.get_schema_warnings()[table]


def test_demo_shapes_give_counts_and_explicit_zeros():
    adapter, _connection = make_adapter(
        inventory_handler(columns=fixture_rows("columns-demo.json"))
    )
    counts = _counts(adapter)
    assert len(counts) == 40
    assert counts["order_total"] == 8
    assert counts["region"] == 8
    assert sum(1 for v in counts.values() if v == 5) == 10
    assert sum(1 for v in counts.values() if v == 0) == 28
    assert all(v is not None for v in counts.values())


def test_casefold_matching_sums_spellings():
    # The spellings fixture carries recorded names and ordinals; the type
    # is synthetic here because the test is about name matching.
    columns = [
        (name, "STRING", ordinal, None) for name, ordinal in fixture_rows("columns-spellings.json")
    ]
    adapter, _connection = make_adapter(
        inventory_handler(
            columns=columns,
            reads=fixture_rows("reads-casefold.json"),
        )
    )
    assert _counts(adapter) == {
        "order_total": 1,
        "Mixed_Case": 1,
        "with space": 1,
        "we`ird": 1,
        "ünï": 1,
    }


def test_nested_head_match_credits_leading_column():
    adapter, _connection = make_adapter(
        inventory_handler(reads=[("user_id.v", 3), ("event_name", 1)])
    )
    assert _counts(adapter) == {"user_id": 3, "event_name": 1, "Mixed_Case": 0}


def test_unmatched_names_are_ignored_as_old_names():
    adapter, _connection = make_adapter(
        inventory_handler(reads=[("dropped_col", 4), ("event_name", 2)])
    )
    assert _counts(adapter) == {"user_id": 0, "event_name": 2, "Mixed_Case": 0}


@pytest.mark.parametrize(
    ("stored", "lineage"),
    [
        # Dotless i vs I: no casefold match, but a per-character case match.
        ("ı", "I"),
        # Circled digit vs digit: no casefold match, but an NFKC match.
        ("①", "1"),
    ],
)
def test_loose_only_match_reads_unknown(stored, lineage):
    adapter, _connection = make_adapter(
        inventory_handler(
            columns=[(stored, "STRING", 0, None)],
            reads=[(lineage, 3)],
        )
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "looser key" in warning


def test_no_read_events_reads_unknown():
    adapter, _connection = make_adapter(inventory_handler(read_events=(0, 0), reads=[]))
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "no read events" in warning


def test_column_less_reads_read_unknown():
    adapter, _connection = make_adapter(
        inventory_handler(read_events=fixture_rows("read-events-column-less.json")[0], reads=[])
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    warning = _warning(adapter)
    assert "UNKNOWN" in warning
    assert "column-less" in warning


def test_target_events_without_column_rows_do_not_block():
    # The recorded clone reads carry targets, so the read-events query
    # reports (3 events, 0 column-less) and the columns read explicit zero.
    adapter, _connection = make_adapter(inventory_handler(reads=[], read_events=(3, 0)))
    assert _counts(adapter) == {"user_id": 0, "event_name": 0, "Mixed_Case": 0}


def test_counts_run_after_gates():
    adapter, _connection = make_adapter(
        inventory_handler(share_rows=fixture_rows("share-membership-table.json"))
    )
    assert adapter.get_column_usage(TABLE, 7) == []
    assert "shared via" in _warning(adapter)


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"reads": [("user_id", "five")]}, "non-integer"),
        ({"reads": [("user_id", 1.5)]}, "non-integer"),
        ({"reads": [("user_id", -1)]}, "negative"),
        ({"reads": [(None, 1)]}, "NULL or empty"),
        ({"reads": [("", 1)]}, "NULL or empty"),
        ({"reads": [("user_id", 1, "extra")]}, "documented shape"),
        ({"read_events": None}, "exactly one"),
        ({"read_events": (5, 0, 1)}, "documented shape"),
        ({"read_events": (-1, 0)}, "negative"),
    ],
)
def test_malformed_count_rows_raise(kwargs, fragment):
    adapter, _connection = make_adapter(inventory_handler(**kwargs))
    with pytest.raises(DatabricksAdapterError, match=fragment):
        adapter.get_column_usage(TABLE, 7)


def test_count_templates_pass_allowlist_and_stay_on_system_tables():
    for sql in (USAGE_READS_SQL, USAGE_READ_EVENTS_SQL):
        assert allowlist_refusal(sql) is None
        assert "wide_events" not in sql
        assert "created_by" not in sql
        # Both direct and view-mediated rows count: no direct_access filter.
        assert "direct_access" not in sql
    assert "system.access" in USAGE_READS_SQL
    assert "system.access" in USAGE_READ_EVENTS_SQL


def test_count_queries_use_named_parameters_and_window_bounds():
    adapter, connection = make_adapter()
    adapter.get_column_usage(TABLE, 7)
    by_sql = {sql: params for sql, params in connection.executed}
    for key in (USAGE_READS_SQL, USAGE_READ_EVENTS_SQL):
        epoch = by_sql[key].pop("scan_epoch")
        assert by_sql[key] == {"days": 7, "fqn": "main.demo.wide_events"}
        assert abs(epoch - int(datetime.now(UTC).timestamp())) < 120
    assert "timestampadd(DAY, -:days, timestamp_seconds(:scan_epoch))" in USAGE_READS_SQL
    assert "date_sub(to_date(timestamp_seconds(:scan_epoch)), :days + 1)" in USAGE_READS_SQL


def test_usage_review_reason_is_partial_evidence():
    adapter, _connection = make_adapter()
    reason = adapter.usage_review_reason(TABLE)
    assert reason is not None
    assert "projection" in reason


def test_usage_latency_note_names_lag_and_partial_evidence():
    from dataprune.adapters.databricks import DatabricksAdapter

    assert "1 h" in DatabricksAdapter.usage_latency_note
    assert "lineage" in DatabricksAdapter.usage_latency_note


def test_scan_warning_key_maps_gate_warnings():
    from dataprune.adapters.databricks import DatabricksAdapter

    adapter, _connection = make_adapter(
        inventory_handler(share_rows=fixture_rows("share-membership-table.json"))
    )
    adapter.get_column_usage(TABLE, 7)
    warning = adapter.get_schema_warnings()[TABLE]
    assert DatabricksAdapter.scan_warning_key(warning) == "databricks_usage_quality"
    assert DatabricksAdapter.scan_warning_key("some other warning") is None


def test_scan_warning_key_maps_kind_warnings():
    from dataprune.adapters.databricks import DatabricksAdapter

    kind_warning = (
        "column kind unknown: main.demo.wide_events is table type MANAGED "
        "with format PARQUET, which has no known storage kind, so every column is kept"
    )
    assert DatabricksAdapter.scan_warning_key(kind_warning) == "databricks_column_kind"
    usage_warning = "Databricks usage is UNKNOWN for main.demo.wide_events: non-Delta table"
    assert DatabricksAdapter.scan_warning_key(usage_warning) == "databricks_usage_quality"
    joined = kind_warning + "; " + usage_warning
    assert DatabricksAdapter.scan_warning_key(joined) == "databricks_usage_quality"


def test_counts_run_once_per_table_not_per_column():
    adapter, connection = make_adapter()
    adapter.get_column_usage(TABLE, 7)
    sql = executed_sql(connection)
    assert sql.count(USAGE_READS_SQL) == 1
    assert sql.count(USAGE_READ_EVENTS_SQL) == 1


class _NoConsumersLineage:
    """Lineage double: no downstream consumers for any column."""

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])


def test_pipeline_routes_low_usage_to_review_with_proven_lineage():
    def on_sql(sql, _params):
        if "UNIX_TIMESTAMP" in sql.upper():
            return fixture_rows("recency-demo.json")
        return None

    adapter, _connection = make_adapter(
        inventory_handler(columns=fixture_rows("columns-demo.json"), on_sql=on_sql)
    )
    config = DataPruneConfig(table=TABLE, adapter={"type": "databricks"})
    config.usage_guard.window_days = 7
    config.recency_guard.min_age_days = 3
    config.lineage_guard.enabled = True
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=_NoConsumersLineage(),
        config=config,
    )
    result = pipeline.run(TABLE)

    demo_columns = [name for name, _type, _ord, _part in fixture_rows("columns-demo.json")]
    read = dict(fixture_rows("reads-per-column.json"))
    zero = sorted(name for name in demo_columns if name not in read)
    counted = sorted(read)
    assert len(zero) == 28
    assert len(counted) == 12
    assert result.prunable == []
    assert sorted(result.needs_review) == zero
    assert sorted(result.kept) == counted
    assert result.guard_metadata["usage"]["review_reason"] == USAGE_REVIEW_REASON
    review_cards = {
        card.column.name: card for card in result.evidence_cards if card.column.name in set(zero)
    }
    assert len(review_cards) == 28
    assert all(card.column.query_count == 0 for card in review_cards.values())

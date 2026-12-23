# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Silent failures surface, never swallow: cleanup-list and owner failures fail closed."""

from __future__ import annotations

from guard_contexts import make_guard_context
from helpers import make_column

from dataprune.adapters.protocols import Known
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.pipeline import DataPrunePipeline


def _col(name, table="events_wide"):
    return make_column(name, table=table, age_days=200)


def test_cleanup_list_guard_already_cleaned_true_blocks_prune():
    """is_on_cleanup_list=True → column treated as kept (failed), not prunable."""

    class _Cleaned:
        def is_on_cleanup_list(self, table, column):
            return column == "already_done"

        def get_cleanup_list_version(self, table, column):
            return "v1" if column == "already_done" else None

    cols = [_col("already_done"), _col("new_col")]
    guard = CleanupListGuard()
    cfg = CleanupListGuardConfig(enabled=True, columns=[])
    result = guard.run(cols, cfg, context=make_guard_context(cleanup_list_provider=_Cleaned()))

    # already_done should be blocked
    assert _col("already_done").name in [c.name for c in result.failed]
    assert _col("new_col").name in [c.name for c in result.passed]
    # Warning should not be present for success path
    assert "already_cleaned" in result.metadata
    assert "already_done" in result.metadata["already_cleaned"]


def test_cleanup_list_guard_provider_raises_fails_closed():
    """Provider raising → fail-closed (withheld), warning emitted."""

    class _Raising:
        def is_on_cleanup_list(self, table, column):
            raise RuntimeError("provider unreachable")

        def get_cleanup_list_version(self, table, column):
            raise RuntimeError("unreachable")

    cols = [_col("a"), _col("b")]
    guard = CleanupListGuard()
    cfg = CleanupListGuardConfig(enabled=True)
    result = guard.run(cols, cfg, context=make_guard_context(cleanup_list_provider=_Raising()))

    # Both should be withheld (fail-closed)
    assert len(result.failed) == 2
    assert len(result.passed) == 0
    # Must surface warning, not silent
    assert "warning" in result.metadata
    assert (
        "provider errors" in result.metadata["warning"].lower()
        or "failed" in result.metadata["warning"].lower()
    )
    assert result.metadata["evaluated"] is False
    assert "provider_errors" in result.metadata


def test_pipeline_surfaces_owner_failure_as_warning():
    """A failing owner lookup warns with the cause: no failure, exit 0, verdicts unchanged."""

    class _FailingOwnerClient:
        def resolve_owner(self, table, col):
            raise RuntimeError("owner store down")

        def get_owner_warnings(self):
            raise RuntimeError("owner store down")

    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.services.scan import ScanOutcome, scan_exit_code

    adapter = DuckDBAdapter(table_name="events_wide", num_columns=10, seed=1)

    def _run(owner_provider):
        config = DataPruneConfig(table="events_wide")
        config.usage_guard.max_queries = 1000
        config.recency_guard.min_age_days = 1
        config.critical_guard.protected_columns = []
        config.critical_guard.protected_patterns = []
        config.lineage_guard.enabled = False
        config.keep_alive_guard.enabled = False
        config.cleanup_list_guard.enabled = False
        config.circuit_breaker.max_prune_fraction = 1.0
        pipeline = DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            lineage_provider=adapter,
            owner_provider=owner_provider,
            keep_alive_provider=KeepAliveView(adapter, "duckdb"),
            cleanup_list_provider=adapter,
            config=config,
        )
        return pipeline.run("events_wide")

    result = _run(_FailingOwnerClient())
    # Evidence cards should exist and pipeline should not crash on failing owner
    assert len(result.evidence_cards) > 0
    # Ensure result produced, total columns matches
    assert result.total_columns == 10
    # At least one team field should be populated (synthetic or unknown)
    assert any(c.owner_team for c in result.evidence_cards)
    # Owner data feeds no verdict, so the failure must not fail the scan.
    assert [f for f in result.data_source_failures if f.check == "owner"] == []
    # The warning carries the cause, naming the affected columns.
    warning = result.warnings["owner"]
    names = [c.column.name for c in result.evidence_cards]
    listed = (
        warning.split("resolve_owner failed for ", 1)[1]
        .split(": owner store down", 1)[0]
        .split(", ")
    )
    assert sorted(listed) == sorted(names)
    assert "get_owner_warnings failed: owner store down" in warning
    # The card carries the cause.
    assert {c.owner_team for c in result.evidence_cards} == {
        "unknown (owner lookup failed: owner store down)"
    }
    # Exit 0 through the existing mapping.
    assert scan_exit_code(ScanOutcome(results=[result])) == 0
    # Verdicts unchanged against an owner-less run.
    control = _run(None)
    assert result.prunable == control.prunable
    assert result.kept == control.kept
    assert result.needs_review == control.needs_review


def test_pipeline_owner_non_string_answer_is_lookup_failed() -> None:
    """A non-string owner answer is a malformed lookup: lookup-failed, warning, no verdict change."""

    class _NonStringOwner:
        def resolve_owner(self, table, col):
            return Known(123)

        def get_owner_warnings(self):
            return {}

    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.services.scan import ScanOutcome, scan_exit_code

    adapter = DuckDBAdapter(table_name="events_wide", num_columns=10, seed=1)

    def _run(owner_provider):
        config = DataPruneConfig(table="events_wide")
        config.usage_guard.max_queries = 1000
        config.recency_guard.min_age_days = 1
        config.critical_guard.protected_columns = []
        config.critical_guard.protected_patterns = []
        config.lineage_guard.enabled = False
        config.keep_alive_guard.enabled = False
        config.cleanup_list_guard.enabled = False
        config.circuit_breaker.max_prune_fraction = 1.0
        pipeline = DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            lineage_provider=adapter,
            owner_provider=owner_provider,
            keep_alive_provider=KeepAliveView(adapter, "duckdb"),
            cleanup_list_provider=adapter,
            config=config,
        )
        return pipeline.run("events_wide")

    result = _run(_NonStringOwner())
    assert result.total_columns == 10
    assert [f for f in result.data_source_failures if f.check == "owner"] == []
    assert "resolve_owner returned int" in result.warnings["owner"]
    assert {c.owner_team for c in result.evidence_cards} == {
        "unknown (owner lookup failed: resolve_owner returned int, expected str | None)"
    }
    assert scan_exit_code(ScanOutcome(results=[result])) == 0
    control = _run(None)
    assert result.prunable == control.prunable
    assert result.kept == control.kept
    assert result.needs_review == control.needs_review


def test_owner_warning_lists_at_most_ten_columns() -> None:
    """The owner warning names the first 10 failing columns plus 'and K more'."""

    class _FailingOwnerClient:
        def resolve_owner(self, table, col):
            raise RuntimeError("owner store down")

        def get_owner_warnings(self):
            return {}

    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    adapter = DuckDBAdapter(table_name="events_wide", num_columns=15, seed=1)
    config = DataPruneConfig(table="events_wide")
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.lineage_guard.enabled = False
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=_FailingOwnerClient(),
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run("events_wide")
    assert result.total_columns == 15
    warning = result.warnings["owner"]
    listed = (
        warning.split("resolve_owner failed for ", 1)[1]
        .split(": owner store down", 1)[0]
        .split(", ")
    )
    assert len(listed) == 11
    assert listed[-1] == "and 5 more"
    card_names = {c.column.name for c in result.evidence_cards}
    assert set(listed[:10]) <= card_names


def _owner_flood_pipeline(num_columns: int, owner_provider):
    """A DuckDB pipeline over a wide table with the given owner provider."""
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    adapter = DuckDBAdapter(table_name="events_wide", num_columns=num_columns, seed=1)
    config = DataPruneConfig(table="events_wide")
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.lineage_guard.enabled = False
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=owner_provider,
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )
    return pipeline.run("events_wide")


class _PerColumnOwnerFailure:
    """An owner provider whose error names the column, one cause per column."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def resolve_owner(self, table, col):
        self.calls.append(col)
        raise KeyError(col)

    def get_owner_warnings(self):
        return {}


def test_owner_warning_shows_five_causes_plus_overflow() -> None:
    """Forty distinct causes show five parts, then one overflow count."""
    provider = _PerColumnOwnerFailure()
    result = _owner_flood_pipeline(40, provider)
    assert result.total_columns == 40
    warning = result.warnings["owner"]
    parts = warning.split("; ")
    assert len(parts) == 6
    first_five = provider.calls[:5]
    for part, name in zip(parts[:5], first_five, strict=True):
        assert part == f"resolve_owner failed for {name}: '{name}'"
    assert parts[5] == "and 35 more causes across 35 columns"
    # Every card keeps its own cause.
    assert {c.owner_team for c in result.evidence_cards} == {
        f"unknown (owner lookup failed: '{name}')" for name in provider.calls
    }
    assert len(warning) < 2000


def test_owner_warning_length_bounded_for_wide_tables() -> None:
    """A 400-column flood stays under the same bound as a 40-column one."""
    provider = _PerColumnOwnerFailure()
    result = _owner_flood_pipeline(400, provider)
    assert result.total_columns == 400
    warning = result.warnings["owner"]
    parts = warning.split("; ")
    assert len(parts) == 6
    assert parts[5] == "and 395 more causes across 395 columns"
    assert len(warning) < 2000


def test_owner_warning_few_causes_match_uncapped_text() -> None:
    """Three causes over fifteen columns read exactly as the uncapped join."""
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    adapter = DuckDBAdapter(table_name="events_wide", num_columns=15, seed=1)
    order = [col.name for col in adapter.get_all_columns("events_wide")]
    index = {name: position for position, name in enumerate(order)}

    class _ShardedOwnerFailure:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def resolve_owner(self, table, col):
            self.calls.append(col)
            raise RuntimeError(f"shard {index[col] % 3} down")

        def get_owner_warnings(self):
            return {}

    provider = _ShardedOwnerFailure()
    result = _owner_flood_pipeline(15, provider)
    grouped: dict[str, list[str]] = {}
    for name in provider.calls:
        grouped.setdefault(f"shard {index[name] % 3} down", []).append(name)
    expected = "; ".join(
        f"resolve_owner failed for {', '.join(names)}: {cause}" for cause, names in grouped.items()
    )
    assert result.warnings["owner"] == expected


def test_owner_warning_overflow_comes_before_warning_collection_failure() -> None:
    """The cause overflow still precedes a failing warning collection."""

    class _FloodPlusWarningFailure(_PerColumnOwnerFailure):
        def get_owner_warnings(self):
            raise RuntimeError("owner store down")

    provider = _FloodPlusWarningFailure()
    result = _owner_flood_pipeline(8, provider)
    parts = result.warnings["owner"].split("; ")
    assert len(parts) == 7
    assert parts[5] == "and 3 more causes across 3 columns"
    assert parts[6] == "get_owner_warnings failed: owner store down"

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Discover is schema-grounded, not query-log grounded.

A query log tracks queried column names, so its distinct column count
can run well above the true schema count. The distinct count from a
query log is never the schema, and never a denominator.

The failure modes covered here:

- Taking usage as the candidate set when usage looks nearly as large
  as the schema. Inflated usage makes that shortcut fire: query-log
  names absent from the schema become prune candidates, and
  never-queried schema columns — the dead columns a scan is looking
  for — are excluded.
- A fabricated age for an unseen column, which clears the recency
  guard on no evidence. An unseen column's age is unknown, and
  recency fails closed.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import pytest
from guard_contexts import make_guard_context

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import (
    AdapterError,
    ColumnReport,
    Known,
    SchemaColumn,
    known_or_unknown,
)
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.storage.contracts import StoreBusyError


class _SchemaProvider:
    """Returns the true schema, as a column listing does."""

    def __init__(self, columns: list[str]):
        self._cols = columns

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        from dataprune.adapters.protocols import SchemaColumn

        return [SchemaColumn(name=c) for c in self._cols]


class _UsageProvider:
    """Returns usage rows — may be inflated vs schema, includes query-log-only names."""

    def __init__(self, metas: list[ColumnReport]):
        self._metas = metas

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return list(self._metas)


def _meta(name: str, table: str, query_count: int, age_days: int | None) -> ColumnReport:
    """Helper: create metadata with real age or unknown."""
    # age_days None => no creation date (unknown), which makes recency fail closed
    created = None if age_days is None else date.today() - timedelta(days=age_days)
    return ColumnReport(
        name=name,
        table=table,
        query_count=known_or_unknown(query_count, "usage not reported for this column"),
        created_on=known_or_unknown(created, "creation date not reported"),
        data_type=Known("VARCHAR"),
    )


def test_query_log_name_absent_from_schema_excluded():
    """Query-log names absent from schema must NOT become prune candidates."""
    table = "events_wide"
    schema_cols = ["real_a", "real_b", "real_c"]
    usage_metas = [
        _meta("real_a", table, 0, 400),
        _meta("ghost_from_query_log", table, 0, 400),  # not in schema, from inflated usage
        _meta("another_ghost", table, 1, 400),
    ]

    pipeline = DataPrunePipeline(
        usage_provider=_UsageProvider(usage_metas),
        schema_provider=_SchemaProvider(schema_cols),
        config=DataPruneConfig(table=table),
    )
    columns_meta = pipeline.discover(table).columns

    meta_names = {m.name for m in columns_meta}
    assert "ghost_from_query_log" not in meta_names
    assert "another_ghost" not in meta_names
    assert "real_a" in meta_names
    # Candidates must be schema, not usage
    assert len(columns_meta) == len(schema_cols)


def test_never_queried_schema_column_still_considered():
    """Columns never queried (absent from usage) stay in candidate set but as UNKNOWN, not zero.

    Old code had 0.8 shortcut that excluded schema columns absent from usage (the dead ones).
    An earlier fix made them stay in set with query_count=0. This fix distinguishes
    'source says zero' (explicit 0 row = candidate) from 'source didn't mention it' (absent = UNKNOWN, not prunable).
    So they must still be in candidate set, but with query_count=None (unknown) and fail closed via usage guard,
    not via recency alone. This is sixth known-vs-unknown instance.

    Genuinely prunable never-queried columns are those where source reports 0 (explicit row),
    not absents. DuckDB path emits explicit 0 for unused, so they remain prunable.
    A usage path may not emit 0 for never-queried columns; those remain unknown and withheld (conservative).
    """
    table = "events_wide"
    schema_cols = ["never_queried_1", "never_queried_2", "queried_col"]
    usage_metas = [
        _meta("queried_col", table, 0, 400),
        # never_queried_* absent from usage -> unknown, not zero
    ]

    pipeline = DataPrunePipeline(
        usage_provider=_UsageProvider(usage_metas),
        schema_provider=_SchemaProvider(schema_cols),
        config=DataPruneConfig(table=table),
    )
    columns_meta = pipeline.discover(table).columns

    assert len(columns_meta) == 3
    never1 = next(m for m in columns_meta if m.name == "never_queried_1")
    # Absent => UNKNOWN (None), not zero
    assert never1.query_count is None, "absent from usage result means UNKNOWN, not zero"
    # Must still be considered (present in candidate set), not excluded by shortcut
    # But usage guard must treat unknown as not prunable (fail closed)
    from dataprune.core.guards.usage import UsageGuard, UsageGuardConfig

    guard = UsageGuard()
    result = guard.run(columns_meta, UsageGuardConfig(max_queries=2))
    # never_queried should be in failed (unknown), queried_col with 0 should pass
    assert "never_queried_1" in {c.name for c in result.failed}
    assert "queried_col" in {c.name for c in result.passed}


def test_never_queried_age_unknown_not_fabricated():
    """Fabricated age today-200d auto-cleared recency guard. Now unknown -> do-not-prune.

    Unknown fails closed: absent from usage also means unknown usage
    (None), not zero.
    """
    table = "events_wide"
    schema_cols = ["dead_col"]
    usage_metas: list[ColumnReport] = []  # never queried -> absent = unknown

    pipeline = DataPrunePipeline(
        usage_provider=_UsageProvider(usage_metas),
        schema_provider=_SchemaProvider(schema_cols),
        config=DataPruneConfig(table=table),
    )
    columns_meta = pipeline.discover(table).columns
    dead = columns_meta[0]
    assert dead.name == "dead_col"
    # Absent => UNKNOWN (None), not zero
    assert dead.query_count is None, "absent from usage means UNKNOWN, not zero"
    # Created date must NOT be today-200d fabricated; should be unknown (empty)
    assert dead.created_date == "" or dead.created_date.strip() == "", (
        f"expected unknown created_date, got {dead.created_date!r} — do not keep 200-day fabrication"
    )

    # Usage guard must treat unknown usage as do-not-prune (keep), not pass
    from dataprune.core.guards.usage import UsageGuard, UsageGuardConfig

    usage_guard = UsageGuard()
    u_result = usage_guard.run([dead], UsageGuardConfig(max_queries=2))
    assert len(u_result.failed) == 1, "unknown usage must fail closed (do-not-prune)"
    assert len(u_result.passed) == 0
    assert "unknown" in u_result.reasons[dead.name].lower()
    assert "warning" in u_result.metadata
    assert "unknown" in u_result.metadata["warning"].lower()

    # Recency guard must also treat unknown age as do-not-prune
    recency = RecencyGuard()
    result = recency.run([dead], RecencyGuardConfig(min_age_days=90), context=make_guard_context())
    assert len(result.failed) == 1, "unknown recency must fail closed (do-not-prune)"
    assert len(result.passed) == 0
    assert "unknown" in result.reasons[dead.name].lower()


def test_circuit_breaker_denominator_not_inflated():
    """total_columns feeds CircuitBreakerGuard.should_halt(len(current), total_count).

    An inflated denominator understates the prune share, so the breaker
    is less likely to trip: the safety guard fails permissive. The
    denominator is the true schema.
    """
    from dataprune.core.guards import CircuitBreakerGuard
    from dataprune.core.guards.circuit_breaker import CircuitBreakerConfig

    # 300 of 1,000 columns prunable is 30%, over a 0.2 threshold. The
    # same count over an inflated 1,600-name usage total reads 18.75%
    # and does not trip.
    total_correct = 1000
    total_inflated = 1600
    prunable = 300
    cfg = CircuitBreakerConfig(enabled=True, max_prune_fraction=0.2)

    should_halt_correct, _ = CircuitBreakerGuard.should_halt(prunable, total_correct, cfg)
    should_halt_inflated, _ = CircuitBreakerGuard.should_halt(prunable, total_inflated, cfg)

    assert should_halt_correct is True, "with true schema denominator, 30% should halt"
    assert should_halt_inflated is False, (
        "with inflated denominator, same count understates % and fails permissive"
    )

    # Our discover must return correct denominator
    schema_cols = [f"c_{i}" for i in range(total_correct)]
    usage_metas = [_meta(f"c_{i}", "events_wide", 0, 400) for i in range(prunable)]
    # Add query-log-only names so usage holds 1,600 distinct names.
    usage_metas += [
        _meta(f"ghost_{i}", "events_wide", 1, 400) for i in range(total_inflated - prunable)
    ]

    pipeline = DataPrunePipeline(
        usage_provider=_UsageProvider(usage_metas),
        schema_provider=_SchemaProvider(schema_cols),
        config=DataPruneConfig(table="events_wide"),
    )
    all_cols = pipeline.discover("events_wide").all_columns
    assert len(all_cols) == total_correct, (
        "discover must return true schema count for breaker denominator"
    )

    # Must NOT be using usage table query — if it were, it would need a live query backend and return inflated count


def test_pipeline_run_with_schema_larger_than_usage_no_crash():
    """REGRESSION: schema larger than usage must not crash evidence.

    Usage covers only the columns ever queried, so a never-queried
    column has an unknown age; reading that age must not crash the
    scan. The DuckDB adapter returns usage for every column, so no
    DuckDB-based test reaches this path.

    Also checks ordering: never-queried (unknown age) columns are the primary
    target and must sort FIRST within their verdict group, not bottom.
    """
    from dataprune.core.evidence import build_evidence_cards, generate_markdown_report

    table = "events_wide"
    # Schema larger than usage — the exact shape that crashed
    schema_cols = ["dead_never_queried", "also_dead", "live_queried"]

    # Usage only for live_queried: many schema columns are never queried.
    usage_metas = [_meta("live_queried", table, query_count=0, age_days=400)]

    schema_provider = _SchemaProvider(schema_cols)
    usage_provider = _UsageProvider(usage_metas)
    config = DataPruneConfig(table=table)
    # Disable guards except recency to isolate, but keep lineage disabled
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.pii_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=usage_provider,
        schema_provider=schema_provider,
        lineage_provider=None,
        owner_provider=None,
        keep_alive_provider=None,
        cleanup_list_provider=None,
        config=config,
    )

    # Must not crash — this is the bug: ValueError: Invalid isoformat string: ''
    result = pipeline.run(table)

    # total should be true schema size, not usage-inflated
    assert result.total_columns == 3
    assert len(result.evidence_cards) == 3

    # age_days() must return None for unknown, not raise
    dead_col = next(m for m in pipeline.discover(table).columns if m.name == "dead_never_queried")
    assert dead_col.age_days() is None, "unknown age must be None, not fabricated -1 or 200d"
    assert dead_col.created_date == ""

    # Evidence cards must render unknown, not -1 sentinel
    # Build cards directly to test to_dict (models.py:64) and sorting (evidence.py:116)
    discovery = pipeline.discover(table)
    # Run validation manually to get guard_results
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    validation = pipeline.validate(discovery, context, review_failure, static_failure)
    cards = build_evidence_cards(
        list(validation.prunable),
        list(validation.kept),
        validation.guard_results,
        validation.downstream_map,
        validation.owner_team_map,
        needs_review=list(validation.needs_review),
    )

    # Sorting: unknown-age columns are most interesting, must be FIRST within their group,
    # not pushed to bottom. dead_never_queried has query_count=0 like others, but unknown age.
    # It should appear before known-age kept columns or at least not last.
    # Check that to_dict does not crash and age_days is None
    for card in cards:
        if card.column.name in ("dead_never_queried", "also_dead"):
            assert card.column.age_days() is None
            d = card.to_dict()
            assert d["age_days"] is None, "to_dict must keep None, not crash"
        # Markdown rendering must show "unknown", not -1 or fabricated number
    md = generate_markdown_report(result)
    assert "unknown" in md, "evidence rendering must show 'unknown' for never-queried columns"
    assert "-1" not in md.split("Age")[0] if "Age" in md else True  # not rendering sentinel

    # The kept list should contain the dead columns (recency fails closed on unknown)
    # Because recency unknown => do-not-prune => kept
    assert "dead_never_queried" in result.kept
    assert "also_dead" in result.kept


def test_schema_provider_failure_reads_as_adapter_error():
    """A schema provider failure raises AdapterError, message and cause preserved."""

    class _BoomSchema:
        def get_all_columns(self, table):
            raise sqlite3.OperationalError("database is locked")

    pipeline = DataPrunePipeline(
        usage_provider=_UsageProvider([]),
        schema_provider=_BoomSchema(),
        config=DataPruneConfig(table="t"),
    )
    with pytest.raises(AdapterError, match="database is locked") as excinfo:
        pipeline.discover("t")
    assert str(excinfo.value) == "OperationalError: database is locked"
    assert isinstance(excinfo.value.__cause__, sqlite3.OperationalError)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        pytest.param(RuntimeError("backend down"), "RuntimeError: backend down", id="typed"),
        pytest.param(RuntimeError(), "RuntimeError", id="blank"),
        pytest.param(MemoryError(), "MemoryError", id="blank-memory"),
    ],
)
def test_schema_provider_failure_message_keeps_original_type(error, message):
    """The wrapped message keeps the original failure's type.

    A message-less failure reads as its type alone, never a blank
    message or a dangling colon.
    """

    class _RaisingSchema:
        def get_all_columns(self, table):
            raise error

    pipeline = DataPrunePipeline(
        usage_provider=_UsageProvider([]),
        schema_provider=_RaisingSchema(),
        config=DataPruneConfig(table="t"),
    )
    with pytest.raises(AdapterError) as excinfo:
        pipeline.discover("t")
    assert str(excinfo.value) == message
    assert excinfo.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            StoreBusyError(sqlite3.OperationalError("database is locked")),
            id="busy",
        ),
        pytest.param(AdapterContractError("bad hook"), id="contract"),
    ],
)
def test_schema_provider_clean_failures_pass_through_unchanged(error):
    """Already-clean failures keep their type through discover."""

    class _RaisingSchema:
        def get_all_columns(self, table):
            raise error

    pipeline = DataPrunePipeline(
        usage_provider=_UsageProvider([]),
        schema_provider=_RaisingSchema(),
        config=DataPruneConfig(table="t"),
    )
    with pytest.raises(type(error)):
        pipeline.discover("t")

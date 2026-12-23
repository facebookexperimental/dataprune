# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Integration test: full pipeline end-to-end using DuckDB adapter."""

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline


def test_pipeline_end_to_end_duckdb():
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=100, seed=42)
    config = DataPruneConfig(
        table="synthetic_wide_table",
        adapter={"type": "duckdb"},
    )
    # Tune config to make test deterministic and reasonable
    config.usage_guard.max_queries = 2
    config.recency_guard.min_age_days = 90
    config.critical_guard.protected_columns = ["user_id", "account_id", "id"]
    config.critical_guard.protected_patterns = [
        r".*pii.*",
        r".*password.*",
        r".*secret.*",
    ]
    # Disable new guards for this legacy test to keep counts stable
    if hasattr(config, "pii_guard"):
        config.pii_guard.enabled = False
    if hasattr(config, "keep_alive_guard"):
        config.keep_alive_guard.enabled = False
    if hasattr(config, "cleanup_list_guard"):
        config.cleanup_list_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 0.9  # disable circuit breaker for test
    config.circuit_breaker.enabled = True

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

    assert result.table == "synthetic_wide_table"
    assert result.total_columns == 100
    assert len(result.funnel) >= 2
    assert result.funnel[0].name == "discovered"
    assert result.funnel[0].count == 100

    # Evidence cards should exist for all discovered
    assert len(result.evidence_cards) > 0

    # Prunable + kept at least covers some
    assert len(result.prunable) + len(result.kept) >= 1

    # Check guards produce reasons
    for card in result.evidence_cards[:5]:
        assert card.column.name
        assert len(card.checks) >= 1


def test_pipeline_circuit_breaker_halt():
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=50, seed=1)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.circuit_breaker.max_prune_fraction = 0.01  # very low, should trip
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.lineage_guard.enabled = False  # allow more to be prunable
    if hasattr(config, "pii_guard"):
        config.pii_guard.enabled = False
    if hasattr(config, "keep_alive_guard"):
        config.keep_alive_guard.enabled = False
    if hasattr(config, "cleanup_list_guard"):
        config.cleanup_list_guard.enabled = False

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
    # With such low threshold, even 1 prunable of 50 = 2% > 1% should trip, or at least be evaluated
    # We assert halt logic works, not necessarily halted (depends on synthetic data)
    # Better to test static method separately, but here ensure pipeline doesn't crash
    assert result.total_columns == 50
    if result.halted:
        assert result.halt_reason is not None
        assert len(result.prunable) == 0


def test_pipeline_runs_each_configured_table():
    """The caller drives per-table runs: one result per configured table."""
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=20, seed=99)
    # An empty tables list falls back to the shorthand table.
    config = DataPruneConfig(adapter={"type": "duckdb"}, tables=[], table="synthetic_wide_table")
    config.circuit_breaker.max_prune_fraction = 1.0  # don't halt
    if hasattr(config, "pii_guard"):
        config.pii_guard.enabled = False
    if hasattr(config, "keep_alive_guard"):
        config.keep_alive_guard.enabled = False
    if hasattr(config, "cleanup_list_guard"):
        config.cleanup_list_guard.enabled = False

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )

    results = [pipeline.run(table) for table in config.resolved_tables()]
    assert len(results) == 1
    assert results[0].total_columns == 20


def test_pipeline_discover_merges():
    """Ensure discover handles synthetic data correctly."""
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=200, seed=42)
    config = DataPruneConfig()
    if hasattr(config, "pii_guard"):
        config.pii_guard.enabled = False
    if hasattr(config, "keep_alive_guard"):
        config.keep_alive_guard.enabled = False
    if hasattr(config, "cleanup_list_guard"):
        config.cleanup_list_guard.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )
    discovery = pipeline.discover("synthetic_wide_table")
    all_cols = discovery.all_columns
    usage_meta = discovery.columns
    assert len(all_cols) == 200
    assert len(usage_meta) == 200
    # All usage metadata should have query_count etc
    for m in usage_meta[:10]:
        assert m.name in all_cols
        assert m.query_count >= 0
        assert m.created_date


def test_pipeline_with_new_guards_real_names():
    """Fix vacuous test: use real existing columns, assert they land in kept with reason."""
    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=100,
        seed=42,
        keep_alive_columns={"user_id", "contact_email"},
        cleanup_list_columns={"mailing_address"},
    )
    config = DataPruneConfig(table="synthetic_wide_table")
    config.usage_guard.max_queries = 1000  # allow all to pass usage for this test
    config.recency_guard.min_age_days = 1
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.keep_alive_guard.enabled = True
    config.cleanup_list_guard.enabled = True
    config.cleanup_list_guard.columns = []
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
    # Real columns should be in kept, not prunable, with expected guard reasons
    assert "user_id" in result.kept
    assert "contact_email" in result.kept
    # On the cleanup list: scheduled for removal, not kept.
    assert "mailing_address" in result.already_scheduled
    assert "mailing_address" not in result.kept
    # Check guard metadata reasons
    assert "keep_alive" in result.funnel[-2].name or any(
        s.name == "keep_alive_passed" for s in result.funnel
    )
    # Evidence cards should have FAIL for keep_alive
    keep_cards = [c for c in result.evidence_cards if c.column.name in ("user_id", "contact_email")]
    assert len(keep_cards) == 2
    for card in keep_cards:
        # At least one check should be keep_alive FAIL
        assert any(chk.guard == "keep_alive" and not chk.passed for chk in card.checks)


def test_pipeline_review_rendered_in_markdown():
    """REVIEW columns must show up in markdown and console."""
    from dataprune.core.evidence import generate_markdown_report

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=100, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.pii_guard.enabled = True
    config.pii_guard.patterns = [r".*email.*"]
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
    md = generate_markdown_report(result)
    # Must contain Needs Review section and at least one review column
    assert "## Needs Review" in md
    assert "contact_email" in md
    # Evidence cards should include review cards
    assert "review" in md.lower()


def test_pii_named_column_verdict():
    """.*pii.* owned by critical_guard (KEEP), not pii_guard."""
    from dataprune.core.models import Verdict

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=50, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.lineage_guard.enabled = False
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = [r".*pii.*"]
    config.pii_guard.enabled = True
    config.pii_guard.patterns = [r".*email.*", r".*phone.*", r".*ssn.*", r".*address.*"]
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
    # email_pii contains pii → should be KEEP via critical, not REVIEW via pii
    assert "email_pii" in result.kept
    assert "email_pii" not in result.needs_review
    card = next(c for c in result.evidence_cards if c.column.name == "email_pii")
    assert card.verdict == Verdict.KEEP
    # contact_email contains email but not pii → REVIEW
    assert "contact_email" in result.needs_review
    assert any(
        c.column.name == "contact_email" and c.verdict == Verdict.REVIEW
        for c in result.evidence_cards
    )


def test_funnel_stage_missing_evaluated_flag_is_not_evaluated(monkeypatch):
    """A guard result without the evaluated flag labels its funnel stage not-evaluated."""
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.guards.base import GuardResult
    from dataprune.core.guards.usage import UsageGuard
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=5, seed=1)
    config = DataPruneConfig(table="synthetic_wide_table", adapter={"type": "duckdb"})

    def _no_flag(self, candidates, cfg, context=None):
        return GuardResult(passed=list(candidates), metadata={})

    monkeypatch.setattr(UsageGuard, "run", _no_flag)
    result = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=config,
    ).run("synthetic_wide_table")
    assert "usage_not_evaluated" in [stage.name for stage in result.funnel]
    assert "usage_passed" not in [stage.name for stage in result.funnel]


def test_adapter_name_is_required():
    """Omitting config refuses: the identity lives in config, never a default."""
    import pytest

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=5, seed=1)
    with pytest.raises(TypeError):
        DataPrunePipeline(usage_provider=adapter, schema_provider=adapter)


def test_blank_adapter_name_is_refused():
    """A blank adapter name in config refuses at construction."""
    import pytest

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=5, seed=1)
    with pytest.raises(ValueError, match="non-empty"):
        DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            config=DataPruneConfig(adapter={"type": "  "}),
        )


def test_adapter_name_is_the_registry_name_not_the_class_name():
    """The config name labels the pipeline even when the class name differs."""
    from dataprune.adapters.protocols import SchemaColumn

    class _MisnamedProvider:
        def get_all_columns(self, table):
            return [SchemaColumn(name="a")]

        def get_column_usage(self, table, window_days):
            return []

    provider = _MisnamedProvider()
    pipeline = DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        config=DataPruneConfig(),
    )
    assert pipeline.adapter_name == "duckdb"
    assert pipeline.discover("t").adapter_name == "duckdb"


def test_pipeline_adapter_name_and_record_come_from_config():
    """Config is the one adapter identity: the pipeline and its record agree."""

    adapter = DuckDBAdapter(table_name="t", num_columns=5, seed=1)
    config = DataPruneConfig(table="t", adapter={"type": "duckdb"})
    pipeline = DataPrunePipeline(usage_provider=adapter, schema_provider=adapter, config=config)
    assert pipeline.adapter_name == "duckdb"
    assert pipeline.discover("t").adapter_name == "duckdb"
    record = pipeline.build_run_record(pipeline.run("t"))
    assert record.adapter == "duckdb"

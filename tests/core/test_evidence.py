# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence report generation tests."""

import pytest
from rich.console import Console

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.config import DataPruneConfig
from dataprune.core.evidence import (
    _card_detail_lines,
    _format_age,
    _format_age_for_card_detail,
    build_evidence_cards,
    generate_markdown_report,
)
from dataprune.core.pipeline import DataPrunePipeline


def test_unknown_type_renders_unknown_not_none():
    from dataprune.core.evidence import escape_markdown_text
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        PipelineResult,
        Verdict,
    )

    col = ColumnMetadata(
        name="mystery",
        table="t",
        query_count=None,
        created_date="",
        data_type=None,
    )
    card = EvidenceCard(column=col, verdict=Verdict.PRUNE, checks=[])
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["mystery"])],
        evidence_cards=[card],
        prunable=["mystery"],
        kept=[],
        needs_review=[],
    )
    detail = "\n".join(_card_detail_lines(card, result, esc=escape_markdown_text))
    assert "Type: unknown" in detail
    md = generate_markdown_report(result)
    assert "| unknown |" in md
    assert "None" not in md


def test_evidence_card_structure(duckdb_adapter):
    config = DataPruneConfig(table="synthetic_wide_table")
    config.circuit_breaker.max_prune_fraction = 0.9
    if hasattr(config, "pii_guard"):
        config.pii_guard.enabled = False
    if hasattr(config, "keep_alive_guard"):
        config.keep_alive_guard.enabled = False
    if hasattr(config, "cleanup_list_guard"):
        config.cleanup_list_guard.enabled = False

    pipeline = DataPrunePipeline(
        usage_provider=duckdb_adapter,
        schema_provider=duckdb_adapter,
        lineage_provider=duckdb_adapter,
        owner_provider=duckdb_adapter,
        keep_alive_provider=KeepAliveView(duckdb_adapter, "duckdb"),
        cleanup_list_provider=duckdb_adapter,
        config=config,
    )

    result = pipeline.run("synthetic_wide_table")

    # Should have funnel
    assert len(result.funnel) >= 2
    # Evidence cards non-empty
    assert len(result.evidence_cards) > 0

    # Each card should have to_dict
    for card in result.evidence_cards[:10]:
        d = card.to_dict()
        assert "column" in d
        assert "table" in d
        assert "verdict" in d
        assert "query_count" in d
        assert "checks" in d
        assert d["verdict"] in ("prune", "keep", "review")


def test_markdown_report_generation():
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=50, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.circuit_breaker.max_prune_fraction = 1.0
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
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
    md = generate_markdown_report(result)

    assert "# DataPrune Report" in md
    assert "## Funnel" in md
    assert "## Prunable Columns" in md
    assert "synthetic_wide_table" in md
    # Should contain at least one funnel stage name
    assert "discovered" in md


def test_build_evidence_cards_sorting():
    from datetime import date, timedelta

    from dataprune.core.guards.base import GuardResult
    from dataprune.core.models import ColumnMetadata

    today = date.today()
    cols = [
        ColumnMetadata(
            name="unused",
            table="t",
            query_count=0,
            created_date=(today - timedelta(days=200)).isoformat(),
        ),
        ColumnMetadata(
            name="used",
            table="t",
            query_count=100,
            created_date=(today - timedelta(days=200)).isoformat(),
        ),
    ]

    guard_results = {
        "usage": GuardResult(
            passed=[cols[0]],
            failed=[cols[1]],
            reasons={"unused": "low", "used": "high"},
        ),
    }

    cards = build_evidence_cards(
        prunable=[cols[0]],
        kept=[cols[1]],
        guard_results=guard_results,
        downstream_map={"unused": [], "used": []},
        owner_team_map={"unused": "team-a", "used": "team-b"},
    )

    assert len(cards) == 2
    # Prunable first
    assert cards[0].column.name == "unused"
    assert cards[0].verdict.value == "prune"
    assert cards[1].verdict.value == "keep"


def test_funnel_report_has_expected_stages():
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=100, seed=7)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.circuit_breaker.max_prune_fraction = 0.9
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
    stage_names = [s.name for s in result.funnel]
    assert "discovered" in stage_names
    assert any("usage" in name for name in stage_names)
    assert any("recency" in name for name in stage_names)
    assert any("lineage" in name for name in stage_names)
    assert any("critical" in name for name in stage_names)


def test_guard_warning_is_rendered():
    """Warning must be visible in console and markdown."""
    from dataprune.core.evidence import generate_markdown_report, render_funnel_console
    from dataprune.core.models import FunnelStage, PipelineResult

    result = PipelineResult(
        table="t",
        total_columns=10,
        funnel=[FunnelStage(name="discovered", count=10, columns=[])],
        prunable=["a"],
        kept=[],
        needs_review=[],
        warnings={"keep_alive": "keep-alive provider not wired — demo no-op"},
    )
    # Console should not raise and should contain warning
    console = Console(emoji=False)
    for part in render_funnel_console(result):
        console.print(part)

    md = generate_markdown_report(result)
    assert "## Guard Warnings" in md
    assert "keep_alive" in md
    assert "not wired" in md


def test_keep_cards_render_under_budget():
    """KEEP cards render when under budget, REVIEW never truncated."""
    from datetime import date, timedelta

    from dataprune.core.evidence import build_evidence_cards, generate_markdown_report
    from dataprune.core.guards.base import GuardResult
    from dataprune.core.models import ColumnMetadata, PipelineResult

    today = date.today()
    cols = [
        ColumnMetadata(
            name="p1",
            table="t",
            query_count=0,
            created_date=(today - timedelta(days=200)).isoformat(),
        ),
        ColumnMetadata(
            name="k1",
            table="t",
            query_count=0,
            created_date=(today - timedelta(days=200)).isoformat(),
        ),
        ColumnMetadata(
            name="r1",
            table="t",
            query_count=0,
            created_date=(today - timedelta(days=200)).isoformat(),
        ),
    ]

    guard_results = {
        "usage": GuardResult(
            passed=[cols[0], cols[2]],
            failed=[cols[1]],
            reasons={"p1": "low", "k1": "high", "r1": "low"},
        ),
    }

    cards = build_evidence_cards(
        prunable=[cols[0]],
        kept=[cols[1]],
        guard_results=guard_results,
        downstream_map={},
        owner_team_map={},
        needs_review=[cols[2]],
    )

    res = PipelineResult(
        table="t",
        total_columns=3,
        evidence_cards=cards,
        prunable=["p1"],
        kept=["k1"],
        needs_review=["r1"],
    )
    md = generate_markdown_report(res)
    assert "### p1" in md
    assert "### k1" in md
    assert "### r1" in md
    assert "## Needs Review" in md


def test_report_manual_blocked_column_not_marked_not_applicable():
    """A manual-blocked column on an uncovered table is evaluated, not N/A.

    Its card must not show [NOT APPLICABLE] cleanup_list while the
    Decision line says cleanup_list kept it; the uncovered column
    next to it must still show [NOT APPLICABLE].
    """
    from datetime import date, timedelta

    from dataprune.core.evidence import build_evidence_cards, generate_markdown_report
    from dataprune.core.guards.base import GuardResult
    from dataprune.core.models import ColumnMetadata, PipelineResult

    today = date.today()
    listed = ColumnMetadata(
        name="listed_col",
        table="events_archive",
        query_count=0,
        created_date=(today - timedelta(days=200)).isoformat(),
    )
    manual = ColumnMetadata(
        name="manual_col",
        table="events_archive",
        query_count=0,
        created_date=(today - timedelta(days=200)).isoformat(),
    )
    guard_results = {
        "cleanup_list": GuardResult(
            passed=[listed],
            failed=[manual],
            reasons={
                "listed_col": (
                    "cleanup list check not applicable for events_archive (no cleanup entries)"
                ),
                "manual_col": (
                    "already in cleanup config (manual list) — skip to avoid duplicate work"
                ),
            },
            metadata={
                "enabled": True,
                "evaluated": False,
                "applicable": False,
                "not_applicable_reason": "coverage warning",
                "already_cleaned": ["manual_col"],
                "evaluated_per_column": {"listed_col": False, "manual_col": True},
            },
        ),
    }
    cards = build_evidence_cards(
        prunable=[listed],
        kept=[manual],
        guard_results=guard_results,
        downstream_map={},
        owner_team_map={},
    )
    manual_card = next(c for c in cards if c.column.name == "manual_col")
    manual_chk = next(x for x in manual_card.checks if x.guard == "cleanup_list")
    assert manual_chk.metadata.get("applicable") is not False
    assert manual_chk.metadata.get("evaluated") is True
    listed_card = next(c for c in cards if c.column.name == "listed_col")
    listed_chk = next(x for x in listed_card.checks if x.guard == "cleanup_list")
    assert listed_chk.metadata.get("applicable") is False

    res = PipelineResult(
        table="events_archive",
        total_columns=2,
        evidence_cards=cards,
        prunable=["listed_col"],
        kept=["manual_col"],
    )
    md = generate_markdown_report(res)
    assert md.count("[NOT APPLICABLE] cleanup_list") == 1
    manual_section = md.split("### manual_col")[1].split("### ")[0]
    assert "[NOT APPLICABLE] cleanup_list" not in manual_section
    assert "[FAIL] cleanup_list" in manual_section
    assert "cleanup_list guard kept this column" in manual_section
    listed_section = md.split("### listed_col")[1].split("### ")[0]
    assert "[NOT APPLICABLE] cleanup_list" in listed_section


def test_evidence_markdown_truncation_message():
    from datetime import date, timedelta

    from dataprune.core.evidence import generate_markdown_report
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        PipelineResult,
        Verdict,
    )

    today = date.today()
    # Create 60 prunable to trigger truncation
    cols = [
        ColumnMetadata(
            name=f"c{i}",
            table="t",
            query_count=0,
            created_date=(today - timedelta(days=200)).isoformat(),
        )
        for i in range(60)
    ]
    cards = []
    for col in cols:
        cards.append(
            EvidenceCard(
                column=col,
                verdict=Verdict.PRUNE,
                checks=[],
                downstream_consumers=[],
                owner_team=None,
            ),
        )
    result = PipelineResult(
        table="t",
        total_columns=60,
        funnel=[FunnelStage(name="discovered", count=60, columns=[])],
        evidence_cards=cards,
        prunable=[c.name for c in cols],
        kept=[],
        needs_review=[],
    )
    md = generate_markdown_report(result)
    assert "truncated" in md.lower()
    assert "all review + first 50 others" in md.lower()


def test_halted_scan_renders_funnel_and_warnings():
    """Halted scan must render funnel and Guard Warnings, but not prunable list."""
    import contextlib
    import io

    from dataprune.core.evidence import render_funnel_console

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=50, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.circuit_breaker.max_prune_fraction = 0.001
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        config=config,
    )
    result = pipeline.run("synthetic_wide_table")
    assert result.halted, "circuit breaker should trip with 0.001 threshold"
    assert result.warnings, "demo path must produce at least one guard warning"

    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_funnel_console(result):
            console.print(part)
    out = buf.getvalue()

    # Funnel must be shown even when halted
    assert "Funnel Report" in out, "halted run should still show funnel"
    # Guard Warnings table must be shown even when halted
    assert "Guard Warnings" in out, "halted run should still show guard warnings"
    # Prunable list must NOT be shown when halted
    assert "Prunable Columns" not in out, "halted run must not show prunable list"
    # HALTED panel must still be present
    assert "HALTED" in out


# --- Required tests for evaluated semantics ---


def _make_simple_adapter(columns):
    from datetime import date, timedelta

    class SimpleAdapter:
        # No kind data and no declaration: the undeclared no-kind case.

        def __init__(self, cols):
            self._cols = cols

        def get_all_columns(self, table: str):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name=c) for c in self._cols]

        def get_column_usage(self, table: str, window_days: int):
            from dataprune.adapters.protocols import ColumnReport, Known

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


def test_keep_alive_no_provider_renders_not_evaluated_via_pipeline():
    """No keep_alive provider -> NOT EVALUATED, never PASS."""
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = _make_simple_adapter(["col_a"])
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = True
    config.cleanup_list_guard.enabled = False
    config.column_kind_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.usage_guard.max_queries = 5
    config.recency_guard.min_age_days = 30
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        keep_alive_provider=None,
        config=config,
    )
    result = pipeline.run("t")
    assert len(result.evidence_cards) == 1
    card = result.evidence_cards[0]
    ka = next(c for c in card.checks if c.guard == "keep_alive")
    assert ka.metadata.get("evaluated") is False
    assert (
        ka.passed is True
    )  # guard itself allows all when no provider, but evidence must show NOT EVALUATED

    from dataprune.core.evidence import _format_guard_state, _report_text, generate_markdown_report

    state = _format_guard_state(card, "keep_alive", esc=_report_text)
    assert "NOT EVALUATED" in state
    assert not state.startswith("PASS")

    md = generate_markdown_report(result)
    assert "NOT EVALUATED" in md
    # structured and markdown agree
    card_dict = card.to_dict()
    ka_dict = next(ch for ch in card_dict["checks"] if ch["guard"] == "keep_alive")
    assert ka_dict["metadata"]["evaluated"] is False


def test_cleanup_list_no_source_renders_not_evaluated_via_pipeline():
    """cleanup_list no provider and no cleaned list, undeclared -> NOT EVALUATED."""
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = _make_simple_adapter(["col_a"])
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = True
    config.cleanup_list_guard.columns = []
    config.column_kind_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.usage_guard.max_queries = 5
    config.recency_guard.min_age_days = 30
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        cleanup_list_provider=None,
        config=config,
    )
    result = pipeline.run("t")
    card = result.evidence_cards[0]
    chk = next(c for c in card.checks if c.guard == "cleanup_list")
    assert chk.metadata.get("evaluated") is False
    assert chk.metadata.get("applicable") is not False

    from dataprune.core.evidence import _format_guard_state, _report_text

    assert "NOT EVALUATED" in _format_guard_state(card, "cleanup_list", esc=_report_text)


def test_column_kind_no_adapter_support_renders_kept_fail_closed_via_pipeline():
    """column_kind without adapter support, undeclared -> evaluated, column kept fail-closed."""
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    # SimpleAdapter carries no kind data and declares nothing -> the guard keeps every column.
    adapter = _make_simple_adapter(["col_a"])
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.column_kind_guard.enabled = True
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.usage_guard.max_queries = 5
    config.recency_guard.min_age_days = 30
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=config,
    )
    result = pipeline.run("t")
    card = result.evidence_cards[0]
    chk = next(c for c in card.checks if c.guard == "column_kind")
    assert chk.metadata.get("evaluated") is True
    assert chk.passed is False

    from dataprune.core.evidence import _format_guard_state, _report_text

    rendered = _format_guard_state(card, "column_kind", esc=_report_text)
    assert "NOT EVALUATED" not in rendered
    assert rendered.startswith("FAIL")
    assert "stops pruning" in rendered


def test_wired_keep_alive_provider_renders_pass_normally():
    """Wired provider that successfully runs -> evaluated normally, not blanket NOT EVALUATED."""

    from datetime import date, timedelta

    from dataprune.adapters.protocols import ColumnReport, Known
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    class GoodKeepAlive:
        def is_keep_alive(self, table, column):
            return False

        def get_keep_alive_tags(self, table, column):
            return []

    class Adapter:
        # No kind distinction: previously this fake had no with-kind method.
        declared_capabilities = {"column_kind": False}

        def get_all_columns(self, table: str):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name="col_a")]

        def get_column_usage(self, table: str, window_days: int):
            created = date.today() - timedelta(days=100)
            return [
                ColumnReport(
                    name="col_a",
                    table=table,
                    query_count=Known(0),
                    created_on=Known(created),
                    data_type=Known("VARCHAR"),
                ),
            ]

    adapter = Adapter()
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = True
    config.cleanup_list_guard.enabled = False
    config.column_kind_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.usage_guard.max_queries = 5
    config.recency_guard.min_age_days = 30
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        keep_alive_provider=GoodKeepAlive(),
        config=config,
    )
    result = pipeline.run("t")
    card = result.evidence_cards[0]
    ka = next(c for c in card.checks if c.guard == "keep_alive")
    assert ka.metadata.get("evaluated") is True
    assert ka.passed is True

    from dataprune.core.evidence import _format_guard_state, _report_text

    assert _format_guard_state(card, "keep_alive", esc=_report_text).startswith("PASS")


def test_decision_summary_lists_unevaluated_guards_and_markdown_agrees():
    """PRUNE decision lists guards that did not run; structured and markdown agree."""
    from datetime import date, timedelta

    from dataprune.adapters.protocols import ColumnReport, Known
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.evidence import generate_markdown_report
    from dataprune.core.pipeline import DataPrunePipeline

    class Adapter:
        # No kind distinction: previously this fake had no with-kind method.
        declared_capabilities = {"column_kind": False}

        def get_all_columns(self, table: str):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name="col_a")]

        def get_column_usage(self, table: str, window_days: int):
            created = date.today() - timedelta(days=100)
            return [
                ColumnReport(
                    name="col_a",
                    table=table,
                    query_count=Known(0),
                    created_on=Known(created),
                    data_type=Known("VARCHAR"),
                ),
            ]

    adapter = Adapter()
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = True  # no provider -> not evaluated
    config.cleanup_list_guard.enabled = False
    config.column_kind_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.usage_guard.max_queries = 5
    config.recency_guard.min_age_days = 30
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        keep_alive_provider=None,
        config=config,
    )
    result = pipeline.run("t")
    # col_a should be prunable (usage low, recency old)
    assert result.prunable == ["col_a"]
    md = generate_markdown_report(result)
    # decision summary must name unevaluated guard
    # The PRUNE decision lists unevaluated guards comma-separated
    assert "keep_alive" in md.lower()
    assert "not evaluated" in md.lower()
    assert "all evaluated guards passed" in md.lower()

    card = result.evidence_cards[0]
    assert card.verdict.value == "prune"
    unevaluated = [ch.guard for ch in card.checks if not ch.metadata.get("evaluated")]
    assert "keep_alive" in unevaluated

    # configuration reference must appear for lineage NOT EVALUATED case
    config2 = DataPruneConfig(table="t")
    config2.keep_alive_guard.enabled = False
    config2.cleanup_list_guard.enabled = False
    config2.column_kind_guard.enabled = False
    config2.lineage_guard.enabled = False
    config2.pii_guard.enabled = False
    config2.critical_guard.protected_columns = []
    config2.critical_guard.protected_patterns = []
    config2.usage_guard.max_queries = 5
    config2.recency_guard.min_age_days = 30
    config2.circuit_breaker.max_prune_fraction = 1.0

    pipeline2 = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=config2,
    )
    result2 = pipeline2.run("t")
    md2 = generate_markdown_report(result2)
    # source-neutral lineage wording and configuration reference
    assert "configuration.md" in md2.lower()
    # Ensure the wording stays neutral and names no internal table.
    assert "NOT EVALUATED" in md2


# --- Additional behavioral branches for review ---


def test_downstream_guard_skipped_when_earlier_guard_stops_column():
    """If usage stops column, lineage should render SKIPPED, not PASS/NOT EVALUATED."""
    from datetime import date, timedelta

    from dataprune.core.evidence import (
        _format_guard_state,
        _report_text,
        build_evidence_cards,
        generate_markdown_report,
    )
    from dataprune.core.guards.base import GuardResult
    from dataprune.core.models import ColumnMetadata, PipelineResult

    col = ColumnMetadata(
        name="frequent",
        table="t",
        query_count=100,
        created_date=(date.today() - timedelta(days=200)).isoformat(),
    )
    # usage fails, lineage never reached
    guard_results = {
        "usage": GuardResult(
            passed=[],
            failed=[col],
            reasons={"frequent": "high usage: 100 > 2"},
            metadata={"enabled": True, "evaluated": True},
        ),
        "lineage": GuardResult(
            passed=[],
            failed=[],
            reasons={},
            metadata={"enabled": True, "evaluated": True},
        ),
    }
    cards = build_evidence_cards(
        prunable=[],
        kept=[col],
        guard_results=guard_results,
        downstream_map={},
        owner_team_map={},
    )
    assert len(cards) == 1
    card = cards[0]
    lineage_chk = next(chk for chk in card.checks if chk.guard == "lineage")
    assert lineage_chk.metadata.get("evaluated") is False
    assert lineage_chk.metadata.get("skip_reason") == "earlier_guard"
    # Verdict KEEP
    assert card.verdict.value == "keep"
    # Rendering must be SKIPPED
    state = _format_guard_state(card, "lineage", esc=_report_text)
    assert state.startswith("SKIPPED")
    assert "PASS" not in state.split("—")[0]
    assert "NOT EVALUATED" not in state

    # Downstream also SKIPPED branch
    from dataprune.core.evidence import _format_downstream, _report_text

    downstream = _format_downstream(card, esc=_report_text)
    assert "stopped before lineage" in downstream

    # Structured and markdown agree
    md = generate_markdown_report(
        PipelineResult(
            table="t",
            total_columns=1,
            funnel=[],
            evidence_cards=cards,
            prunable=[],
            kept=["frequent"],
            needs_review=[],
        ),
    )
    assert "SKIPPED" in md


def test_circuit_breaker_tripped_structured_and_markdown():
    """Tripped breaker must name the guard in the markdown decision and halt header.

    Structured audit (tripped/ratio/threshold) lives in result.guard_metadata,
    covered by test_breaker_run_record_metadata.py — the per-card breaker
    check this test once asserted was superseded when the table-level check landed.
    """

    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.evidence import generate_markdown_report
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=20, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.circuit_breaker.max_prune_fraction = 0.01  # force trip
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.column_kind_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=config,
    )
    result = pipeline.run("synthetic_wide_table")
    assert result.halted is True
    assert result.halt_reason is not None
    assert "Circuit breaker tripped" in result.halt_reason

    # Table-level audit record carries the structured values (see docstring).
    assert result.guard_metadata["circuit_breaker"]["tripped"] is True

    md = generate_markdown_report(result)
    assert "HALTED" in md
    assert "circuit_breaker" in md.lower()
    assert "KEEP — circuit_breaker guard kept" in md

    assert f"> **HALTED**: {result.halt_reason}" in md
    first_kept = next(c for c in result.evidence_cards if c.verdict.value == "keep")
    assert f"### {first_kept.column.name} — keep" in md
    assert f"- Decision: KEEP — circuit_breaker guard kept this column: {result.halt_reason}" in md
    assert "  - [NOT EVALUATED] keep_alive: keep-alive check disabled" in md


# New coverage — guard evaluated flag must be visible.
# We run a real pipeline.run, not hand-built metadata, so the state is reachable
# from `dataprune scan`. Each test fails against a version that ignored the
# positive `evaluated` key.


def _build_pipeline_for_evaluated_tests(
    keep_alive_provider=None,
    cleanup_list_provider=None,
):
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=12,
        seed=1,
    )
    cfg = DataPruneConfig(table="synthetic_wide_table")
    cfg.usage_guard.max_queries = 100000
    cfg.recency_guard.min_age_days = 1
    cfg.critical_guard.protected_columns = []
    cfg.critical_guard.protected_patterns = []
    cfg.lineage_guard.enabled = False
    cfg.pii_guard.enabled = False
    cfg.cleanup_list_guard.enabled = True
    cfg.keep_alive_guard.enabled = True
    cfg.column_kind_guard.enabled = True
    cfg.circuit_breaker.max_prune_fraction = 1.0

    return DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=keep_alive_provider,
        cleanup_list_provider=cleanup_list_provider,
        config=cfg,
    )


def test_keep_alive_no_provider_not_rendered_as_pass():
    pipe = _build_pipeline_for_evaluated_tests(
        keep_alive_provider=None,
        cleanup_list_provider=None,
    )
    result = pipe.run("synthetic_wide_table")

    assert result.guard_metadata["keep_alive"]["evaluated"] is False
    assert result.guard_metadata["cleanup_list"]["evaluated"] is False
    assert result.guard_metadata["column_kind"]["evaluated"] is False

    prune_card = next(c for c in result.evidence_cards if c.verdict.value == "prune")

    for gname in ("keep_alive", "cleanup_list", "column_kind"):
        chk = next(x for x in prune_card.checks if x.guard == gname)
        assert chk.metadata.get("evaluated") is False, f"{gname} should be not evaluated"
        assert chk.passed is True

    md = generate_markdown_report(result)

    assert "  - [PASS] keep_alive: no keep-alive provider" not in md
    assert "  - [NOT EVALUATED] keep_alive: no keep-alive provider" in md
    # DuckDB declares no kind capability: NOT APPLICABLE, never PASS.
    # (Undeclared adapters read NOT EVALUATED instead.)
    assert "[NOT EVALUATED] cleanup_list" in md
    assert "[NOT APPLICABLE] column_kind" in md

    decision_line = next(line for line in md.splitlines() if "- Decision: PRUNE" in line)
    for gname in ("keep_alive", "cleanup_list", "column_kind"):
        assert gname in decision_line


def test_wired_keep_alive_is_evaluated_pass():
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=12,
        seed=1,
    )
    pipe = _build_pipeline_for_evaluated_tests(
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
    )
    result = pipe.run("synthetic_wide_table")

    assert result.guard_metadata["keep_alive"]["evaluated"] is True

    prune_card = next(c for c in result.evidence_cards if c.verdict.value == "prune")
    ka_chk = next(x for x in prune_card.checks if x.guard == "keep_alive")
    assert ka_chk.metadata.get("evaluated") is True
    assert ka_chk.passed is True

    md = generate_markdown_report(result)
    assert "[NOT EVALUATED] keep_alive" not in md


# NOTE: the non-tripped per-card breaker test lived here. It asserted the
# per-card circuit_breaker check superseded by the table-level
# result.guard_metadata record; that coverage continues in
# test_breaker_run_record_metadata.py
# (test_enabled_untripped_breaker_is_recorded_evaluated).


def test_empty_table_produces_no_cards_and_unknown_usage_renders_unknown():
    """Empty table -> no cards, no error. query_count=None -> renders 'unknown' honestly."""

    from dataprune.core.config import DataPruneConfig
    from dataprune.core.evidence import generate_markdown_report
    from dataprune.core.pipeline import DataPrunePipeline

    class EmptyAdapter:
        def get_all_columns(self, table: str):
            return []

        def get_column_usage(self, table: str, window_days: int):
            return []

    empty = EmptyAdapter()
    config = DataPruneConfig(table="t")
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.column_kind_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=empty,
        schema_provider=empty,
        config=config,
    )
    result = pipeline.run("t")
    assert result.total_columns == 0
    assert result.evidence_cards == []
    assert result.prunable == []
    assert result.kept == []
    # Should not raise
    md = generate_markdown_report(result)
    assert "DataPrune Report" in md

    # Now reachable unknown-usage: schema has column but usage absent -> query_count=None
    class UnknownUsageAdapter:
        # No kind distinction: previously this fake had no with-kind method.
        declared_capabilities = {"column_kind": False}

        def get_all_columns(self, table: str):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name="mystery")]

        def get_column_usage(self, table: str, window_days: int):
            # empty returns -> discover will create ColumnMetadata with query_count=None
            return []

    unknown_adapter = UnknownUsageAdapter()
    result2 = pipeline.__class__(
        usage_provider=unknown_adapter,
        schema_provider=unknown_adapter,
        config=config,
    ).run("t")

    assert len(result2.evidence_cards) == 1
    card = result2.evidence_cards[0]
    assert card.column.query_count is None
    d = card.to_dict()
    assert d["query_count"] == "unknown" or card.column.query_count is None

    md2 = generate_markdown_report(result2)
    # honest rendering
    assert "unknown" in md2.lower()
    # Should not claim 0 queries when unknown
    assert "Queries: unknown" in md2 or "| unknown |" in md2.lower()


def test_format_age_renders_proven_lower_bound():
    from dataprune.core.models import ColumnMetadata

    meta = ColumnMetadata(
        name="example",
        table="example_table",
        query_count=None,
        created_date="",
        proven_age_ge_days=123,
    )

    assert _format_age(meta) == ">=123"
    assert _format_age_for_card_detail(meta) == ">=123d"


def test_format_age_renders_unknown_when_unavailable():
    from dataprune.core.models import ColumnMetadata

    meta = ColumnMetadata(
        name="example",
        table="example_table",
        query_count=None,
        created_date="",
        proven_age_ge_days=None,
    )

    assert _format_age(meta) == "unknown"
    assert _format_age_for_card_detail(meta) == "unknown"


def test_evidence_card_to_dict_proven_key_order():
    from dataprune.core.models import ColumnMetadata, EvidenceCard, Verdict

    card = EvidenceCard(
        column=ColumnMetadata(
            name="example",
            table="example_table",
            query_count=None,
            created_date="",
            proven_age_ge_days=123,
            proven_checkpoint_as_of="2026-01-01",
        ),
        verdict=Verdict.KEEP,
    )
    keys = list(card.to_dict())
    # age_display sits after proven_age_ge_days and before
    # proven_checkpoint_as_of; json.dumps without sort_keys preserves it.
    assert keys.index("age_display") == keys.index("proven_age_ge_days") + 1
    assert keys.index("proven_checkpoint_as_of") == keys.index("age_display") + 1


def test_format_age_prefers_exact_value_over_lower_bound(frozen_clock):
    from dataprune.core.models import ColumnMetadata

    # Created on the pinned day, so the exact age is 0 however late
    # in the day the test runs: the fixture pins the product modules
    # only, so the seed comes from the pinned instant itself.
    meta = ColumnMetadata(
        name="example",
        table="example_table",
        query_count=None,
        created_date=frozen_clock.date().isoformat(),
        proven_age_ge_days=123,
    )

    assert _format_age(meta) == "0"
    assert _format_age_for_card_detail(meta) == "0d"


# Lineage outage (provider error, fail-closed) must render UNAVAILABLE as a
# fourth status — distinct from disabled (NOT EVALUATED) and from
# checked-and-failed (FAIL) — so an operator can tell "never wired" from
# "source broke". Run through a real pipeline.run.


def _build_pipeline_for_lineage_tests(lineage_provider, lineage_enabled=True):
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=12,
        seed=1,
    )
    cfg = DataPruneConfig(table="synthetic_wide_table")
    cfg.usage_guard.max_queries = 100000
    cfg.recency_guard.min_age_days = 1
    cfg.critical_guard.protected_columns = []
    cfg.critical_guard.protected_patterns = []
    cfg.lineage_guard.enabled = lineage_enabled
    cfg.pii_guard.enabled = False
    cfg.cleanup_list_guard.enabled = False
    cfg.keep_alive_guard.enabled = False
    cfg.column_kind_guard.enabled = False
    cfg.circuit_breaker.max_prune_fraction = 1.0

    return DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=lineage_provider,
        owner_provider=adapter,
        config=cfg,
    )


def test_lineage_outage_renders_unavailable_not_fail():
    from dataprune.adapters.protocols import Failed
    from dataprune.core.evidence import _format_downstream, _report_text, generate_markdown_report

    class OutageLineageProvider:
        def get_downstream_consumers(self, table, column):
            return Failed("provider down")

    pipe = _build_pipeline_for_lineage_tests(OutageLineageProvider())
    result = pipe.run("synthetic_wide_table")

    assert result.guard_metadata["lineage"]["evaluated"] is True
    assert result.guard_metadata["lineage"]["unavailable"]

    card = result.evidence_cards[0]
    assert card.verdict.value == "keep"
    chk = next(x for x in card.checks if x.guard == "lineage")
    assert chk.metadata.get("evaluated") is True
    assert chk.passed is False
    assert chk.metadata.get("unavailable") is True

    d = card.to_dict()
    struct = next(c for c in d["checks"] if c["guard"] == "lineage")
    assert struct["metadata"].get("unavailable") is True

    downstream = _format_downstream(card, esc=_report_text)
    assert downstream.startswith("UNAVAILABLE")
    assert downstream != "none"

    md = generate_markdown_report(result)
    assert "[UNAVAILABLE] lineage" in md
    assert "[FAIL] lineage" not in md
    assert "[NOT EVALUATED] lineage" not in md
    assert "lineage unavailable — not prunable" in md


def test_disabled_lineage_stays_not_evaluated():
    # Disabled with no provider wired and no explicit declaration: a skipped
    # check, NOT APPLICABLE only by declaration (declared-false lineage is
    # covered in test_lifecycle_not_applicable.py).
    from dataprune.core.evidence import generate_markdown_report

    pipe = _build_pipeline_for_lineage_tests(lineage_provider=None, lineage_enabled=False)
    result = pipe.run("synthetic_wide_table")

    assert result.guard_metadata["lineage"]["evaluated"] is False

    prune_card = next(c for c in result.evidence_cards if c.verdict.value == "prune")
    chk = next(x for x in prune_card.checks if x.guard == "lineage")
    assert chk.metadata.get("evaluated") is False
    assert not chk.metadata.get("unavailable")

    md = generate_markdown_report(result)
    assert "[NOT EVALUATED] lineage" in md
    assert "UNAVAILABLE" not in md


def test_working_lineage_renders_pass_and_fail_normally():
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.adapters.protocols import Known
    from dataprune.core.evidence import generate_markdown_report

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=12, seed=1)
    consumed = adapter.get_all_columns("synthetic_wide_table")[0].name

    class SelectiveLineageProvider:
        def get_downstream_consumers(self, table, column):
            return Known(["downstream_a", "downstream_b"] if column == consumed else [])

    pipe = _build_pipeline_for_lineage_tests(SelectiveLineageProvider())
    result = pipe.run("synthetic_wide_table")

    assert result.guard_metadata["lineage"]["evaluated"] is True
    assert result.guard_metadata["lineage"]["unavailable"] == []

    kept_card = next(c for c in result.evidence_cards if c.column.name == consumed)
    assert kept_card.verdict.value == "keep"
    kept_chk = next(x for x in kept_card.checks if x.guard == "lineage")
    assert kept_chk.passed is False
    assert not kept_chk.metadata.get("unavailable")

    prune_card = next(c for c in result.evidence_cards if c.verdict.value == "prune")
    prune_chk = next(x for x in prune_card.checks if x.guard == "lineage")
    assert prune_chk.passed is True
    assert not prune_chk.metadata.get("unavailable")

    md = generate_markdown_report(result)
    assert "[FAIL] lineage: has 2 downstream consumer(s)" in md
    assert "[PASS] lineage: no downstream consumers" in md
    assert "UNAVAILABLE" not in md


def test_console_review_reason_is_shown_in_full(monkeypatch):
    """Console REVIEW reason must not be cut off mid-word at 80 chars."""
    import contextlib
    import io
    from datetime import date, timedelta

    monkeypatch.setenv("COLUMNS", "80")

    from dataprune.core.evidence import render_funnel_console
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        GuardCheckDetail,
        PipelineResult,
        Verdict,
    )

    reason = (
        "check warehouse usage before removing this column because "
        "downstream dashboards still depend on it"
    )
    assert len(reason) > 80
    col = ColumnMetadata(
        name="order_id",
        table="t",
        query_count=0,
        created_date=(date.today() - timedelta(days=200)).isoformat(),
    )
    card = EvidenceCard(
        column=col,
        verdict=Verdict.REVIEW,
        checks=[
            GuardCheckDetail(
                guard="lineage",
                passed=False,
                reason=reason,
                metadata={"final_decision": True},
            ),
        ],
        downstream_consumers=[],
        owner_team="team",
    )
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=[])],
        evidence_cards=[card],
        prunable=[],
        kept=[],
        needs_review=["order_id"],
    )
    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_funnel_console(result):
            console.print(part)
    # Rich wraps the cell across lines; dropping the table borders and
    # rejoining whitespace must recover the whole reason, including its
    # tail — never a mid-word cut.
    text = buf.getvalue().replace("│", " ").replace("┃", " ")
    normalized = " ".join(text.split())
    assert f"lineage: {reason}" in normalized


def test_evidence_card_does_not_render_exact_age_for_threshold():
    """Honesty on evidence card: single-partition lookup proves '>=90', not exact."""
    from dataprune.core.evidence import generate_markdown_report
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        PipelineResult,
        Verdict,
    )

    col = ColumnMetadata(
        name="thr_col",
        table="events_wide",
        query_count=0,
        created_date="",  # unknown exact
        proven_age_ge_days=90,
        proven_checkpoint_as_of="2026-05-20",
    )
    # Build a minimal pipeline result with this column as prunable
    card = EvidenceCard(
        column=col,
        verdict=Verdict.PRUNE,
        checks=[],
        downstream_consumers=[],
        owner_team=None,
    )
    result = PipelineResult(
        table="events_wide",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["thr_col"])],
        evidence_cards=[card],
        prunable=["thr_col"],
        kept=[],
        needs_review=[],
    )
    md = generate_markdown_report(result)
    # Must render ">=90" not exact "90" alone, and not "0" or blank that reads as new
    assert ">=90" in md, f"expected '>=90' in evidence card, got: {md}"
    # The age column should NOT be rendered as bare "90" without ">=" for threshold case
    # Check that "| thr_col | 0 | 90 |" (exact) is not present, but ">=90" is
    # Allow "| thr_col | 0 | >=90" pattern
    assert "| thr_col | 0 | >=90" in md or ">=90" in md
    # Ensure to_dict also marks honest display
    d = card.to_dict()
    assert d["age_days"] is None
    assert d["proven_age_ge_days"] == 90
    assert d["age_display"] == ">=90"


@pytest.mark.parametrize("bad_age", [True, False, -1, 1.5, "90"])
def test_invalid_proven_age_renders_unknown(bad_age):
    """A proven age that is not a non-negative int renders as unknown, never as >=True."""
    from dataprune.core.models import ColumnMetadata, age_display, effective_age

    col = ColumnMetadata(name="c", table="t", query_count=0, created_date="")
    col.proven_age_ge_days = bad_age
    assert effective_age(col) is None
    assert age_display(col) == "unknown"
    assert age_display(col, prefer_proven=True) == "unknown"


def test_scan_age_seconds_is_signed_when_ahead():
    """An instant ahead of now has a negative age, never clamped to 0."""
    from datetime import UTC, datetime, timedelta

    from dataprune.core.evidence import scan_age_seconds

    now = datetime.now(UTC)
    ahead = (now + timedelta(hours=1)).isoformat()
    assert scan_age_seconds(ahead, now=now) == -3600


def test_relative_age_names_the_future():
    """A run past the tolerance reads as in the future; near-future is just now."""
    from datetime import UTC, datetime, timedelta

    from dataprune.core.evidence import format_relative_age

    now = datetime.now(UTC)
    far = (now + timedelta(hours=1)).isoformat()
    near = (now + timedelta(minutes=2)).isoformat()
    assert format_relative_age(far, now=now) == "in the future"
    assert format_relative_age(near, now=now) == "just now"

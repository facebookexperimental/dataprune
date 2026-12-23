# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Funnel label fix: when guard evaluated=False, stage name must be _not_evaluated not _passed.

A disabled guard must not label its stage <guard>_passed.
A scan with lineage disabled must report lineage_not_evaluated
while its warning says NOT EVALUATED.

Fix: when guard reports evaluated=False, name stage <guard>_not_evaluated.

Constraints:
- Counts must not change, only label (DuckDB frozen 500 -> 179/314/7;
  the sample config enables lineage/cleanup_list)
- Guard warnings and evidence cards unchanged (already correct)
"""

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline


def test_lineage_disabled_produces_not_evaluated_not_passed():
    """Scan with lineage disabled produces lineage_not_evaluated and no lineage_passed."""
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=20, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.lineage_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    # keep other guards enabled where possible to isolate lineage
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
    funnel_names = [s.name for s in result.funnel]
    assert "lineage_not_evaluated" in funnel_names, (
        f"expected lineage_not_evaluated, got {funnel_names}"
    )
    assert "lineage_passed" not in funnel_names, (
        f"lineage_passed should not exist when disabled, got {funnel_names}"
    )
    # Ensure warning still present and says NOT EVALUATED
    assert "lineage" in result.warnings
    assert "NOT EVALUATED" in result.warnings["lineage"]
    # Evidence cards for prunable columns still say NOT EVALUATED (kept may say blocked)
    prunable_cards = [c for c in result.evidence_cards if c.column.name in result.prunable]
    assert len(prunable_cards) > 0
    for card in prunable_cards:
        chk = next(chk for chk in card.checks if chk.guard == "lineage")
        assert "NOT EVALUATED" in chk.reason, (
            f"prunable {card.column.name} should be NOT EVALUATED, got {chk.reason}"
        )


def test_guard_enabled_and_evaluating_normally_still_passed():
    """A scan with a guard enabled and evaluating normally still produces <guard>_passed."""
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=20, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    # Enable lineage with provider present — it will evaluate True (no downstream for these)
    config.lineage_guard.enabled = True
    config.keep_alive_guard.enabled = True
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.pii_guard.enabled = False
    config.cleanup_list_guard.enabled = False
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
    funnel_names = [s.name for s in result.funnel]

    # keep_alive has provider and enabled, so evaluated True -> _passed
    assert "keep_alive_passed" in funnel_names
    assert "keep_alive_not_evaluated" not in funnel_names

    # usage always evaluated
    assert "usage_passed" in funnel_names

    # recency always evaluated
    assert "recency_passed" in funnel_names

    # lineage enabled with provider -> evaluated True -> _passed
    assert "lineage_passed" in funnel_names
    assert "lineage_not_evaluated" not in funnel_names

    # critical always evaluated
    assert "critical_passed" in funnel_names


def test_duckdb_funnel_counts_unchanged():
    """DuckDB funnel counts unchanged after label fix: 500 -> 179/314/7."""
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "dataprune.yml.example"
    config = DataPruneConfig.from_yaml(example)
    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=500, seed=42)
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
    assert result.funnel[0].count == 500
    assert len(result.prunable) == 179, f"expected 179 prunable, got {len(result.prunable)}"
    assert len(result.kept) == 314, f"expected 314 kept, got {len(result.kept)}"
    assert len(result.needs_review) == 7, f"expected 7 review, got {len(result.needs_review)}"

    # Additionally verify stage labels and counts: cleanup_list evaluates
    # (488), column_kind has no kind capability on DuckDB so it is
    # _not_applicable (488), and lineage evaluates and filters the 27
    # downstream columns (215 in, 188 out).
    stage_dict = {s.name: s.count for s in result.funnel}
    assert stage_dict.get("cleanup_list_passed") == 488
    assert stage_dict.get("column_kind_not_applicable") == 488
    assert stage_dict.get("lineage_passed") == 188

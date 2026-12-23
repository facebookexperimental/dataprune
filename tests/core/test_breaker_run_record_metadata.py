# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Circuit-breaker state in run-record audit metadata.

The breaker runs outside ``guard_results`` (``CircuitBreakerGuard.should_halt``
in ``pipeline.validate``, not the guard loop). The pipeline records the
breaker in ``guard_metadata`` at the ``should_halt`` site, and the run
record classifies it through the guard-metadata path: disabled in config
records not applicable, enabled but unevaluated records not evaluated,
and evaluated records neither.
"""

from __future__ import annotations

import dataclasses
from datetime import date

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RunRecord


class _Schema:
    def __init__(self, columns):
        self._columns = columns

    def get_all_columns(self, table: str):
        # Native kinds so columns reach the breaker; this test is
        # about the breaker, not kind.
        return [SchemaColumn(name=c, kind=Known("native")) for c in self._columns]


class _Usage:
    """Nine heavily-used columns plus one never-queried candidate."""

    def get_column_usage(self, table: str, window_days: int):
        cols = [
            ColumnReport(
                name=f"aaa_col_{i:02d}",
                table=table,
                query_count=Known(100),
                created_on=Known(date(2020, 1, 1)),
            )
            for i in range(9)
        ]
        cols.append(
            ColumnReport(
                name="aaa_candidate",
                table=table,
                query_count=Known(0),
                created_on=Known(date(2020, 1, 1)),
            ),
        )
        return cols


def _run_with_breaker(breaker_cfg: dict) -> tuple:
    config = DataPruneConfig.model_validate({"circuit_breaker": breaker_cfg})
    pipe = DataPrunePipeline(
        usage_provider=_Usage(),
        schema_provider=_Schema([f"aaa_col_{i:02d}" for i in range(9)] + ["aaa_candidate"]),
        config=config,
    )
    result = pipe.run("t")
    record = RunRecord.from_result(result, run_id="r", adapter="duckdb")
    return result, record


def test_disabled_breaker_is_recorded_not_applicable():
    """Disabled breaker ⇒ not applicable, so emit proceeds with a warning."""
    result, record = _run_with_breaker({"enabled": False})
    meta = result.guard_metadata["circuit_breaker"]
    assert meta["enabled"] is False
    assert meta["evaluated"] is False
    assert "circuit_breaker" in record.not_applicable
    assert "circuit_breaker" not in record.not_evaluated


def test_breaker_meta_without_enabled_key_is_recorded_unevaluated():
    """Breaker meta without an enabled key (older records) refuses."""
    result, _ = _run_with_breaker({"enabled": True})
    metadata = {
        **result.guard_metadata,
        "circuit_breaker": {
            "evaluated": False,
            "tripped": False,
            "prunable_count": 1,
            "total_columns": 10,
            "threshold": 0.2,
        },
    }
    record = RunRecord.from_result(
        dataclasses.replace(result, guard_metadata=metadata),
        run_id="r",
        adapter="duckdb",
    )
    assert "circuit_breaker" in record.not_evaluated
    assert "circuit_breaker" not in record.not_applicable


def test_enabled_unevaluated_breaker_is_recorded_unevaluated():
    """Enabled breaker that did not evaluate ⇒ not_evaluated, so emit refuses."""
    result, _ = _run_with_breaker({"enabled": True})
    metadata = {
        **result.guard_metadata,
        "circuit_breaker": {
            "enabled": True,
            "evaluated": False,
            "tripped": False,
            "prunable_count": 1,
            "total_columns": 10,
            "threshold": 0.2,
        },
    }
    record = RunRecord.from_result(
        dataclasses.replace(result, guard_metadata=metadata),
        run_id="r",
        adapter="duckdb",
    )
    assert "circuit_breaker" in record.not_evaluated
    assert "circuit_breaker" not in record.not_applicable


def test_enabled_untripped_breaker_is_recorded_evaluated():
    """Enabled breaker that does not trip ⇒ evaluated, absent from not_evaluated.

    One prunable column out of ten is a 10% ratio under the 0.2 default.
    """
    result, record = _run_with_breaker({"enabled": True})
    meta = result.guard_metadata["circuit_breaker"]
    assert meta["enabled"] is True
    assert meta["evaluated"] is True
    assert meta["tripped"] is False
    assert result.halted is False
    assert "circuit_breaker" not in record.not_evaluated


def test_tripped_breaker_is_recorded_evaluated_and_tripped():
    """A 0.0 threshold trips on any prunable column — still evaluated, not missing."""
    result, record = _run_with_breaker(
        {"enabled": True, "max_prune_fraction": 0.0},
    )
    meta = result.guard_metadata["circuit_breaker"]
    assert meta["enabled"] is True
    assert meta["evaluated"] is True
    assert meta["tripped"] is True
    assert result.halted is True
    assert "circuit_breaker" not in record.not_evaluated

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pipeline: optional provider hooks probed by name.

A provider may expose a usage ds, a recency checkpoint with max_ds,
and a cleanup-list path. The pipeline reads them when
present and treats their absence as unknown — no adapter is required
to implement them.
"""

from __future__ import annotations

from datetime import date

import pytest
from toy_adapter import ToyAdapter

from dataprune.adapters.protocols import (
    ColumnAge,
    Known,
    RecencyCheckpoint,
    SourceValue,
)
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline


def _config():
    config = DataPruneConfig(table="toy_table")
    config.circuit_breaker.max_prune_fraction = 1.0
    # The cleanup guard is off by default; the hook tests need it on.
    config.cleanup_list_guard.enabled = True
    return config


def _run(provider):
    pipeline = DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        lineage_provider=provider,
        owner_provider=provider,
        keep_alive_provider=KeepAliveView(provider, "duckdb"),
        cleanup_list_provider=provider,
        config=_config(),
    )
    return pipeline.run("toy_table")


class _ToyWithUsageDs(ToyAdapter):
    def usage_as_of(self, table: str) -> SourceValue[date]:
        return Known(date(2026, 8, 20))


def test_usage_provider_usage_as_of_reaches_usage_guard():
    result = _run(_ToyWithUsageDs(table_name="toy_table"))
    assert result.guard_metadata["usage"]["usage_as_of"] == "2026-08-20"


@pytest.mark.parametrize("value", [123, "  "])
def test_non_string_or_blank_usage_as_of_reads_as_unknown(value):
    """A malformed usage date is unknown; no attribute stands in for the method."""

    class _Malformed(ToyAdapter):
        last_usage_ds = "2026-08-20"

        def usage_as_of(self, table: str):
            return Known(value)

    result = _run(_Malformed(table_name="toy_table"))
    assert "usage_ds" not in result.guard_metadata["usage"]


def test_raising_usage_as_of_reads_as_unknown():
    """A failing usage-date lookup is unknown, never a failed scan."""

    class _Raising(ToyAdapter):
        last_usage_ds = "2026-08-20"

        def usage_as_of(self, table: str) -> SourceValue[date]:
            raise RuntimeError("usage date store down")

    result = _run(_Raising(table_name="toy_table"))
    assert "usage_ds" not in result.guard_metadata["usage"]


class _ToyWithCheckpoint(ToyAdapter):
    def get_recency_checkpoint_columns(self, table: str, min_age_days: int):
        return RecencyCheckpoint(
            columns=Known({"old_unused": Known(ColumnAge(True))}),
            checkpoint_as_of=Known(date(2026, 8, 20)),
            max_as_of=Known(date(2026, 8, 21)),
        )


def test_checkpoint_max_ds_falls_back_to_usage_ds_and_proves_column():
    result = _run(_ToyWithCheckpoint(table_name="toy_table"))
    assert result.guard_metadata["usage"]["usage_as_of"] == "2026-08-21"
    assert result.guard_metadata["recency"]["max_as_of"] == "2026-08-21"
    card = next(c for c in result.evidence_cards if c.column.name == "old_unused")
    assert card.column.proven_checkpoint_as_of == "2026-08-20"
    assert card.column.proven_age_ge_days == 90


class _ToyWithCleanupPath(ToyAdapter):
    cleanup_list_path = "custom/cleanup"


def test_cleanup_provider_path_reaches_the_run_record():
    provider = _ToyWithCleanupPath(table_name="toy_table")
    pipeline = DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        lineage_provider=provider,
        owner_provider=provider,
        keep_alive_provider=KeepAliveView(provider, "duckdb"),
        cleanup_list_provider=provider,
        config=_config(),
    )
    result = pipeline.run("toy_table")
    record = pipeline.build_run_record(result)
    assert record.cleanup_list_path == "custom/cleanup"

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for fail-silent fixes in pipeline run/validate.

These were invisible to existing suite: narrowing to specific exception types
changes behaviour — unexpected exception now propagates instead of being
logged and swallowed.

- Site 1: crash-path tracking must not mask original exception even if tracking
  store raises TypeError (not in narrowed OSError,ValueError).
- Site 2: owner warning collection must never fail pipeline even if the
  provider raises KeyError from get_owner_warnings.
"""

from __future__ import annotations

from datetime import date

import pytest

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import ColumnReport, Known, Unknown
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RunRecord


class _ExplodingAdapter(DuckDBAdapter):
    """Explodes in the schema provider: a usage-provider failure no longer fails the table."""

    def get_all_columns(self, table):
        raise RuntimeError("ORIGINAL PIPELINE FAILURE")


class _TypeErrorRunRecorder:
    def record(self, rec: RunRecord) -> None:
        raise TypeError("tracking store bug")


def test_crash_path_tracking_preserves_original_when_store_raises_typeerror():
    """Site 1: pipeline.py:651 must surface original RuntimeError even if store raises TypeError."""
    pipe = DataPrunePipeline(
        usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
        schema_provider=_ExplodingAdapter(table_name="synthetic_wide_table"),
        run_store=_TypeErrorRunRecorder(),
        config=DataPruneConfig(),
    )
    with pytest.raises(RuntimeError) as excinfo:
        pipe.run("synthetic_wide_table")
    # Must be original failure, not tracking store bug
    assert "ORIGINAL PIPELINE FAILURE" in str(excinfo.value)
    assert "tracking store bug" not in str(excinfo.value)


class _KeyErrorOnLoadProvider:
    """owner provider whose get_owner_warnings raises KeyError during warning collection."""

    def get_owner_warnings(self):
        raise KeyError("client get_owner_warnings raises KeyError")

    def get_column_usage(self, table, window_days):
        # Minimal usage to let pipeline proceed
        return [
            ColumnReport(
                name="col_a",
                table=table,
                query_count=Known(0),
                created_on=Known(date(2024, 1, 1)),
                data_type=Known("VARCHAR"),
            ),
        ]

    def get_all_columns(self, table):
        from dataprune.adapters.protocols import SchemaColumn

        return [SchemaColumn(name="col_a")]

    def get_downstream_consumers(self, table, column):
        return Known([])

    def resolve_owner(self, table, column):
        return Unknown("no team reported for this column")

    def get_table_owner(self, table):
        return None

    def is_keep_alive(self, table, column):
        return Known(False)

    def get_keep_alive_tags(self, table, column):
        return Known([])

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_cleanup_list_version(self, table, column):
        return Unknown("no cleanup list version reported")


def test_owner_warning_collection_keyerror_does_not_abort_scan():
    """Site 2: pipeline.py:502 must not abort scan when warning collection raises KeyError."""
    cfg = DataPruneConfig(table="t1")
    # Use provider that will raise KeyError during warning collection
    provider = _KeyErrorOnLoadProvider()
    pipe = DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        owner_provider=provider,
        config=cfg,
    )
    # Should complete with warnings, not raise KeyError
    result = pipe.discover("t1")
    # If warning collection aborts, discover would raise KeyError; we want it to succeed
    assert result is not None
    # Also full run should succeed (not abort)
    res = pipe.run("t1")
    assert res.table == "t1"

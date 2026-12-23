# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression: failed tag lookup recorded as fully evaluated.

Measured on one column, one provider:
  is_keep_alive raises        -> evaluated_per_column {"c1": False}, errors ["c1"]
  get_keep_alive_tags raises  -> evaluated_per_column {"c1": True},  errors ["c1"]
Second is defect: same record says evaluated and errored.

Also assert RunRecord.not_evaluated.
"""

from guard_contexts import make_guard_context
from helpers import make_column

from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.models import ColumnMetadata, FunnelStage, PipelineResult
from dataprune.core.runs import RunRecord


def _col(name: str) -> ColumnMetadata:
    return make_column(name, created_date="2020-01-01")


def test_is_keep_alive_failure_marks_not_evaluated():
    class Provider:
        def is_keep_alive(self, table, column):
            raise RuntimeError("primary down")

        def get_keep_alive_tags(self, table, column):
            return []

    guard = KeepAliveGuard()
    result = guard.run(
        [_col("c1")],
        KeepAliveGuardConfig(),
        make_guard_context(keep_alive_provider=Provider()),
    )

    assert result.metadata["evaluated_per_column"] == {"c1": False}
    assert "c1" in result.metadata["provider_errors"]
    assert result.metadata["evaluated"] is False


def test_get_keep_alive_tags_failure_marks_not_evaluated():
    class Provider:
        def is_keep_alive(self, table, column):
            return True

        def get_keep_alive_tags(self, table, column):
            raise RuntimeError("tags down")

    guard = KeepAliveGuard()
    result = guard.run(
        [_col("c1")],
        KeepAliveGuardConfig(),
        make_guard_context(keep_alive_provider=Provider()),
    )

    # Defect on c6f436a: was True, should be False
    assert result.metadata["evaluated_per_column"] == {"c1": False}, (
        "secondary failure should be not evaluated"
    )
    assert "c1" in result.metadata["provider_errors"]
    assert result.metadata["evaluated"] is False

    # Also assert what reaches RunRecord
    pipeline_result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["c1"])],
        prunable=[],
        kept=["c1"],
        guard_metadata={"keep_alive": result.metadata},
    )
    record = RunRecord.from_result(
        pipeline_result,
        run_id="r",
        adapter="duckdb",
        recorded_at="2026-08-26T00:00:00+00:00",
    )
    assert record.evaluated_per_column["keep_alive"]["c1"] is False
    assert "keep_alive" in record.not_evaluated


def test_get_lock_state_failure_reads_as_degraded_with_warning():
    class Provider:
        def is_keep_alive(self, table, column):
            return False

        def get_keep_alive_tags(self, table, column):
            return []

        def get_lock_state(self):
            raise RuntimeError("lock probe down")

    result = KeepAliveGuard().run(
        [_col("c1")],
        KeepAliveGuardConfig(),
        make_guard_context(keep_alive_provider=Provider()),
    )

    # The lock probe is report-level: the failure degrades the lock and
    # is recorded in the warning, without invalidating the tag reads.
    assert result.metadata["lock_degraded"] is True
    assert "get_lock_state failed: lock probe down" in result.metadata["warning"]
    assert result.metadata["evaluated_per_column"] == {"c1": True}
    assert [c.name for c in result.passed] == ["c1"]


def test_get_lock_state_malformed_reads_as_degraded_with_warning():
    class Provider:
        def is_keep_alive(self, table, column):
            return False

        def get_keep_alive_tags(self, table, column):
            return []

        def get_lock_state(self):
            return None

    result = KeepAliveGuard().run(
        [_col("c1")],
        KeepAliveGuardConfig(),
        make_guard_context(keep_alive_provider=Provider()),
    )

    assert result.metadata["lock_degraded"] is True
    assert "expected tuple[bool, str | None]" in result.metadata["warning"]
    assert result.metadata["evaluated_per_column"] == {"c1": True}
    assert [c.name for c in result.passed] == ["c1"]


def test_get_lock_state_well_formed_unlocked_reports_no_warning():
    """A well-formed unlocked state reports no degradation and no warning."""

    class Provider:
        def is_keep_alive(self, table, column):
            return False

        def get_keep_alive_tags(self, table, column):
            return []

        def get_lock_state(self):
            return (False, None)

    result = KeepAliveGuard().run(
        [_col("c1")],
        KeepAliveGuardConfig(),
        make_guard_context(keep_alive_provider=Provider()),
    )
    assert result.metadata["lock_degraded"] is False
    assert "lock" not in result.metadata.get("warning", "")
    assert result.metadata["evaluated_per_column"] == {"c1": True}


def test_get_lock_state_well_formed_degraded_carries_reason():
    """A well-formed degraded state carries the provider's reason."""

    class Provider:
        def is_keep_alive(self, table, column):
            return False

        def get_keep_alive_tags(self, table, column):
            return []

        def get_lock_state(self):
            return (True, "soup on aisle five")

    result = KeepAliveGuard().run(
        [_col("c1")],
        KeepAliveGuardConfig(),
        make_guard_context(keep_alive_provider=Provider()),
    )
    assert result.metadata["lock_degraded"] is True
    assert "soup on aisle five" in result.metadata["warning"]

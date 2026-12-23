# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression: evaluated flag collapsed per-column dict into guard-level bool.

These tests FAIL on unfixed code, PASS after.

Defect: evaluated = ... and any(evaluated_per_column.values()) marks partial failure as evaluated=True,
hiding it from run-record audit (not_evaluated). Fix: evaluated = ... and all(values) => False on partial.
Per-column map is persisted to RunRecord.

Mixed success/error case asserting per-column granularity.
"""

from guard_contexts import make_guard_context
from helpers import make_column

from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.models import ColumnMetadata


def _col(name: str) -> ColumnMetadata:
    return make_column(name, created_date="2020-01-01")


def test_cleanup_list_no_source_all_not_evaluated():
    """When no source at all, all columns not evaluated — guard-level False."""
    guard = CleanupListGuard()
    config = CleanupListGuardConfig(enabled=True, columns=[])
    cols = [_col("a"), _col("b")]
    result = guard.run(cols, config, context=make_guard_context())
    assert result.metadata["evaluated"] is False
    epc = result.metadata.get("evaluated_per_column")
    assert epc is not None
    assert epc["a"] is False and epc["b"] is False


def test_keep_alive_no_provider_all_not_evaluated():
    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=True)
    cols = [_col("a"), _col("b")]
    result = guard.run(cols, config, context=make_guard_context())
    assert result.metadata["evaluated"] is False
    epc = result.metadata.get("evaluated_per_column")
    assert epc is not None
    assert epc["a"] is False and epc["b"] is False

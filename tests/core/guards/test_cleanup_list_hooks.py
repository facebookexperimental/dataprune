# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list guard: optional provider hooks and uncovered tables.

A provider may report per-table coverage (covers_table) and a custom
coverage warning (coverage_warning). When one table is covered
and another is not, the uncovered column reads not applicable and the
custom warning surfaces, while the covered column is still checked.
"""

from __future__ import annotations

import pytest
from guard_contexts import make_guard_context
from helpers import make_column
from toy_adapter import ToyAdapter

from dataprune.adapters.protocols import Known, SourceValue
from dataprune.core.adapter_values import CleanupView
from dataprune.core.guards.cleanup_list import (
    CleanupListGuard,
    CleanupListGuardConfig,
)


class _HookedToyAdapter(ToyAdapter):
    """Toy adapter exposing the optional cleanup hooks."""

    def covers_table(self, table: str) -> SourceValue[bool]:
        return Known(table == "covered_table")

    def coverage_warning(self, table: str) -> str:
        return "toy coverage note"


def test_uncovered_table_uses_provider_warning_and_marks_not_applicable():
    provider = _HookedToyAdapter(table_name="t")
    covered = make_column("covered_col", table="covered_table", age_days=400)
    uncovered = make_column("uncovered_col", table="uncovered_table", age_days=400)
    result = CleanupListGuard().run(
        [covered, uncovered],
        CleanupListGuardConfig(enabled=True, columns=[]),
        context=make_guard_context(cleanup_list_provider=CleanupView(provider)),
    )
    assert [c.name for c in result.passed] == ["covered_col", "uncovered_col"]
    assert result.failed == []
    assert result.metadata["warning"] == "toy coverage note"
    assert result.metadata["evaluated"] is False
    assert result.metadata["evaluated_per_column"]["uncovered_col"] is False
    assert result.metadata["evaluated_per_column"]["covered_col"] is True
    assert result.reasons["uncovered_col"] == (
        "cleanup list check not applicable for uncovered_table (no cleanup entries)"
    )


@pytest.mark.parametrize("value", [None, 0, "", [], {}])
def test_non_bool_covers_table_is_provider_failure_not_uncovered(value):
    """Only an explicit bool is a coverage decision: a non-bool value is a failure, never NOT APPLICABLE."""

    class _NonBoolCoverage(_HookedToyAdapter):
        def covers_table(self, table: str):
            return Known(value)

        def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
            return Known(True)

    provider = _NonBoolCoverage(table_name="t")
    col = make_column("col_a", table="t", age_days=400)
    result = CleanupListGuard().run(
        [col],
        CleanupListGuardConfig(enabled=True, columns=[]),
        context=make_guard_context(cleanup_list_provider=CleanupView(provider)),
    )
    # Membership True withholds the column; the coverage failure is recorded,
    # and the table is never treated as uncovered (NOT APPLICABLE).
    assert [c.name for c in result.failed] == ["col_a"]
    assert result.passed == []
    assert (
        f"covers_table failed: returned {type(value).__name__}, expected bool"
        in (result.metadata["warning"])
    )
    assert "coverage not verified" in result.metadata["warning"]
    assert result.metadata.get("applicable") is not False


@pytest.mark.parametrize("value", [123, ["custom"], True, 1.5])
def test_non_string_coverage_warning_reads_as_absent(value):
    """A non-string coverage warning reads as absent, never as warning text."""

    class _NonStringWarning(_HookedToyAdapter):
        def covers_table(self, table: str) -> SourceValue[bool]:
            return Known(False)

        def coverage_warning(self, table: str):
            return value

    provider = _NonStringWarning(table_name="t")
    col = make_column("col_a", table="t", age_days=400)
    result = CleanupListGuard().run(
        [col],
        CleanupListGuardConfig(enabled=True, columns=[]),
        context=make_guard_context(cleanup_list_provider=CleanupView(provider)),
    )
    assert [c.name for c in result.passed] == ["col_a"]
    assert "cleanup config has no entries for table t" in result.metadata["warning"]
    assert str(value) not in result.metadata["warning"]


def test_covers_table_failure_is_recorded_in_warning():
    """A failing coverage probe is recorded in the warning; the verdict still rests on the list."""

    class _RaisingCoverage(_HookedToyAdapter):
        def covers_table(self, table: str) -> SourceValue[bool]:
            raise RuntimeError("coverage store down")

    provider = _RaisingCoverage(table_name="t")
    col = make_column("col_a", table="t", age_days=400)
    result = CleanupListGuard().run(
        [col],
        CleanupListGuardConfig(enabled=True, columns=[]),
        context=make_guard_context(cleanup_list_provider=CleanupView(provider)),
    )
    assert [c.name for c in result.passed] == ["col_a"]
    assert result.failed == []
    assert "covers_table failed: coverage store down" in result.metadata["warning"]
    assert "coverage not verified" in result.metadata["warning"]


def test_coverage_warning_failure_is_recorded_not_silent():
    """A failing coverage-warning hook names its failure instead of claiming no entries."""

    class _RaisingWarning(_HookedToyAdapter):
        def covers_table(self, table: str) -> SourceValue[bool]:
            return Known(False)

        def coverage_warning(self, table: str) -> str:
            raise RuntimeError("warning store down")

    provider = _RaisingWarning(table_name="t")
    col = make_column("col_a", table="t", age_days=400)
    result = CleanupListGuard().run(
        [col],
        CleanupListGuardConfig(enabled=True, columns=[]),
        context=make_guard_context(cleanup_list_provider=CleanupView(provider)),
    )
    assert [c.name for c in result.passed] == ["col_a"]
    assert result.failed == []
    assert "cleanup coverage warning failed for table t" in result.metadata["warning"]
    assert "coverage_warning failed: warning store down" in (result.metadata["warning"])
    assert "no entries" not in result.metadata["warning"]

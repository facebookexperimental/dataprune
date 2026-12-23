# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list providers answering with the wrong type are provider failures.

`is_on_cleanup_list` must return a bool. A malformed answer keeps the
column, records the cause, and marks the guard not evaluated — it must
never read as "not on the list" and clear the column for pruning.
"""

from __future__ import annotations

import pytest

from dataprune.core.guards.base import GuardContext
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.models import ColumnMetadata


def _col(name: str = "c") -> ColumnMetadata:
    return ColumnMetadata(name=name, table="t", query_count=0, created_date="2020-01-01")


class _Provider:
    def __init__(self, answer):
        self._answer = answer

    def is_on_cleanup_list(self, table: str, column: str):
        return self._answer

    def covers_table(self, table: str):
        return True

    def coverage_warning(self, table: str):
        return None


@pytest.mark.parametrize("answer", [None, 0, "", "yes", 1, []])
def test_is_on_cleanup_list_non_bool_keeps_column_and_records_failure(answer) -> None:
    provider = _Provider(answer)
    context = GuardContext(cleanup_list_provider=provider)
    result = CleanupListGuard().run([_col()], CleanupListGuardConfig(enabled=True), context=context)
    assert [c.name for c in result.failed] == ["c"]
    assert "cleanup list check failed" in result.reasons["c"]
    assert "c" in result.metadata["provider_errors"]
    assert "expected bool" in result.metadata["provider_errors"]["c"]
    assert result.metadata["evaluated_per_column"] == {"c": False}
    assert result.metadata["evaluated"] is False
    failures = result.metadata["data_source_failures"]
    assert len(failures) == 1
    assert failures[0].check == "cleanup_list"
    assert "expected bool" in failures[0].cause


def test_well_typed_answers_still_work() -> None:
    provider = _Provider(False)
    context = GuardContext(cleanup_list_provider=provider)
    result = CleanupListGuard().run([_col()], CleanupListGuardConfig(enabled=True), context=context)
    assert [c.name for c in result.passed] == ["c"]
    assert result.metadata["provider_errors"] == {}
    assert result.metadata["evaluated"] is True


class _VersionProvider(_Provider):
    def __init__(self, answer):
        super().__init__(answer)
        self.version_called = False

    def get_cleanup_list_version(self, table: str, column: str):
        self.version_called = True
        raise RuntimeError("version store down")


def test_malformed_primary_skips_version_call_and_keeps_primary_error() -> None:
    provider = _VersionProvider(None)
    context = GuardContext(cleanup_list_provider=provider)
    result = CleanupListGuard().run([_col()], CleanupListGuardConfig(enabled=True), context=context)
    assert provider.version_called is False
    assert [c.name for c in result.failed] == ["c"]
    assert "cleanup list check failed" in result.reasons["c"]
    assert "is_on_cleanup_list failed" in result.metadata["provider_errors"]["c"]
    assert "expected bool" in result.metadata["provider_errors"]["c"]
    assert "get_cleanup_list_version failed" not in result.metadata["provider_errors"]["c"]
    assert result.metadata["evaluated_per_column"] == {"c": False}
    assert result.metadata["evaluated"] is False
    assert result.metadata["already_cleaned"] == []
    assert result.metadata["already_cleaned_source"] == {}

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan service types: exit-code precedence, data-source equivalence, pure helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fakes_storage import FakeRunRepo
from helpers import make_run_record

from dataprune.cli.output import summarize_data_source_failures
from dataprune.core.models import DataSourceFailure, PipelineResult
from dataprune.services.runs import RunService
from dataprune.services.scan import (
    ScanOutcome,
    _report_table_slug,
    _report_table_slugs,
    check_run_id_mismatch,
    recommendation_counts,
    scan_exit_code,
)

RUN_ID = "run-1"
TABLE = "orders"


def _outcome(**kwargs) -> ScanOutcome:
    """ScanOutcome with only the given fields set."""
    return ScanOutcome(**kwargs)


def test_report_table_slug_sanitizes_separators() -> None:
    used: set[str] = set()
    assert _report_table_slug("folder/orders", used) == "folder_orders"
    assert _report_table_slug("a\\b", used) == "a_b"
    assert _report_table_slug("plain", used) == "plain"


def test_report_table_slug_suffixes_collisions() -> None:
    used: set[str] = set()
    assert _report_table_slug("a/b", used) == "a_b"
    assert _report_table_slug("a_b", used) == "a_b_2"
    assert _report_table_slug("a/b", used) == "a_b_3"


def test_report_table_slug_guards_dot_names() -> None:
    used: set[str] = set()
    assert _report_table_slug(".", used) == "_"
    assert _report_table_slug("..", used) == "__2"


def test_report_table_slug_uniqueness_is_case_insensitive() -> None:
    used: set[str] = set()
    assert _report_table_slug("Orders", used) == "Orders"
    assert _report_table_slug("orders", used) == "orders_2"


def test_report_table_slugs_precomputed_in_config_order() -> None:
    assert _report_table_slugs(["a/b", "a_b", "c"]) == ["a_b", "a_b_2", "c"]


def _failure(check: str = "usage", table: str = TABLE, column: str = "a") -> DataSourceFailure:
    """One data-source failure for a check on a table."""
    return DataSourceFailure(check=check, table=table, columns=[column], cause="boom")


def test_scan_exit_code_clean() -> None:
    """An empty outcome exits 0."""
    assert scan_exit_code(_outcome()) == 0


def test_scan_exit_code_failed_table() -> None:
    """A failed table exits 1."""
    assert scan_exit_code(_outcome(failed_tables=[(TABLE, "boom")])) == 1


def test_scan_exit_code_persistence_failure() -> None:
    """A persistence failure exits 1."""
    assert scan_exit_code(_outcome(persistence_failed=[(TABLE, "run")])) == 1


def test_scan_exit_code_data_source_failure() -> None:
    """A data-source failure in the results exits 1."""
    result = PipelineResult(table=TABLE, total_columns=1, data_source_failures=[_failure()])
    assert scan_exit_code(_outcome(results=[result])) == 1


def test_scan_exit_code_notify_failure() -> None:
    """A notify failure alone exits 3."""
    assert scan_exit_code(_outcome(notify_failed=[(TABLE, "down")])) == 3


def test_scan_exit_code_breaker_beats_failed_and_notify() -> None:
    """A breaker halt beats failed tables and notify failures: exit 4."""
    outcome = _outcome(
        halted=True,
        failed_tables=[(TABLE, "boom")],
        notify_failed=[(TABLE, "down")],
    )
    assert scan_exit_code(outcome) == 4


def test_scan_exit_code_failed_beats_notify() -> None:
    """A failed table beats a notify failure: exit 1, not 3."""
    outcome = _outcome(failed_tables=[(TABLE, "boom")], notify_failed=[(TABLE, "down")])
    assert scan_exit_code(outcome) == 1


def test_scan_exit_code_persistence_beats_notify() -> None:
    """A persistence failure beats a notify failure: exit 1, not 3."""
    outcome = _outcome(persistence_failed=[(TABLE, "run")], notify_failed=[(TABLE, "down")])
    assert scan_exit_code(outcome) == 1


@pytest.mark.parametrize(
    "failures",
    [
        [],
        [_failure()],
        [_failure(column="a"), _failure(column="b")],
        [_failure(check="usage"), _failure(check="lineage")],
    ],
)
def test_scan_exit_code_data_source_agrees_with_summary(failures) -> None:
    """The exit-code data-source check agrees with the CLI summary lines.

    Both collect through ``DataSourceFailure.from_metadata``: grouping
    never drops a failure, so lines exist exactly when a failure exists.
    """
    result = PipelineResult(table=TABLE, total_columns=2, data_source_failures=failures)
    outcome = _outcome(results=[result])
    assert (scan_exit_code(outcome) == 1) == (summarize_data_source_failures([result]) != [])


@pytest.mark.parametrize(
    "metadata",
    ["not a list", [{"check": 1}], [{"check": "usage"}], None],
)
def test_scan_exit_code_malformed_metadata_is_no_failure(metadata) -> None:
    """Malformed failure metadata counts as no failure in both places."""
    result = PipelineResult(table=TABLE, total_columns=0, data_source_failures=metadata)
    outcome = _outcome(results=[result])
    assert scan_exit_code(outcome) == 0
    assert summarize_data_source_failures([result]) == []


def test_check_run_id_mismatch_covers_adapter_table_set_and_fresh() -> None:
    """The refusal covers the adapter, the table set, and a fresh id."""
    repo = FakeRunRepo()
    runs = RunService(repo, repo)
    assert check_run_id_mismatch(runs, RUN_ID, "duckdb", [TABLE]) is None
    runs.record_run(make_run_record(run_id=RUN_ID, table=TABLE, adapter="duckdb"))
    assert check_run_id_mismatch(runs, RUN_ID, "duckdb", [TABLE]) is None
    assert "belongs to adapter" in check_run_id_mismatch(runs, RUN_ID, "snowflake", [TABLE])
    assert "different table set" in check_run_id_mismatch(runs, RUN_ID, "duckdb", ["other"])
    assert check_run_id_mismatch(runs, RUN_ID, "duckdb", [TABLE, "other"]) is None


def test_recommendation_counts_new_returned_and_empty() -> None:
    """A new generation counts as new, a returned row as unchanged."""
    before = {"a": SimpleNamespace(id="1"), "b": SimpleNamespace(id="2")}
    proposed = [SimpleNamespace(id="1"), SimpleNamespace(id="3")]
    assert recommendation_counts(before, proposed) == (1, 1)
    assert recommendation_counts(before, None) == (0, 0)
    assert recommendation_counts(before, []) == (0, 0)

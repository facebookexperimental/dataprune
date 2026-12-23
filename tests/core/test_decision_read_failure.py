# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A failed prior-decision read is a data-source failure.

When the prior-decision lookup raises, the scan records the failure
and exits 1 with the cause. The affected survivors are held as KEEP
with "prior decisions unreadable": a previously rejected column must
never reappear as PRUNE for a human to act on by hand. Exit 1 follows
from the generic data-source-failure exit path, covered by the scan
tests for the other failure kinds; no scan-level test here, because
the store's read is shared with the proposal-saving step and patching
it would crash the save rather than exercise the failure path.
"""

from __future__ import annotations

from datetime import date

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline


class _Schema:
    def get_all_columns(self, table):
        return [
            SchemaColumn(name="a", kind=Known("native")),
            SchemaColumn(name="b", kind=Known("native")),
        ]


class _Usage:
    def get_column_usage(self, table, window):
        return [
            ColumnReport(
                name="a", table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            ),
            ColumnReport(
                name="b", table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            ),
        ]


class _RaisingStore:
    def get(self, adapter, table, column):
        raise RuntimeError("decision store down")


def test_decision_read_failure_is_recorded_and_survivors_kept() -> None:
    config = DataPruneConfig(table="t")
    config.circuit_breaker.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(),
        schema_provider=_Schema(),
        recommendation_store=_RaisingStore(),
        config=config,
    )
    result = pipeline.run("t")
    assert [f.check for f in result.data_source_failures] == ["decision"]
    failure = result.data_source_failures[0]
    assert failure.table == "t"
    assert sorted(failure.columns) == ["a", "b"]
    assert "decision store down" in failure.cause
    assert "human_decision" in result.warnings
    assert "could not read prior decisions" in result.warnings["human_decision"]
    assert result.prunable == []
    assert sorted(result.kept) == ["a", "b"]
    assert result.needs_review == []
    human = result.guard_metadata["human_decision"]
    assert human["evaluated"] is False
    assert human["unreadable"] == ["a", "b"]
    for card in result.evidence_cards:
        check = next(c for c in card.checks if c.guard == "human_decision")
        assert check.reason == "prior decisions unreadable"


def test_decision_read_failure_notification_lists_nothing_prunable() -> None:
    from dataprune.core.config import NotificationConfig
    from dataprune.notifiers.builtins import notify_all

    config = DataPruneConfig(table="t")
    config.circuit_breaker.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(),
        schema_provider=_Schema(),
        recommendation_store=_RaisingStore(),
        config=config,
    )
    result = pipeline.run("t")
    message = notify_all(result, NotificationConfig(type="stdout"))
    assert "Prunable: 0 columns" in message
    assert "Kept: 2" in message

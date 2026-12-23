# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approval-seq ordering: event order decides, and an ack counts by the approval it cites."""

from __future__ import annotations

from helpers import make_run_record

from dataprune.cli.commands.checklist import (
    _latest_approval_seq,
    _stored_acknowledgements_for_record,
)
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    RecommendationState,
    UnevaluatedAcknowledgement,
)


class _FakeStore:
    """A recommendation read surface over canned events and acks."""

    def __init__(self, events: list, acks: list) -> None:
        self._events = events
        self._acks = acks

    def events(self, adapter: str, table: str, column: str) -> list:
        return self._events

    def unevaluated_acknowledgements(self, *, adapter: str, table: str, run_id: str) -> list:
        return [ack for ack in self._acks if ack.run_id == run_id]


def _approve(seq: int) -> DecisionEvent:
    return DecisionEvent(
        recommendation_id="r",
        actor="a",
        recorded_at="2026-09-10T00:00:00+00:00",
        action=DecisionAction.APPROVE,
        new_state=RecommendationState.APPROVED,
        seq=seq,
    )


def _ack(seq: int, columns: list[str]) -> UnevaluatedAcknowledgement:
    return UnevaluatedAcknowledgement(
        guard="lineage",
        reason="r",
        actor="a",
        run_id="run2",
        adapter="duckdb",
        table="t",
        columns=columns,
        recorded_at="2026-09-10T00:00:00+00:00",
        max_decision_seq=seq,
    )


def _reject(seq: int) -> DecisionEvent:
    return DecisionEvent(
        recommendation_id="r",
        actor="a",
        recorded_at="2026-09-10T00:00:00+00:00",
        action=DecisionAction.REJECT,
        new_state=RecommendationState.REJECTED,
        seq=seq,
    )


def test_latest_approval_seq_picks_latest_approve_event():
    """The latest APPROVE event wins; a later non-APPROVE event does not affect it."""
    events = [_approve(5), _reject(9)]
    assert _latest_approval_seq(_FakeStore(events, []), "duckdb", "t", "c") == 5
    assert _latest_approval_seq(_FakeStore([_reject(9)], []), "duckdb", "t", "c") is None


def test_latest_approval_seq_corrupt_latest_fails_closed():
    """A corrupt latest approval fails closed instead of falling back to an older one."""
    corrupt = DecisionEvent(
        recommendation_id="r",
        actor="a",
        recorded_at="2026-09-10T00:00:00+00:00",
        action=DecisionAction.APPROVE,
        new_state=RecommendationState.APPROVED,
        seq="bad",  # type: ignore[arg-type]
    )
    events = [_approve(5), corrupt]
    assert _latest_approval_seq(_FakeStore(events, []), "duckdb", "t", "c") is None


def test_stored_acknowledgements_count_approval_not_on_latest_run():
    """An ack counts when its seq reaches the approval, even though the approval is not on this run."""
    rec = make_run_record(["c"], run_id="run2", table="t")
    store = _FakeStore([_approve(7)], [_ack(7, ["c"])])
    found = _stored_acknowledgements_for_record(store, rec)
    assert [ack.columns for ack in found] == [["c"]]
    stale = _FakeStore([_approve(7)], [_ack(6, ["c"])])
    assert _stored_acknowledgements_for_record(stale, rec) == []

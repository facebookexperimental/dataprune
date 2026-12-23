# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Subsumption coverage sees rejections dormant beneath holds.

A rejection superseded by a live hold resumes when the hold
lapses, so coverage compares it on both sides: a target
whose rejection sits beneath its own hold covers a source
rejection that ends no later, and a longer dormant source
rejection is never covered by a hold alone.
"""

from __future__ import annotations

from dataprune.core.keep_alive.holds import decision_covers
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    Recommendation,
    RecommendationState,
)


def _event(action: DecisionAction, expires_at: str | None = None) -> DecisionEvent:
    return DecisionEvent(
        recommendation_id="row",
        actor="reviewer",
        recorded_at="2026-01-01T00:00:00Z",
        action=action,
        new_state=RecommendationState.REJECTED,
        reason="legacy",
        expires_at=expires_at,
    )


def _row(*events: DecisionEvent) -> Recommendation:
    return Recommendation(
        id="row",
        adapter="dbt",
        table="orders",
        column="cold",
        schema_fingerprint="fp",
        generation=0,
        state=RecommendationState.REJECTED,
        run_id="run1",
        events=list(events),
    )


def test_target_rejection_beneath_its_hold_covers_shorter_source() -> None:
    """A dormant target rejection counts toward coverage."""
    target = _row(
        _event(DecisionAction.REJECT, "2099-12-31"),
        _event(DecisionAction.KEEP_ALIVE, "2098-06-30"),
    )
    source = _row(
        _event(DecisionAction.REJECT, "2098-12-31"),
        _event(DecisionAction.KEEP_ALIVE, "2098-01-31"),
    )
    assert decision_covers(target, source) is True


def test_dormant_source_rejection_outlasting_target_is_not_covered() -> None:
    """A hold alone never covers a rejection that resumes after it."""
    target = _row(_event(DecisionAction.KEEP_ALIVE, "2098-06-30"))
    source = _row(
        _event(DecisionAction.REJECT, "2099-12-31"),
        _event(DecisionAction.KEEP_ALIVE, "2098-01-31"),
    )
    assert decision_covers(target, source) is False
    shorter = _row(
        _event(DecisionAction.REJECT, "2098-12-31"),
        _event(DecisionAction.KEEP_ALIVE, "2098-06-30"),
    )
    longer_source = _row(
        _event(DecisionAction.REJECT, "2099-06-30"),
        _event(DecisionAction.KEEP_ALIVE, "2098-01-31"),
    )
    assert decision_covers(shorter, longer_source) is False

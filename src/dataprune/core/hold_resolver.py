# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One hold resolver over the decision source.

Holds live in the store now: the resolver reads live decision
holds only. Errors propagate untouched; readers keep their
handling. ``Hold.text`` is today's exact string. Governing
order: longest expiry first (none longest). Readers render per
source.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from dataprune.core.expiry import decision_expired, expiry_sort_key
from dataprune.core.keep_alive.holds import describe_decision_hold
from dataprune.core.recommendations import (
    DecisionEvent,
    Recommendation,
    hold_run_candidates,
    live_keep_alive_hold,
    original_hold_parts,
)


class HoldSource(StrEnum):
    """Where a hold was recorded."""

    DECISION = "decision"


@dataclass(frozen=True)
class Hold:
    """One live hold, with today's exact reader text."""

    source: HoldSource
    actor: str | None
    reason: str | None
    expires_at: str | None
    text: str
    event: DecisionEvent | None = None


@dataclass(frozen=True)
class HoldResolution:
    """Live holds, governing first."""

    holds: tuple[Hold, ...] = ()

    @property
    def held(self) -> bool:
        """Whether any source holds the column."""
        return bool(self.holds)

    def from_source(self, source: HoldSource) -> tuple[Hold, ...]:
        """Holds from one source, in governing order."""
        return tuple(hold for hold in self.holds if hold.source == source)

    def text_from(self, source: HoldSource) -> str | None:
        """Joined texts of one source, or None."""
        texts = [hold.text for hold in self.from_source(source)]
        return "; ".join(texts) if texts else None


def _ordered(holds: list[Hold]) -> tuple[Hold, ...]:
    return tuple(sorted(holds, key=lambda hold: expiry_sort_key(hold.expires_at), reverse=True))


def _decision_hold(event: DecisionEvent) -> Hold:
    """One decision hold from its event."""
    actor, reason, _when = original_hold_parts(event)
    return Hold(
        HoldSource.DECISION,
        actor,
        reason,
        event.expires_at,
        describe_decision_hold(event),
        event=event,
    )


def decision_holds(
    record: Recommendation | None, *, now: date | datetime | None = None
) -> tuple[Hold, ...]:
    """Every live decision hold, governing first.

    Live keep-alive events of the current hold run
    (``hold_run_candidates``, unexpired), longest expiry first, no
    expiry longest, ties newest first; the first is
    ``decision_hold_event``'s. Candidates arrive newest first, so
    the stable sort keeps ties newest first.

    Args:
        record: Recommendation to read the holds from, or None.
        now: Reference time for the expiry check, or None for the live clock.

    Returns:
        Live decision holds, governing first.
    """
    if record is None:
        return ()
    holds = [
        _decision_hold(event)
        for event in hold_run_candidates(record.events)
        if not decision_expired(event.expires_at, now=now)
    ]
    return _ordered(holds)


def resolve_hold(
    adapter: str,
    table: str,
    column: str,
    *,
    record: Recommendation | None = None,
    now: date | datetime | None = None,
) -> HoldResolution:
    """Resolve holds; source errors propagate unchanged.

    ``now`` is the instant decision expiry is judged at (None: the
    live clock). Tag sources are gone; providers are never consulted:
    every caller passes record only.
    """
    holds: list[Hold] = []
    event = live_keep_alive_hold(record, now=now) if record is not None else None
    if event is not None:
        holds.append(_decision_hold(event))
    return HoldResolution(_ordered(holds))


def decision_hold_event(
    record: Recommendation | None, *, now: date | datetime | None = None
) -> DecisionEvent | None:
    """Governing decision event through the resolver."""
    if record is None:
        return None
    holds = resolve_hold(
        record.adapter, record.table, record.column, record=record, now=now
    ).from_source(HoldSource.DECISION)
    return holds[0].event if holds else None

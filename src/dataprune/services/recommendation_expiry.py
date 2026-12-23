# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Expiry notes and acknowledgements for the recommendation service."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from dataprune.core.expiry import decision_expired, expiry_sort_key, utc_now_iso
from dataprune.core.recommendations import (
    KEEP_ALIVE_EXPIRED_MARKER,
    REJECT_EXPIRED_MARKER,
    DecisionAction,
    DecisionEvent,
    DecisionOrigin,
    Recommendation,
    RecommendationState,
    UnevaluatedAcknowledgement,
    latest_hold_expiry,
    live_keep_alive_hold,
    operative_reject,
)
from dataprune.storage.contracts import DecisionRepo, NewDecisionEvent


class ExpiryEngine:
    """Expiry notes and acknowledgements over a DecisionRepo.

    Args:
        decisions: Decision store the steps read and write.
    """

    def __init__(self, decisions: DecisionRepo) -> None:
        self._decisions = decisions

    @staticmethod
    def _expiry_marker_reason(
        action: DecisionAction, marker: str, events: Sequence[Any], last: Any
    ) -> str:
        """Expiry note naming the decision that governed last.

        A keep-alive note dates the longest hold in the run, not the
        last event; when a resumed reject ran out later, the note
        credits the reject instead.
        """
        if action != DecisionAction.KEEP_ALIVE:
            return f"{marker} on {last.expires_at}; column re-enters review"
        governed = latest_hold_expiry(events) or last.expires_at
        resumed = operative_reject(events)
        if (
            resumed is not None
            and resumed.expires_at is not None
            and expiry_sort_key(resumed.expires_at) > expiry_sort_key(governed)
        ):
            return f"{REJECT_EXPIRED_MARKER} on {resumed.expires_at}; column re-enters review"
        return f"{marker} on {governed}; column re-enters review"

    def _expiry_note_needed(
        self,
        current: Recommendation,
        *,
        action: DecisionAction,
        marker: str,
        now: datetime | None = None,
    ) -> DecisionEvent | None:
        """The expired event a note must re-enter, or None when no note is due.

        Reads only its arguments and the judging instant (via
        decision_expired): ``now``, or the live clock when None.
        Callers re-check inside the write transaction, so a
        concurrent note landing between the read and the lock
        cannot double-note.
        """
        if not current.events:
            return None
        last = current.events[-1]
        if (
            last.action == DecisionAction.PROPOSE
            and last.reason is not None
            and last.reason.startswith(marker)
        ):
            return None
        if current.state != RecommendationState.REJECTED:
            return None
        if action == DecisionAction.REJECT:
            rej = operative_reject(current.events, now=now)
            if rej is None:
                return None
            last = rej
        elif last.action != action:
            return None
        if not decision_expired(last.expires_at, now=now):
            return None
        if action == DecisionAction.REJECT and live_keep_alive_hold(current, now=now) is not None:
            # An expired reject under a live hold stays held: re-entering
            # review would print "back to review" while approve and emit
            # still refuse. The scan names the hold instead.
            return None
        if action == DecisionAction.KEEP_ALIVE:
            if live_keep_alive_hold(current, now=now) is not None:
                # A longer live hold remains: the shorter expiry changes nothing.
                return None
            resumed = operative_reject(current.events, now=now)
            if resumed is not None and not decision_expired(resumed.expires_at, now=now):
                # The hold expired but a live reject resumes: the column
                # stays rejected until the reject expires too.
                return None
        return last

    def _note_decision_expired(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        action: DecisionAction,
        marker: str,
        actor: str,
        reason: str | None,
        now: datetime | None = None,
    ) -> Recommendation | None:
        """Shared expiry re-entry: an expired REJECTED decision returns to review.

        Idempotent: checks whether a note is due on a plain read first,
        so no-op notes never take the write lock. When one is due, the
        write transaction re-checks before noting, so two concurrent
        notes cannot both pass the checks. Expiry is judged at ``now``,
        or the live clock when None; the note itself is still recorded
        at the live clock. Storage errors propagate as-is; the facade
        unwraps them.
        """
        with self._decisions.transaction(write=False) as tx:
            current = tx.latest_recommendation(adapter, table, column)
        if (
            current is None
            or self._expiry_note_needed(current, action=action, marker=marker, now=now) is None
        ):
            return current
        with self._decisions.transaction(write=True) as tx:
            current = tx.latest_recommendation(adapter, table, column)
            if current is None:
                return None
            last = self._expiry_note_needed(current, action=action, marker=marker, now=now)
            if last is None:
                return current
            marker_reason = reason or self._expiry_marker_reason(
                action, marker, current.events, last
            )
            tx.append_event(
                current.id,
                NewDecisionEvent(
                    actor=actor.strip() or "system",
                    recorded_at=utc_now_iso(),
                    action=DecisionAction.PROPOSE,
                    reason=marker_reason,
                    prev_state=current.state,
                    new_state=RecommendationState.PROPOSED,
                    expires_at=None,
                    origin=DecisionOrigin.EXPIRY,
                ),
            )
        # Return the read-back directly: the row can move after
        # the note lands, and None is the value callers already
        # handle for "no such row".
        with self._decisions.transaction(write=False) as tx:
            return tx.latest_recommendation(adapter, table, column)

    def note_keep_alive_expired(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str = "system",
        reason: str | None = None,
        now: datetime | None = None,
    ) -> Recommendation | None:
        """System note returning an expired keep-alive to review. Idempotent.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to note.
            actor: Actor recording the note.
            reason: Note reason, or None for the default marker.
            now: Instant to judge expiry against; None reads the live clock.

        Returns:
            Updated recommendation row, or None when none exists.
        """
        return self._note_decision_expired(
            adapter,
            table,
            column,
            action=DecisionAction.KEEP_ALIVE,
            marker=KEEP_ALIVE_EXPIRED_MARKER,
            actor=actor,
            reason=reason,
            now=now,
        )

    def note_reject_expired(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str = "system",
        reason: str | None = None,
        now: datetime | None = None,
    ) -> Recommendation | None:
        """System note returning an expired rejection to review. Idempotent.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to note.
            actor: Actor recording the note.
            reason: Note reason, or None for the default marker.
            now: Instant to judge expiry against; None reads the live clock.

        Returns:
            Updated recommendation row, or None when none exists.
        """
        return self._note_decision_expired(
            adapter,
            table,
            column,
            action=DecisionAction.REJECT,
            marker=REJECT_EXPIRED_MARKER,
            actor=actor,
            reason=reason,
            now=now,
        )

    def record_unevaluated_acknowledgement(
        self,
        acknowledgement: UnevaluatedAcknowledgement,
    ) -> UnevaluatedAcknowledgement:
        """Record an emit-time acknowledgement.

        The table, run id and column names are stored exactly as given,
        so they match the run record's names: a blank one is refused or
        dropped, but none is stripped. The reason is stored verbatim too.

        Args:
            acknowledgement: Acknowledgement to record.

        Returns:
            Recorded acknowledgement, with the store-stamped seq.
        """
        guard = acknowledgement.guard.strip()
        reason = acknowledgement.reason.strip() if acknowledgement.reason else ""
        actor = acknowledgement.actor.strip() if acknowledgement.actor else ""
        run_id = acknowledgement.run_id or ""
        adapter = acknowledgement.adapter.strip() if acknowledgement.adapter else ""
        table = acknowledgement.table or ""
        columns = [c for c in (acknowledgement.columns or []) if str(c).strip()]
        if not guard:
            raise ValueError("unevaluated acknowledgement requires a guard")
        if not reason:
            raise ValueError("unevaluated acknowledgement requires a non-empty reason")
        if len(acknowledgement.reason) > 500:
            raise ValueError("unevaluated acknowledgement reason must be at most 500 characters")
        try:
            acknowledgement.reason.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                "unevaluated acknowledgement reason must be valid UTF-8 text"
            ) from None
        if not actor:
            raise ValueError("unevaluated acknowledgement requires an actor")
        if not run_id.strip():
            raise ValueError("unevaluated acknowledgement requires a run id")
        if not adapter or not table.strip():
            raise ValueError("unevaluated acknowledgement requires an adapter and table")
        if not columns:
            raise ValueError("unevaluated acknowledgement requires at least one column")
        # The seq is always stamped in the transaction, never taken from
        # the caller: a caller-supplied seq from the future would
        # survive re-approvals. The max-seq read and the insert share
        # one IMMEDIATE transaction: no other writer can slip a
        # decision in between, so the stamped seq is exactly the max
        # seq visible at write time.
        cleaned = UnevaluatedAcknowledgement(
            guard=guard,
            reason=acknowledgement.reason,
            actor=actor,
            run_id=run_id,
            adapter=adapter,
            table=table,
            columns=sorted(set(columns)),
            recorded_at=acknowledgement.recorded_at,
        )
        with self._decisions.transaction(write=True) as tx:
            return tx.insert_acknowledgement(cleaned)

    def unevaluated_acknowledgements(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        run_id: str | None = None,
    ) -> Sequence[UnevaluatedAcknowledgement]:
        """Acknowledgements, oldest first.

        Args:
            adapter: Adapter to filter by, or None for all.
            table: Table to filter by, or None for all.
            run_id: Run to filter by, or None for all.

        Returns:
            Matching acknowledgements, oldest first.
        """
        with self._decisions.transaction(write=False) as tx:
            return tx.acknowledgements(adapter=adapter, table=table, run_id=run_id)

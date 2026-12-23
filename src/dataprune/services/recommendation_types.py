# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Outcome types and pure helpers for the recommendation service.

The decision rules stay in ``recommendations.py``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, NamedTuple

from dataprune.core.expiry import decision_expired, validate_expiry_value
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    IllegalTransitionError,
    Recommendation,
    RecommendationState,
    live_keep_alive_hold,
    operative_reject,
)
from dataprune.core.runs import RunRecord


def _normalize_expiry(expires_at: str | None) -> str | None:
    """Validate an optional ISO expiry at entry; returns the normalized value."""
    return validate_expiry_value(expires_at)


def _coerce_action(action: DecisionAction | str) -> DecisionAction:
    """Coerce an action value to DecisionAction."""
    if isinstance(action, DecisionAction):
        return action
    try:
        return DecisionAction(str(action).strip().lower())
    except ValueError:
        legal = sorted(a.value for a in DecisionAction)
        raise ValueError(f"unknown decision action {action!r}, expected one of {legal}") from None


def _coerce_state(state: RecommendationState | str) -> RecommendationState:
    """Coerce a state value to RecommendationState."""
    if isinstance(state, RecommendationState):
        return state
    try:
        return RecommendationState(str(state).strip().lower())
    except ValueError:
        legal = sorted(s.value for s in RecommendationState)
        raise ValueError(
            f"unknown recommendation state {state!r}, expected one of {legal}",
        ) from None


def _withheld_for_keep_verdict(rec: Recommendation) -> bool:
    """Whether a KEEP verdict withholds an APPROVED or EMITTED column at emit.

    A force approval grants one emission: once EMITTED, any recorded KEEP
    verdict withholds re-emission, because verdict arrival is not ordered
    against approvals. Reopen to start over.
    """
    if rec.state not in (RecommendationState.APPROVED, RecommendationState.EMITTED):
        return False
    if rec.scan_verdict is None or rec.scan_verdict.strip().lower() != "keep":
        return False
    return not (
        rec.events and rec.events[-1].action == DecisionAction.APPROVE and rec.events[-1].force
    )


def _withheld_for_scheduled_verdict(rec: Recommendation) -> bool:
    """Whether a scheduled verdict withholds an APPROVED or EMITTED column.

    Unlike KEEP, there is no force carve-out: the removal is already
    scheduled, so any emission would duplicate in-flight work. A rescan
    after the list entry goes away re-enables emission.
    """
    if rec.state not in (RecommendationState.APPROVED, RecommendationState.EMITTED):
        return False
    if rec.scan_verdict is None:
        return False
    return rec.scan_verdict.strip().lower() == "already_scheduled"


class RecommendationRef(NamedTuple):
    """A recommendation as the caller last saw it: id plus decision-event count."""

    recommendation_id: str
    version: int


@dataclass(frozen=True)
class DecisionCommand:
    """One human decision: everything decide() needs, nothing it prints.

    The adapter and table are raw (as the flags gave them); decide()
    resolves them through the resolver. The CLI passes None for
    request_id and expected.

    Args:
        table: Table holding the column.
        column: Column the decision covers.
        action: Decision to record.
        actor: Human behind the decision.
        reason: Auditable reason for the decision.
        adapter: Resolved adapter, or None when the resolver resolves it.
        adapter_options: Raw adapter-option pairs from the flags.
        hook_options: Offline hook options from the flags.
        pinned_adapter: Adapter the resolved config types, or None.
            It breaks spelling and adapter ties only.
        expires_at: ISO expiry for the decision, or None for no expiry.
        force: Override the approve gates.
        request_id: Idempotency key, or None for no replay check.
        expected: Recommendation as the caller last saw it, or None for no stale check.
        extra_holds: Live holds from keep-alive sources the primary
            repo does not read, counted by the approve gates.
            Derived state, left out of the request hash like
            repo_holds.
        owner: Who the hold is held for, or None when the actor is
            the owner. Only a keep-alive decision stores it.
    """

    table: str
    column: str
    action: DecisionAction
    actor: str
    reason: str
    adapter: str | None = None
    pinned_adapter: str | None = None
    adapter_options: Mapping[str, str] = field(default_factory=dict)
    hook_options: Mapping[str, str | None] = field(default_factory=dict)
    expires_at: str | None = None
    force: bool = False
    request_id: str | None = None
    expected: RecommendationRef | None = None
    extra_holds: tuple[str, ...] = ()
    owner: str | None = None


@dataclass(frozen=True)
class Note:
    """One line the command prints for an outcome: a kind the command renders.

    ``fields`` carries the render parts a kind needs beyond one detail
    string (e.g. a follow-up's owner and expiry, which the command
    combines with the lift hint it alone knows).

    Args:
        kind: Render kind.
        detail: Single detail string.
        fields: Extra render parts by name.
    """

    kind: str
    detail: str = ""
    fields: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DecisionOutcome:
    """A decided recommendation: the recorded row, whether it replayed, and the notes to print.

    Args:
        recommendation: Decided recommendation row.
        action: Decision recorded or replayed.
        event: Recorded event, or None when the decision replayed.
        replayed: True when nothing new was recorded.
        warnings: Force-override notes to print.
    """

    recommendation: Recommendation
    action: DecisionAction
    event: DecisionEvent | None
    replayed: bool
    warnings: list[Note]


@dataclass(frozen=True)
class ReentryNote:
    """One re-entry note's render parts: the scan formats the line.

    ``kind`` is ``"live-hold"`` (a live decision hold keeps the
    column out).

    Args:
        column: Column kept out of review.
        kind: Hold kind: ``"live-hold"``.
        owner: Hold owner for a live decision hold.
        expires_at: Hold expiry for a live decision hold.
    """

    column: str
    kind: Literal["live-hold"]
    owner: str | None = None
    expires_at: str | None = None


@dataclass(frozen=True)
class KeepAliveReentryOutcome:
    """Expired keep-alive re-entry: keep-alive re-entries, rejection credits.

    ``reentered`` counts the keep-alive loop's re-entries;
    ``reject_credited`` counts the keep-alive loop's re-entries
    that credit the reject (the reject ran out last).

    Args:
        reentered: Re-entries counted as keep-alive re-entries.
        reject_credited: Re-entries credited to the reject.
    """

    reentered: int
    reject_credited: int


@dataclass(frozen=True)
class RejectionReentryOutcome:
    """Expired rejection re-entry: rejection re-entries, notes.

    ``reject_credited`` counts the rejection loop's re-entries;
    ``notes`` carries the columns a live hold kept out.

    Args:
        reject_credited: Re-entries counted as rejection re-entries.
        notes: Columns a live hold kept out.
    """

    reject_credited: int
    notes: list[ReentryNote]


@dataclass(frozen=True)
class EmitSelection:
    """A run's emit/checklist selection: approved columns plus every withhold.

    ``kept_on_request`` names each withheld candidate with its reason
    (live decision hold or absence). ``keep`` and ``scheduled`` name
    the KEEP- and ALREADY_SCHEDULED-verdict columns
    (force and display guidance). ``rejected`` maps each operatively
    rejected column to its expiry (None = permanent).
    ``approved_keep`` names APPROVED columns with a KEEP verdict outside
    the record's candidates. ``emit_record`` is the record with the
    kept-on-request columns removed from both candidate lists.
    ``versions`` maps each approved column to the (generation, last
    event seq) its approval was selected under; the recording
    recheck refuses when the row no longer matches.

    Args:
        approved: Approved columns for the run.
        kept_on_request: Withheld candidates with their reasons.
        keep: Columns with a KEEP verdict.
        scheduled: Columns with an ALREADY_SCHEDULED verdict.
        rejected: Operatively rejected columns with their expiries.
        approved_keep: APPROVED columns with a KEEP verdict outside the candidates.
        emit_record: Record with withheld columns removed from both candidate lists.
        versions: Selection-time version per approved column.
    """

    approved: Sequence[str]
    kept_on_request: dict[str, str]
    keep: Collection[str]
    scheduled: Collection[str]
    rejected: dict[str, str | None]
    approved_keep: Collection[str]
    emit_record: RunRecord
    versions: dict[str, tuple[int, int | None]]
    approved_unproven: Collection[str] = ()


class DecisionFailedError(IllegalTransitionError):
    """An illegal transition that collected warnings before failing.

    The gates ran and collected force-override warnings; the record
    then failed the transition check. The command prints the
    warnings even though the decision did not land.

    Args:
        message: Transition failure message.
        warnings: Force-override warnings collected before the failure.
    """

    def __init__(self, message: str, *, warnings: Sequence[Note]) -> None:
        super().__init__(message)
        self.warnings = list(warnings)


def _decision_request_hash(
    *,
    action: DecisionAction,
    adapter: str | None,
    table: str,
    column: str,
    actor: str,
    reason: str,
    expires_at: str | None,
    force: bool,
    owner: str | None = None,
) -> str:
    """Hash of a decision's parameters over their normalized values.

    Same parameters replay; different ones conflict. Normalized so a
    padded re-send of the same decision replays instead of conflicting.
    """
    payload = {
        "action": action.value,
        "adapter": adapter,
        "table": table,
        "column": column,
        "actor": actor,
        "reason": reason,
        "expires_at": expires_at,
        "force": force,
    }
    if owner is not None:
        # Only a set owner joins the hash: an ownerless decision
        # hashes exactly as before owners existed, so a retried
        # pre-upgrade request still replays.
        payload["owner"] = owner
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _has_expired_reject(rec: Recommendation | None, *, now: datetime | None = None) -> bool:
    """Whether the operative reject past any lift has expired at ``now``.

    None judges on the live clock.
    """
    if rec is None or not rec.events:
        return False
    rej = operative_reject(rec.events, now=now)
    return rej is not None and decision_expired(rej.expires_at, now=now)


def _live_hold_over_expired_reject(
    rec: Recommendation | None, *, now: datetime | None = None
) -> DecisionEvent | None:
    """Live hold when the operative reject past any lift has expired, else None.

    Expiry is judged at ``now``; None reads the live clock.
    """
    if rec is None or not _has_expired_reject(rec, now=now):
        return None
    return live_keep_alive_hold(rec, now=now)


@dataclass(frozen=True)
class HoldImportEntry:
    """One validated hold-import entry: everything import_keep_alives needs.

    The command validated the reason (non-blank), the expiry
    (normalized, future) and the target (canonical table, exact
    column) before building it; the service re-checks the target
    inside the write transaction.

    Args:
        adapter: Adapter holding the column.
        table: Canonical table holding the column.
        column: Column the hold covers, as the scan stored it.
        reason: Auditable reason for the hold.
        expires_at: Normalized expiry, or None for no expiry.
        owner: Owner the holds JSON entry names, or None.
    """

    adapter: str
    table: str
    column: str
    reason: str
    expires_at: str | None = None
    owner: str | None = None


@dataclass(frozen=True)
class HoldImportResult:
    """One imported entry: whether it recorded or replayed.

    Args:
        entry: Imported entry.
        replayed: True when an identical standing live keep already
            held the column, so nothing new was recorded.
    """

    entry: HoldImportEntry
    replayed: bool

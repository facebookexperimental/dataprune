# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence overlays: live store decisions over stored cards.

Pure: no console, no Click, no ``sys.exit``. The caller maps
failures to its own lines.
"""

from __future__ import annotations

from typing import Any

from dataprune.core.expiry import decision_expired
from dataprune.core.hold_resolver import decision_hold_event
from dataprune.core.models import GuardCheckDetail, KeptOnRequestColumn, Verdict
from dataprune.core.recommendations import (
    RecommendationState,
    live_rejection_reason,
    operative_live_rejection,
)


def expired_hold_names(result: Any) -> list[str]:
    """Stored kept-on-request columns whose hold expiry has passed (warn, never un-keep)."""
    return [
        kept.name
        for kept in result.kept_on_request
        if kept.expires_at is not None and decision_expired(kept.expires_at)
    ]


def _live_hold_reason(event: Any) -> str:
    """Reason line for a live keep-alive decision, from the decision event."""
    reason = (event.reason or "keep").strip() or "keep"
    actor = (event.actor or "").strip()
    head = (
        f"keep-alive decision by {actor}: {reason}" if actor else f"keep-alive decision: {reason}"
    )
    if event.expires_at:
        return f"{head} — protected until {event.expires_at}"
    return f"{head} — permanently excluded"


def _flip_card_to_keep(card: Any, check: Any, *, reason: str) -> None:
    """Flip one stored card to KEEP on a live hold, rejection, or tag.

    Sets the named check as the failing decision check. The caller
    adds the kept-on-request entry and rebuilds the summary lists once, after all
    overlays. Never flips KEEP back: overlays only keep columns.
    """
    check.passed = False
    check.reason = reason
    for other in card.checks:
        other.metadata.pop("final_decision", None)
    check.metadata["final_decision"] = True
    card.verdict = Verdict.KEEP


def _add_kept_on_request(result: Any, kept: KeptOnRequestColumn) -> None:
    """Add a kept-on-request entry unless the column already has one."""
    if not any(h.name == kept.name for h in result.kept_on_request):
        result.kept_on_request.append(kept)


def _rebuild_after_flips(result: Any) -> None:
    """Rebuild summary lists and kept-on-request order after flips."""
    result.kept_on_request.sort(key=lambda h: h.name)
    for attr, verdict in (
        ("prunable", Verdict.PRUNE),
        ("kept", Verdict.KEEP),
        ("needs_review", Verdict.REVIEW),
        ("already_scheduled", Verdict.ALREADY_SCHEDULED),
    ):
        setattr(
            result,
            attr,
            [c.column.name for c in result.evidence_cards if c.verdict == verdict],
        )
    result.already_scheduled_sources = {
        name: source
        for name, source in result.already_scheduled_sources.items()
        if name in result.already_scheduled
    }


def can_flip_card(check: Any) -> bool:
    """Whether a stored check really evaluated and passed, so a live hold applies.

    A disabled guard (evaluated False) still would not apply the hold,
    and a skipped check never saw it; a fresh scan would agree.
    """
    if check is None:
        return False
    if not check.metadata.get("evaluated") or check.metadata.get("skip_reason"):
        return False
    return bool(check.passed)


def apply_live_store_overlays(result: Any, *, latest: dict[str, Any]) -> int:
    """Overlay live store holds and rejections onto stored cards; return flip count.

    Decisions are local and cheap, so reuse still reads them live: a
    hold or rejection recorded after the scan keeps a column a stored
    card shows as prunable or review. A hold wins over a rejection on
    the same column, matching guard order (keep-alive runs first, so a
    fresh scan would have stopped there), but only when the hold
    actually flips: when the keep-alive check cannot apply it (the
    guard was disabled), the rejection is still checked, because the
    pipeline applies the operative rejection independently of the
    keep-alive guard. A rejection flips guard survivors only, like the
    pipeline's human-decision stage: an already-scheduled or kept
    column never reaches it, so a live rejection leaves it alone. A
    stored failure never flips back: a lifted hold or rejection
    needs ``--fresh``; the stored KEEP stays fail-closed.
    """
    flipped = 0
    for card in result.evidence_cards:
        recommendation = latest.get(card.column.name)
        if recommendation is None:
            continue
        hold = decision_hold_event(recommendation)
        if hold is not None:
            check = next((c for c in card.checks if c.guard == "keep_alive"), None)
            if can_flip_card(check):
                _flip_card_to_keep(card, check, reason=_live_hold_reason(hold))
                _add_kept_on_request(
                    result,
                    KeptOnRequestColumn(
                        name=card.column.name,
                        source="keep-alive",
                        expires_at=hold.expires_at,
                    ),
                )
                flipped += 1
                continue
        if recommendation.state != RecommendationState.REJECTED:
            continue
        event = operative_live_rejection(recommendation.events)
        if event is None:
            continue
        # Survivors only, like the pipeline's human-decision stage.
        if card.verdict not in (Verdict.PRUNE, Verdict.REVIEW):
            continue
        check = next((c for c in card.checks if c.guard == "human_decision"), None)
        if check is None:
            # The scan ran without a store (no
            # human-decision check): the appended check sits last, like
            # the pipeline's stage.
            check = GuardCheckDetail(
                guard="human_decision",
                passed=True,
                reason="no live rejection",
                metadata={"evaluated": True, "enabled": True},
            )
            card.checks.append(check)
        if not can_flip_card(check):
            continue
        _flip_card_to_keep(card, check, reason=live_rejection_reason(event))
        _add_kept_on_request(
            result,
            KeptOnRequestColumn(
                name=card.column.name,
                source="rejection",
                expires_at=event.expires_at,
            ),
        )
        flipped += 1
    if flipped:
        _rebuild_after_flips(result)
    return flipped

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Typed scan evidence and the approval refresh policy.

One place decides whether a scan's evidence about a column may
change a decision. A column's evidence is ``Proven`` or
``Unproven``: only proven evidence, or a person, may revoke or
reset an approval. Unknown, failed, halted or withheld evidence
leaves every decision and the stored verdict as they are.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from dataprune.core.expiry import decision_expired
from dataprune.core.guards import BUILTIN_GUARD_ROUTES
from dataprune.core.models import (
    DataSourceFailure,
    EvidenceCard,
    GuardCheckDetail,
    Verdict,
)
from dataprune.core.recommendations import (
    REKEY_RESET_REASON,
    DecisionAction,
    DecisionEvent,
    DecisionOrigin,
    RecommendationState,
    canonical_blockers,
    live_keep_alive_hold,
    places_match,
    reject_to_carry,
    transition_state,
)

# Blockers a column's name alone proves. A newly appearing one
# revokes an approval even when the scan's other evidence about
# the column is unproven: the name is known whatever failed.
NAME_BLOCKERS = frozenset({"unsafe_name", "hidden_name"})


@dataclass(frozen=True)
class Proven:
    """Evidence that may refresh the stored verdict and revoke an approval.

    Attributes:
        verdict: The card's verdict value.
        blockers: Failed checks that block the verdict.
    """

    verdict: str
    blockers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Unproven:
    """Evidence that never refreshes the stored verdict or revokes.

    Attributes:
        reason: Why the evidence is unproven.
    """

    reason: str


ColumnEvidence = Proven | Unproven


@dataclass(frozen=True)
class EvidenceContext:
    """Run-level facts that make a column's evidence unproven.

    Attributes:
        error: Whether the run failed.
        failures: Columns a data-source failure covers.
        not_attempted: Columns whose keep-alive check did not run.
        withheld: Columns the circuit breaker withheld.
        unproven_guards: Guards whose answer is unknown for every
            column (an invalid configuration, say).
        routes: Route per guard.
    """

    error: bool = False
    failures: frozenset[str] = frozenset()
    not_attempted: frozenset[str] = frozenset()
    withheld: frozenset[str] = frozenset()
    unproven_guards: frozenset[str] = frozenset()
    routes: Mapping[str, str] = field(default_factory=lambda: dict(BUILTIN_GUARD_ROUTES))


@dataclass(frozen=True)
class ScanRefresh:
    """What a scan does to one stored row.

    Attributes:
        verdict: Verdict to store, or None to leave the stored one.
        blockers: Blockers to store with it.
        supersede_reason: Why the approval no longer stands, or
            None when it stands.
    """

    verdict: str | None
    blockers: Sequence[str] | None
    supersede_reason: str | None = None


def guard_routes(guard_metadata: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Route per guard: the built-in declarations, then any a result recorded."""
    routes = dict(BUILTIN_GUARD_ROUTES)
    for name, meta in (guard_metadata or {}).items():
        if isinstance(meta, Mapping) and isinstance(meta.get("route"), str):
            routes[str(name)] = meta["route"]
    return routes


def _route(check: GuardCheckDetail, routes: Mapping[str, str]) -> str:
    route = routes.get(check.guard, check.metadata.get("route"))
    return route if isinstance(route, str) else "standard"


def verdict_blockers(card: EvidenceCard, routes: Mapping[str, str] | None = None) -> list[str]:
    """Failed checks that ran and block the verdict, review-routed ones excluded.

    A review-routed guard (pii) sends a column to review; it never
    blocks a verdict, so it never makes an approval refuse.

    Args:
        card: Evidence card.
        routes: Route per guard, or None for the built-in routes.

    Returns:
        Sorted guard names.
    """
    table = routes if routes else BUILTIN_GUARD_ROUTES
    return sorted(
        {
            check.guard
            for check in card.checks
            if not check.passed
            and check.metadata.get("evaluated")
            and check.metadata.get("skip_reason") != "earlier_guard"
            and _route(check, table) != "review"
        }
    )


def _input_known(card: EvidenceCard, check: GuardCheckDetail, context: EvidenceContext) -> bool:
    """Whether a failed check rests on a known input for this column.

    Each built-in guard fails closed on an unknown input; that
    failure keeps the column but proves nothing about it.
    """
    if check.guard in context.unproven_guards or check.metadata.get("unavailable"):
        return False
    column = card.column
    if check.guard == "usage":
        return column.query_count is not None
    if check.guard == "column_kind":
        kind = column.column_kind
        return isinstance(kind, str) and kind.strip().lower() == "derived"
    if check.guard == "recency":
        # Too recent is proven by a known creation date or by the
        # checkpoint's own "too recent" answer. A proven-age lower
        # bound below the minimum proves nothing: the column may be
        # older.
        return check.reason.startswith("too recent: ") or column.age_days() is not None
    return True


def column_evidence(card: EvidenceCard, *, context: EvidenceContext) -> ColumnEvidence:
    """Classify one card's evidence.

    Unproven when the run failed, a data-source failure covers the
    column, its keep-alive check did not run, the circuit breaker
    withheld it, or its verdict is KEEP and no failed check rests
    on a known input.

    Args:
        card: Evidence card.
        context: Run-level facts.

    Returns:
        The column's evidence.
    """
    name = card.column.name
    if context.error:
        return Unproven("the run failed")
    if name in context.failures:
        return Unproven("a data-source check failed")
    if name in context.not_attempted:
        return Unproven("the keep-alive check did not run")
    if name in context.withheld:
        return Unproven("the circuit breaker withheld it")
    routes = context.routes or BUILTIN_GUARD_ROUTES
    proven_blocker = any(
        not check.passed
        and check.metadata.get("evaluated") is True
        and check.metadata.get("skip_reason") != "earlier_guard"
        and _route(check, routes) != "review"
        and _input_known(card, check, context)
        for check in card.checks
    )
    if card.verdict == Verdict.KEEP and not proven_blocker:
        return Unproven("the KEEP verdict has no proven blocker")
    return Proven(card.verdict.value, tuple(verdict_blockers(card, routes)))


def _names(meta: Mapping[str, Any], guard: str, key: str) -> frozenset[str]:
    entry = meta.get(guard)
    raw = entry.get(key) if isinstance(entry, Mapping) else None
    return frozenset(str(name) for name in raw) if isinstance(raw, list) else frozenset()


def _failure_columns(result: Any) -> frozenset[str]:
    return frozenset(
        column
        for failure in DataSourceFailure.from_metadata(
            getattr(result, "data_source_failures", None)
        )
        for column in failure.columns
    )


def evidence_for_result(result: Any) -> dict[str, ColumnEvidence]:
    """Evidence per column for a pipeline result."""
    meta = getattr(result, "guard_metadata", None) or {}
    context = EvidenceContext(
        error=bool(getattr(result, "error", None)),
        failures=_failure_columns(result),
        not_attempted=_names(meta, "keep_alive", "not_attempted"),
        withheld=_names(meta, "circuit_breaker", "withheld"),
        unproven_guards=frozenset(
            str(name)
            for name, entry in meta.items()
            if isinstance(entry, Mapping) and entry.get("invalid_patterns")
        ),
        routes=guard_routes(meta),
    )
    return {
        card.column.name: column_evidence(card, context=context)
        for card in getattr(result, "evidence_cards", None) or []
    }


def unproven_columns(result: Any) -> list[str]:
    """Sorted unproven columns of a result, failure-covered names without cards included."""
    meta = getattr(result, "guard_metadata", None) or {}
    names = {
        name
        for name, evidence in evidence_for_result(result).items()
        if isinstance(evidence, Unproven)
    }
    names.update(_failure_columns(result))
    names.update(_names(meta, "keep_alive", "not_attempted"))
    names.update(_names(meta, "circuit_breaker", "withheld"))
    return sorted(names)


def _lower(verdict: str | None) -> str | None:
    return verdict.strip().lower() if verdict is not None else None


def scan_refresh(
    state: RecommendationState,
    old_verdict: str | None,
    new_verdict: str | None,
    old_blockers: Sequence[str] | None,
    new_blockers: Sequence[str] | None,
    evidence: ColumnEvidence,
) -> ScanRefresh:
    """What a scan does to an existing row with the same schema.

    Proven evidence refreshes the stored verdict, and revokes an
    APPROVED row when the verdict turns KEEP or already-scheduled,
    leaves already-scheduled, or a name blocker newly appears.
    Unproven evidence leaves the stored verdict as it is and
    revokes only on a newly appearing name blocker. EMITTED rows
    are never revoked.

    Args:
        state: The row's state.
        old_verdict: Stored verdict, or None.
        new_verdict: The scan's verdict, or None for none.
        old_blockers: Stored blockers, or None.
        new_blockers: The scan's blockers, or None.
        evidence: The column's evidence.

    Returns:
        The refresh to apply.
    """
    new = _lower(new_verdict)
    old = _lower(old_verdict)
    appeared = sorted(
        (set(canonical_blockers(new_blockers)) - set(canonical_blockers(old_blockers)))
        & NAME_BLOCKERS
    )
    approved = state == RecommendationState.APPROVED
    name_flagged = bool(appeared) and approved
    if isinstance(evidence, Unproven):
        if name_flagged:
            return ScanRefresh(
                None,
                None,
                f"scan gained blocker {', '.join(appeared)}; approval no longer stands",
            )
        return ScanRefresh(None, None)
    superseded = name_flagged or (
        approved
        and (
            (new in ("keep", "already_scheduled") and old != new)
            or (old == "already_scheduled" and new not in (None, "already_scheduled"))
        )
    )
    if not superseded:
        return ScanRefresh(new_verdict, new_blockers)
    if name_flagged and old != new:
        reason = (
            f"scan verdict changed from {old_verdict or 'unknown'} to {new} and gained "
            f"blocker {', '.join(appeared)}; approval no longer stands"
        )
    elif name_flagged:
        reason = f"scan gained blocker {', '.join(appeared)}; approval no longer stands"
    else:
        reason = (
            f"scan verdict changed from {old_verdict or 'unknown'} to {new}; "
            "approval no longer stands"
        )
    return ScanRefresh(new_verdict, new_blockers, reason)


RekeyStatus = Literal["move", "reset", "merge", "subsumed", "conflict"]


@dataclass(frozen=True)
class RekeyStep:
    """What a rekey does with one store group.

    Attributes:
        status: ``move`` (the rows move, keeping their decision),
            ``reset`` (an approval resets to proposed, then the rows
            move), ``merge`` (the canonical key has only a proposal:
            ``carried`` lands on its latest row and the old rows
            retire), ``subsumed`` (the canonical key's decision
            protects at least as long: the old rows retire) or
            ``conflict`` (the canonical key holds a different or
            shorter decision: nothing changes).
        carried: For ``merge``, the old row's events to carry onto
            the canonical row, oldest first.
    """

    status: RekeyStatus
    carried: tuple[DecisionEvent, ...] = ()
    emission_not_carried: bool = False


def rekey_row_kind(rec: Any) -> str | None:
    """The kind a rekey plans for a group's latest row, by its state first.

    An emitted row is ``emitted`` and an approved row ``approved``,
    even with a live keep-alive hold under the approval: the hold
    moves with the rows and stays live, since a reopen drops only a
    hold it directly follows. Otherwise a live hold is ``hold`` and
    a rejection ``rejected``.

    Args:
        rec: The group's latest generation.

    Returns:
        The kind, or None when the row holds no decision.
    """
    if rec.state == RecommendationState.EMITTED:
        return "emitted"
    if rec.state == RecommendationState.APPROVED:
        return "approved"
    if live_keep_alive_hold(rec) is not None:
        return "hold"
    if rec.state == RecommendationState.REJECTED:
        return "rejected"
    return None


def _proposal_only(rec: Any) -> bool:
    """True when a row holds only a proposal: no decision and no live hold."""
    return rec.state == RecommendationState.PROPOSED and live_keep_alive_hold(rec) is None


def _place(rec: Any) -> tuple[str | None, str | None]:
    # Test doubles may omit the place fields.
    return (getattr(rec, "relation_name", None), getattr(rec, "source_digest", None))


def _merge_carry(
    source: Any, kind: str, *, carry_emission: bool = True
) -> tuple[DecisionEvent, ...]:
    """The old row's standing decision, as the events a merge carries.

    An approval is never carried, but a live hold under it is. An
    emission carries its latest approval, then its emission, after a
    live hold under them, only onto a row for the same place (relation
    and source); otherwise only the live hold, as for an approval. A
    hold or rejection carries like a new
    generation does: the standing rejection, if it has not expired,
    then the live hold. Carried events keep their original order.
    """
    hold = live_keep_alive_hold(source)
    if kind == "approved":
        return (hold,) if hold is not None else ()
    if kind == "emitted":
        if not carry_emission:
            return (hold,) if hold is not None else ()
        latest_of = {
            action: next((e for e in reversed(source.events) if e.action == action), None)
            for action in (DecisionAction.APPROVE, DecisionAction.EMIT)
        }
        approve, emit = latest_of[DecisionAction.APPROVE], latest_of[DecisionAction.EMIT]
        if approve is None or emit is None:
            return ()
        return (hold, approve, emit) if hold is not None else (approve, emit)
    if kind in ("hold", "rejected"):
        reject = reject_to_carry(source.events)
        if reject is not None and decision_expired(reject.expires_at):
            reject = None
        return tuple(event for event in (reject, hold) if event is not None)
    return ()


def rekey_transition(source: Any, target: Any | None) -> RekeyStep:
    """What a rekey does with a group, given the canonical key's latest row.

    The one rule the rekey plan and the rekey itself both use:

    - no canonical row: an approval resets to proposed and moves;
      anything else moves keeping its decision (an emitted row stays
      emitted);
    - a canonical row with only a proposal: the old row's standing
      decision is carried onto it (``merge``) and the old row
      retires;
    - a canonical row with a decision: ``subsumed`` when that
      decision protects the column at least as long, else
      ``conflict``.

    Args:
        source: The group's latest generation.
        target: The canonical key's latest generation, or None.

    Returns:
        The step to apply.
    """
    # Imported here: the keep-alive module imports this one to plan rekeys.
    from dataprune.core.keep_alive.holds import decision_covers

    kind = rekey_row_kind(source) or "proposed"
    if target is None:
        return RekeyStep("reset" if kind == "approved" else "move")
    if not _proposal_only(target):
        return RekeyStep("subsumed" if decision_covers(target, source) else "conflict")
    same_place = places_match(_place(source), _place(target))
    return RekeyStep(
        "merge",
        _merge_carry(source, kind, carry_emission=same_place),
        kind == "emitted" and not same_place,
    )


def carried_root_seq(event: DecisionEvent) -> int | None:
    """The seq of the original decision an event carries, or its own seq."""
    return event.carried_from_seq if event.carried_from_seq is not None else event.seq


def project_reset(latest: Any) -> Any:
    """A group's latest row as it reads once a rekey resets its approval.

    The rekey appends a REOPEN to proposed; a live hold under the
    approval stays live, since a reopen drops only a hold it
    directly follows.

    Args:
        latest: The group's latest generation, approved.

    Returns:
        A copy of ``latest`` with the REOPEN appended.
    """
    reopen = DecisionEvent(
        recommendation_id=latest.id,
        actor="",
        recorded_at="",
        action=DecisionAction.REOPEN,
        new_state=transition_state(latest.state, DecisionAction.REOPEN),
        reason=REKEY_RESET_REASON,
        prev_state=latest.state,
        origin=DecisionOrigin.REKEY,
    )
    return dataclasses.replace(latest, state=reopen.new_state, events=[*latest.events, reopen])


def project_rekey_step(step: RekeyStep, group: list[Any], target_group: list[Any]) -> list[Any]:
    """The canonical key's rows as they read after a rekey applies ``step``.

    The rekey plan reads the canonical key through this after every
    group it plans, so a later group mapping to the same key is
    planned against exactly what the rekey will have written: moved
    rows, a reset approval, merged decisions.

    Args:
        step: The step planned for ``group``.
        group: The group's generations, oldest first.
        target_group: The canonical key's generations, oldest first.

    Returns:
        The canonical key's generations after the step.
    """
    if step.status == "move":
        return list(group)
    if step.status == "reset":
        return [*group[:-1], project_reset(group[-1])]
    if step.status == "merge" and step.carried:
        return [*target_group[:-1], project_merge(target_group[-1], step)]
    return list(target_group)


def project_merge(target: Any, step: RekeyStep) -> Any:
    """The canonical row as it reads once a merge's carried events land.

    The rekey plan uses it as the canonical row for later groups
    mapping to the same key, so the plan matches the rekey.

    Args:
        target: The canonical key's latest generation.
        step: A ``merge`` step.

    Returns:
        A copy of ``target`` with the carried events appended.
    """
    state, events = target.state, list(target.events)
    for event in step.carried:
        new_state = transition_state(state, event.action)
        events.append(
            dataclasses.replace(
                event,
                recommendation_id=target.id,
                prev_state=state,
                new_state=new_state,
                origin=DecisionOrigin.REKEY,
                carried_from_seq=carried_root_seq(event),
            )
        )
        state = new_state
    return dataclasses.replace(target, state=state, events=events)

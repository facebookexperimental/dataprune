# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Human decisions over pruning recommendations.

State derives from an append-only event log (reversals are new
events); DataPrune never deletes, and `emitted` means removal
instructions were produced for a human. Emission stays blocked unless
the canonical record allows it (fail-closed).
"""

from __future__ import annotations

import getpass
import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Protocol

from dataprune.core.expiry import decision_expired, expiry_sort_key
from dataprune.core.expiry import utc_now_iso as utc_now_iso
from dataprune.core.text import has_lone_surrogate
from dataprune.errors import DataPruneError

logger = logging.getLogger(__name__)


REJECT_EXPIRY_DAYS = 30
"""Default snooze for a new rejection: the column re-enters review after this many days."""


KEEP_ALIVE_EXPIRED_MARKER = "keep-alive expired"
REJECT_EXPIRED_MARKER = "reject expired"


def canonical_blockers(blockers: Sequence[str] | None) -> list[str]:
    """Blocker names in stored form: stripped, de-duplicated, sorted.

    Args:
        blockers: Blocker names, or None.

    Returns:
        Canonical blocker names.
    """
    return sorted({str(b).strip() for b in (blockers or []) if str(b).strip()})


def default_reject_expiry() -> str:
    """Expiry date (YYYY-MM-DD) for a new rejection, REJECT_EXPIRY_DAYS from today.

    Returns:
        Default rejection expiry date.
    """
    return (date.today() + timedelta(days=REJECT_EXPIRY_DAYS)).isoformat()


def hold_run_candidates(events: Sequence[DecisionEvent]) -> Iterator[DecisionEvent]:
    """Keep-alive events that can still hold, newest first.

    Any lift ends the run: lifting ends the hold even when a live
    reject keeps the column rejected. A reopen out of REJECTED drops
    only the keep-alive it directly follows. Expired events are
    included: liveness is the caller's check.

    Args:
        events: Decision events, oldest first.

    Returns:
        Hold-run keep-alive events, newest first.
    """
    dropped: set[int] = set()
    for i in range(len(events) - 1, -1, -1):
        event = events[i]
        if event.action == DecisionAction.LIFT:
            return
        if event.action == DecisionAction.KEEP_ALIVE:
            if i not in dropped:
                yield event
            continue
        if (
            event.action == DecisionAction.REOPEN
            and event.prev_state == RecommendationState.REJECTED
            and i > 0
            and events[i - 1].action == DecisionAction.KEEP_ALIVE
        ):
            dropped.add(i - 1)


def live_keep_alive_hold(
    rec: Recommendation, *, now: date | datetime | None = None
) -> DecisionEvent | None:
    """Longest-lived keep-alive decision still holding the column, or None.

    An approve, emit, or later reject after the decision does not lift
    it, and neither does a reopen that undoes anything but the
    keep-alive itself: only a hold lift, expiry, or a reopen out of
    REJECTED supersedes it — and a reopen drops only the keep-alive
    it directly follows, so older holds stand. An expired decision
    holds nothing. Among the keep-alives that stand, the latest expiry
    wins — no expiry counts as longest, ties go to the newest — so a
    shorter or past-dated hold never shortens a longer live one.
    Scans, approve, and emit share this rule.

    Args:
        rec: Recommendation to read the hold from.
        now: Instant to judge expiry against; None reads the live clock.

    Returns:
        Longest-lived live keep-alive decision, or None.
    """
    best: DecisionEvent | None = None
    for event in hold_run_candidates(rec.events):
        if decision_expired(event.expires_at, now=now):
            continue
        if best is None or expiry_sort_key(event.expires_at) > expiry_sort_key(best.expires_at):
            best = event
    return best


def latest_hold_expiry(events: Sequence[DecisionEvent]) -> str | None:
    """Latest keep-alive expiry in the current hold run, if any.

    Same run live_keep_alive_hold reads: lifts end it, reopens
    drop only the keep-alive they follow. Expiry notes date the hold
    that governed rather than the last event.

    Args:
        events: Decision events, oldest first.

    Returns:
        Latest keep-alive expiry in the hold run, or None.
    """
    best: DecisionEvent | None = None
    for event in hold_run_candidates(events):
        if best is None or expiry_sort_key(event.expires_at) > expiry_sort_key(best.expires_at):
            best = event
    return best.expires_at if best is not None else None


def operative_reject(
    events: Sequence[DecisionEvent], *, now: date | datetime | None = None
) -> DecisionEvent | None:
    """Latest rejection still standing, or None.

    Looks past lifts that stayed REJECTED: lifting a hold ends the
    hold, not the snooze, so a lift over a live reject leaves the
    reject operative. A lift that left the column out of REJECTED is a
    barrier: the reject it disposed stays disposed. Expired
    keep-alives are skipped too: a dead hold no longer supersedes an
    older reject, so the reject resumes until it expires. Any other
    newer decision ends it — notably a live keep_alive, which
    supersedes an older reject (matching the pre-lift reopen mirror:
    REJ -> KA -> reopen also returns to review). decide, scans,
    expiry, and lift notes share this rule; callers check
    decision_expired on the result for live vs re-enterable.

    Args:
        events: Decision events, oldest first.
        now: Instant to judge expiry against; None reads the live clock.

    Returns:
        Latest rejection still standing, or None.
    """
    for event in reversed(events):
        if event.action == DecisionAction.LIFT:
            if event.new_state == RecommendationState.REJECTED:
                continue
            return None
        if event.action == DecisionAction.KEEP_ALIVE and decision_expired(
            event.expires_at, now=now
        ):
            continue
        return event if event.action == DecisionAction.REJECT else None
    return None


def operative_live_rejection(
    events: Sequence[DecisionEvent], *, now: date | datetime | None = None
) -> DecisionEvent | None:
    """Operative rejection still holding the column, or None.

    Same rule as :func:`operative_reject`, plus the expiry check:
    an expired rejection re-enters review instead of holding. The
    pipeline's human-decision stage and the evidence reuse overlay
    share this, so a rejection means the same thing in both.

    Args:
        events: Decision events, oldest first.
        now: Instant to judge expiry against; None reads the live clock.

    Returns:
        Operative rejection still holding the column, or None.
    """
    event = operative_reject(events, now=now)
    if event is None or decision_expired(event.expires_at, now=now):
        return None
    return event


def live_rejection_reason(event: DecisionEvent) -> str:
    """Reason line for an operative rejection, as the pipeline renders it.

    Args:
        event: Operative rejection event.

    Returns:
        Reason line naming the rejecter, reason, and expiry.
    """
    reason = f"rejected by {event.actor}: {event.reason or 'no reason given'}"
    if event.expires_at:
        return f"{reason} (rejection expires {event.expires_at})"
    return f"{reason} (rejection has no expiry)"


def reject_to_carry(events: Sequence[DecisionEvent]) -> DecisionEvent | None:
    """Latest standing rejection to carry into a new generation, or None.

    Unlike :func:`operative_reject`, this looks beneath a live keep-alive
    hold: the hold supersedes the rejection while it lives, but the
    rejection resumes when the hold expires, so a schema change must
    carry both (rejection first, then hold) or the snooze is lost when
    the hold lapses. An expired hold never supersedes anything. Any
    decision that ends the rejection — reopen, a lift out of REJECTED,
    approve, emit, or a re-entry propose — ends the walk, as does a
    lift that left the column out of REJECTED. Callers check expiry:
    an already-expired rejection is not carried.

    Args:
        events: Decision events, oldest first.

    Returns:
        Latest standing rejection to carry, or None.
    """
    for event in reversed(events):
        if event.action == DecisionAction.LIFT:
            if event.new_state == RecommendationState.REJECTED:
                continue
            return None
        if event.action == DecisionAction.KEEP_ALIVE:
            continue
        return event if event.action == DecisionAction.REJECT else None
    return None


class RecommendationState(str, Enum):  # noqa: UP042 - str() must stay the member name, not the value
    """Recommendation states."""

    PROPOSED = "proposed"
    APPROVED = "approved"
    REJECTED = "rejected"
    EMITTED = "emitted"


class DecisionAction(str, Enum):  # noqa: UP042 - str() must stay the member name, not the value
    """Decision actions."""

    PROPOSE = "propose"
    APPROVE = "approve"
    REJECT = "reject"
    KEEP_ALIVE = "keep_alive"
    REOPEN = "reopen"
    EMIT = "emit"
    LIFT = "lift"


class DecisionOrigin(str, Enum):  # noqa: UP042 - str() must stay the member name, not the value
    """Who or what recorded a decision event."""

    HUMAN = "human"
    SCAN = "scan"
    EXPIRY = "expiry"
    REKEY = "rekey"

    @property
    def operator_initiated(self) -> bool:
        """True for a person's command or a rekey the operator ran."""
        return self in (DecisionOrigin.HUMAN, DecisionOrigin.REKEY)

    @property
    def tool_recorded(self) -> bool:
        """True for scan proposals and expiry notes."""
        return self in (DecisionOrigin.SCAN, DecisionOrigin.EXPIRY)


class IllegalTransitionError(DataPruneError):
    """Raised when a decision action is not legal from the current state."""


class RecommendationNotFoundError(KeyError):
    """Raised when no recommendation exists for the requested identity."""

    def __str__(self) -> str:
        # KeyError str() renders the message quoted; CLI errors print
        # str(e), so render the message itself, unquoted.
        return str(self.args[0]) if self.args else ""


# keep_alive lands on REJECTED under its own action name (owner intent, not
# evidence dispute); reversals are new events; EMITTED re-emits idempotently
# and reopens to PROPOSED. REOPEN is the human reversal: it returns a decided
# column to PROPOSED (e.g. undoing a keep-alive), never to a removal verdict.
# A REJECTED column stays changeable: reject appends without lifting a live
# hold underneath; a new keep_alive supersedes the hold it replaces.
# LIFT ends a live keep-alive hold (`dataprune hold remove`): from
# REJECTED the column returns to review unless a live reject stands (the
# lift ends the hold, not the snooze — see decide); from PROPOSED or
# APPROVED the state is unchanged and only the hold ends. The stored scan
# verdict survives the lift, so a KEEP verdict still gates approve and
# emit until the next scan. EMITTED must reopen first.
TRANSITIONS: dict[RecommendationState, dict[DecisionAction, RecommendationState]] = {
    RecommendationState.PROPOSED: {
        DecisionAction.APPROVE: RecommendationState.APPROVED,
        DecisionAction.REJECT: RecommendationState.REJECTED,
        DecisionAction.KEEP_ALIVE: RecommendationState.REJECTED,
        DecisionAction.LIFT: RecommendationState.PROPOSED,
    },
    RecommendationState.APPROVED: {
        DecisionAction.REJECT: RecommendationState.REJECTED,
        DecisionAction.KEEP_ALIVE: RecommendationState.REJECTED,
        DecisionAction.REOPEN: RecommendationState.PROPOSED,
        DecisionAction.EMIT: RecommendationState.EMITTED,
        DecisionAction.LIFT: RecommendationState.APPROVED,
    },
    RecommendationState.REJECTED: {
        DecisionAction.APPROVE: RecommendationState.APPROVED,
        DecisionAction.REJECT: RecommendationState.REJECTED,
        DecisionAction.KEEP_ALIVE: RecommendationState.REJECTED,
        DecisionAction.REOPEN: RecommendationState.PROPOSED,
        DecisionAction.LIFT: RecommendationState.PROPOSED,
        # System path only (note_keep_alive_expired): an expired keep-alive
        # decision re-enters review. decide() still rejects PROPOSE outright.
        DecisionAction.PROPOSE: RecommendationState.PROPOSED,
    },
    RecommendationState.EMITTED: {
        DecisionAction.EMIT: RecommendationState.EMITTED,
        DecisionAction.REOPEN: RecommendationState.PROPOSED,
    },
}


def transition_state(state: RecommendationState, action: DecisionAction) -> RecommendationState:
    """The state ``action`` leads to from ``state``.

    Args:
        state: Current state.
        action: Decision action to apply.

    Returns:
        The state after the action.

    Raises:
        IllegalTransitionError: The action is not legal from ``state``.
    """
    try:
        return TRANSITIONS[state][action]
    except KeyError:
        raise IllegalTransitionError(
            f"{action.value} is not a legal decision from {state.value}"
        ) from None


def legal_actions(state: RecommendationState) -> list[DecisionAction]:
    """Return the decision actions legal from ``state``."""
    return sorted(TRANSITIONS[state].keys(), key=lambda a: a.value)


@dataclass
class DecisionEvent:
    """One append-only audit record. Never edited, never deleted.

    Args:
        recommendation_id: Recommendation the event belongs to.
        actor: Human or system behind the event.
        recorded_at: ISO time the event was recorded.
        action: Decision action.
        new_state: State after the event.
        reason: Auditable reason, or None.
        prev_state: State before the event, or None.
        seq: Event seq, or None when unknown.
        expires_at: ISO expiry, or None for no expiry.
        force: True when the decision overrode a KEEP scan verdict.
        request_id: Idempotency key, or None.
        request_hash: Hash of the decision's parameters, or None.
        origin: Who or what recorded the event, or None when unknown.
        carried_from_seq: Root event seq for a carried decision, or None.
        owner: Who the hold is held for, or None when the actor is the owner.
    """

    recommendation_id: str
    actor: str
    recorded_at: str
    action: DecisionAction
    new_state: RecommendationState
    reason: str | None = None
    prev_state: RecommendationState | None = None
    seq: int | None = None
    # Optional ISO expiry (keep-alive decisions): past expiry returns the
    # column to review via note_keep_alive_expired. None means no expiry.
    expires_at: str | None = None
    # True when the decision explicitly overrode a KEEP scan verdict.
    force: bool = False
    # Exact-idempotency key and the hash of the decision's parameters,
    # set only on events recorded through `decide` with a request id.
    request_id: str | None = None
    request_hash: str | None = None
    # Who or what recorded the event; None only for events built
    # without a store row. Stored events always carry one.
    origin: DecisionOrigin | None = None
    # Root event seq for a carried decision, or None when the event
    # carries nothing forward.
    carried_from_seq: int | None = None
    # Who the hold is held for; None means the actor, or a carried
    # hold's original actor. Set only on keep-alive events: a carried
    # event keeps its owner, and any other normalizes an owner equal
    # to the actor to NULL.
    owner: str | None = None


CARRIED_PREFIX = "carried from gen "

# Reason prefix on the events rekey appends when it retires a
# subsumed row: the human-readable text on retire events.
REKEY_SUBSUMED_REASON_PREFIX = "rekey: subsumed by "
# Structural marker readers use to tell a retired row from a
# fresh proposal: on the retire event's request id, which the
# CLI never writes.
REKEY_RETIRE_REQUEST_PREFIX = "rekey-retire:"
REKEY_CARRIED_REASON_PREFIX = "rekey: carried from "
# Reason on the REOPEN that resets an approval a rekey moves.
REKEY_RESET_REASON = "rekey: approval reset, needs approving again"
REKEY_MERGED_REASON_PREFIX = "rekey: merged into "


def retired_by_rekey(rec: Recommendation) -> bool:
    """Whether rekey retired this row as subsumed: history, not pending work.

    The newest generation stands proposed, and its latest
    event carries the retire marker in its request id. The
    marker is structural, never read from the reason text: a
    manual reopen whose reason happens to look like a retire
    is ordinary pending work. A row decided again afterwards,
    or re-proposed by a later scan, no longer matches and
    reports normally.
    """
    if rec.state != RecommendationState.PROPOSED or not rec.events:
        return False
    return (getattr(rec.events[-1], "request_id", None) or "").startswith(
        REKEY_RETIRE_REQUEST_PREFIX
    )


def original_hold_parts(hold: DecisionEvent) -> tuple[str, str | None, str]:
    """Actor, reason, and time a carried decision was first placed.

    A carry is recognized by origin and carried_from_seq, never actor name.
    Anything unparsable falls back to the event itself.

    Args:
        hold: Carried or original hold event.

    Returns:
        Original actor, reason, and recorded time.
    """
    reason = hold.reason or ""
    prefix = (
        {
            DecisionOrigin.SCAN: CARRIED_PREFIX,
            DecisionOrigin.REKEY: REKEY_CARRIED_REASON_PREFIX,
        }.get(hold.origin)
        if hold.origin is not None
        else None
    )
    if hold.carried_from_seq is None or prefix is None or not reason.startswith(prefix):
        return hold.actor, hold.reason, hold.recorded_at
    head, sep, rest = reason[len(prefix) :].partition(": ")
    body, sep2, stamped = rest.rpartition(" (")
    if not sep or not sep2 or not stamped.endswith(")"):
        return hold.actor, hold.reason, hold.recorded_at
    if hold.origin == DecisionOrigin.SCAN and not head.isdigit():
        return hold.actor, hold.reason, hold.recorded_at
    actor, sep3, quoted = body.partition(" '")
    if not sep3 or not quoted.endswith("'"):
        return hold.actor, hold.reason, hold.recorded_at
    return actor, quoted[:-1], stamped[:-1]


@dataclass
class UnevaluatedAcknowledgement:
    """An explicit acknowledgement that emit proceeded with one guard unevaluated.

    Recorded in the store when emit runs with
    ``--acknowledge-unevaluated <guard>``: the guard named, the human reason, the
    actor who acknowledged, the run the acknowledgement covered, and the
    table/columns it covered. The reason is stored verbatim (audit fidelity);
    emitted output prints a sanitized form. ``recorded_at`` is set by the store
    when empty.

    Args:
        guard: Guard the acknowledgement covers.
        reason: Human reason, stored verbatim.
        actor: Human who acknowledged.
        run_id: Run the acknowledgement covered.
        adapter: Adapter holding the table.
        table: Table the acknowledgement covered.
        columns: Columns the acknowledgement covered.
        recorded_at: ISO time recorded, or empty for the store to set.
        max_decision_seq: Max decision-event seq at emit time, or None.
    """

    guard: str
    reason: str
    actor: str
    run_id: str
    adapter: str = ""
    table: str = ""
    columns: list[str] = field(default_factory=list)
    recorded_at: str = ""
    # Max decision-event seq at emit time, stamped by the store at record
    # time; a caller-supplied value is ignored on input. The checklist
    # counts the ack for a column only when this is at least that column's
    # latest APPROVE seq, so the store's decision order — immune to clock
    # skew — decides, not the clock. None when unknown: never counted.
    max_decision_seq: int | None = None


@dataclass
class Recommendation:
    """One column's prune recommendation with its decision history.

    Identity is (adapter, table, column, fingerprint, generation): the
    fingerprint pins the justifying schema; the generation
    disambiguates drop/re-add cycles the fingerprint cannot see.

    Args:
        id: Recommendation id.
        adapter: Adapter holding the column.
        table: Table holding the column.
        column: Column the recommendation covers.
        schema_fingerprint: Fingerprint of the justifying schema.
        generation: Generation, disambiguating drop/re-add cycles.
        state: Current decision state.
        run_id: Run that proposed the recommendation.
        candidate_commit: VCS commit for the tree, or None.
        created_at: ISO time the recommendation was created.
        last_seen_run_id: Run that last saw the column, or None.
        scan_verdict: Latest scan verdict, or None when unknown.
        scan_verdict_blockers: Guards behind the scan verdict.
        scan_scheduled_source: List path behind a scheduled verdict.
        events: Decision events, oldest first.
        absent_since_run_id: Run that first noticed the absence, or None.
        version: Decision-event count on the row.
        relation_name: Physical relation the approval was given for, or
            None when the scan recorded none.
        source_digest: Digest of the warehouse source the approval was
            given for, or None when the adapter declares no identity.
    """

    id: str
    adapter: str
    table: str
    column: str
    schema_fingerprint: str
    generation: int
    state: RecommendationState
    run_id: str
    candidate_commit: str | None = None
    created_at: str = ""
    last_seen_run_id: str | None = None
    # Scan verdict ("prune" / "keep" / "review" / "already_scheduled")
    # recorded with the proposal; None for recommendations proposed before
    # verdicts were stored.
    scan_verdict: str | None = None
    # Guards whose checks failed for that verdict; empty when unknown.
    scan_verdict_blockers: list[str] = field(default_factory=list)
    # List path (or manual-list label) behind an already_scheduled verdict;
    # None otherwise.
    scan_scheduled_source: str | None = None
    events: list[DecisionEvent] = field(default_factory=list)
    # Run that first noticed the column missing from a scan, or None when
    # present in the latest scan. No new state: the column keeps its
    # decision state, flagged as absent until it reappears.
    absent_since_run_id: str | None = None
    # Decision-event count on the row; scan refreshes do not bump it.
    # Callers pass it back as `expected` for the stale-page check.
    version: int = 0
    # Physical place the recommendation's decisions were given for:
    # the warehouse relation plus the source digest. (None, None) is
    # unknown place: a row from before places were recorded, or an
    # adapter that declares no place identity.
    relation_name: str | None = None
    source_digest: str | None = None


def describe_absence(current: Recommendation) -> str:
    """Absence detail: an emitted-then-dropped column is removed, not withheld.

    Args:
        current: Recommendation to describe.

    Returns:
        Absence detail line.
    """
    absent_since = current.absent_since_run_id
    if current.state == RecommendationState.EMITTED:
        return (
            f"not in latest scan (absent since run {absent_since})"
            " — emitted before removal; treated as removed"
        )
    return (
        f"not in latest scan (absent since run {absent_since})"
        " — approval and emit withheld until it reappears"
    )


class ObservationResult(list["Recommendation"]):
    """A scan's recorded recommendations, with counts from the write transaction.

    A plain list stays a list (callers index, iterate, and measure it),
    but the new/unchanged split is counted where the rows are written —
    inside the store's transaction — so two scans racing on one store
    cannot both report the same columns as new. ``new`` counts rows
    inserted by this observation (a first recommendation or a new generation);
    ``unchanged`` counts rows this observation only touched.

    Args:
        recommendations: Recorded recommendations.
        new_count: Rows inserted by this observation.
        unchanged_count: Rows this observation only touched.
    """

    def __init__(
        self,
        recommendations: Sequence[Recommendation],
        *,
        new_count: int,
        unchanged_count: int,
    ) -> None:
        super().__init__(recommendations)
        self.new_count = new_count
        self.unchanged_count = unchanged_count


def recommendation_id_for(
    adapter: str,
    table: str,
    column: str,
    schema_fingerprint: str,
    generation: int,
) -> str:
    r"""Deterministic, stable id for a recommendation identity.

    Each part escapes ``\`` and ``|`` before the parts join with
    ``|``, so a part containing either character can never make
    two distinct identities join to the same string. A part with
    neither character is unchanged, so identities over ordinary
    names keep the id they have always had. The id is computed
    only when a row is inserted: lookups key on the identity
    fields and updates key on the stored id, so a row stored
    under an older id stays found, decided and re-scanned, and
    only its next inserted generation takes the escaped form.

    Args:
        adapter: Adapter holding the column.
        table: Table holding the column.
        column: Column the recommendation covers.
        schema_fingerprint: Fingerprint of the justifying schema.
        generation: Generation.

    Returns:
        Recommendation id.
    """
    parts = [adapter, table, column, schema_fingerprint, str(generation)]
    joined = "|".join(part.replace("\\", "\\\\").replace("|", "\\|") for part in parts)
    digest = hashlib.sha256(joined.encode()).hexdigest()[:16]
    return f"rec_{digest}"


def normalize_adapter_name(adapter: str) -> str:
    """Adapter lookup key: stripped, lowercased.

    The one normalizer for adapter keys, shared by the CLI's
    adapter name and the store: recommendations, run rows, and evidence
    are all keyed by it, while record payloads keep the adapter as
    the scan wrote it.

    Args:
        adapter: Adapter name to normalize.

    Returns:
        Adapter lookup key.
    """
    return adapter.strip().lower()


def _is_ordinary_fingerprint_entry(name: str, kind: str) -> bool:
    """True when a fingerprint entry serializes unambiguously in the plain form.

    Plain lines are ``name:kind`` joined by newlines, so a name
    with surrounding whitespace, a colon, or a newline can collide
    with a different inventory. A colon in an already-normalised
    kind stays ordinary: with colon-free names, ``name:kind``
    splits unambiguously at the first colon. A newline in the
    kind still needs the ``v2`` form, since it breaks line
    framing. Kind case and surrounding kind whitespace are
    normalised away before this check, so they do not make an
    entry non-ordinary.
    """
    if name != name.strip() or ":" in name or "\n" in name:
        return False
    return "\n" not in kind


def normalized_place(
    relation_name: str | None, source_digest: str | None
) -> tuple[str | None, str | None]:
    """Place pair with blank parts as unknown.

    Args:
        relation_name: Physical relation, or None when unknown.
        source_digest: Source digest, or None when unknown.

    Returns:
        (relation, digest) with blank strings normalized to None.
    """
    relation = relation_name.strip() or None if isinstance(relation_name, str) else None
    digest = source_digest.strip() or None if isinstance(source_digest, str) else None
    return relation, digest


def places_match(
    first: tuple[str | None, str | None], second: tuple[str | None, str | None]
) -> bool:
    """True when two normalized places are the same place.

    Args:
        first: First (relation, digest) pair.
        second: Second (relation, digest) pair.

    Returns:
        True when both parts are equal.
    """
    return normalized_place(*first) == normalized_place(*second)


def schema_fingerprint_for_table(columns: Mapping[str, str | None]) -> str:
    """Hash the table's full column inventory (sorted, normalised name:type pairs).

    Drop/re-add cycles hash the same — presence tracking (generation),
    not this hash, sees history. Content-only — adding run ids or
    recorded times breaks idempotency.

    Two modes: when every entry is ordinary, the serialization is
    exactly the historic one (sorted ``name:kind`` lines joined by
    newlines), so existing approvals survive an upgrade. Otherwise
    every entry is length-prefixed behind a ``v2`` marker that no
    plain serialization can start with (a plain body is empty or
    starts with a ``name:`` line), so distinct inventories never
    collide. Names are exact in the ``v2`` form; kinds keep the
    historic strip/lower normalisation in both forms.

    Args:
        columns: Column inventory mapping names to types.

    Returns:
        Schema fingerprint hash.
    """
    entries = [
        (str(name), "" if kind is None else str(kind).strip().lower())
        for name, kind in columns.items()
    ]
    if all(_is_ordinary_fingerprint_entry(name, kind) for name, kind in entries):
        # The fingerprint form is "name:kind" strings, sorted as
        # strings and joined. Sorting (name, kind) tuples instead
        # reorders prefix pairs (col/col1, address/address2) and
        # changes their hash.
        lines = sorted(f"{name}:{kind}" for name, kind in entries)
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    framed = [
        f"{len(name.encode('utf-8'))}:{name}:{len(kind.encode('utf-8'))}:{kind}"
        for name, kind in sorted(entries)
    ]
    return hashlib.sha256("\n".join(["v2", *framed]).encode("utf-8")).hexdigest()


class SurrogateActorError(DataPruneError):
    """The resolved actor holds a lone surrogate: it can never be recorded."""


def resolve_actor(explicit: str | None = None) -> str:
    """Resolve the human behind a decision.

    Precedence: --actor, else DATAPRUNE_ACTOR, else OS login, else
    "unknown". A blank explicit actor means unset, like a blank env
    value. A resolved actor holding a lone surrogate is refused:
    it can never be encoded for the store or the output.

    Args:
        explicit: Explicit actor, or None.

    Returns:
        Resolved actor, never empty.

    Raises:
        SurrogateActorError: The resolved actor holds a lone surrogate.
    """
    if explicit is not None and explicit.strip():
        resolved = explicit.strip()
    else:
        env_actor = os.environ.get("DATAPRUNE_ACTOR", "").strip()
        if env_actor:
            resolved = env_actor
        else:
            resolved = "unknown"
            try:
                user = getpass.getuser()
                if user and user.strip():
                    resolved = user.strip()
            except (OSError, KeyError, ImportError) as exc:
                # ImportError covers platforms without the pwd module.
                logger.debug("getpass.getuser() failed, falling back to 'unknown': %s", exc)
    if has_lone_surrogate(resolved):
        raise SurrogateActorError(
            f"actor {json.dumps(resolved, ensure_ascii=True)} contains a lone "
            "surrogate; pass --actor with a valid name"
        )
    return resolved


def resolve_candidate_commit(cwd: str | Path | None = None) -> str | None:
    """Best-effort VCS commit for the tree; None when unavailable, never raises.

    Args:
        cwd: Directory to resolve in, or None for the current directory.

    Returns:
        VCS commit, or None when unavailable.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=10,
        )
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            return sha
        return None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        # ValueError covers UnicodeDecodeError: git runs with text=True,
        # so non-UTF-8 output means the commit is unavailable, not an error.
        return None


class RecommendationGetter(Protocol):
    """The single-recommendation read the pipeline and the keep-alive provider need.

    The recommendation service satisfies it: callers read one
    column's latest recommendation per call.
    """

    def get(
        self,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str | None = None,
    ) -> Recommendation | None:
        """Latest recommendation for a column, or the exact-fingerprint one.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to read.
            schema_fingerprint: Fingerprint to match, or None for the latest.

        Returns:
            Recommendation row, or None when none exists.
        """
        ...

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision steps for the recommendation service."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.core.expiry import PastExpiryError, decision_expired
from dataprune.core.hold_resolver import (
    HoldSource,
    decision_hold_event,
    resolve_hold,
)
from dataprune.core.keep_alive.owners import owner_of
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    IllegalTransitionError,
    Recommendation,
    RecommendationNotFoundError,
    RecommendationState,
    original_hold_parts,
)
from dataprune.core.text import has_refuse_chars, reveal_text
from dataprune.services.errors import (
    DecisionInputError,
    DecisionRecordedUnconfirmedError,
    DecisionRefusedError,
    DecisionTargetReadError,
    IdempotencyConflictError,
)
from dataprune.services.recommendation_resolvers import (
    RecommendationListing,
    RecommendationResolver,
    _list_for_target,
)
from dataprune.services.recommendation_types import (
    DecisionCommand,
    DecisionFailedError,
    DecisionOutcome,
    Note,
    _coerce_action,
    _decision_request_hash,
    _normalize_expiry,
)
from dataprune.storage.contracts import (
    DecisionRepo,
    DecisionTx,
    StaleVersionError,
    StoreBusyError,
)


class DecisionEngine:
    """Decision steps over a DecisionRepo.

    Args:
        decisions: Decision store the steps read and write.
        resolver: Decision-target resolver, or None.
        decide_in_tx: Transition-checked recorder from the facade.
        listing: Recommendation listing for target resolution.
    """

    def __init__(
        self,
        decisions: DecisionRepo,
        resolver: RecommendationResolver | None = None,
        *,
        decide_in_tx: Callable[..., Recommendation],
        listing: RecommendationListing,
    ) -> None:
        self._decisions = decisions
        self._resolver = resolver
        self._decide_in_tx = decide_in_tx
        self._listing = listing

    def list(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
    ) -> Sequence[Recommendation]:
        """Recommendation listing for the resolver: forward to the injected listing."""
        return self._listing.list(adapter=adapter, table=table)

    def record_decision(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str,
        action: DecisionAction | str,
        reason: str,
        expires_at: str | None = None,
        force: bool = False,
        _tx: DecisionTx | None = None,
    ) -> Recommendation:
        """Record a human decision; reversals are new events, EMIT is idempotent.

        The read and the insert share one write transaction, so two
        concurrent decisions on one column cannot both pass the
        transition check. With ``_tx`` the caller owns the
        transaction (emit-once shares it with the duplicate check)
        and no read-back runs.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to decide.
            actor: Human behind the decision.
            action: Decision to record.
            reason: Auditable reason for the decision.
            expires_at: ISO expiry for the decision, or None for no expiry.
            force: Override the approve gates.
            _tx: Caller-owned transaction, or None to open one.

        Returns:
            Updated recommendation row.

        Raises:
            ValueError: Empty actor or reason, a past keep-alive expiry,
                or PROPOSE as a decision.
            IllegalTransitionError: The action is not legal from the state.
            RecommendationNotFoundError: No recommendation for the column.
            DecisionRecordedUnconfirmedError: The commit landed but the
                confirmation read failed busy.
        """
        if not actor or not actor.strip():
            raise ValueError("decide requires a resolved actor, got empty")
        if not reason or not reason.strip():
            raise ValueError(
                "decide requires a reason — a decision without a reason is not auditable"
            )
        # _normalize_expiry refuses past expiries of every kind: a hold
        # whose expiry is already past protects nothing, while the owner
        # would be told it was recorded. Holds recorded with a future
        # expiry that later lapse are still represented (and noted back
        # to review); only recording a hold that is already expired is
        # refused.
        expiry = _normalize_expiry(expires_at)
        act = _coerce_action(action)
        if act == DecisionAction.PROPOSE:
            raise ValueError("propose is not a decision — use propose() / record_observation()")
        if _tx is not None:
            return self._decide_in_tx(
                _tx,
                adapter,
                table,
                column,
                actor=actor.strip(),
                action=act,
                reason=reason.strip(),
                expires_at=expiry,
                force=force,
            )
        # Storage errors propagate as-is; the facade unwraps them.
        with self._decisions.transaction(write=True) as tx:
            self._decide_in_tx(
                tx,
                adapter,
                table,
                column,
                actor=actor.strip(),
                action=act,
                reason=reason.strip(),
                expires_at=expiry,
                force=force,
            )
        try:
            with self._decisions.transaction(write=False) as tx:
                updated = tx.latest_recommendation(adapter, table, column)
        except StoreBusyError as exc:
            # The commit already succeeded; only the confirmation
            # read failed. Say so: "nothing was recorded" would be
            # false here, and a retry would trip over the landed
            # event ("cannot approve from approved"). Non-busy
            # read-back failures still propagate as-is.
            raise DecisionRecordedUnconfirmedError() from exc
        if updated is None:
            # The write landed but the row is no longer under this
            # identity (another process moved it): recorded, but
            # the read-back cannot confirm it here.
            raise DecisionRecordedUnconfirmedError()
        return updated

    def decide(self, command: DecisionCommand) -> DecisionOutcome:
        """Record one human decision: gates, replay and record in one transaction.

        The target resolves through the resolver (the command passes
        the raw flags); without one, the adapter must already be
        resolved and the table is used as given. The store holds,
        gates and record all share one write transaction, so a
        concurrent decision cannot slip between the gate check and
        the record. A keep-alive decision is recorded in the store
        only: every reader takes the hold from the store. The
        read-back that confirms the record can still fail busy;
        that raises DecisionRecordedUnconfirmedError.

        Args:
            command: Decision to record.

        Returns:
            Outcome with the decided row, event, replay flag, and notes.

        Raises:
            DecisionInputError: Unresolved actor, blank reason, PROPOSE,
                or past keep-alive expiry.
            DecisionTargetReadError: A store listing failed while
                resolving the target; nothing is recorded.
            DecisionRefusedError: A gate refused the decision.
            IdempotencyConflictError: The request id was reused with
                different parameters.
            RecommendationNotFoundError: No recommendation for the column.
            StaleVersionError: The caller's expected version is stale.
            DecisionFailedError: Gates collected warnings, then the
                transition failed.
            DecisionRecordedUnconfirmedError: The commit landed but the
                confirmation read failed busy.
        """
        expiry, act, actor, reason, owner = self._validate_decision(command)
        adapter, table = self._resolve_target(command)
        request_hash = self._request_hash_for(
            command, act, adapter, table, actor, reason, expiry, owner
        )
        # The transaction decides whether this is a replay (nothing new
        # recorded) or a fresh record.
        recorded: Recommendation | None = None
        warnings: list[Note] = []
        with self._decisions.transaction(write=True) as tx:
            replayed = self._check_request_replay(
                tx,
                adapter,
                table,
                command.column,
                command.request_id,
                request_hash,
            )
            if replayed is None:
                current = tx.latest_recommendation(adapter, table, command.column)
                if current is None:
                    raise RecommendationNotFoundError(
                        f"no recommendation for {adapter}.{table}.{command.column} — scan first"
                    )
                if command.expected is not None and (
                    command.expected.recommendation_id != current.id
                    or command.expected.version != current.version
                ):
                    raise StaleVersionError(current)
                if act == DecisionAction.APPROVE:
                    warnings = list(self._approve_gates(current, command.force))
                if self._keep_alive_replay(current, act, actor, reason, expiry, owner):
                    replayed = current
                else:
                    recorded = self._record_with_warnings(
                        tx,
                        adapter,
                        table,
                        command.column,
                        actor,
                        act,
                        reason,
                        expiry,
                        command.force,
                        command.request_id,
                        request_hash,
                        warnings,
                        owner,
                    )
        if replayed is not None:
            return DecisionOutcome(
                recommendation=replayed,
                action=act,
                event=None,
                replayed=True,
                warnings=[],
            )
        assert recorded is not None
        return self._outcome_for_recorded(recorded, act, adapter, table, command.column, warnings)

    def _validate_decision(
        self, command: DecisionCommand
    ) -> tuple[str | None, DecisionAction, str, str, str | None]:
        """Validate a decision command: expiry, action, actor, reason, owner."""
        # Past expiry before blank reason, as the command did: a past
        # expiry is a usage error (exit 2), a blank reason is not (exit 1).
        try:
            expiry = _normalize_expiry(command.expires_at)
        except PastExpiryError as exc:
            if _coerce_action(command.action) == DecisionAction.KEEP_ALIVE:
                raise DecisionInputError(
                    f"keep-alive expiry {exc.normalized!r} is already in the past — "
                    "a hold that has already expired protects nothing; pass a "
                    "future expiry or none for a permanent hold",
                    usage=True,
                ) from None
            # Every other action refuses the same way: the command
            # checked the expiry at parse time, so this one lapsed
            # before the decision ran (for example after a busy wait).
            raise DecisionInputError(str(exc), usage=False) from None
        act = _coerce_action(command.action)
        actor = command.actor.strip()
        reason = command.reason.strip()
        if not actor:
            raise DecisionInputError("decide requires a resolved actor, got empty", usage=False)
        if not reason:
            raise DecisionInputError(
                "decide requires a reason — a decision without a reason is not auditable",
                usage=False,
            )
        if act == DecisionAction.PROPOSE:
            raise DecisionInputError(
                "propose is not a decision — use propose() / record_observation()", usage=False
            )
        owner = command.owner.strip() if command.owner is not None else None
        if not owner:
            owner = None
        elif act != DecisionAction.KEEP_ALIVE:
            raise DecisionInputError(
                "decide stores an owner only on a keep-alive decision", usage=False
            )
        return expiry, act, actor, reason, owner

    def _resolve_target(self, command: DecisionCommand) -> tuple[str, str]:
        """Resolve a decision target: adapter and stored table spelling.

        Reopen does not canonicalize: it retires a stored row,
        so it must reach the row under its stored spelling. A
        short name with no row under the typed spelling retries
        the canonical one, so reopen reaches a stored canonical
        row through the name the operator typed.
        """
        if self._resolver is not None:
            resolved = self._resolver.resolve(
                self,
                command.adapter,
                command.table,
                command.column,
                command.adapter_options,
                command.hook_options,
                canonicalize=command.action != DecisionAction.REOPEN,
                pinned_adapter=command.pinned_adapter,
            )
            if command.action == DecisionAction.REOPEN and not any(
                r.column == command.column
                for r in _list_for_target(self, resolved.table, adapter=resolved.adapter)
            ):
                try:
                    canonical = self._resolver.resolve(
                        self,
                        command.adapter,
                        command.table,
                        command.column,
                        command.adapter_options,
                        command.hook_options,
                        canonicalize=True,
                        pinned_adapter=command.pinned_adapter,
                    )
                except (AdapterContractError, AmbiguousTableError):
                    raise
                except DecisionTargetReadError:
                    # A failed store listing is not a canonicalization
                    # failure: it refuses cleanly, never as a
                    # best-effort miss.
                    raise
                except Exception:
                    # The retry is best-effort: a canonicalization
                    # failure (a missing database/schema default)
                    # means no canonical row can be found, so the
                    # typed spelling stands and the caller reports
                    # "no recommendation", never a traceback.
                    canonical = None
                if (
                    canonical is not None
                    and canonical.table != resolved.table
                    and any(
                        r.column == command.column
                        for r in _list_for_target(self, canonical.table, adapter=canonical.adapter)
                    )
                ):
                    return canonical.adapter, canonical.table
            return resolved.adapter, resolved.table
        if command.adapter is None:
            raise DecisionInputError("decide requires a resolved adapter", usage=False)
        return command.adapter, command.table

    def _request_hash_for(
        self,
        command: DecisionCommand,
        act: DecisionAction,
        adapter: str,
        table: str,
        actor: str,
        reason: str,
        expiry: str | None,
        owner: str | None,
    ) -> str | None:
        """Idempotency hash for a command, or None without a request id."""
        if command.request_id is None:
            return None
        return _decision_request_hash(
            action=act,
            adapter=adapter,
            table=table,
            column=command.column,
            actor=actor,
            reason=reason,
            expires_at=expiry,
            force=command.force,
            owner=owner,
        )

    def _check_request_replay(
        self,
        tx: DecisionTx,
        adapter: str,
        table: str,
        column: str,
        request_id: str | None,
        request_hash: str | None,
    ) -> Recommendation | None:
        """The request-id replay, if this request id already landed."""
        if request_id is None:
            return None
        existing = tx.event_by_request_id(request_id)
        if existing is None:
            return None
        if existing.request_hash != request_hash:
            raise IdempotencyConflictError()
        current = tx.latest_recommendation(adapter, table, column)
        if current is None:
            raise DecisionRecordedUnconfirmedError()
        return current

    def _approve_gates(
        self,
        current: Recommendation,
        force: bool,
    ) -> Sequence[Note]:
        """Approve gates for a recommendation: unsafe name, scheduled, holds, KEEP verdict."""
        effective_table = (current.relation_name or "").strip() or current.table
        if has_refuse_chars(current.column) or has_refuse_chars(effective_table):
            offender = current.column if has_refuse_chars(current.column) else effective_table
            raise DecisionRefusedError(
                "unsafe_name",
                f"{reveal_text(offender)} cannot be emitted by DataPrune; drop by hand",
            )
        if (current.scan_verdict or "").strip().casefold() == "already_scheduled":
            listed_by = current.scan_scheduled_source or "the cleanup list"
            raise DecisionRefusedError("scheduled", listed_by)
        decision = resolve_hold(current.adapter, current.table, current.column, record=current)
        holds = [h.text for h in decision.from_source(HoldSource.DECISION)]
        warnings: list[Note] = []
        if holds:
            detail = "; ".join(holds)
            if not force:
                raise DecisionRefusedError("live_hold", detail)
            warnings.append(Note("force_over_hold", detail))
        if (current.scan_verdict or "").strip().lower() == "keep":
            blockers = list(current.scan_verdict_blockers or [])
            real_blockers = [b for b in blockers if b != "human_decision"]
            if real_blockers or "human_decision" not in blockers:
                if not force:
                    detail = (
                        f"blocked by {', '.join(real_blockers)} guard evidence"
                        if real_blockers
                        else "guard evidence says do not prune"
                    )
                    raise DecisionRefusedError("keep_verdict", detail)
                warnings.append(Note("force_over_keep"))
        return warnings

    def _keep_alive_replay(
        self,
        current: Recommendation,
        act: DecisionAction,
        actor: str,
        reason: str,
        expiry: str | None,
        owner: str | None,
    ) -> bool:
        """Whether this keep-alive repeats the standing hold, so it replays."""
        if not (
            act == DecisionAction.KEEP_ALIVE
            and current.state == RecommendationState.REJECTED
            and current.events
            and current.events[-1].action == DecisionAction.KEEP_ALIVE
            and current.events[-1].actor == actor
            and current.events[-1].reason == reason
            and (current.events[-1].expires_at or None) == expiry
        ):
            return False
        return owner_of(current.events[-1]) == (owner or actor)

    def _record_with_warnings(
        self,
        tx: DecisionTx,
        adapter: str,
        table: str,
        column: str,
        actor: str,
        act: DecisionAction,
        reason: str,
        expiry: str | None,
        force: bool,
        request_id: str | None,
        request_hash: str | None,
        warnings: Sequence[Note],
        owner: str | None,
    ) -> Recommendation:
        """Record through the transition check, carrying gate warnings on failure."""
        try:
            return self._decide_in_tx(
                tx,
                adapter,
                table,
                column,
                actor=actor,
                action=act,
                reason=reason,
                expires_at=expiry,
                force=force,
                request_id=request_id,
                request_hash=request_hash,
                owner=owner,
            )
        except IllegalTransitionError as exc:
            if warnings:
                raise DecisionFailedError(str(exc), warnings=warnings) from exc
            raise

    def _outcome_for_recorded(
        self,
        recorded: Recommendation,
        act: DecisionAction,
        adapter: str,
        table: str,
        column: str,
        warnings: Sequence[Note],
    ) -> DecisionOutcome:
        """Outcome for a fresh decision, confirmed with a read-back."""
        try:
            with self._decisions.transaction(write=False) as tx:
                updated = tx.latest_recommendation(adapter, table, column)
        except StoreBusyError as exc:
            raise DecisionRecordedUnconfirmedError() from exc
        if updated is None or not updated.events:
            raise DecisionRecordedUnconfirmedError()
        return DecisionOutcome(
            recommendation=updated,
            action=act,
            event=updated.events[-1],
            replayed=False,
            warnings=list(warnings),
        )

    def decision_followups(
        self,
        outcome: DecisionOutcome,
    ) -> Sequence[Note]:
        """Longer-hold and reopen notes for a decided outcome.

        The command calls this after printing the success line and
        prints the returned notes. The notes read the outcome's
        event history only; the reopen pre-decision hold is
        derived from the outcome's
        event history: a reopen out of REJECTED drops only the
        keep-alive it directly follows, so when nothing remains,
        that event is the lifted hold.

        Args:
            outcome: Decided outcome to annotate.

        Returns:
            Follow-up notes to print.
        """
        rec = outcome.recommendation
        if outcome.action == DecisionAction.KEEP_ALIVE:
            return self._keep_alive_followups(rec)
        if outcome.action == DecisionAction.REOPEN:
            return self._reopen_followups(outcome)
        return []

    def _keep_alive_followups(
        self,
        rec: Recommendation,
    ) -> Sequence[Note]:
        effective = decision_hold_event(rec)
        recorded = rec.events[-1] if rec.events else None
        if effective is not None and recorded is not None and effective is not recorded:
            owner, _, _ = original_hold_parts(effective)
            return [
                Note(
                    "longer_hold",
                    fields={"owner": owner, "until": effective.expires_at or ""},
                )
            ]
        return []

    def _reopen_followups(
        self,
        outcome: DecisionOutcome,
    ) -> Sequence[Note]:
        rec = outcome.recommendation
        remaining = decision_hold_event(rec)
        if remaining is not None:
            owner, _, _ = original_hold_parts(remaining)
            return [
                Note(
                    "reopen_hold_remains",
                    fields={"owner": owner, "until": remaining.expires_at or ""},
                )
            ]
        held_before = self._dropped_hold(outcome)
        if held_before is None:
            return []
        owner, _, _ = original_hold_parts(held_before)
        return [Note("reopen_lifted_hold", fields={"owner": owner})]

    def _dropped_hold(self, outcome: DecisionOutcome) -> DecisionEvent | None:
        """The live KEEP_ALIVE a reopen dropped, if any.

        The new event is the outcome's event; the hold it dropped is
        the KEEP_ALIVE directly before it, when the reopen is out of
        REJECTED. A replay has no new event, so nothing was dropped.
        """
        event = outcome.event
        if event is None:
            return None
        rec = outcome.recommendation
        idx = next((i for i, e in enumerate(rec.events) if e is event), None)
        if idx is None or idx == 0:
            return None
        if event.action != DecisionAction.REOPEN:
            return None
        if event.prev_state != RecommendationState.REJECTED:
            return None
        prev = rec.events[idx - 1]
        if prev.action != DecisionAction.KEEP_ALIVE or decision_expired(prev.expires_at):
            return None
        return prev

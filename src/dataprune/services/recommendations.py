# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision rules over a DecisionRepo.

The recommendation service owns the decision rules; the SQLite facade
delegates to it. It talks to storage only through the ``DecisionRepo``
protocol, never through a concrete backend. Outcome types live in
``recommendation_types``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime

from dataprune.core.decision_policy import carried_root_seq, rekey_transition
from dataprune.core.expiry import decision_expired, utc_now_iso
from dataprune.core.hold_resolver import decision_hold_event, decision_holds
from dataprune.core.keep_alive.holds import (
    RekeyItem,
    decision_row_kind,
    rekey_group_proof,
)
from dataprune.core.keep_alive.owners import owner_for_record, owner_of
from dataprune.core.models import EvidenceCard
from dataprune.core.recommendations import (
    REJECT_EXPIRED_MARKER,
    REKEY_CARRIED_REASON_PREFIX,
    REKEY_MERGED_REASON_PREFIX,
    REKEY_RESET_REASON,
    REKEY_RETIRE_REQUEST_PREFIX,
    REKEY_SUBSUMED_REASON_PREFIX,
    TRANSITIONS,
    DecisionAction,
    DecisionEvent,
    DecisionOrigin,
    IllegalTransitionError,
    ObservationResult,
    Recommendation,
    RecommendationNotFoundError,
    RecommendationState,
    UnevaluatedAcknowledgement,
    legal_actions,
    live_keep_alive_hold,
    operative_reject,
    original_hold_parts,
)
from dataprune.core.runs import RunRecord, StoredRun
from dataprune.services.errors import (
    DecisionInputError,
    EmitRecheckRefusalError,
    HoldImportRefusedError,
    RekeyRefusedError,
)
from dataprune.services.recommendation_decisions import DecisionEngine
from dataprune.services.recommendation_emit import EmitEngine
from dataprune.services.recommendation_expiry import ExpiryEngine
from dataprune.services.recommendation_proposals import ProposalEngine
from dataprune.services.recommendation_resolvers import RecommendationResolver
from dataprune.services.recommendation_types import (
    DecisionCommand,
    DecisionFailedError,
    DecisionOutcome,
    EmitSelection,
    HoldImportEntry,
    HoldImportResult,
    KeepAliveReentryOutcome,
    Note,
    RecommendationRef,
    ReentryNote,
    RejectionReentryOutcome,
    _live_hold_over_expired_reject,
)
from dataprune.storage.contracts import (
    DecisionRepo,
    DecisionTx,
    NewDecisionEvent,
    RunKey,
    StoreBusyError,
    StoreReadOnlyError,
    StoreUnavailableError,
    WriteStepStatus,
)

__all__ = [
    "DecisionCommand",
    "DecisionFailedError",
    "DecisionOutcome",
    "EmitSelection",
    "HoldImportEntry",
    "HoldImportResult",
    "KeepAliveReentryOutcome",
    "Note",
    "RecommendationRef",
    "RecommendationService",
    "ReentryNote",
    "RejectionReentryOutcome",
]

logger = logging.getLogger(__name__)


def _replace_rekey_status(item: RekeyItem, status: str) -> RekeyItem:
    """The item with an applied status (its plan is otherwise unchanged)."""
    return item._replace(status=status)


def _read_group(tx: DecisionTx, adapter: str, table: str, column: str) -> list[Recommendation]:
    """Every generation of one column, in generation order, inside ``tx``."""
    group = [row for row in tx.recommendations(adapter, table) if row.column == column]
    group.sort(key=lambda row: row.generation)
    return group


def _retire_group(
    tx: DecisionTx,
    group: list[Recommendation],
    target: str,
    column: str,
    actor: str,
    prefix: str = REKEY_SUBSUMED_REASON_PREFIX,
) -> None:
    """Retire a subsumed group to proposed, keeping its history.

    Each flagged row reopens to proposed; when a hold still
    stands after that reopen (it followed a rejection, so the
    reopen did not drop it), a LIFT ends it. The post-reopen
    view is built locally from the appended event, never by
    re-reading the group. Every retire event carries the
    structural marker in its request id (the CLI never writes
    request ids), so the removal report can tell a retired
    row from a manual reopen whatever its reason says.
    """
    reason = f"{prefix}{target}.{column}"
    for row in group:
        if decision_row_kind(row) is None:
            continue
        current = row
        if current.state != RecommendationState.PROPOSED:
            seq_before = current.events[-1].seq if current.events else 0
            reopened = tx.append_event(
                current.id,
                NewDecisionEvent(
                    actor=actor,
                    recorded_at=utc_now_iso(),
                    action=DecisionAction.REOPEN,
                    reason=reason,
                    prev_state=current.state,
                    new_state=RecommendationState.PROPOSED,
                    expires_at=None,
                    origin=DecisionOrigin.REKEY,
                    request_id=(
                        f"{REKEY_RETIRE_REQUEST_PREFIX}{current.id}"
                        f":{seq_before}:{DecisionAction.REOPEN.value}"
                    ),
                    request_hash=REKEY_RETIRE_REQUEST_PREFIX,
                ),
            )
            current = replace(
                current,
                state=RecommendationState.PROPOSED,
                events=[*row.events, reopened],
            )
        if live_keep_alive_hold(current) is not None:
            seq_before = current.events[-1].seq if current.events else 0
            tx.append_event(
                current.id,
                NewDecisionEvent(
                    actor=actor,
                    recorded_at=utc_now_iso(),
                    action=DecisionAction.LIFT,
                    reason=reason,
                    prev_state=RecommendationState.PROPOSED,
                    new_state=RecommendationState.PROPOSED,
                    expires_at=None,
                    origin=DecisionOrigin.REKEY,
                    request_id=(
                        f"{REKEY_RETIRE_REQUEST_PREFIX}{current.id}"
                        f":{seq_before}:{DecisionAction.LIFT.value}"
                    ),
                    request_hash=REKEY_RETIRE_REQUEST_PREFIX,
                ),
            )


def _import_replay(current: Recommendation, entry: HoldImportEntry, actor: str) -> bool:
    """Whether an identical standing live keep holds the column, so the entry replays.

    Identical means the same effective reason and expiry with the
    same effective owner, on any unexpired keep of the current
    hold run.
    """
    want_owner = owner_for_record(entry.owner, actor) or actor
    for hold in decision_holds(current):
        event = hold.event
        if event is None:
            continue
        if (
            hold.reason == entry.reason
            and (hold.expires_at or None) == entry.expires_at
            and owner_of(event) == want_owner
        ):
            return True
    return False


def _would_record_replay(
    would_record: Sequence[HoldImportEntry], entry: HoldImportEntry, actor: str
) -> bool:
    """Whether a dry-run entry repeats an earlier would-record entry.

    The same identity `_import_replay` uses: the same target with
    the same reason, expiry, and effective owner.
    """
    want_owner = owner_for_record(entry.owner, actor) or actor
    return any(
        prior.adapter == entry.adapter
        and prior.table == entry.table
        and prior.column == entry.column
        and prior.reason == entry.reason
        and prior.expires_at == entry.expires_at
        and (owner_for_record(prior.owner, actor) or actor) == want_owner
        for prior in would_record
    )


def _import_misses(tx: DecisionTx, entries: Sequence[HoldImportEntry]) -> list[str]:
    """Per-entry target miss lines, in entry order.

    Only a missing recommendation sends the user to a scan: an
    emitted column reopens instead.
    """
    misses: list[str] = []
    for entry in entries:
        current = tx.latest_recommendation(entry.adapter, entry.table, entry.column)
        if current is None:
            misses.append(
                f"{entry.adapter}.{entry.table}.{entry.column}: no recommendation — "
                "scan first, or use the stored spelling"
            )
        elif DecisionAction.KEEP_ALIVE not in TRANSITIONS[current.state]:
            misses.append(
                f"{entry.adapter}.{entry.table}.{entry.column}: already emitted — "
                "reopen it before recording a hold"
            )
    return misses


def _emit_batch_fingerprint(
    latest: Mapping[str, Recommendation],
    currency_seq: int | None,
    columns: Collection[str],
) -> str:
    """Fingerprint of a batch snapshot: decisions and currency.

    Covers everything the snapshot validation depended on, per
    rendered column: decision generation, last event seq, state
    and absence — plus the latest attempt seq. Any movement in
    any of them changes the fingerprint. Other columns are out
    of scope: a change to a column emit does not render cannot
    leak a DROP.
    """
    entries: dict[str, dict[str, int | str | None] | None] = {}
    for column in sorted(columns):
        current = latest.get(column)
        if current is None:
            entries[column] = None
        else:
            entries[column] = {
                "generation": current.generation,
                "last_seq": current.events[-1].seq if current.events else None,
                "state": current.state.value,
                "absent": current.absent_since_run_id,
            }
    payload = {"columns": entries, "currency_seq": currency_seq}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    return f"sha256:{digest}"


class RecommendationService:
    """Decision rules over a DecisionRepo."""

    def __init__(
        self,
        decisions: DecisionRepo,
        resolver: RecommendationResolver | None = None,
    ) -> None:
        self._decisions = decisions
        self._resolver = resolver
        self._proposal_engine = ProposalEngine(self._decisions)
        self._decision_engine = DecisionEngine(
            self._decisions,
            self._resolver,
            decide_in_tx=self._decide_in_tx,
            listing=self,
        )
        self._emit_engine = EmitEngine(self._decisions)
        self._expiry_engine = ExpiryEngine(self._decisions)

    def events(self, adapter: str, table: str, column: str) -> list[DecisionEvent]:
        """Audit events for a column across all generations, oldest first.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to read.

        Returns:
            Decision events, oldest first.
        """
        return self._emit_engine.events(adapter, table, column)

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
        return self._emit_engine.get(adapter, table, column, schema_fingerprint)

    def list(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        state: RecommendationState | str | None = None,
    ) -> Sequence[Recommendation]:
        """Recommendations, optionally filtered by adapter, table, and state.

        Args:
            adapter: Adapter to filter by, or None for all.
            table: Table to filter by, or None for all.
            state: State to filter by, or None for all.

        Returns:
            Matching recommendations in store order.
        """
        return self._emit_engine.list(adapter=adapter, table=table, state=state)

    def recommendation_tables(self, adapter: str) -> Sequence[str]:
        """Distinct table spellings with recommendations for an adapter, sorted.

        Args:
            adapter: Adapter to list tables for.

        Returns:
            Distinct stored table spellings, sorted.
        """
        return self._emit_engine.recommendation_tables(adapter)

    def recommendations_refreshed(self, key: RunKey) -> bool:
        """Whether the refresh ledger already has this key (run id, adapter, table).

        Args:
            key: Refresh-ledger key.

        Returns:
            True when the key is in the ledger.
        """
        return self._emit_engine.recommendations_refreshed(key)

    def refreshed_run_seq(self, key: RunKey) -> int | None:
        """Seq of the attempt that refreshed this key, or None.

        Args:
            key: Refresh-ledger key.

        Returns:
            Refreshing attempt's seq, or None when the key is absent.
        """
        return self._emit_engine.refreshed_run_seq(key)

    def refreshed_runs(self, adapter: str, table: str) -> dict[str, int]:
        """Every run that refreshed the table's recommendations.

        Args:
            adapter: Adapter holding the table.
            table: Table to read.

        Returns:
            Run id to the seq of the attempt that refreshed it.
        """
        return self._emit_engine.refreshed_runs(adapter, table)

    def refreshed_by_newer_run(self, adapter: str, table: str, run_seq: int) -> bool:
        """Whether a newer run already refreshed recommendations for the table.

        Args:
            adapter: Adapter holding the table.
            table: Table to check.
            run_seq: Seq of the run asking.

        Returns:
            True when a newer run refreshed the table.
        """
        return self._emit_engine.refreshed_by_newer_run(adapter, table, run_seq)

    def latest_by_column(self, adapter: str, table: str) -> dict[str, Recommendation]:
        """Latest recommendation per column, by generation (list order).

        Args:
            adapter: Adapter holding the table.
            table: Table to read.

        Returns:
            Latest recommendation by column.
        """
        return self._emit_engine.latest_by_column(adapter, table)

    def approved_columns(
        self,
        adapter: str,
        table: str,
        *,
        schema_fingerprint: str | None = None,
        include_emitted: bool = False,
    ) -> Sequence[str]:
        """Approved columns for a table: emittable, present, and not withheld.

        A column counts when its latest recommendation is APPROVED (or
        EMITTED with ``include_emitted``), present in the latest scan,
        matching ``schema_fingerprint`` when given, and not withheld by a
        KEEP or ALREADY_SCHEDULED verdict.

        Args:
            adapter: Adapter holding the table.
            table: Table to read.
            schema_fingerprint: Fingerprint to match, or None for any.
            include_emitted: Count EMITTED columns alongside APPROVED ones.

        Returns:
            Sorted approved column names.
        """
        return self._emit_engine.approved_columns(
            adapter,
            table,
            schema_fingerprint=schema_fingerprint,
            include_emitted=include_emitted,
        )

    def select_for_emit(
        self,
        record: RunRecord,
        *,
        schema_fingerprint: str | None,
        include_emitted: bool = False,
    ) -> EmitSelection:
        """A run's emit/checklist selection: approved columns plus every withhold.

        The approval list comes from ``approved_columns``; the
        withholds come from the store (live decision holds, absence,
        KEEP and ALREADY_SCHEDULED verdicts, operative rejections).
        Storage errors propagate as-is.

        Args:
            record: Run record to select for.
            schema_fingerprint: Fingerprint to match, or None for any.
            include_emitted: Count EMITTED columns alongside APPROVED ones.

        Returns:
            Emit selection with approved columns and every withhold.
        """
        return self._emit_engine.select_for_emit(
            record,
            schema_fingerprint=schema_fingerprint,
            include_emitted=include_emitted,
        )

    def reenter_expired_keep_alives(
        self,
        adapter: str,
        table: str,
        columns: Collection[str],
        *,
        now: datetime | None = None,
    ) -> KeepAliveReentryOutcome:
        """Note expired keep-alive decisions back to review.

        A check failure is logged and skipped, never fatal.
        ``reentered`` counts the re-entries; ``reject_credited``
        counts the re-entries that credit the reject (the reject
        ran out last). The caller prints the keep-alive line
        before the rejection re-entry, so a rejection check's
        warning never precedes it.

        Args:
            adapter: Adapter holding the table.
            table: Table to re-enter.
            columns: Columns to check.
            now: Instant to judge expiry against; None reads the live clock.

        Returns:
            Keep-alive re-entry counts.
        """
        unique = list(dict.fromkeys(columns))
        reentered = 0
        reject_credited = 0
        for column in unique:
            try:
                before = self.get(adapter, table, column)
                updated = self.note_keep_alive_expired(adapter, table, column, now=now)
            except Exception as e:
                logger.warning("Failed to check keep-alive expiry for '%s': %s", column, e)
                continue
            if (
                updated is not None
                and before is not None
                and before.state.value != updated.state.value
                and updated.state == RecommendationState.PROPOSED
            ):
                last_reason = updated.events[-1].reason if updated.events else ""
                if (last_reason or "").startswith(REJECT_EXPIRED_MARKER):
                    reject_credited += 1
                else:
                    reentered += 1
        return KeepAliveReentryOutcome(reentered=reentered, reject_credited=reject_credited)

    def reenter_expired_rejections(
        self,
        adapter: str,
        table: str,
        columns: Collection[str],
        *,
        now: datetime | None = None,
    ) -> RejectionReentryOutcome:
        """Note expired rejections back to review.

        A rejection under a live decision hold is not
        re-entered; it records a note. A check failure is
        logged and skipped, never fatal. ``reject_credited``
        counts the re-entries.

        Args:
            adapter: Adapter holding the table.
            table: Table to re-enter.
            columns: Columns to check.
            now: Instant to judge expiry against; None reads the live clock.

        Returns:
            Rejection re-entry counts and hold notes.
        """
        unique = list(dict.fromkeys(columns))
        reject_credited = 0
        notes: list[ReentryNote] = []
        for column in unique:
            try:
                before = self.get(adapter, table, column)
                updated = self.note_reject_expired(adapter, table, column, now=now)
            except Exception as e:
                logger.warning("Failed to check rejection expiry for '%s': %s", column, e)
                continue
            if (
                updated is not None
                and before is not None
                and before.state.value != updated.state.value
                and updated.state == RecommendationState.PROPOSED
            ):
                reject_credited += 1
                continue
            hold = _live_hold_over_expired_reject(before, now=now)
            if hold is not None:
                owner, _, _ = original_hold_parts(hold)
                notes.append(
                    ReentryNote(
                        column=column,
                        kind="live-hold",
                        owner=owner,
                        expires_at=hold.expires_at,
                    )
                )
        return RejectionReentryOutcome(reject_credited=reject_credited, notes=notes)

    def decide(self, command: DecisionCommand) -> DecisionOutcome:
        """Record one human decision: gates, replay and record in one transaction.

        Args:
            command: Decision to record.

        Returns:
            Outcome with the decided row, event, replay flag, and notes.

        Raises:
            DecisionInputError: Unresolved actor, blank reason, PROPOSE,
                or past keep-alive expiry.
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
        return self._decision_engine.decide(command)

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
        return self._decision_engine.record_decision(
            adapter,
            table,
            column,
            actor=actor,
            action=action,
            reason=reason,
            expires_at=expires_at,
            force=force,
            _tx=_tx,
        )

    def decision_followups(
        self,
        outcome: DecisionOutcome,
    ) -> Sequence[Note]:
        """Longer-hold and reopen notes for a decided outcome.

        Args:
            outcome: Decided outcome to annotate.

        Returns:
            Follow-up notes to print.
        """
        return self._decision_engine.decision_followups(outcome)

    def import_keep_alives(
        self,
        entries: Sequence[HoldImportEntry],
        *,
        actor: str,
        dry_run: bool = False,
    ) -> Sequence[HoldImportResult]:
        """Record one audited hold per entry, in one transaction.

        Every entry's target is checked before anything records: a
        missing recommendation or an emitted column refuses the
        whole import, naming every refused entry. Each surviving
        entry then records through the same transition-checked
        ``_decide_in_tx`` a decision uses, or replays when an
        identical standing live keep already holds the column. Any
        failure rolls back everything. With ``dry_run`` the checks
        and the replay detection run in a read transaction and
        nothing records.

        Args:
            entries: Validated entries to import.
            actor: Operator running the import.
            dry_run: Check and detect replays without recording.

        Returns:
            Per-entry results in entry order.

        Raises:
            DecisionInputError: Unresolved actor or a blank reason.
            HoldImportRefusedError: A target is missing or emitted.
        """
        actor = actor.strip()
        if not actor:
            raise DecisionInputError(
                "hold import requires a resolved actor, got empty", usage=False
            )
        normalized = []
        for entry in entries:
            reason = entry.reason.strip()
            if not reason:
                raise DecisionInputError(
                    "hold import requires a reason for "
                    f"{entry.adapter}.{entry.table}.{entry.column} "
                    "— a hold without a reason is not auditable",
                    usage=False,
                )
            normalized.append(replace(entry, reason=reason))
        with self._decisions.transaction(write=not dry_run) as tx:
            misses = _import_misses(tx, normalized)
            if misses:
                total = "entry" if len(normalized) == 1 else "entries"
                raise HoldImportRefusedError(
                    f"Refusing the hold import: {len(misses)} of {len(normalized)} "
                    f"{total} refused, nothing was recorded.\n"
                    + "\n".join(f"  {miss}" for miss in misses),
                )
            results: list[HoldImportResult] = []
            would_record: list[HoldImportEntry] = []
            for entry in normalized:
                current = tx.latest_recommendation(entry.adapter, entry.table, entry.column)
                assert current is not None
                if _import_replay(current, entry, actor) or (
                    dry_run and _would_record_replay(would_record, entry, actor)
                ):
                    results.append(HoldImportResult(entry=entry, replayed=True))
                    continue
                if not dry_run:
                    self._decide_in_tx(
                        tx,
                        entry.adapter,
                        entry.table,
                        entry.column,
                        actor=actor,
                        action=DecisionAction.KEEP_ALIVE,
                        reason=entry.reason,
                        expires_at=entry.expires_at,
                        force=False,
                        request_id=None,
                        request_hash=None,
                        owner=owner_for_record(entry.owner, actor),
                    )
                else:
                    would_record.append(entry)
                results.append(HoldImportResult(entry=entry, replayed=False))
        return results

    def check_import_targets(self, entries: Sequence[HoldImportEntry]) -> Sequence[str]:
        """Target miss lines for validated entries, without recording.

        A read-only pre-check so the CLI lists missing targets in
        the same refusal as the static entry checks; the import
        re-checks under the write lock.

        Args:
            entries: Validated entries to check.

        Returns:
            Miss lines in entry order.
        """
        with self._decisions.transaction(write=False) as tx:
            return _import_misses(tx, entries)

    def _decide_in_tx(
        self,
        tx: DecisionTx,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str,
        action: DecisionAction,
        reason: str,
        expires_at: str | None,
        force: bool,
        request_id: str | None = None,
        request_hash: str | None = None,
        owner: str | None = None,
    ) -> Recommendation:
        """The decision rule inside a transaction: check, then append the event."""
        current = tx.latest_recommendation(adapter, table, column)
        if current is None:
            raise RecommendationNotFoundError(
                f"no recommendation for {adapter}.{table}.{column} — scan first",
            )
        if (
            action in (DecisionAction.APPROVE, DecisionAction.EMIT)
            and current.absent_since_run_id is not None
        ):
            raise IllegalTransitionError(
                f"cannot {action.value} {adapter}.{table}.{column}: not in latest scan"
                f" (absent since run {current.absent_since_run_id}) — approval and emit"
                " are withheld until it reappears",
            )
        allowed = TRANSITIONS[current.state]
        if action not in allowed:
            raise IllegalTransitionError(
                f"cannot {action.value} {adapter}.{table}.{column} from {current.state.value};"
                f" legal from here: "
                f"{', '.join(a.value for a in legal_actions(current.state)) or 'none — terminal'}",
            )
        new_state = allowed[action]
        if action == DecisionAction.LIFT and current.state == RecommendationState.REJECTED:
            rej = operative_reject(current.events)
            if rej is not None and not decision_expired(rej.expires_at):
                # The lift ends the hold, not the snooze: a live reject
                # keeps the column rejected.
                new_state = RecommendationState.REJECTED
        tx.append_event(
            current.id,
            NewDecisionEvent(
                actor=actor,
                recorded_at=utc_now_iso(),
                action=action,
                reason=reason,
                prev_state=current.state,
                new_state=new_state,
                expires_at=expires_at,
                origin=DecisionOrigin.HUMAN,
                force=force,
                request_id=request_id,
                request_hash=request_hash,
                owner=owner,
            ),
        )
        updated = tx.latest_recommendation(adapter, table, column)
        assert updated is not None
        return updated

    @staticmethod
    def _recheck_emit(
        current: Recommendation,
        column: str,
        *,
        expected_version: tuple[int, int | None] | None,
    ) -> None:
        """Recheck holds, absence, and version inside the recording transaction.

        Runs after the duplicate check and before the EMIT append, in
        the same transaction, so nothing can land between the check
        and the event. A missing expected version skips only the
        version check: direct callers without a selection have no
        version to compare, while state is still checked by the
        decision rule below.

        Raises:
            EmitRecheckRefusalError: A hold landed, the column went
                absent, or the recommendation changed since selection.
        """
        if current.absent_since_run_id is not None:
            raise EmitRecheckRefusalError(f"absent since run {current.absent_since_run_id}")
        hold = decision_hold_event(current)
        if hold is not None:
            detail = f": {hold.reason}" if hold.reason else ""
            raise EmitRecheckRefusalError(f"live keep-alive decision hold{detail}")
        if expected_version is not None:
            actual = (
                current.generation,
                current.events[-1].seq if current.events else None,
            )
            if actual != expected_version:
                raise EmitRecheckRefusalError("recommendation changed since selection")

    @contextmanager
    def publication_transaction(self) -> Iterator[None]:
        """Hold a write transaction that blocks concurrent decision writers.

        The transaction covers the final validation and line
        assembly: no decision can commit between the check and the
        assembled lines. Reads inside it (via ``transaction(write=False)``)
        join it; nothing writes, so exiting rolls back and
        releases the lock. The lines print after the transaction
        exits, so a decision landing while output prints is caught
        by the caller's post-print recheck, not by this lock. A store
        already held by another writer raises ``StoreBusyError``
        after the busy timeout — the caller refuses cleanly.
        """
        with self._decisions.transaction(write=True):
            yield

    def record_emit_once(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str,
        reason: str,
        run_id: str,
        expected_version: tuple[int, int | None] | None = None,
        run_currency_check: Callable[[], int | None] | None = None,
    ) -> Recommendation | None:
        """Record one EMIT per run while EMITTED, atomically.

        The duplicate check and the insert share one IMMEDIATE
        transaction, so two emits racing on the same run record exactly
        one event. Returns None when this run already has an EMIT event
        (no duplicate, no error). A reopen deliberately records another.
        Raises like record_decision() otherwise. Before the append,
        the same transaction rechecks holds, absence, and (when the
        caller passes one) the selection-time version, so a hold or
        a changed recommendation landing after selection refuses
        instead of emitting.

        The unit runs through the repo's transaction helper, which
        opens a fresh BEGIN IMMEDIATE per attempt: a failure before
        the duplicate check (a failed BEGIN, or a failed
        duplicate-check read) surfaces without a retry, while a
        failed insert or commit retries once after a verify for a
        concurrent EMIT — the verify sees a concurrent emit of the
        same run landing in between instead of recording a second
        EMIT. Storage errors propagate as-is; the facade unwraps them.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to emit.
            actor: Human behind the emission.
            reason: Auditable reason for the emission.
            run_id: Run being emitted.
            expected_version: Selection-time (generation, last event seq),
                or None for no version recheck.
            run_currency_check: Currency check for the selected run,
                or None for no currency check. When given, it runs
                first inside the transaction and refuses when the
                selected attempt is no longer the latest run for the
                table (a newer crashed or successful scan committed
                since selection, same run id or not). Returns the
                latest attempt seq.

        Returns:
            Updated recommendation row, or None when this run already
            has an EMIT event.

        Raises:
            ValueError: Empty actor or reason.
            IllegalTransitionError: The action is not legal from the state.
            RecommendationNotFoundError: No recommendation for the column.
            EmitRecheckRefusalError: A recheck refused the emission.
        """
        suffix = f"for run {run_id}"
        for _attempt in (1, 2):
            # Whether the duplicate check passed: a failure before it
            # is never retried; only a failed insert or commit retries.
            checked = False
            try:
                with self._decisions.transaction(write=True) as tx:
                    if run_currency_check is not None:
                        run_currency_check()
                    current = tx.latest_recommendation(adapter, table, column)
                    last_seq = (
                        current.events[-1].seq if current is not None and current.events else None
                    )
                    # A reopened column returns to APPROVED, so its earlier EMIT event must
                    # not block recording the new emission; only skip when already EMITTED.
                    if current is not None and current.state == RecommendationState.EMITTED:
                        for event in current.events:
                            if event.action == DecisionAction.EMIT and (
                                event.reason or ""
                            ).endswith(suffix):
                                # No writes yet: the commit on exit is a no-op.
                                return None
                    checked = True
                    if current is not None:
                        self._recheck_emit(
                            current,
                            column,
                            expected_version=expected_version,
                        )
                    return self.record_decision(
                        adapter,
                        table,
                        column,
                        actor=actor,
                        action=DecisionAction.EMIT,
                        reason=f"{reason} {suffix}",
                        _tx=tx,
                    )
            except StoreUnavailableError:
                if not checked:
                    raise
                # Did the attempt land despite the error? If the
                # insert or commit failed but an EMIT for this run
                # landed anyway (a concurrent emit), report
                # success, not a miss. Only an EMIT newer than the
                # duplicate check counts: an older one for this
                # run predates a reopen, not our write. A blind
                # retry here would record a duplicate EMIT.
                verify = self.get(adapter, table, column)
                if (
                    verify is not None
                    and verify.state == RecommendationState.EMITTED
                    and any(
                        event.action == DecisionAction.EMIT
                        and (event.reason or "").endswith(suffix)
                        and event.seq is not None
                        and (last_seq is None or event.seq > last_seq)
                        for event in verify.events
                    )
                ):
                    return verify
                # Nothing landed: retry the whole unit below.
                if _attempt == 1:
                    continue
                raise
        # Unreachable: every path above returns, raises, or continues.
        raise AssertionError("record_emit_once: retry loop fell through")

    def snapshot_emit_batch(
        self,
        adapter: str,
        table: str,
        columns: Collection[str],
        *,
        run_currency_check: Callable[[], int | None] | None = None,
    ) -> str:
        """Validate rendered columns against one consistent snapshot; return its fingerprint.

        Runs after the recording loop, immediately before the buffered
        output prints. Decisions are read via ``latest_by_column``
        (the rows, then events and presence per row); run currency
        is read once. A hold landing after a column's own recording
        transaction, a reopen, an absence, or a newer attempt refuses
        the whole batch, not just the column it landed on.

        Args:
            adapter: Adapter holding the table.
            table: Table holding the columns.
            columns: Rendered columns to validate.
            run_currency_check: Currency check for the selected
                attempt, or None for no currency check. When given,
                it runs first and refuses when the selected attempt
                is no longer the latest run for the table. Returns
                the latest attempt seq.

        Returns:
            Fingerprint of the snapshot, for verify_emit_snapshot.

        Raises:
            EmitRecheckRefusalError: A column changed after recording,
                or the attempt is no longer the latest, or the
                decision listing could not be read (a busy or
                read-only storage failure propagates unchanged).
        """
        try:
            latest = self.latest_by_column(adapter, table)
        except (StoreBusyError, StoreReadOnlyError):
            raise
        except Exception as exc:
            raise EmitRecheckRefusalError(str(exc)) from exc
        currency_seq = run_currency_check() if run_currency_check is not None else None

        for column in columns:
            current = latest.get(column)
            if current is None:
                raise EmitRecheckRefusalError(f"recommendation for {column} is gone")
            if current.state != RecommendationState.EMITTED:
                raise EmitRecheckRefusalError(
                    f"recommendation for {column} is no longer EMITTED "
                    f"(state {current.state.value})"
                )
            try:
                self._recheck_emit(
                    current,
                    column,
                    expected_version=None,
                )
            except EmitRecheckRefusalError as e:
                # Name the column, like the per-column refusals do:
                # with many rendered columns the operator must be
                # able to find the one that changed.
                raise EmitRecheckRefusalError(f"cannot emit {column}: {e.reason}") from e
        return _emit_batch_fingerprint(latest, currency_seq, columns)

    def verify_emit_snapshot(
        self,
        adapter: str,
        table: str,
        columns: Collection[str],
        *,
        run_currency_check: Callable[[], int | None] | None = None,
        fingerprint: str,
    ) -> None:
        """Re-verify the snapshot fingerprint immediately before printing.

        Reads in this order, so a change landing during an earlier
        read is still caught by a later one: decisions, then run
        currency, then run currency again. The second currency
        read catches a newer attempt landing after the first.
        Refuses if anything moved since validation (a newer
        attempt, a hold landing after validation, a reopen, an
        absence). The caller prints only after this passes.

        Args:
            adapter: Adapter holding the table.
            table: Table holding the columns.
            columns: Rendered columns to re-verify.
            run_currency_check: Currency check for the selected
                attempt, or None for no currency check.
            fingerprint: Fingerprint from snapshot_emit_batch.

        Raises:
            EmitRecheckRefusalError: Anything moved since validation,
                or the decision listing could not be read (a busy or
                read-only storage failure propagates unchanged).
        """
        try:
            latest = self.latest_by_column(adapter, table)
        except (StoreBusyError, StoreReadOnlyError):
            raise
        except Exception as exc:
            raise EmitRecheckRefusalError(str(exc)) from exc
        currency_seq = run_currency_check() if run_currency_check is not None else None
        currency_seq = run_currency_check() if run_currency_check is not None else None
        if _emit_batch_fingerprint(latest, currency_seq, columns) != fingerprint:
            raise EmitRecheckRefusalError(
                "emit inputs changed between validation and output; re-run emit"
            )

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
        return self._expiry_engine.note_keep_alive_expired(
            adapter, table, column, actor=actor, reason=reason, now=now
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
        return self._expiry_engine.note_reject_expired(
            adapter, table, column, actor=actor, reason=reason, now=now
        )

    def rekey_rows(
        self,
        adapter: str,
        items: Sequence[RekeyItem],
        *,
        actor: str,
        atomic: bool = False,
    ) -> Sequence[RekeyItem]:
        """Move store groups to their planned canonical keys, in one transaction.

        Each (table, column) group applies atomically inside the
        one write transaction: its generations and absence marker
        move together, so a partial re-key never lands. The
        group's planned proof (row ids with last event seqs) is
        re-checked first: a group that changed since planning
        reports ``changed`` and nothing in it moves, so a
        decision landing after planning is never overwritten.
        What happens to each group follows the decision policy's
        ``rekey_transition``, on the rows as they read inside the
        transaction, the same rule the plan used:

        - **No target row:** holds, rejections and emitted rows
          move keeping their decision. An approval resets: a
          REOPEN event, then the move, so an approval is never
          carried, while a live hold under it moves and stays
          live.
        - **The target holds only a proposal:** the group's
          standing decision (its hold, its rejection, or its
          approval and emission) is appended to the target's
          latest row, recorded as a rekey with the original
          decision's seq. The group's flagged rows then retire to
          proposed, their history kept.
        - **The target holds a decision:** it subsumes the group
          when it protects the column at least as long. Its live
          hold must last at least as long as the group's live
          hold, and its rejection, including one that resumes
          when a hold lapses, at least as long as the group's
          rejection (no expiry counts as longest); a group with
          neither is subsumed. The group's flagged rows retire to
          proposed with their history kept. A different or
          shorter decision is a conflict, left unchanged.

        Nothing is deleted. Any failure rolls the whole
        transaction back.
        Tag items pass through untouched.

        Args:
            adapter: Adapter holding the rows.
            items: Planned items (store items applied, the rest passed through).
            actor: Actor recording resets and retirements.
            atomic: Raise on the first changed or conflicting
                group, rolling back the whole transaction,
                instead of applying the rest around it.

        Returns:
            The items with applied statuses (``move``/``reset``/
            ``merge``/``subsumed``/``conflict``/``changed`` for
            store items).

        Raises:
            RekeyRefusedError: With ``atomic``, a group changed
                since planning or resolved to a conflict.
        """
        results: list[RekeyItem] = []
        with self._decisions.transaction(write=True) as tx:
            for item in items:
                if item.source != "store" or item.status not in (
                    "move",
                    "reset",
                    "subsumed",
                    "conflict",
                    "merge",
                ):
                    results.append(item)
                    continue
                if item.target is None:
                    results.append(item)
                    continue
                group = _read_group(tx, adapter, item.table, item.column)
                if not group or rekey_group_proof(group) != item.rows:
                    results.append(_replace_rekey_status(item, "changed"))
                    if atomic:
                        raise RekeyRefusedError(results)
                    continue
                target_group = _read_group(tx, adapter, item.target, item.column)
                step = rekey_transition(group[-1], target_group[-1] if target_group else None)
                applied = item._replace(
                    status=step.status, carried=tuple(e.action.value for e in step.carried)
                )
                if step.status == "conflict":
                    results.append(applied)
                    if atomic:
                        raise RekeyRefusedError(results)
                elif step.status == "subsumed":
                    _retire_group(tx, group, item.target, item.column, actor)
                    results.append(applied)
                elif step.status == "merge":
                    state = target_group[-1].state
                    for event in step.carried:
                        actor0, reason0, recorded0 = original_hold_parts(event)
                        new_state = TRANSITIONS[state][event.action]
                        tx.append_event(
                            target_group[-1].id,
                            NewDecisionEvent(
                                actor=actor,
                                recorded_at=utc_now_iso(),
                                action=event.action,
                                reason=(
                                    f"{REKEY_CARRIED_REASON_PREFIX}{item.table}.{item.column}: "
                                    f"{actor0} '{reason0}' ({recorded0})"
                                ),
                                prev_state=state,
                                new_state=new_state,
                                expires_at=event.expires_at,
                                force=event.force,
                                origin=DecisionOrigin.REKEY,
                                carried_from_seq=carried_root_seq(event),
                                owner=(
                                    owner_of(event)
                                    if event.action == DecisionAction.KEEP_ALIVE
                                    else None
                                ),
                            ),
                        )
                        state = new_state
                    _retire_group(
                        tx, group, item.target, item.column, actor, REKEY_MERGED_REASON_PREFIX
                    )
                    results.append(applied)
                else:
                    latest = group[-1]
                    if step.status == "reset":
                        tx.append_event(
                            latest.id,
                            NewDecisionEvent(
                                actor=actor,
                                recorded_at=utc_now_iso(),
                                action=DecisionAction.REOPEN,
                                reason=REKEY_RESET_REASON,
                                prev_state=latest.state,
                                new_state=RecommendationState.PROPOSED,
                                expires_at=None,
                                origin=DecisionOrigin.REKEY,
                            ),
                        )
                    tx.rekey_column(adapter, item.table, item.column, item.target)
                    results.append(applied)
        return results

    def record_unevaluated_acknowledgement(
        self,
        acknowledgement: UnevaluatedAcknowledgement,
    ) -> UnevaluatedAcknowledgement:
        """Record an emit-time acknowledgement; the reason is stored verbatim.

        Args:
            acknowledgement: Acknowledgement to record.

        Returns:
            Recorded acknowledgement, with the store-stamped seq.
        """
        return self._expiry_engine.record_unevaluated_acknowledgement(acknowledgement)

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
        return self._expiry_engine.unevaluated_acknowledgements(
            adapter=adapter, table=table, run_id=run_id
        )

    def propose(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        schema_fingerprint: str,
        run_id: str,
        candidate_commit: str | None = None,
        verdict: str | None = None,
        verdict_blockers: Sequence[str] | None = None,
        scheduled_source: str | None = None,
        relation_name: str | None = None,
        source_digest: str | None = None,
    ) -> Recommendation:
        """Propose one column in its own transaction.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to propose.
            schema_fingerprint: Fingerprint of the table's schema.
            run_id: Scan run proposing the column.
            candidate_commit: VCS commit for the tree, or None when unavailable.
            verdict: Scan verdict, or None when unknown.
            verdict_blockers: Guards behind the verdict.
            scheduled_source: List path behind an ALREADY_SCHEDULED verdict.
            relation_name: Physical relation observed, or None when unknown.
            source_digest: Digest of the warehouse source, or None when unknown.

        Returns:
            Proposed recommendation row.
        """
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-blank scan run id")
        return self._proposal_engine.propose(
            adapter,
            table,
            column,
            schema_fingerprint=schema_fingerprint,
            run_id=run_id,
            candidate_commit=candidate_commit,
            verdict=verdict,
            verdict_blockers=verdict_blockers,
            scheduled_source=scheduled_source,
            relation_name=relation_name,
            source_digest=source_digest,
        )

    def record_observation(
        self,
        adapter: str,
        table: str,
        columns: Mapping[str, str | None],
        *,
        schema_fingerprint: str,
        run_id: str,
        candidate_commit: str | None = None,
        verdicts: Mapping[str, str] | None = None,
        verdict_blockers: Mapping[str, Sequence[str]] | None = None,
        scheduled_sources: Mapping[str, str] | None = None,
        no_refresh: Collection[str] | None = None,
        relation_name: str | None = None,
        source_digest: str | None = None,
        now: datetime | None = None,
    ) -> ObservationResult:
        """Record one table's full column inventory: one transaction.

        Args:
            adapter: Adapter holding the table.
            table: Table to record.
            columns: Column inventory mapping names to types.
            schema_fingerprint: Fingerprint of the table's schema.
            run_id: Scan run recording the inventory.
            candidate_commit: VCS commit for the tree, or None when unavailable.
            verdicts: Scan verdicts by column.
            verdict_blockers: Verdict guards by column.
            scheduled_sources: List paths behind ALREADY_SCHEDULED verdicts.
            no_refresh: Columns whose stored verdict a check did not complete for.
            relation_name: Physical relation observed, or None when unknown.
            source_digest: Digest of the warehouse source, or None when unknown.
            now: Instant to judge carried holds and rejections against;
                None reads the live clock.

        Returns:
            Saved observation with new and unchanged counts.
        """
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-blank scan run id")
        return self._proposal_engine.record_observation(
            adapter,
            table,
            columns,
            schema_fingerprint=schema_fingerprint,
            run_id=run_id,
            candidate_commit=candidate_commit,
            verdicts=verdicts,
            verdict_blockers=verdict_blockers,
            scheduled_sources=scheduled_sources,
            no_refresh=no_refresh,
            relation_name=relation_name,
            source_digest=source_digest,
            now=now,
        )

    def apply_proposals(
        self,
        run: StoredRun,
        cards: Sequence[EvidenceCard],
        *,
        no_refresh: Collection[str] = (),
        now: datetime | None = None,
    ) -> tuple[WriteStepStatus, ObservationResult | None]:
        """Apply one run's proposals: one decision transaction for the table.

        Args:
            run: Stored run to apply.
            cards: Evidence cards for the run's columns.
            no_refresh: Columns whose stored verdict a check did not complete for.
            now: Instant to judge carried holds and rejections against;
                None reads the live clock.

        Returns:
            Step status and the saved observation; the observation is
            None when skipped or superseded.
        """
        return self._proposal_engine.apply_proposals(run, cards, no_refresh=no_refresh, now=now)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Per-column proposal steps for the recommendation service."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime

from dataprune.adapters._accessors import adapter_defines_hook, adapter_relation_absent
from dataprune.core.decision_policy import Proven, Unproven, scan_refresh
from dataprune.core.expiry import decision_expired, utc_now_iso
from dataprune.core.keep_alive.owners import owner_of
from dataprune.core.models import EvidenceCard
from dataprune.core.recommendations import (
    CARRIED_PREFIX,
    DecisionAction,
    DecisionOrigin,
    ObservationResult,
    Recommendation,
    RecommendationState,
    canonical_blockers,
    live_keep_alive_hold,
    normalize_adapter_name,
    normalized_place,
    original_hold_parts,
    places_match,
    reject_to_carry,
    schema_fingerprint_for_table,
)
from dataprune.core.runs import (
    StoredRun,
    StoredRunError,
    proposal_inputs_from_cards,
)
from dataprune.storage.contracts import (
    DecisionRepo,
    DecisionTx,
    NewDecisionEvent,
    NewRecommendation,
    RunKey,
    WriteStepStatus,
)


class ProposalEngine:
    """Per-column proposal steps over a DecisionRepo.

    Args:
        decisions: Decision store the steps read and write.
    """

    def __init__(self, decisions: DecisionRepo) -> None:
        self._decisions = decisions

    def _insert_proposal(
        self,
        tx: DecisionTx,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str,
        run_id: str,
        candidate_commit: str | None,
        now: str,
        verdict: str | None,
        verdict_blockers: Sequence[str] | None,
        scheduled_source: str | None,
        is_scheduled: bool,
        relation_name: str | None = None,
        source_digest: str | None = None,
    ) -> tuple[Recommendation | None, bool]:
        """Insert the first recommendation for a column."""
        if is_scheduled:
            # Never proposed: the removal is already scheduled, so
            # there is nothing to review.
            return None, False
        relation, digest = normalized_place(relation_name, source_digest)
        inserted = tx.insert_recommendation(
            NewRecommendation(
                adapter=adapter,
                table=table,
                column=column,
                schema_fingerprint=schema_fingerprint,
                generation=0,
                run_id=run_id,
                candidate_commit=candidate_commit,
                created_at=now,
                last_seen_run_id=run_id,
                scan_verdict=verdict,
                scan_verdict_blockers=tuple(verdict_blockers)
                if verdict_blockers is not None
                else None,
                scan_scheduled_source=scheduled_source,
                relation_name=relation,
                source_digest=digest,
            )
        )
        event = tx.append_event(
            inserted.id,
            NewDecisionEvent(
                actor="system",
                recorded_at=now,
                action=DecisionAction.PROPOSE,
                reason=f"proposed by scan run {run_id}",
                prev_state=None,
                new_state=RecommendationState.PROPOSED,
                expires_at=None,
                origin=DecisionOrigin.SCAN,
            ),
        )
        # The append bumped the stored version by one: the returned
        # row must carry the stored form, not the pre-append one.
        return dataclasses.replace(inserted, events=[event], version=inserted.version + 1), True

    def _touch_proposal(
        self,
        tx: DecisionTx,
        latest: Recommendation,
        run_id: str,
        now: str,
        verdict: str | None,
        verdict_blockers: Sequence[str] | None,
        scheduled_source: str | None,
        no_refresh: bool,
    ) -> tuple[Recommendation, bool]:
        """Refresh an existing row with the same schema."""
        # Same schema, continuously present: touch last-seen, never reset
        # decided state, except an approval a newer KEEP verdict supersedes.
        # The verdict still refreshes when given: it describes the latest
        # scan, not the decision. A missing verdict leaves the stored one,
        # and its blockers with it. The scheduled source only ever
        # describes a scheduled verdict: anything else clears it.
        # no_refresh (a check that did not complete) also leaves
        # the stored verdict: it applies only here, to an
        # existing row's refresh — never to a new row or a new
        # generation, which have no approval to lose.
        current = latest
        old_verdict = current.scan_verdict
        refresh = scan_refresh(
            current.state,
            old_verdict,
            verdict,
            current.scan_verdict_blockers,
            verdict_blockers,
            Unproven("no refresh")
            if no_refresh
            else Proven(verdict or "", tuple(verdict_blockers or ())),
        )
        effective_verdict = refresh.verdict
        verdict_blockers = refresh.blockers
        new_verdict = effective_verdict.strip().lower() if effective_verdict is not None else None
        supersede_reason = refresh.supersede_reason
        superseded = supersede_reason is not None
        tx.update_scan_fields(
            current.id,
            last_seen_run_id=run_id,
            verdict=effective_verdict,
            blockers=verdict_blockers,
            scheduled_source=(scheduled_source if new_verdict == "already_scheduled" else None),
        )
        events = list(current.events)
        state = current.state
        if superseded:
            events.append(
                tx.append_event(
                    current.id,
                    NewDecisionEvent(
                        actor="system",
                        recorded_at=now,
                        action=DecisionAction.PROPOSE,
                        reason=supersede_reason,
                        prev_state=RecommendationState.APPROVED,
                        new_state=RecommendationState.PROPOSED,
                        expires_at=None,
                        origin=DecisionOrigin.SCAN,
                    ),
                )
            )
            state = RecommendationState.PROPOSED
        bumped = 1 if superseded else 0
        if effective_verdict is not None:
            return dataclasses.replace(
                current,
                last_seen_run_id=run_id,
                scan_verdict=effective_verdict,
                scan_verdict_blockers=canonical_blockers(verdict_blockers),
                scan_scheduled_source=(
                    scheduled_source if new_verdict == "already_scheduled" else None
                ),
                state=state,
                events=events,
                version=current.version + bumped,
            ), False
        return dataclasses.replace(
            current,
            last_seen_run_id=run_id,
            state=state,
            events=events,
            version=current.version + bumped,
        ), False

    def _refresh_scheduled(
        self,
        tx: DecisionTx,
        latest: Recommendation,
        run_id: str,
        now: str,
        verdict: str | None,
        verdict_blockers: Sequence[str] | None,
        scheduled_source: str | None,
        no_refresh: bool,
        new_lower: str | None,
    ) -> tuple[Recommendation, bool]:
        """Refresh an already-scheduled row without opening a new generation."""
        current = latest
        old_lower = (
            current.scan_verdict.strip().lower() if current.scan_verdict is not None else None
        )
        if no_refresh:
            # Existing-row refresh skipped (see the touch path):
            # only last_seen moves, no supersession.
            tx.update_scan_fields(
                current.id,
                last_seen_run_id=run_id,
                verdict=None,
                blockers=None,
                scheduled_source=None,
            )
            return dataclasses.replace(current, last_seen_run_id=run_id), False
        refresh = scan_refresh(
            current.state,
            current.scan_verdict,
            verdict,
            current.scan_verdict_blockers,
            verdict_blockers,
            Proven(verdict or "", tuple(verdict_blockers or ())),
        )
        superseded_here = refresh.supersede_reason is not None and old_lower != "already_scheduled"
        tx.update_scan_fields(
            current.id,
            last_seen_run_id=run_id,
            verdict=verdict,
            blockers=verdict_blockers,
            scheduled_source=scheduled_source,
        )
        events = list(current.events)
        state = current.state
        if superseded_here:
            events.append(
                tx.append_event(
                    current.id,
                    NewDecisionEvent(
                        actor="system",
                        recorded_at=now,
                        action=DecisionAction.PROPOSE,
                        reason=(
                            f"scan verdict changed from {current.scan_verdict or 'unknown'}"
                            f" to {new_lower}; approval no longer stands"
                        ),
                        prev_state=RecommendationState.APPROVED,
                        new_state=RecommendationState.PROPOSED,
                        expires_at=None,
                        origin=DecisionOrigin.SCAN,
                    ),
                )
            )
            state = RecommendationState.PROPOSED
        # Touched, not created: the scheduled refresh counts as unchanged.
        # The supersede append bumped the stored version by one: the
        # returned row must carry the post-append version.
        return dataclasses.replace(
            current,
            last_seen_run_id=run_id,
            scan_verdict=verdict,
            scan_verdict_blockers=canonical_blockers(verdict_blockers),
            scan_scheduled_source=scheduled_source,
            state=state,
            events=events,
            version=current.version + (1 if superseded_here else 0),
        ), False

    def _new_generation(
        self,
        tx: DecisionTx,
        latest: Recommendation,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str,
        run_id: str,
        candidate_commit: str | None,
        now: str,
        verdict: str | None,
        verdict_blockers: Sequence[str] | None,
        scheduled_source: str | None,
        was_absent: bool,
        new_lower: str | None,
        relation_name: str | None = None,
        source_digest: str | None = None,
        *,
        as_of: datetime | None = None,
    ) -> tuple[Recommendation, bool]:
        """Open a new generation, carrying a live hold and rejection."""
        # Changed fingerprint or reappearance: new generation. A live
        # keep-alive hold carries into it, so a schema change cannot drop
        # protection silently; a live rejection carries the same way
        # (beneath a live hold, so it resumes when the hold lapses).
        # Approvals never carry: approval reset on a schema change stays,
        # fail-closed by design. No decision carries for a re-added
        # column: the old row's decisions — a rejection, an approval, an
        # EMIT most of all — must never carry to the re-added column.
        # A live keep-alive hold is the exception, not a decision: it
        # still carries, because dropping a live protection just
        # because the column briefly vanished would unprotect it.
        # The new row and the carried events
        # commit atomically: a failure between the writes must not
        # leave a generation without its hold or rejection.
        # Scheduled columns are never proposed, so a schema change only
        # refreshes the latest row instead of opening a new generation.
        old_rec = latest
        hold = live_keep_alive_hold(old_rec, now=as_of)
        # A re-added column starts fresh: its rejection never carries.
        reject = None
        if not was_absent:
            candidate = reject_to_carry(old_rec.events)
            if candidate is not None and not decision_expired(candidate.expires_at, now=as_of):
                reject = candidate
        relation, digest = normalized_place(relation_name, source_digest)
        inserted = tx.insert_recommendation(
            NewRecommendation(
                adapter=adapter,
                table=table,
                column=column,
                schema_fingerprint=schema_fingerprint,
                generation=latest.generation + 1,
                run_id=run_id,
                candidate_commit=candidate_commit,
                created_at=now,
                last_seen_run_id=run_id,
                scan_verdict=verdict,
                scan_verdict_blockers=tuple(verdict_blockers)
                if verdict_blockers is not None
                else None,
                scan_scheduled_source=(
                    scheduled_source if new_lower == "already_scheduled" else None
                ),
                relation_name=relation,
                source_digest=digest,
            )
        )
        events = [
            tx.append_event(
                inserted.id,
                NewDecisionEvent(
                    actor="system",
                    recorded_at=now,
                    action=DecisionAction.PROPOSE,
                    reason=f"proposed by scan run {run_id}",
                    prev_state=None,
                    new_state=RecommendationState.PROPOSED,
                    expires_at=None,
                    origin=DecisionOrigin.SCAN,
                ),
            )
        ]
        if reject is not None:
            # Carried first, so a carried hold on top still lets the
            # rejection resume when the hold lapses.
            orig_actor, orig_reason, orig_ts = original_hold_parts(reject)
            events.append(
                tx.append_event(
                    inserted.id,
                    NewDecisionEvent(
                        actor="system",
                        recorded_at=now,
                        action=DecisionAction.REJECT,
                        reason=(
                            f"{CARRIED_PREFIX}{latest.generation}: "
                            f"{orig_actor} '{orig_reason}' ({orig_ts})"
                        ),
                        prev_state=RecommendationState.PROPOSED,
                        new_state=RecommendationState.REJECTED,
                        expires_at=reject.expires_at,
                        origin=DecisionOrigin.SCAN,
                        carried_from_seq=(
                            reject.carried_from_seq
                            if reject.carried_from_seq is not None
                            else reject.seq
                        ),
                    ),
                )
            )
        if hold is not None:
            orig_actor, orig_reason, orig_ts = original_hold_parts(hold)
            events.append(
                tx.append_event(
                    inserted.id,
                    NewDecisionEvent(
                        actor="system",
                        recorded_at=now,
                        action=DecisionAction.KEEP_ALIVE,
                        reason=(
                            f"{CARRIED_PREFIX}{latest.generation}: "
                            f"{orig_actor} '{orig_reason}' ({orig_ts})"
                        ),
                        prev_state=RecommendationState.PROPOSED,
                        new_state=RecommendationState.REJECTED,
                        expires_at=hold.expires_at,
                        origin=DecisionOrigin.SCAN,
                        carried_from_seq=(
                            hold.carried_from_seq if hold.carried_from_seq is not None else hold.seq
                        ),
                        owner=owner_of(hold),
                    ),
                )
            )
        state = (
            RecommendationState.REJECTED
            if reject is not None or hold is not None
            else RecommendationState.PROPOSED
        )
        return dataclasses.replace(
            inserted, state=state, events=events, version=inserted.version + len(events)
        ), True

    def _propose_one(
        self,
        tx: DecisionTx,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str,
        run_id: str,
        candidate_commit: str | None,
        now: str,
        verdict: str | None = None,
        verdict_blockers: Sequence[str] | None = None,
        scheduled_source: str | None = None,
        no_refresh: bool = False,
        is_scheduled: bool = False,
        relation_name: str | None = None,
        source_digest: str | None = None,
        as_of: datetime | None = None,
    ) -> tuple[Recommendation | None, bool]:
        # The caller owns the transaction: one IMMEDIATE transaction
        # from the first read to the commit. Two scans racing the same
        # new column must not both read "no row yet" and both insert.
        # The loser blocks on the lock, then re-reads the marker and
        # the latest row under it and takes the touch path instead of
        # dying on UNIQUE. The hold is one column's propose.
        # The returned bool is whether this call inserted a new row
        # (first recommendation or a new generation) rather than touching an
        # existing one: the caller counts new vs unchanged inside the
        # same transaction, so racing scans cannot both count the same
        # column as new.
        # The marker is taken raw, not through the coerced accessor:
        # the accessor maps '' to None, so a marker written under an
        # empty run id would look like no marker at all and never
        # clear. A returned value that is not None means absent, even
        # for ''. Taking it deletes the row whenever it exists.
        presence = tx.take_absent_marker(adapter, table, column)
        was_absent = presence is not None

        latest = tx.latest_recommendation(adapter, table, column)
        if latest is None:
            return self._insert_proposal(
                tx,
                adapter,
                table,
                column,
                schema_fingerprint,
                run_id,
                candidate_commit,
                now,
                verdict,
                verdict_blockers,
                scheduled_source,
                is_scheduled,
                relation_name,
                source_digest,
            )
        # Same schema and same place: a touch. A different place opens a
        # new generation exactly as a schema change does: an approval
        # given for one physical table never stands for another.
        same_place = places_match(
            (latest.relation_name, latest.source_digest), (relation_name, source_digest)
        )
        if latest.schema_fingerprint == schema_fingerprint and same_place and not was_absent:
            return self._touch_proposal(
                tx,
                latest,
                run_id,
                now,
                verdict,
                verdict_blockers,
                scheduled_source,
                no_refresh,
            )
        new_lower = verdict.strip().lower() if verdict is not None else None
        if new_lower == "already_scheduled" and not was_absent:
            return self._refresh_scheduled(
                tx,
                latest,
                run_id,
                now,
                verdict,
                verdict_blockers,
                scheduled_source,
                no_refresh,
                new_lower,
            )
        return self._new_generation(
            tx,
            latest,
            adapter,
            table,
            column,
            schema_fingerprint,
            run_id,
            candidate_commit,
            now,
            verdict,
            verdict_blockers,
            scheduled_source,
            was_absent,
            new_lower,
            relation_name,
            source_digest,
            as_of=as_of,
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
        with self._decisions.transaction(write=True) as tx:
            rec, _created = self._propose_one(
                tx,
                adapter,
                table,
                column,
                schema_fingerprint,
                run_id,
                candidate_commit,
                utc_now_iso(),
                verdict=verdict,
                verdict_blockers=verdict_blockers,
                scheduled_source=scheduled_source,
                relation_name=relation_name,
                source_digest=source_digest,
            )
            assert rec is not None
            return rec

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

        Absence marks and every column's propose land or roll back
        together, so a crash can never leave half the table's
        recommendations.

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
                None reads the live clock. Recorded timestamps still
                read the live clock: those are when it was written.

        Returns:
            Saved observation with new and unchanged counts.
        """
        with self._decisions.transaction(write=True) as tx:
            return self._observe(
                tx,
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
                as_of=now,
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

        Returns ``(status, result)``: ``skipped`` for a crash run, a
        usage-source failure, a relation failure, or an unanswered
        relation lookup after a known place, ``superseded`` when a newer run already
        refreshed this table or when this attempt already applied,
        ``saved`` with the observation otherwise. The caller writes
        the step row in its own transaction after this one commits.
        The refresh ledger records the run on save; a short card
        list raises ``StoredRunError`` instead of marking the
        missing columns absent.
        The ledger tracks the newest applied attempt of a job:
        each attempt applies at most once, and the newest attempt
        wins. An older attempt arriving later is superseded; a
        newer attempt applies and the ledger moves to its seq
        in the same transaction.

        Args:
            run: Stored run to apply.
            cards: Evidence cards for the run's columns.
            no_refresh: Columns whose stored verdict a check did not complete for.
            now: Instant to judge carried holds and rejections against;
                None reads the live clock. Recorded timestamps still
                read the live clock: those are when it was written.

        Returns:
            Step status and the saved observation; the observation is
            None when skipped or superseded.
        """
        rec = run.record
        adapter = normalize_adapter_name(rec.adapter)
        with self._decisions.transaction(write=True) as tx:
            # A relation failure leaves the physical place unknown: the
            # run cannot tell whether the place changed, so refreshing
            # would open a new generation on an outage, revoking the
            # approval the no-refresh contract keeps. Skip like a
            # usage-source failure; the existing approval stays.
            if rec.error is not None or any(
                failure.check in ("usage", "relation", "schema_types")
                for failure in rec.data_source_failures
            ):
                return "skipped", None
            # An unanswered lookup leaves the place unknown: when the
            # stored place is known, the run cannot tell whether the
            # place changed, so refreshing would open a new generation
            # on an unanswered lookup, revoking the approval the
            # no-refresh contract keeps. Skip like a relation failure;
            # the existing approval stays. When no stored place is
            # known, the run records the unknown place as usual. The
            # guard matters only for adapters that declare the lookup:
            # without it, the scan name is the target, and a stored
            # place from an earlier lookup must not freeze the table.
            # An adapter that reports the relation absent by design
            # has answered the lookup, so the run opens a new
            # generation instead of skipping.
            if (
                normalized_place(rec.relation_name, rec.source_digest)[0] is None
                and adapter_defines_hook(adapter, "get_relation_name")
                and any(
                    latest is not None
                    and normalized_place(latest.relation_name, latest.source_digest)[0] is not None
                    for latest in (
                        tx.latest_recommendation(adapter, rec.table, card.column.name)
                        for card in cards
                    )
                )
                and not adapter_relation_absent(adapter, rec)
            ):
                return "skipped", None
            if tx.refreshed_by_newer_run(adapter, rec.table, run.seq):
                return "superseded", None
            ledger_seq = tx.refreshed_run_seq(RunKey(rec.run_id, adapter, rec.table))
            if ledger_seq is not None and ledger_seq == run.seq:
                # This attempt already applied: no re-apply. The
                # caller keeps the step saved, never downgrades it.
                return "superseded", None
            covered = {card.column.name for card in cards}
            if len(covered) != rec.total_columns:
                raise StoredRunError(
                    f"run {rec.run_id} has {len(covered)} cards for "
                    f"{rec.total_columns} columns; the recommendations step needs "
                    "the run's full cards — scan again"
                )
            schema, verdicts, verdict_blockers = proposal_inputs_from_cards(cards)
            result = self._observe(
                tx,
                adapter,
                rec.table,
                schema,
                schema_fingerprint=schema_fingerprint_for_table(schema),
                run_id=rec.run_id,
                candidate_commit=rec.candidate_commit,
                verdicts=verdicts,
                verdict_blockers=verdict_blockers,
                scheduled_sources=dict(rec.already_scheduled_sources),
                no_refresh=no_refresh,
                relation_name=rec.relation_name,
                source_digest=rec.source_digest,
                as_of=now,
            )
            tx.record_recommendations_refreshed(RunKey(rec.run_id, adapter, rec.table), run.seq)
            return "saved", result

    def _observe(
        self,
        tx: DecisionTx,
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
        as_of: datetime | None = None,
    ) -> ObservationResult:
        """One table's observation inside a transaction the caller owns.

        Shared by record_observation and apply_proposals, which
        each open the transaction.
        """
        # Exact identifiers: a renamed column is new, never the old one.
        # Blank names carry no identifier and stay dropped.
        present = {str(c) for c in columns if str(c).strip()}
        now = utc_now_iso()
        verdicts = verdicts or {}
        verdict_blockers = verdict_blockers or {}
        scheduled_sources = scheduled_sources or {}
        observed: list[Recommendation] = []
        new_count = 0
        known = set(tx.known_columns(adapter, table))
        for missing in sorted(known - present):
            # First absence wins: keep the run that noticed the drop.
            tx.mark_absent(adapter, table, missing, run_id)
        for col in sorted(present):
            verdict = verdicts.get(col)
            is_scheduled = (
                isinstance(verdict, str) and verdict.strip().lower() == "already_scheduled"
            )
            rec, created = self._propose_one(
                tx,
                adapter,
                table,
                col,
                schema_fingerprint,
                run_id,
                candidate_commit,
                now,
                verdict=verdict,
                verdict_blockers=verdict_blockers.get(col),
                scheduled_source=scheduled_sources.get(col),
                relation_name=relation_name,
                source_digest=source_digest,
                # Honored only for existing rows (see
                # _propose_one): a new row has no approval to
                # lose, so it still records the verdict.
                no_refresh=no_refresh is not None and col in no_refresh,
                is_scheduled=is_scheduled,
                as_of=as_of,
            )
            if rec is None:
                # Never proposed: the removal is already scheduled, so there
                # is nothing to review. The column stays present, so absence
                # tracking still sees it.
                continue
            if is_scheduled and created:
                # Reappeared while scheduled: the new generation exists so
                # the old row's decisions never carry, but it is never
                # proposed — the removal is already scheduled. Its
                # creation is not counted: the counts cover only
                # the recommendations this observation returns.
                continue
            if created:
                new_count += 1
            observed.append(rec)
        return ObservationResult(
            observed, new_count=new_count, unchanged_count=len(observed) - new_count
        )

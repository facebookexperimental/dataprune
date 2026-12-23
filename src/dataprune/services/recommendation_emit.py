# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reads and emit selection for the recommendation service."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from dataprune.core.expiry import decision_expired
from dataprune.core.hold_resolver import decision_hold_event
from dataprune.core.keep_alive.holds import describe_decision_hold
from dataprune.core.recommendations import (
    DecisionEvent,
    Recommendation,
    RecommendationState,
    describe_absence,
    operative_reject,
)
from dataprune.core.runs import RunRecord
from dataprune.services.recommendation_types import (
    EmitSelection,
    _coerce_state,
    _withheld_for_keep_verdict,
    _withheld_for_scheduled_verdict,
)
from dataprune.storage.contracts import DecisionRepo, RunKey


class EmitEngine:
    """Reads and emit selection over a DecisionRepo.

    Args:
        decisions: Decision store the steps read and write.
    """

    def __init__(self, decisions: DecisionRepo) -> None:
        self._decisions = decisions

    def events(self, adapter: str, table: str, column: str) -> list[DecisionEvent]:
        """Audit events for a column across all generations, oldest first.

        Args:
            adapter: Adapter holding the column.
            table: Table holding the column.
            column: Column to read.

        Returns:
            Decision events, oldest first.
        """
        with self._decisions.transaction(write=False) as tx:
            return tx.events_for_column(adapter, table, column)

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
        with self._decisions.transaction(write=False) as tx:
            if schema_fingerprint is None:
                return tx.latest_recommendation(adapter, table, column)
            return tx.recommendation(adapter, table, column, schema_fingerprint)

    # Sequence return type: see the shadowing note on the Protocol's list().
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
        with self._decisions.transaction(write=False) as tx:
            recs = tx.recommendations(adapter=adapter, table=table)
        if state is not None:
            want = _coerce_state(state)
            recs = [r for r in recs if r.state == want]
        return recs

    def recommendation_tables(self, adapter: str) -> Sequence[str]:
        """Distinct table spellings with recommendations for an adapter, sorted.

        Args:
            adapter: Adapter to list tables for.

        Returns:
            Distinct stored table spellings, sorted.
        """
        with self._decisions.transaction(write=False) as tx:
            return tx.recommendation_tables(adapter)

    def recommendations_refreshed(self, key: RunKey) -> bool:
        """Whether the refresh ledger already has this key (run id, adapter, table).

        Args:
            key: Refresh-ledger key.

        Returns:
            True when the key is in the ledger.
        """
        with self._decisions.transaction(write=False) as tx:
            return tx.recommendations_refreshed(key)

    def refreshed_run_seq(self, key: RunKey) -> int | None:
        """Seq of the attempt that refreshed this key, or None.

        Args:
            key: Refresh-ledger key.

        Returns:
            Refreshing attempt's seq, or None when the key is absent.
        """
        with self._decisions.transaction(write=False) as tx:
            return tx.refreshed_run_seq(key)

    def refreshed_runs(self, adapter: str, table: str) -> dict[str, int]:
        """Every run that refreshed the table's recommendations.

        Args:
            adapter: Adapter holding the table.
            table: Table to read.

        Returns:
            Run id to the seq of the attempt that refreshed it.
        """
        with self._decisions.transaction(write=False) as tx:
            return tx.refreshed_runs(adapter, table)

    def refreshed_by_newer_run(self, adapter: str, table: str, run_seq: int) -> bool:
        """Whether a newer run already refreshed recommendations for the table.

        Args:
            adapter: Adapter holding the table.
            table: Table to check.
            run_seq: Seq of the run asking.

        Returns:
            True when a newer run refreshed the table.
        """
        with self._decisions.transaction(write=False) as tx:
            return tx.refreshed_by_newer_run(adapter, table, run_seq)

    def latest_by_column(self, adapter: str, table: str) -> dict[str, Recommendation]:
        """Latest recommendation per column, by generation (list order).

        Args:
            adapter: Adapter holding the table.
            table: Table to read.

        Returns:
            Latest recommendation by column.
        """
        with self._decisions.transaction(write=False) as tx:
            recs = tx.recommendations(adapter=adapter, table=table)
        latest: dict[str, Recommendation] = {}
        for rec in recs:
            latest[rec.column] = rec
        return latest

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
        with self._decisions.transaction(write=False) as tx:
            recs = tx.recommendations(adapter=adapter, table=table)
        latest_by_column: dict[str, Recommendation] = {}
        for rec in recs:
            # Ordered by (table, column, generation): last write wins.
            latest_by_column[rec.column] = rec
        emittable = {RecommendationState.APPROVED}
        if include_emitted:
            emittable.add(RecommendationState.EMITTED)
        return sorted(
            col
            for col, rec in latest_by_column.items()
            if rec.state in emittable
            and rec.absent_since_run_id is None
            and (schema_fingerprint is None or rec.schema_fingerprint == schema_fingerprint)
            and not _withheld_for_keep_verdict(rec)
            and not _withheld_for_scheduled_verdict(rec)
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
        adapter = record.adapter
        table = record.table
        candidates = list(record.prunable)
        for column in record.needs_review:
            if column not in candidates:
                candidates.append(column)
        approved = self.approved_columns(
            adapter, table, schema_fingerprint=schema_fingerprint, include_emitted=include_emitted
        )
        latest = self.latest_by_column(adapter, table)
        kept_on_request: dict[str, str] = {}
        for column in candidates:
            current = self.get(adapter, table, column)
            if current is not None and current.absent_since_run_id is not None:
                kept_on_request[column] = describe_absence(current)
                continue
            holds: list[str] = []
            if current is not None:
                event = decision_hold_event(current)
                if event is not None:
                    holds.append(describe_decision_hold(event))
            if holds:
                kept_on_request[column] = "; ".join(holds)
        emit_record = dataclasses.replace(
            record,
            prunable=[c for c in record.prunable if c not in kept_on_request],
            needs_review=[c for c in record.needs_review if c not in kept_on_request],
        )
        rejected: dict[str, str | None] = {}
        for column, rec in latest.items():
            rej = operative_reject(rec.events)
            if rej is None or decision_expired(rej.expires_at):
                continue
            rejected[column] = rej.expires_at
        # Held columns leave the record's candidates (see emit_record
        # above), so they still read as approved-but-KEEP, not vanish:
        # the exclusion uses emit_record's candidates, not the full list.
        emit_candidates = set(emit_record.prunable) | set(emit_record.needs_review)
        unproven = set(record.no_refresh_columns)
        approved_keep = sorted(
            column
            for column, rec in latest.items()
            if rec.state == RecommendationState.APPROVED
            and (rec.scan_verdict or "").strip().casefold() == "keep"
            and rec.absent_since_run_id is None
            and column not in emit_candidates
        )
        approved_set = set(approved)
        versions = {
            column: (rec.generation, rec.events[-1].seq if rec.events else None)
            for column, rec in latest.items()
            if column in approved_set
        }
        return EmitSelection(
            approved=approved,
            kept_on_request=kept_on_request,
            keep=self._verdict_columns(latest, "keep"),
            scheduled=self._verdict_columns(latest, "already_scheduled"),
            rejected=rejected,
            approved_keep=approved_keep,
            emit_record=emit_record,
            versions=versions,
            # Approved, but the latest scan could not prove its
            # evidence: the approval stands, and the column waits for
            # a scan that proves it instead of being emitted now.
            approved_unproven=sorted(
                column
                for column, rec in latest.items()
                if rec.state == RecommendationState.APPROVED
                and column in unproven
                and column not in emit_candidates
                and rec.absent_since_run_id is None
            ),
        )

    def _verdict_columns(self, latest: dict[str, Recommendation], verdict: str) -> set[str]:
        """Columns whose latest scan verdict equals ``verdict``."""
        return {
            column
            for column, rec in latest.items()
            if isinstance(rec.scan_verdict, str) and rec.scan_verdict.strip().casefold() == verdict
        }

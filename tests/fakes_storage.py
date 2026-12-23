# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""In-memory fakes for the storage protocols services use.

They hold real ``Recommendation`` and ``DecisionEvent`` objects, so
service unit tests exercise the same shapes the backend stores. Write
transactions roll back to a snapshot on any exception. Injectable
failures raise the real error shapes. The fakes cover the decision
reads plus the seeding writes (insert, append, absence), the
request-id index, acknowledgements, the refresh ledger, and the run log/query.
"""

from __future__ import annotations

import copy
import dataclasses
import sqlite3
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager

from dataprune.core.expiry import utc_now_iso
from dataprune.core.recommendations import (
    DecisionEvent,
    DecisionOrigin,
    Recommendation,
    RecommendationState,
    UnevaluatedAcknowledgement,
    canonical_blockers,
    normalize_adapter_name,
    recommendation_id_for,
)
from dataprune.core.runs import (
    RUN_STEP_FAILED,
    RUN_STEP_PENDING,
    RUN_STEP_SAVED,
    RUN_STEP_SKIPPED,
    RUN_STEP_SUPERSEDED,
    EvidencePayload,
    EvidenceUndecodableError,
    RunRecord,
    RunStepStatus,
    StoredEvidence,
    StoredRun,
    StoredRunError,
)
from dataprune.storage.contracts import (
    DecisionTx,
    NewDecisionEvent,
    NewRecommendation,
    RecommendationIdClashError,
    RekeyIdClashError,
    RunKey,
    StaleVersionError,
    Step,
    StoreIntegrityError,
    UnknownRecommendationError,
    WriteStepStatus,
)


class FakeDecisionTx:
    """One decision transaction over a fake repo's state."""

    def __init__(self, repo: FakeDecisionRepo, *, fail_with: Exception | None = None) -> None:
        self._repo = repo
        self._fail_with = fail_with

    def _fail(self) -> None:
        if self._fail_with is not None:
            raise self._fail_with
        if self._repo.fail_with is not None:
            raise self._repo.fail_with

    def _view(self, row: Recommendation) -> Recommendation:
        viewed = copy.deepcopy(row)
        viewed.absent_since_run_id = (
            self._repo._absent.get((row.adapter, row.table, row.column)) or None
        )
        viewed.version = self._repo._versions.get(row.id, 0)
        return viewed

    def _matches(self, row: Recommendation, adapter: str | None, table: str | None) -> bool:
        return (adapter is None or row.adapter == adapter) and (table is None or row.table == table)

    def latest_recommendation(self, adapter: str, table: str, column: str) -> Recommendation | None:
        """Latest generation for a column, or None."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        candidates = [
            row
            for row in self._repo._rows.values()
            if row.adapter == adapter and row.table == table and row.column == column
        ]
        if not candidates:
            return None
        return self._view(max(candidates, key=lambda row: row.generation))

    def recommendation(
        self,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str,
    ) -> Recommendation | None:
        """Recommendation for the exact fingerprint, or None."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        candidates = [
            row
            for row in self._repo._rows.values()
            if row.adapter == adapter
            and row.table == table
            and row.column == column
            and row.schema_fingerprint == schema_fingerprint
        ]
        if not candidates:
            return None
        return self._view(max(candidates, key=lambda row: row.generation))

    def recommendations(
        self,
        adapter: str | None = None,
        table: str | None = None,
    ) -> list[Recommendation]:
        """Recommendations, optionally filtered."""
        self._fail()
        if adapter is not None:
            adapter = normalize_adapter_name(adapter)
        rows = [row for row in self._repo._rows.values() if self._matches(row, adapter, table)]
        rows.sort(key=lambda row: (row.table, row.column, row.generation))
        return [self._view(row) for row in rows]

    def recommendation_tables(self, adapter: str) -> list[str]:
        """Distinct table spellings with recommendations for an adapter, sorted."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        return sorted({row.table for row in self._repo._rows.values() if row.adapter == adapter})

    def events_for_column(self, adapter: str, table: str, column: str) -> list[DecisionEvent]:
        """Audit events for a column across generations, oldest first."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        events = [
            event
            for row in self._repo._rows.values()
            if row.adapter == adapter and row.table == table and row.column == column
            for event in row.events
        ]
        events.sort(key=lambda event: event.seq or 0)
        return copy.deepcopy(events)

    def absent_since_run_id(self, adapter: str, table: str, column: str) -> str | None:
        """Run that first noticed the column missing, or None."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        return self._repo._absent.get((adapter, table, column)) or None

    def mark_absent(
        self, adapter: str, table: str, column: str, absent_since_run_id: str | None
    ) -> None:
        """Mark a column absent; the first absence wins."""
        self._fail()
        if absent_since_run_id is None:
            return
        if not absent_since_run_id.strip():
            raise ValueError("run_id must be a non-blank scan run id")
        adapter = normalize_adapter_name(adapter)
        self._repo._absent.setdefault((adapter, table, column), absent_since_run_id)

    def take_absent_marker(self, adapter: str, table: str, column: str) -> str | None:
        """Read and delete the absence marker, returning its raw run id, or None when no row exists."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        return self._repo._absent.pop((adapter, table, column), None)

    def known_columns(self, adapter: str, table: str) -> Collection[str]:
        """Columns known for a table, present or previously absent."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        return {
            row.column
            for row in self._repo._rows.values()
            if row.adapter == adapter and row.table == table
        } | {column for (a, t, column) in self._repo._absent if a == adapter and t == table}

    def update_scan_fields(
        self,
        rec_id: str,
        *,
        last_seen_run_id: str,
        verdict: str | None,
        blockers: Sequence[str] | None,
        scheduled_source: str | None,
    ) -> None:
        """Refresh scan fields; a None verdict moves only the last-seen run."""
        self._fail()
        row = self._repo._rows[rec_id]
        row.last_seen_run_id = last_seen_run_id
        if verdict is None:
            return
        row.scan_verdict = verdict
        row.scan_verdict_blockers = canonical_blockers(blockers)
        row.scan_scheduled_source = scheduled_source

    def insert_recommendation(self, row: NewRecommendation) -> Recommendation:
        """Insert the recommendation row only, at version 0."""
        self._fail()
        adapter = normalize_adapter_name(row.adapter)
        rec_id = recommendation_id_for(
            adapter, row.table, row.column, row.schema_fingerprint, row.generation
        )
        holder = self._repo._rows.get(rec_id)
        if holder is not None and (holder.table, holder.column) != (row.table, row.column):
            raise RecommendationIdClashError(adapter, row.table, row.column, rec_id, holder.table)
        if rec_id in self._repo._rows:
            raise StoreIntegrityError(
                sqlite3.IntegrityError(
                    "UNIQUE constraint failed: recommendations.adapter,"
                    " recommendations.table_name, recommendations.column_name,"
                    " recommendations.schema_fingerprint,"
                    " recommendations.generation"
                )
            )
        stored = Recommendation(
            id=rec_id,
            adapter=adapter,
            table=row.table,
            column=row.column,
            schema_fingerprint=row.schema_fingerprint,
            generation=row.generation,
            state=RecommendationState.PROPOSED,
            run_id=row.run_id,
            candidate_commit=row.candidate_commit,
            created_at=row.created_at,
            last_seen_run_id=row.last_seen_run_id,
            scan_verdict=row.scan_verdict,
            scan_verdict_blockers=canonical_blockers(row.scan_verdict_blockers),
            scan_scheduled_source=row.scan_scheduled_source,
            events=[],
            absent_since_run_id=None,
            relation_name=row.relation_name,
            source_digest=row.source_digest,
        )
        self._repo._rows[rec_id] = stored
        self._repo._versions[rec_id] = 0
        return self._view(stored)

    def rekey_column(self, adapter: str, table: str, column: str, target_table: str) -> None:
        """Move every generation of a column, with its absence marker."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        moving = [
            row
            for row in self._repo._rows.values()
            if row.adapter == adapter and row.table == table and row.column == column
        ]
        for row in moving:
            new_id = recommendation_id_for(
                adapter, target_table, column, row.schema_fingerprint, row.generation
            )
            holder = self._repo._rows.get(new_id)
            if holder is not None and new_id != row.id:
                raise RekeyIdClashError(adapter, table, column, target_table, new_id, holder.table)
            clash = any(
                other.adapter == adapter
                and other.table == target_table
                and other.column == column
                and other.schema_fingerprint == row.schema_fingerprint
                and other.generation == row.generation
                for other in self._repo._rows.values()
            )
            if clash:
                raise StoreIntegrityError(
                    sqlite3.IntegrityError(
                        "UNIQUE constraint failed: recommendations.adapter,"
                        " recommendations.table_name, recommendations.column_name,"
                        " recommendations.schema_fingerprint,"
                        " recommendations.generation"
                    )
                )
        for row in moving:
            old_id = row.id
            row.id = recommendation_id_for(
                adapter, target_table, column, row.schema_fingerprint, row.generation
            )
            row.table = target_table
            self._repo._rows[row.id] = self._repo._rows.pop(old_id)
            self._repo._versions[row.id] = self._repo._versions.pop(old_id)
            for event in row.events:
                event.recommendation_id = row.id
        source_key = (adapter, table, column)
        if source_key in self._repo._absent:
            marker = self._repo._absent.pop(source_key)
            self._repo._absent.setdefault((adapter, target_table, column), marker)

    def append_event(
        self,
        rec_id: str,
        event: NewDecisionEvent,
        *,
        expected_version: int | None = None,
    ) -> DecisionEvent:
        """Append one event and bump the row version, checking it first."""
        self._fail()
        if rec_id not in self._repo._rows and expected_version is None:
            raise UnknownRecommendationError(rec_id)
        if expected_version is not None:
            current_version = self._repo._versions.get(rec_id)
            if current_version != expected_version:
                raise StaleVersionError(current_version)
        if event.request_id is not None and event.request_id in self._repo._by_request_id:
            raise StoreIntegrityError(
                sqlite3.IntegrityError("UNIQUE constraint failed: decision_events.request_id")
            )
        self._repo._seq += 1
        stored_event = DecisionEvent(
            recommendation_id=rec_id,
            actor=event.actor,
            recorded_at=event.recorded_at,
            action=event.action,
            reason=event.reason,
            prev_state=event.prev_state,
            new_state=event.new_state,
            seq=self._repo._seq,
            expires_at=event.expires_at,
            force=event.force,
            request_id=event.request_id,
            request_hash=event.request_hash,
            origin=DecisionOrigin(event.origin),
            carried_from_seq=event.carried_from_seq,
            owner=event.owner if event.owner != event.actor else None,
        )
        row = self._repo._rows[rec_id]
        row.events.append(stored_event)
        row.state = event.new_state
        self._repo._versions[rec_id] = self._repo._versions.get(rec_id, 0) + 1
        if event.request_id is not None:
            self._repo._by_request_id[event.request_id] = stored_event
        return copy.deepcopy(stored_event)

    def event_by_request_id(self, request_id: str) -> DecisionEvent | None:
        """Event recorded under this request id, or None."""
        self._fail()
        found = self._repo._by_request_id.get(request_id)
        return copy.deepcopy(found) if found is not None else None

    def max_event_seq(self) -> int | None:
        """Highest decision-event seq, for acknowledgement stamping.

        None when no event exists yet.
        """
        self._fail()
        return self._repo._seq if self._repo._seq > 0 else None

    def refreshed_by_newer_run(self, adapter: str, table: str, run_seq: int) -> bool:
        """Whether a newer run already refreshed recommendations for the table."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        return any(
            entry[1] == adapter and entry[2] == table and seq > run_seq
            for entry, (seq, _recorded_at) in self._repo._ledger.items()
        )

    def recommendations_refreshed(self, key: RunKey) -> bool:
        """Whether recommendations were already refreshed for this run key."""
        self._fail()
        return (key.run_id, normalize_adapter_name(key.adapter), key.table) in self._repo._ledger

    def refreshed_run_seq(self, key: RunKey) -> int | None:
        """Seq of the attempt that refreshed this run key, or None."""
        self._fail()
        entry = self._repo._ledger.get((key.run_id, normalize_adapter_name(key.adapter), key.table))
        return entry[0] if entry is not None else None

    def refreshed_runs(self, adapter: str, table: str) -> dict[str, int]:
        """Every run that refreshed the table's recommendations: run id to attempt seq."""
        self._fail()
        adapter = normalize_adapter_name(adapter)
        return {
            run_id: entry[0]
            for (run_id, entry_adapter, entry_table), entry in self._repo._ledger.items()
            if (entry_adapter, entry_table) == (adapter, table)
        }

    def record_recommendations_refreshed(self, key: RunKey, run_seq: int) -> None:
        """Ledger that recommendations refreshed; keeps the highest run seq."""
        self._fail()
        entry = (key.run_id, normalize_adapter_name(key.adapter), key.table)
        prior = self._repo._ledger.get(entry)
        if prior is None or run_seq > prior[0]:
            self._repo._ledger[entry] = (run_seq, utc_now_iso())

    def acknowledgements(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        run_id: str | None = None,
    ) -> list[UnevaluatedAcknowledgement]:
        """Acknowledgements, oldest first, optionally filtered."""
        self._fail()
        if adapter is not None:
            adapter = normalize_adapter_name(adapter)
        return [
            copy.deepcopy(ack)
            for ack in self._repo._acks
            if (adapter is None or ack.adapter == adapter)
            and (table is None or ack.table == table)
            and (run_id is None or ack.run_id == run_id)
        ]

    def insert_acknowledgement(self, ack: UnevaluatedAcknowledgement) -> UnevaluatedAcknowledgement:
        """Record one emit-time acknowledgement and return it stored."""
        self._fail()
        stored = dataclasses.replace(
            ack,
            adapter=normalize_adapter_name(ack.adapter),
            recorded_at=ack.recorded_at.strip() or utc_now_iso(),
            max_decision_seq=self.max_event_seq(),
        )
        self._repo._acks.append(stored)
        return copy.deepcopy(stored)


class FakeDecisionRepo:
    """An in-memory DecisionRepo, for service unit tests."""

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self._rows: dict[str, Recommendation] = {}
        self._versions: dict[str, int] = {}
        self._absent: dict[tuple[str, str, str], str] = {}
        self._seq = 0
        self._by_request_id: dict[str, DecisionEvent] = {}
        self._acks: list[UnevaluatedAcknowledgement] = []
        self._ledger: dict[tuple[str, str, str], tuple[int, str]] = {}
        self._tx_count = 0
        self._fail_on_transaction: dict[int, Exception] = {}

    def fail_next(self, number: int, error: Exception) -> None:
        """Fail the nth transaction from now (1 = the next one)."""
        self._fail_on_transaction[self._tx_count + number] = error

    @contextmanager
    def transaction(self, *, write: bool) -> Iterator[DecisionTx]:
        """A decision transaction; a failed write rolls back to a snapshot."""
        self._tx_count += 1
        fail_with = self._fail_on_transaction.get(self._tx_count)
        if not write:
            yield FakeDecisionTx(self, fail_with=fail_with)
            return
        snapshot = (
            copy.deepcopy(self._rows),
            copy.deepcopy(self._versions),
            copy.deepcopy(self._absent),
            self._seq,
            copy.deepcopy(self._by_request_id),
            copy.deepcopy(self._acks),
            copy.deepcopy(self._ledger),
        )
        try:
            yield FakeDecisionTx(self, fail_with=fail_with)
        except Exception:
            (
                self._rows,
                self._versions,
                self._absent,
                self._seq,
                self._by_request_id,
                self._acks,
                self._ledger,
            ) = snapshot
            raise


class FakeRunRepo:
    """An in-memory RunLog and RunQuery, for service unit tests."""

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.fail_once: Exception | None = None
        self._seq = 0
        self._runs: dict[int, dict] = {}
        self._evidence: dict[tuple[str, str], tuple[int, EvidencePayload]] = {}
        self._tx_depth = 0

    def _fail(self) -> None:
        if self.fail_once is not None:
            error, self.fail_once = self.fail_once, None
            raise error
        if self.fail_with is not None:
            raise self.fail_with

    @contextmanager
    def _joined(self) -> Iterator[None]:
        """Mark the fake as inside a transaction the caller owns."""
        self._tx_depth += 1
        try:
            yield
        finally:
            self._tx_depth -= 1

    def _statuses(self, seq: int) -> tuple[RunStepStatus, RunStepStatus]:
        steps = self._runs[seq]["steps"]
        evidence = steps.get("evidence", [])
        recommendations = steps.get("recommendations", [])
        return (
            evidence[-1] if evidence else RUN_STEP_PENDING,
            recommendations[-1] if recommendations else RUN_STEP_PENDING,
        )

    def _stored(self, seq: int) -> StoredRun:
        row = self._runs[seq]
        evidence_status, proposals_status = self._statuses(seq)
        notify_rows = row["steps"].get("notify", [])
        notify_detail = row.get("notify")
        return StoredRun(
            seq=seq,
            record=copy.deepcopy(row["record"]),
            attempt=row["attempt"],
            evidence_status=evidence_status,
            proposals_status=proposals_status,
            notify_status=notify_rows[-1] if notify_rows else RUN_STEP_PENDING,
            notify_error=notify_detail["error"] if notify_detail is not None else None,
            notify_owed=(list(notify_detail["owed"]) if notify_detail is not None else []),
        )

    def _require(self, seq: int) -> dict:
        row = self._runs.get(seq)
        if row is None:
            raise StoredRunError(f"no stored run with seq {seq}")
        return row

    def append_run(
        self,
        rec: RunRecord,
        *,
        notify_status: WriteStepStatus | None = None,
        notify_error: str | None = None,
        notify_owed: Sequence[str] | None = None,
    ) -> StoredRun:
        """Append a new attempt row for the run key, with its step rows."""
        self._fail()
        key = (rec.run_id, normalize_adapter_name(rec.adapter), rec.table)
        attempt = (
            max(
                (row["attempt"] for row in self._runs.values() if row["key"] == key),
                default=0,
            )
            + 1
        )
        self._seq += 1
        seq = self._seq
        self._runs[seq] = {
            "record": copy.deepcopy(rec),
            "attempt": attempt,
            "key": key,
            "steps": {},
        }
        if rec.error is not None:
            with self._joined():
                self.append_step(self._stored(seq), "evidence", RUN_STEP_SKIPPED)
                self.append_step(self._stored(seq), "recommendations", RUN_STEP_SKIPPED)
        elif notify_status is not None:
            with self._joined():
                self.append_step(
                    self._stored(seq),
                    "notify",
                    notify_status,
                    error=notify_error,
                    columns=notify_owed,
                )
        return self._stored(seq)

    def append_evidence(self, run: StoredRun, payload: EvidencePayload | None) -> RunStepStatus:
        """Store the run's cards with its evidence step row. The newest run wins."""
        self._fail()
        self._require(run.seq)
        rec = run.record
        if payload is None:
            status: RunStepStatus = RUN_STEP_SKIPPED
        else:
            key = (normalize_adapter_name(rec.adapter), rec.table)
            existing = self._evidence.get(key)
            if existing is not None and existing[0] >= run.seq:
                status = RUN_STEP_SAVED if existing[0] == run.seq else RUN_STEP_SUPERSEDED
            else:
                self._evidence[key] = (run.seq, copy.deepcopy(payload))
                status = RUN_STEP_SAVED
        with self._joined():
            self.append_step(run, "evidence", status)
        return status

    def append_step(
        self,
        run: StoredRun,
        step: Step,
        status: WriteStepStatus,
        *,
        error: str | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        """Append one step row. A no-op when the newest already has that status,
        except notify, where every outcome lands.
        Raises ``RuntimeError`` outside a transaction: the joined entry
        point joins the caller's transaction.
        """
        if self._tx_depth == 0:
            raise RuntimeError("append_step joins the caller's transaction; called outside one")
        self._fail()
        self._require(run.seq)
        steps = self._runs[run.seq]["steps"].setdefault(step, [])
        if step != "notify":
            if status == RUN_STEP_FAILED:
                if steps:
                    return
            elif steps and steps[-1] == status:
                return
        steps.append(status)
        if step == "notify":
            self._runs[run.seq]["notify"] = {
                "error": error,
                "owed": list(columns or []),
            }

    def append_step_standalone(
        self,
        run: StoredRun,
        step: Step,
        status: WriteStepStatus,
        *,
        error: str | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        """Append one step row in its own transaction."""
        with self._joined():
            self.append_step(run, step, status, error=error, columns=columns)

    def latest_run(self, adapter: str, table: str) -> StoredRun | None:
        self._fail()
        candidates = [
            seq
            for seq, row in self._runs.items()
            if row["record"].adapter.strip().lower() == normalize_adapter_name(adapter)
            and row["record"].table == table
        ]
        if not candidates:
            return None
        return self._stored(max(candidates))

    def run_by_id(
        self,
        run_id: str,
        *,
        adapter: str | None = None,
        table: str | None = None,
    ) -> StoredRun | None:
        self._fail()
        rows = [
            seq
            for seq, row in self._runs.items()
            if row["record"].run_id == run_id
            and (
                adapter is None
                or row["record"].adapter.strip().lower() == normalize_adapter_name(adapter)
            )
            and (table is None or row["record"].table == table)
        ]
        if not rows:
            return None
        if table is None and len({self._runs[s]["record"].table for s in rows}) > 1:
            raise StoredRunError(f"run {run_id} spans several tables; pass --table to select one")
        return self._stored(max(rows))

    def run_by_seq(self, seq: int) -> StoredRun | None:
        """Stored run by seq, or None."""
        self._fail()
        if seq not in self._runs:
            return None
        return self._stored(seq)

    def runs_for_id(self, run_id: str) -> list[StoredRun]:
        self._fail()
        rows = [seq for seq, row in self._runs.items() if row["record"].run_id == run_id]
        return [self._stored(seq) for seq in sorted(rows, reverse=True)]

    def list_runs(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        limit: int | None = None,
    ) -> list[StoredRun]:
        self._fail()
        if limit is not None and limit < 0:
            raise ValueError(f"list_runs limit must be >= 0, got {limit}")
        rows = [
            seq
            for seq, row in self._runs.items()
            if (
                adapter is None
                or row["record"].adapter.strip().lower() == normalize_adapter_name(adapter)
            )
            and (table is None or row["record"].table == table)
        ]
        rows.sort(reverse=True)
        if limit is not None:
            rows = rows[:limit]
        return [self._stored(seq) for seq in rows]

    def run_tables(self) -> list[str]:
        self._fail()
        return sorted({row["record"].table for row in self._runs.values()})

    def evidence_for_run(self, run: StoredRun) -> StoredEvidence | None:
        self._fail()
        key = (normalize_adapter_name(run.record.adapter), run.record.table)
        found = self._evidence.get(key)
        if found is None:
            return None
        run_seq, payload = found
        if run_seq != run.seq:
            return None
        if (
            payload.run_id != run.record.run_id
            or payload.table != run.record.table
            or normalize_adapter_name(payload.adapter) != normalize_adapter_name(run.record.adapter)
        ):
            raise EvidenceUndecodableError(
                f"stored evidence for {key[0]}.{key[1]} is bound to a different run"
            )
        stored = copy.deepcopy(payload)
        for card in stored.evidence_cards:
            card.usage_as_of = run.record.usage_as_of
            card.checkpoint_max_as_of = run.record.checkpoint_max_as_of
        return StoredEvidence(run_seq=run_seq, payload=stored)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Test-only SQLite store for the suites.

The suites keep pinning behavior through the real services, and
migrating them to the services API stays optional. Do not import
this from ``src/``.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

from dataprune.core.models import EvidenceCard
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    ObservationResult,
    Recommendation,
    RecommendationState,
    UnevaluatedAcknowledgement,
)
from dataprune.core.runs import (
    RunRecord,
    RunStepStatus,
    StoredEvidence,
    StoredRun,
    StoredRunError,
)
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService
from dataprune.services.scan_save import save_proposals_step, save_table_scan
from dataprune.storage.contracts import StorageError, StoreBusyError, WriteStepStatus
from dataprune.storage.sqlite_backend import SqliteBackend


def _unwrap_storage_error(exc: StorageError) -> NoReturn:
    """Re-raise the original exception a storage error wraps.

    Harness-only: the service raises storage-neutral errors, and the
    harness unwraps them for callers. Reads ``wrapped``, which a later
    ``raise ... from`` cannot replace, unlike ``__cause__``.
    """
    if exc.wrapped is not None:
        raise exc.wrapped
    raise exc


class SqliteStore:
    """Test-only SQLite store: the deleted facade, kept for the suites.

    The suites pin behavior through the real services: this
    wraps the backend and the services exactly as the facade did,
    including unwrapping storage errors to the original sqlite3
    exceptions.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        read_only: bool = False,
        busy_timeout_seconds: float | None = None,
    ):
        try:
            self._repo = SqliteBackend(
                path, read_only=read_only, busy_timeout_seconds=busy_timeout_seconds
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)
        self._service = RecommendationService(self._repo)
        self._runs = RunService(self._repo, self._repo)

    @property
    def path(self) -> Path:
        return self._repo.path

    @property
    def read_only(self) -> bool:
        return self._repo.read_only

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._repo._conn

    @_conn.setter
    def _conn(self, conn: sqlite3.Connection) -> None:
        self._repo._conn = conn

    # --- Run reads (RunReader) ---

    def latest_run(self, adapter: str, table: str) -> StoredRun | None:
        try:
            return self._runs.latest_run(adapter, table)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def run_by_id(
        self,
        run_id: str,
        *,
        adapter: str | None = None,
        table: str | None = None,
    ) -> StoredRun | None:
        try:
            return self._runs.run_by_id(run_id, adapter=adapter, table=table)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def runs_for_id(self, run_id: str) -> list[StoredRun]:
        try:
            return self._runs.runs_for_id(run_id)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def list_runs(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        limit: int | None = None,
    ) -> list[StoredRun]:
        try:
            return self._runs.list_runs(adapter=adapter, table=table, limit=limit)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def run_tables(self) -> list[str]:
        try:
            return self._runs.run_tables()
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def evidence_for_run(self, run: StoredRun) -> StoredEvidence | None:
        try:
            return self._runs.evidence_for_run(run)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    # --- Run writes (RunWriter) ---

    def record_run(
        self,
        rec: RunRecord,
        *,
        notify_status: WriteStepStatus | None = None,
        notify_error: str | None = None,
        notify_owed: Sequence[str] | None = None,
    ) -> StoredRun:
        """Step 1: record the run row, in its own transaction.

        A crash record (``error`` set) writes only the run row: its
        evidence and recommendations steps start out ``skipped``, not
        pending. Any other run starts them ``pending``. The
        StoredRun is built from the insert before COMMIT, so a busy
        re-read can never report a committed step as failed.
        """
        try:
            return self._runs.record_run(
                rec,
                notify_status=notify_status,
                notify_error=notify_error,
                notify_owed=notify_owed,
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def save_evidence(self, stored: StoredRun) -> RunStepStatus:
        """Step 2: save the table's latest evidence, in its own transaction.

        The evidence row is replaced only when this run is at least
        as new as the row it would replace: the newest run wins, so
        an older run's evidence never clobbers a newer run's, and
        its step records ``superseded``. A run that carries no
        evidence payload because it crashed or its table is empty
        flips to ``skipped`` instead. Any other run without a
        payload — a run read back from the store carries no cards —
        raises ``StoredRunError``: the evidence step is not
        resumable from stored data; scan again.
        """
        try:
            return self._runs.save_evidence(stored)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def save_proposals(
        self, stored: StoredRun, evidence_cards: Sequence[EvidenceCard]
    ) -> ObservationResult | None:
        """Step 3: save the recommendations, in two transactions.

        The recommendations commit first, then the step row commits
        in its own transaction: a crash between the two leaves the
        recommendations saved and the step pending, never half the
        table's recommendations. Recommendations skipped by design
        (a crash run, a usage-source failure, or a newer run that
        already saved recommendations — recorded ``superseded``)
        flip without writing anything. The cards must cover the
        record's full column inventory; a short list raises
        ``StoredRunError`` instead of marking the missing columns
        absent. A failure mid-recommendations rolls everything back
        and the status flips to ``failed`` (best-effort).
        """
        try:
            _, result = save_proposals_step(self._runs, self._service, stored, evidence_cards)
            return result
        except StoreBusyError as exc:
            _unwrap_storage_error(exc)
        except StoredRunError:
            raise
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def record(self, rec: RunRecord) -> None:
        """Persist a whole run: all three save steps, in order.

        A step failure propagates (with that step marked failed),
        and later steps are not attempted; earlier steps stay saved.
        A step that records ``superseded`` is not a failure: the
        remaining steps still run, each with its own newest-wins
        check.
        """
        try:
            outcome = save_table_scan(self._runs, self._service, rec)
        except StorageError as exc:
            _unwrap_storage_error(exc)
        if outcome.failed_step is not None:
            error = outcome.error
            if isinstance(error, StorageError):
                _unwrap_storage_error(error)
            if error is not None:
                raise error
            raise StoredRunError(f"step {outcome.failed_step} failed")

    def check_writable(self) -> None:
        """Fail fast when the store cannot be written, before work starts."""
        try:
            self._repo.check_writable()
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def close(self) -> None:
        try:
            self._repo.close()
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def __enter__(self) -> SqliteStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # --- internal helpers ---

    def events(self, adapter: str, table: str, column: str) -> list[DecisionEvent]:
        """Audit events for a column across all generations, oldest first."""
        try:
            return self._service.events(adapter, table, column)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    # --- Protocol ---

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
        try:
            return self._service.propose(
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
        except StorageError as exc:
            _unwrap_storage_error(exc)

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
    ) -> list[Recommendation]:
        """Record one table's full column inventory: one transaction.

        Absence marks and every column's propose land or roll back
        together, so a crash can never leave half the table's
        recommendations.
        """
        try:
            return self._service.record_observation(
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
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def get(
        self,
        adapter: str,
        table: str,
        column: str,
        schema_fingerprint: str | None = None,
    ) -> Recommendation | None:
        try:
            return self._service.get(adapter, table, column, schema_fingerprint)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    # Sequence return type: see the shadowing note on the Protocol's list().
    def list(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        state: RecommendationState | str | None = None,
    ) -> Sequence[Recommendation]:
        try:
            return self._service.list(adapter=adapter, table=table, state=state)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def decide(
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
    ) -> Recommendation:
        return self.record_decision(
            adapter,
            table,
            column,
            actor=actor,
            action=action,
            reason=reason,
            expires_at=expires_at,
            force=force,
        )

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
    ) -> Recommendation:
        """Record a human decision; reversals are new events, EMIT is idempotent.

        The read and the insert share one write transaction, so two
        concurrent decisions on one column cannot both pass the
        transition check.
        """
        try:
            return self._service.record_decision(
                adapter,
                table,
                column,
                actor=actor,
                action=action,
                reason=reason,
                expires_at=expires_at,
                force=force,
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def record_emit_once(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str,
        reason: str,
        run_id: str,
    ) -> Recommendation | None:
        """Record one EMIT per run while EMITTED, atomically.

        The duplicate check and the insert share one IMMEDIATE
        transaction, so two emits racing on the same run record exactly
        one event. Returns None when this run already has an EMIT event
        (no duplicate, no error). A reopen deliberately records another.
        Raises like record_decision() otherwise.
        """
        try:
            return self._service.record_emit_once(
                adapter,
                table,
                column,
                actor=actor,
                reason=reason,
                run_id=run_id,
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def note_keep_alive_expired(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str = "system",
        reason: str | None = None,
    ) -> Recommendation | None:
        """System note returning an expired keep-alive to review. Idempotent."""
        try:
            return self._service.note_keep_alive_expired(
                adapter,
                table,
                column,
                actor=actor,
                reason=reason,
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def note_reject_expired(
        self,
        adapter: str,
        table: str,
        column: str,
        *,
        actor: str = "system",
        reason: str | None = None,
    ) -> Recommendation | None:
        """System note returning an expired rejection to review. Idempotent."""
        try:
            return self._service.note_reject_expired(
                adapter,
                table,
                column,
                actor=actor,
                reason=reason,
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def approved_columns(
        self,
        adapter: str,
        table: str,
        *,
        schema_fingerprint: str | None = None,
        include_emitted: bool = False,
    ) -> Sequence[str]:
        try:
            return self._service.approved_columns(
                adapter,
                table,
                schema_fingerprint=schema_fingerprint,
                include_emitted=include_emitted,
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def record_unevaluated_acknowledgement(
        self,
        acknowledgement: UnevaluatedAcknowledgement,
    ) -> UnevaluatedAcknowledgement:
        """Record an emit-time acknowledgement; the reason is stored verbatim."""
        try:
            return self._service.record_unevaluated_acknowledgement(acknowledgement)
        except StorageError as exc:
            _unwrap_storage_error(exc)

    def unevaluated_acknowledgements(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        run_id: str | None = None,
    ) -> Sequence[UnevaluatedAcknowledgement]:
        """Acknowledgements, oldest first."""
        try:
            return self._service.unevaluated_acknowledgements(
                adapter=adapter, table=table, run_id=run_id
            )
        except StorageError as exc:
            _unwrap_storage_error(exc)

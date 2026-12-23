# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run log rules over a RunLog and a RunQuery.

The run service owns the step rules; the SQLite facade delegates
to it. It talks to storage only through the RunLog and RunQuery
protocols, never through a concrete backend.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal

import dataprune
from dataprune.core.evidence import (
    FUTURE_TOLERANCE,
    format_age_span,
    format_scan_instant_seconds,
    scan_age_seconds,
)
from dataprune.core.runs import (
    RUN_RECORD_VERSION,
    RUN_STEP_FAILED,
    RUN_STEP_SAVED,
    RUN_STEP_SKIPPED,
    RUN_STEP_SUPERSEDED,
    EvidencePayload,
    EvidenceUndecodableError,
    RunRecord,
    RunRecordTooNewError,
    RunStepStatus,
    StoredEvidence,
    StoredRun,
    StoredRunError,
    adapter_code_id,
    compute_evidence_fingerprint,
)
from dataprune.storage.contracts import RunLog, RunQuery, Step, StoreBusyError, WriteStepStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReuseExpectations:
    """What a stored run must match to be reused.

    The fingerprint inputs come from the command's resolved config:
    the fingerprint itself is table-sensitive, so the service
    computes it per candidate run. ``max_age`` zero or less
    disables reuse.

    Args:
        dataprune_version: DataPrune version the run must match.
        adapter_options: Adapter options the run must match.
        config_values: Config values the run must match.
        max_age: Maximum age for a reusable run.
    """

    dataprune_version: str
    adapter_options: Mapping[str, str] = field(default_factory=dict)
    config_values: Mapping[str, Any] = field(default_factory=dict)
    max_age: timedelta = timedelta(hours=24)


ReuseRefusalKind = Literal[
    "no_run",
    "crashed",
    "record_version_older",
    "halted",
    "data_source_failures",
    "version_mismatch",
    "unknown_build",
    "unknown_adapter_code",
    "fingerprint_mismatch",
    "unparsable_recorded_at",
    "reuse_disabled",
    "future_recorded_at",
    "too_old",
    "evidence_not_saved",
    "evidence_missing",
    "evidence_undecodable",
    "corrupt_run",
]


@dataclass(frozen=True)
class ReuseRefusal:
    """Why a stored run cannot be reused: a kind plus the values the message interpolates.

    Args:
        kind: Refusal kind.
        run: Refused stored run, or None when no run exists.
        detail: Values the message interpolates.
    """

    kind: ReuseRefusalKind
    run: StoredRun | None
    detail: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ReuseDecision:
    """The reuse verdict: the run and its evidence when reusable, else the refusal.

    ``refusal`` None means reusable; ``run`` and ``evidence`` are set
    only then.

    Args:
        run: Reusable stored run, or None when refused.
        evidence: Stored evidence for the run, or None when refused.
        refusal: Refusal, or None when reusable.
    """

    run: StoredRun | None
    evidence: StoredEvidence | None
    refusal: ReuseRefusal | None


class RunService:
    """Run log rules over a RunLog and a RunQuery."""

    def __init__(self, log: RunLog, query: RunQuery) -> None:
        self._log = log
        self._query = query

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
        pending, and it never has a notify step. Any other run
        starts them ``pending``; with a notify outcome it also
        writes its first notify step here.

        Args:
            rec: Run record to store.
            notify_status: First notify step status, or None to
                leave the step pending.
            notify_error: Notify error for a failed first step.
            notify_owed: Columns still owed a notification.

        Returns:
            Stored run.
        """
        return self._log.append_run(
            rec,
            notify_status=notify_status,
            notify_error=notify_error,
            notify_owed=notify_owed,
        )

    def save_evidence(self, stored: StoredRun) -> RunStepStatus:
        """Step 2: store the run's evidence cards, in its own transaction.

        The payload lives on the run record. A run without cards
        but with no error and a nonzero column count is a usage
        error, not a silent skip. The newest run wins.

        Args:
            stored: Stored run to save evidence for.

        Returns:
            Evidence step status.

        Raises:
            StoredRunError: The run has no cards to save.
        """
        try:
            return self._save_evidence_in_log(stored)
        except Exception as exc:
            # The backend translates every sqlite3 error, so a busy
            # error always arrives as StoreBusyError; the raw-error
            # check can never fire here.
            if not isinstance(exc, (StoreBusyError, StoredRunError)):
                self.mark_step(stored, "evidence")
            raise

    def _save_evidence_in_log(self, stored: StoredRun) -> RunStepStatus:
        """Save one run's evidence cards through the log."""
        rec = stored.record
        has_payload = rec.record_version == RUN_RECORD_VERSION and (
            rec.evidence_cards or rec.funnel_stages or rec.kept
        )
        if not has_payload and rec.error is None and rec.total_columns != 0:
            raise StoredRunError(
                f"run {rec.run_id}: the evidence step needs the run's cards; scan again"
            )
        payload = (
            EvidencePayload(
                run_id=rec.run_id,
                table=rec.table,
                adapter=rec.adapter,
                evidence_cards=list(rec.evidence_cards),
                funnel_stages=list(rec.funnel_stages),
                kept=list(rec.kept),
            )
            if has_payload
            else None
        )
        return self._log.append_evidence(stored, payload)

    def require_prior_step(self, run: StoredRun, step: Step) -> StoredRun:
        """Fresh run row, requiring the prior step finished.

        Raises ``StoredRunError`` when the run is missing or the
        prior step never finished: a step must not write on a run
        whose earlier step is pending or failed. The row is read
        fresh by seq — the caller's copy is stale once its
        earlier steps commit.

        Args:
            run: Stored run to refresh.
            step: Step whose prior step must have finished.

        Returns:
            Fresh stored run row.

        Raises:
            StoredRunError: The run is missing or its prior step never finished.
        """
        fresh = self._query.run_by_seq(run.seq)
        if fresh is None:
            raise StoredRunError(f"no stored run with seq {run.seq}")
        if step == "recommendations" and fresh.evidence_status not in (
            RUN_STEP_SAVED,
            RUN_STEP_SKIPPED,
            RUN_STEP_SUPERSEDED,
        ):
            # Superseded counts as finished: a newer run finished the
            # evidence step, so recommendations may proceed to their own
            # newest-wins check instead of raising.
            raise StoredRunError(
                f"run seq {run.seq} has evidence step {fresh.evidence_status},"
                " not saved, skipped, or superseded"
            )
        return fresh

    def mark_step(
        self, run: StoredRun, step: Step, status: WriteStepStatus = RUN_STEP_FAILED
    ) -> None:
        """Best-effort: mark one step's status.

        Failures here are swallowed — the step's own error is the
        one the caller reports. Callers skip this on busy errors:
        the marking would wait a second full timeout and cannot
        succeed anyway, so the status stays ``pending``.

        Args:
            run: Stored run to mark.
            step: Step to mark.
            status: Status to write.
        """
        try:
            self._log.append_step_standalone(run, step, status)
        except Exception as exc:
            logger.debug("Failed to mark run step %s: %s", status, exc)

    def record_step(
        self,
        run: StoredRun,
        step: Step,
        status: WriteStepStatus,
        *,
        error: str | None = None,
        columns: Sequence[str] | None = None,
    ) -> None:
        """Write one step row, raising on failure.

        Unlike ``mark_step`` (best-effort, for failure marking),
        this is the success-path write: a failure must reach the
        caller, which marks the step failed (except on busy) and
        re-raises. A swallowed failure here would report success
        for a step that never landed.

        Args:
            run: Stored run to write for.
            step: Step to write.
            status: Status to write.
            error: Step error, or None.
            columns: Notify step's still-owed columns, or None.
        """
        self._log.append_step_standalone(run, step, status, error=error, columns=columns)

    def latest_run(self, adapter: str, table: str) -> StoredRun | None:
        """Latest stored run for a table, or None.

        Args:
            adapter: Adapter holding the table.
            table: Table to read.

        Returns:
            Latest stored run, or None when none exists.
        """
        return self._query.latest_run(adapter, table)

    def run_by_id(
        self,
        run_id: str,
        *,
        adapter: str | None = None,
        table: str | None = None,
    ) -> StoredRun | None:
        """Stored run by id, optionally scoped to one table.

        Args:
            run_id: Run id to find.
            adapter: Adapter to scope to, or None for all.
            table: Table to scope to, or None for all.

        Returns:
            Newest stored run with the id, or None when none exists.
        """
        return self._query.run_by_id(run_id, adapter=adapter, table=table)

    def runs_for_id(self, run_id: str) -> list[StoredRun]:
        """Stored runs with one id, oldest first.

        Args:
            run_id: Run id to find.

        Returns:
            Stored runs with the id.
        """
        return self._query.runs_for_id(run_id)

    def run_by_seq(self, seq: int) -> StoredRun | None:
        """Stored run by seq, or None.

        Args:
            seq: Run seq to find.

        Returns:
            Stored run with the seq, or None when none exists.
        """
        return self._query.run_by_seq(seq)

    def list_runs(
        self,
        *,
        adapter: str | None = None,
        table: str | None = None,
        limit: int | None = None,
    ) -> list[StoredRun]:
        """Stored runs, newest first, optionally filtered and limited.

        Args:
            adapter: Adapter to filter by, or None for all.
            table: Table to filter by, or None for all.
            limit: Maximum runs to return, or None for all.

        Returns:
            Stored runs, newest first.
        """
        return self._query.list_runs(adapter=adapter, table=table, limit=limit)

    def run_tables(self) -> list[str]:
        """Tables with stored runs.

        Returns:
            Table names with stored runs.
        """
        return self._query.run_tables()

    def evidence_for_run(self, run: StoredRun) -> StoredEvidence | None:
        """Stored evidence for a run, or None.

        Args:
            run: Stored run to read evidence for.

        Returns:
            Stored evidence, or None when none was saved.
        """
        return self._query.evidence_for_run(run)

    def latest_reusable(
        self,
        adapter: str,
        tables: Collection[str],
        *,
        expect: ReuseExpectations,
        now: datetime | None = None,
    ) -> ReuseDecision:
        """Newest reusable run over the table spellings, with its evidence.

        The newest run by seq across the spellings is the candidate.
        Checks, in order: crashed, record version (older refuses,
        newer raises), halted,
        data-source failures, DataPrune version, unknown build,
        unknown adapter code, evidence fingerprint, readable
        ``recorded_at``, ``max_age`` disabled, future
        ``recorded_at``, too old; then the evidence
        step saved, and evidence present and bound to that run. Never
        raises for a run that cannot be reused,
        except a newer record: a corrupt stored run refuses like
        undecodable evidence, other storage errors propagate, and
        every other outcome is a refusal the command renders.

        Args:
            adapter: Adapter holding the tables.
            tables: Table spellings to consider.
            expect: What a stored run must match to be reused.
            now: Current time, or None for the current time.

        Returns:
            Reuse decision with the run and evidence, or the refusal.
        """
        candidates = []
        try:
            for name in tables:
                stored = self._query.latest_run(adapter, name)
                if stored is not None:
                    candidates.append(stored)
        except StoredRunError as exc:
            # A corrupt stored run cannot be reused: refuse it
            # like undecodable evidence, so the caller falls
            # back to a fresh scan instead of failing on it.
            return ReuseDecision(
                run=None,
                evidence=None,
                refusal=ReuseRefusal(kind="corrupt_run", run=None, detail={"error": str(exc)}),
            )
        if not candidates:
            return ReuseDecision(
                run=None,
                evidence=None,
                refusal=ReuseRefusal(kind="no_run", run=None),
            )
        latest = max(candidates, key=lambda s: s.seq)
        rec = latest.record

        def _refuse(
            kind: ReuseRefusalKind, detail: Mapping[str, str] | None = None
        ) -> ReuseDecision:
            return ReuseDecision(
                run=None,
                evidence=None,
                refusal=ReuseRefusal(kind=kind, run=latest, detail=dict(detail or {})),
            )

        if rec.error is not None:
            return _refuse(
                "crashed",
                {"stage": rec.failed_stage or "scan", "error": rec.error},
            )
        if rec.record_version > RUN_RECORD_VERSION:
            # A newer record built in memory refuses like a stored
            # one: every reader says upgrade, never falls back.
            raise RunRecordTooNewError(rec.run_id, rec.table, rec.record_version)
        if rec.record_version != RUN_RECORD_VERSION:
            return _refuse(
                "record_version_older",
                {
                    "record_version": str(rec.record_version),
                    "supported": str(RUN_RECORD_VERSION),
                },
            )
        if rec.halted:
            return _refuse("halted", {"reason": rec.halt_reason or "circuit breaker tripped"})
        if rec.data_source_failures:
            checks = ", ".join(sorted({f.check for f in rec.data_source_failures}))
            return _refuse("data_source_failures", {"checks": checks})
        if rec.dataprune_version is not None and rec.dataprune_version != expect.dataprune_version:
            return _refuse(
                "version_mismatch",
                {"dataprune_version": rec.dataprune_version, "build": expect.dataprune_version},
            )
        if dataprune.build_id() is None:
            # An unidentifiable build must refuse explicitly: two
            # "unknown" fingerprints could otherwise match.
            return _refuse("unknown_build")
        if adapter_code_id(adapter) is None:
            # An adapter whose code cannot be identified must
            # refuse like an unknown build, naming the adapter.
            return _refuse("unknown_adapter_code", {"adapter": adapter.strip().lower()})
        fingerprint = compute_evidence_fingerprint(
            adapter=adapter,
            table=rec.table,
            adapter_options=expect.adapter_options,
            config_values=expect.config_values,
        )
        if rec.evidence_fingerprint is None or rec.evidence_fingerprint != fingerprint:
            return _refuse("fingerprint_mismatch")
        age = scan_age_seconds(rec.recorded_at, now=now)
        if age is None:
            return _refuse("unparsable_recorded_at")
        if expect.max_age.total_seconds() <= 0:
            return _refuse("reuse_disabled")
        if age < -FUTURE_TOLERANCE:
            return _refuse(
                "future_recorded_at",
                {
                    "recorded_at": format_scan_instant_seconds(rec.recorded_at),
                    "ahead": format_age_span(-age),
                },
            )
        if age > expect.max_age.total_seconds():
            return _refuse("too_old", {"age": format_age_span(age)})
        if latest.evidence_status != RUN_STEP_SAVED:
            return _refuse("evidence_not_saved", {"status": latest.evidence_status})
        try:
            stored_evidence = self._query.evidence_for_run(latest)
        except EvidenceUndecodableError as exc:
            return _refuse("evidence_undecodable", {"error": str(exc)})
        if stored_evidence is None:
            return _refuse("evidence_missing")
        return ReuseDecision(run=latest, evidence=stored_evidence, refusal=None)

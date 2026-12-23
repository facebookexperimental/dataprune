# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One table scan's save: its three steps in order, over the services.

The CLI scan calls ``save_table_scan`` per table, and decides
each table's retry plan with ``retry_plan`` before the
pipeline runs. Steps stop at the first failure: a failed
step is already marked failed by the step that raised, and
later steps are not attempted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import dataprune
from dataprune import __version__ as _DATAPRUNE_VERSION
from dataprune.core.models import EvidenceCard
from dataprune.core.recommendations import ObservationResult, normalize_adapter_name
from dataprune.core.runs import (
    RUN_RECORD_VERSION,
    EvidenceTooNewError,
    EvidenceUndecodableError,
    RunRecord,
    StoredEvidence,
    StoredRun,
    StoredRunError,
    adapter_code_id,
)
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService
from dataprune.storage.contracts import RunKey, Step, StoreBusyError, WriteStepStatus


@dataclass(frozen=True)
class RetryPlan:
    """Per-table retry plan, decided before the pipeline runs.

    ``done``: the newest attempt holds the ledger; skip the
    table. ``resume``: the newest attempt's evidence is saved
    and bound, and its verdict inputs match the current scan;
    apply its proposals from the stored evidence, with no
    warehouse reads. ``skip``: a newer run refreshed
    the table, or the newest attempt's evidence was superseded;
    the newer run stands. ``rescan``: no attempt, or nothing
    resumable; run the pipeline fresh. ``stored`` is the newest
    attempt (for done, resume, skip, and an inputs-changed
    rescan); ``evidence`` is its stored evidence (for resume).
    ``inputs_changed`` marks a rescan whose stored evidence is
    saved and bound but was produced under different verdict
    inputs than the current scan. ``evidence_unusable`` marks a
    rescan whose stored evidence cannot be decoded at all:
    ``newer`` for a payload written by a newer DataPrune,
    ``corrupt`` for anything else undecodable; ``evidence_detail``
    is the payload version then, else the decode error.

    Args:
        action: Retry action: ``done``, ``resume``, ``skip``, or ``rescan``.
        stored: Newest attempt, or None when no attempt exists.
        evidence: Stored evidence for a resume, or None otherwise.
        inputs_changed: True when a rescan replaces stored evidence
            produced under different verdict inputs.
        evidence_unusable: Why a rescan's stored evidence cannot be
            decoded, or None when it decoded.
        evidence_detail: Payload version for ``newer``, decode error
            for ``corrupt``, else None.
    """

    action: Literal["done", "resume", "skip", "rescan"]
    stored: StoredRun | None = None
    evidence: StoredEvidence | None = None
    inputs_changed: bool = False
    evidence_unusable: Literal["newer", "corrupt"] | None = None
    evidence_detail: str | None = None


def _stored_inputs_match(record: RunRecord, current_fingerprint: str) -> bool:
    """True when a stored attempt carries the current scan's verdict inputs."""
    # An unidentifiable build never resumes: two "unknown"
    # fingerprints could otherwise match.
    if dataprune.build_id() is None:
        return False
    # An adapter whose code cannot be identified never resumes
    # either, for the same reason.
    if adapter_code_id(record.adapter) is None:
        return False
    # The fingerprint payload covers the DataPrune version but not
    # the record version; check both versions explicitly so a
    # payload-scheme change can never read as a match.
    return (
        record.record_version == RUN_RECORD_VERSION
        and record.dataprune_version == _DATAPRUNE_VERSION
        and record.evidence_fingerprint == current_fingerprint
    )


def retry_plan(
    runs: RunService,
    recs: RecommendationService,
    run_id: str,
    adapter: str,
    table: str,
    *,
    current_fingerprint: str,
) -> RetryPlan:
    """Decide a table's retry plan for one run id, without warehouse reads.

    Fail-closed: only saved, bound, non-crashed evidence resumes,
    and only when the stored attempt's verdict inputs match the
    current scan. Anything else rescans, except a superseded
    evidence (skip) and a refreshed key (done). The plan keys on
    the newest attempt of the job for the table: the newest
    attempt holds the ledger means done; a newer different run
    having refreshed means skip; otherwise the newest attempt's
    state decides resume vs rescan — so a newer attempt that
    died as a bare run row never wedges the job.

    Args:
        runs: Run service to read attempts from.
        recs: Recommendation service to read the ledger from.
        run_id: Run id of the job.
        adapter: Adapter holding the table.
        table: Table to plan for.
        current_fingerprint: Evidence fingerprint of the current
            scan's verdict inputs for the table.

    Returns:
        Retry plan for the table.
    """
    key = RunKey(run_id, adapter, table)
    attempts = [
        stored
        for stored in runs.runs_for_id(run_id)
        if normalize_adapter_name(stored.record.adapter) == adapter and stored.record.table == table
    ]
    latest = max(attempts, key=lambda stored: stored.seq, default=None)
    # The newest attempt holds the ledger: the job is done. A
    # bare later attempt never earns this: the ledger names the
    # attempt that refreshed.
    if latest is not None and recs.refreshed_run_seq(key) == latest.seq:
        return RetryPlan(action="done", stored=latest)
    if latest is None:
        return RetryPlan(action="rescan")
    # A newer different run already refreshed the table: it stands.
    if recs.refreshed_by_newer_run(adapter, table, latest.seq):
        return RetryPlan(action="skip", stored=latest)
    if latest.record.error is not None:
        return RetryPlan(action="rescan")
    if latest.evidence_status == "superseded":
        return RetryPlan(action="skip", stored=latest)
    if latest.evidence_status != "saved":
        return RetryPlan(action="rescan")
    try:
        evidence = runs.evidence_for_run(latest)
    except EvidenceTooNewError as exc:
        return RetryPlan(
            action="rescan",
            stored=latest,
            evidence_unusable="newer",
            evidence_detail=str(exc.version),
        )
    except EvidenceUndecodableError as exc:
        # The note already names the table and run: report only the
        # underlying cause, not the storage wrapper around it. A
        # cause-less error (a mis-bound payload) keeps its own text.
        cause = exc.__cause__
        return RetryPlan(
            action="rescan",
            stored=latest,
            evidence_unusable="corrupt",
            evidence_detail=str(cause) if cause is not None else str(exc),
        )
    if evidence is None:
        return RetryPlan(action="rescan")
    # A skipped recommendations step never converges by resuming:
    # the resume would skip again. A fresh scan re-evaluates,
    # and applies once the source recovers.
    if latest.proposals_status == "skipped":
        return RetryPlan(action="rescan")
    if any(failure.check == "usage" for failure in latest.record.data_source_failures):
        return RetryPlan(action="rescan")
    # Stored verdicts stand only under the inputs that produced
    # them: a changed config, adapter option, or build rescans
    # instead of applying stale cards. The evidence decode above
    # runs first, so undecodable evidence rescans with a note
    # instead of refusing outright.
    if not _stored_inputs_match(latest.record, current_fingerprint):
        return RetryPlan(action="rescan", stored=latest, inputs_changed=True)
    return RetryPlan(action="resume", stored=latest, evidence=evidence)


@dataclass(frozen=True)
class TableSaveOutcome:
    """One ``save_table_scan`` call: the run, the failed step, the proposals.

    ``failed_step`` is None when every attempted step finished;
    ``proposals`` is the saved observation, or None when the run
    skipped or superseded its recommendations step, or when a step
    failed. ``error`` is the original step error when one failed.
    ``superseded`` is True when a newer run already refreshed the
    table's recommendations, so the caller prints the superseded
    note without re-reading the store.

    Args:
        run: Stored run that was saved.
        failed_step: Failed step, or None when every attempted step finished.
        proposals: Saved observation, or None when skipped, superseded, or failed.
        error: Original step error, or None when no step failed.
        superseded: True when a newer run already refreshed the table.
    """

    run: StoredRun
    failed_step: Step | None
    proposals: ObservationResult | None
    error: Exception | None = None
    superseded: bool = False


def save_proposals_step(
    runs: RunService,
    recs: RecommendationService,
    run: StoredRun,
    cards: Sequence[EvidenceCard],
    *,
    now: datetime | None = None,
) -> tuple[WriteStepStatus, ObservationResult | None]:
    """Step 3: save one run's recommendations, writing the step row after.

    Returns the step status and the saved observation: ``saved``
    with the observation, ``skipped`` (a crash run, a usage-source
    failure, a relation failure, or an unanswered relation lookup
    after a known place) or ``superseded`` (a newer run already refreshed the
    table, or this attempt already applied), both with no
    observation. The decision transaction commits first, then the
    step row commits in its own transaction. The step row is written
    with the raising ``record_step`` (not the best-effort
    ``mark_step``): a failed step-row write re-raises — unmarked on
    busy, marked failed otherwise — instead of reporting success
    for a step that never landed. A caller error
    (``StoredRunError``) or a busy store re-raises unmarked; any
    other failure marks the step failed before re-raising. An
    already-applied attempt never downgrades: when the ledger is
    at this attempt's seq, the step stays/ends ``saved``
    (appended only when it is missing, pending, or failed and
    the evidence is saved).

    Args:
        runs: Run service to write the step row with.
        recs: Recommendation service to apply proposals with.
        run: Stored run to save proposals for.
        cards: Evidence cards for the run's columns.
        now: Instant to judge carried holds and rejections against;
            None reads the live clock.

    Returns:
        Step status and the saved observation.

    Raises:
        StoredRunError: The prior step never finished.
        StoreBusyError: The store is busy.
    """
    try:
        fresh = runs.require_prior_step(run, "recommendations")
        status, result = recs.apply_proposals(
            run,
            cards,
            no_refresh=set(run.record.no_refresh_columns),
            now=now,
        )
        if (
            status == "superseded"
            and recs.refreshed_run_seq(
                RunKey(
                    run.record.run_id, normalize_adapter_name(run.record.adapter), run.record.table
                )
            )
            == run.seq
        ):
            # Already applied by this attempt: write nothing that
            # downgrades. Append "saved" only for a missing,
            # pending, or failed step with saved evidence.
            if fresh.evidence_status == "saved" and fresh.proposals_status in ("pending", "failed"):
                runs.record_step(run, "recommendations", "saved")
        else:
            runs.record_step(run, "recommendations", status)
        return status, result
    except (StoredRunError, StoreBusyError):
        raise
    except Exception:
        runs.mark_step(run, "recommendations")
        raise


def save_table_scan(
    runs: RunService,
    recs: RecommendationService,
    rec: RunRecord,
    *,
    propose: bool = True,
    notify_status: WriteStepStatus | None = None,
    notify_error: str | None = None,
    notify_owed: Sequence[str] | None = None,
    now: datetime | None = None,
) -> TableSaveOutcome:
    """Persist a whole run: all three save steps, in order.

    A step failure stops the scan at that step and returns the
    outcome with ``failed_step`` set; earlier steps stay saved.
    A step that records ``superseded`` is not a failure: the
    remaining steps still run, each with its own newest-wins
    check. With ``propose=False`` the recommendations step is
    not attempted and stays pending.

    Args:
        runs: Run service to write steps with.
        recs: Recommendation service to apply proposals with.
        rec: Run record to persist.
        propose: False to skip the recommendations step.
        notify_status: First notify step status, or None to
            leave the step pending.
        notify_error: Notify error for a failed first step.
        notify_owed: Columns still owed a notification.
        now: Instant to judge carried holds and rejections against;
            None reads the live clock.

    Returns:
        Save outcome with the run, the failed step, and the proposals.
    """
    run = runs.record_run(
        rec,
        notify_status=notify_status,
        notify_error=notify_error,
        notify_owed=notify_owed,
    )
    try:
        runs.save_evidence(run)
    except Exception as exc:
        return TableSaveOutcome(run, failed_step="evidence", proposals=None, error=exc)
    if not propose:
        return TableSaveOutcome(run, failed_step=None, proposals=None)
    try:
        status, proposals = save_proposals_step(runs, recs, run, rec.evidence_cards, now=now)
    except Exception as exc:
        return TableSaveOutcome(run, failed_step="recommendations", proposals=None, error=exc)
    return TableSaveOutcome(
        run,
        failed_step=None,
        proposals=proposals,
        superseded=status == "superseded",
    )

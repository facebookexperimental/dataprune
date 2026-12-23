# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan service types and helpers: loop outcome, exit code, shared payloads."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from dataprune.adapters._accessors import (
    adapter_artifact_warnings,
    adapter_defines_hook,
    adapter_option_specs,
    adapter_run_record_data,
    adapter_scan_warning_key,
    adapter_usage_latency_note,
    call_hook,
)
from dataprune.adapters._contract import AdapterContractError, provides_protocol
from dataprune.adapters.options import source_identity_digest
from dataprune.adapters.protocols import (
    AdapterError,
    OwnerContactProvider,
    SchemaWarningsProvider,
)
from dataprune.core import adapter_values
from dataprune.core.busy import is_busy_error
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.evidence import pipeline_result_from_record, write_report
from dataprune.core.file_output import (
    NodeIdentity,
    overwritten_file,
    protected_content,
    resolve_output_path,
)
from dataprune.core.keep_alive.holds import (
    build_recorded_relations,
    find_old_decision_rows,
    find_stale_decision_rows,
    is_old_spelling,
    old_spelling_refusal_message,
    other_table_stale_decision_rows,
    source_time_for_adapter,
    spelling_set_for_adapter,
)
from dataprune.core.models import (
    DataSourceFailure,
    EvidenceCard,
    GuardCheckDetail,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.recommendations import (
    ObservationResult,
    Recommendation,
    RecommendationState,
    normalize_adapter_name,
    normalized_place,
    places_match,
)
from dataprune.core.runs import (
    RecordInvalidError,
    RunRecord,
    RunRecordTooNewError,
    StoredEvidence,
    StoredRun,
    StoredRunError,
    compute_evidence_fingerprint,
    crash_record_failure,
    evidence_config_values,
)
from dataprune.core.table_identity import resolve_table
from dataprune.core.text import (
    has_hidden_chars,
    has_refuse_chars,
    reveal_text,
)
from dataprune.services.bundle import Services
from dataprune.services.recommendations import RecommendationService, ReentryNote
from dataprune.services.runs import RunService
from dataprune.services.scan_save import (
    TableSaveOutcome,
    retry_plan,
    save_proposals_step,
    save_table_scan,
)
from dataprune.storage.contracts import (
    RecommendationIdClashError,
    RunKey,
    StorageError,
    StoreBusyError,
    WriteStepStatus,
)
from dataprune.storage.keep_alive.contract import KeepAliveReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RevokedApproval:
    """Approval the scan revoked: verdict changed after approval.

    Args:
        column: Column whose approval was revoked.
        old_verdict: Verdict at approval time.
        new_verdict: Verdict in the new scan.
        blockers: Scan-verdict blockers behind the new verdict.
    """

    column: str
    old_verdict: str
    new_verdict: str
    blockers: list[str]


@dataclass(frozen=True)
class ResetApproval:
    """Approval the scan reset: a new generation superseded it.

    Args:
        column: Column whose approval was reset.
        cause: Why it reset: a reappearance after absence, a schema change, or a place change.
        prior_generation: Generation of the reset approval.
        generation: Generation of the new recommendation.
    """

    column: str
    cause: Literal["reappearance", "schema-change", "place-change"]
    prior_generation: int
    generation: int


@dataclass(frozen=True)
class SavedTableInfo:
    """One table's save outcome, for the CLI to render.

    Args:
        outcome_kind: What happened to the recommendations: proposed,
            not refreshed because the usage source failed, not
            refreshed because the relation lookup left the place
            unknown, superseded by a newer run, or already applied
            for this run.
        new_count: New recommendations proposed.
        unchanged_count: Unchanged recommendations proposed.
        total: Total recommendations proposed.
        store_path: Store the recommendations were proposed to.
        revoked: Approvals the scan revoked.
        resets: Approvals the scan reset.
        schema_reset_columns: Columns whose approvals a schema change reset.
        report_path: Report written, spelled as the user asked, or None.
        run_id: Current pipeline run id, used by the already-applied note.
        report_text: Exact report text written, or None when none was.
        report_write_path: Resolved path the note sections append to, or None.
        report_written: Identity of the node the report went to, or None.
    """

    outcome_kind: Literal[
        "proposed",
        "not-refreshed-usage",
        "not-refreshed-relation",
        "superseded",
        "already-applied",
    ]
    new_count: int
    unchanged_count: int
    total: int
    store_path: str
    revoked: list[RevokedApproval]
    resets: list[ResetApproval]
    schema_reset_columns: list[str]
    report_path: Path | None
    run_id: str | None
    report_text: str | None = None
    report_write_path: Path | None = None
    report_written: NodeIdentity | None = None


@dataclass(frozen=True)
class ScanOutcome:
    """One scan's outcome: what ran, what failed, what to print and exit.

    Args:
        results: Pipeline results, one per table that ran.
        failed_tables: Tables the pipeline failed, with the error each hit.
        skipped_tables: Tables skipped, with why each was skipped.
        notify_failed: Tables whose notification failed, with the error.
        persistence_failed: Tables whose save failed, with the step lost.
        report_failed: Tables whose report write failed, with the
            error and whether the result was saved.
        halted: Whether any result halted on the circuit breaker.
    """

    results: list[PipelineResult] = field(default_factory=list)
    failed_tables: list[tuple[str, str]] = field(default_factory=list)
    skipped_tables: list[tuple[str, str]] = field(default_factory=list)
    notify_failed: list[tuple[str, str]] = field(default_factory=list)
    persistence_failed: list[tuple[str, str]] = field(default_factory=list)
    report_failed: list[tuple[str, str, bool]] = field(default_factory=list)
    halted: bool = False


def revoked_approvals(
    before: dict[str, Any],
    proposed: list[Any] | None,
) -> list[RevokedApproval]:
    """Collect approvals the scan revoked: verdict changed after approval.

    Args:
        before: Recommendations stored before this scan, by column.
        proposed: Proposed recommendations, or None when none were saved.

    Returns:
        Revoked approvals, in proposed order.
    """
    revoked: list[RevokedApproval] = []
    if not proposed:
        return revoked
    for rec in proposed:
        prior = before.get(rec.column)
        if prior is None or prior.id != rec.id:
            continue
        old_verdict = (prior.scan_verdict or "unknown").strip().lower()
        new_verdict = (rec.scan_verdict or "").strip().lower()
        if prior.state != RecommendationState.APPROVED or rec.state != RecommendationState.PROPOSED:
            continue
        if old_verdict == new_verdict:
            continue
        if new_verdict not in ("keep", "already_scheduled") and old_verdict != "already_scheduled":
            continue
        revoked.append(
            RevokedApproval(
                column=rec.column,
                old_verdict=old_verdict,
                new_verdict=new_verdict,
                blockers=list(rec.scan_verdict_blockers or []),
            )
        )
    return revoked


def reset_approvals(
    before: dict[str, Any],
    proposed: list[Any] | None,
) -> list[ResetApproval]:
    """Collect approvals the scan reset: schema, place, or reappearance.

    Args:
        before: Recommendations stored before this scan, by column.
        proposed: Proposed recommendations, or None when none were saved.

    Returns:
        Reset approvals, in proposed order.
    """
    resets: list[ResetApproval] = []
    if not proposed:
        return resets
    for rec in proposed:
        prior = before.get(rec.column)
        if prior is None or prior.id == rec.id:
            continue
        if prior.state != RecommendationState.APPROVED:
            continue
        cause: Literal["reappearance", "schema-change", "place-change"]
        if prior.schema_fingerprint != rec.schema_fingerprint:
            cause = "schema-change"
        elif not places_match(
            (prior.relation_name, prior.source_digest),
            (rec.relation_name, rec.source_digest),
        ):
            cause = "place-change"
        else:
            cause = "reappearance"
        resets.append(
            ResetApproval(
                column=rec.column,
                cause=cause,
                prior_generation=prior.generation,
                generation=rec.generation,
            )
        )
    return resets


def relation_refresh_skipped(
    result: PipelineResult,
    before: dict[str, Any],
    adapter_name: str,
) -> bool:
    """True when the run left the place unknown after a known place.

    The recommendation refresh skips in that case, so the scan must
    say so: without the warning the scan looks like a normal empty
    scan while the table stays frozen. A relation failure is not
    this case: the scan already fails loudly for it.

    Args:
        result: Pipeline result for the table.
        before: Recommendations stored before this scan, by column.
        adapter_name: Adapter holding the table.

    Returns:
        True when the refresh was skipped for an unanswered lookup.
    """
    if (result.relation_name or "").strip():
        return False
    if any(failure.check == "relation" for failure in result.data_source_failures):
        return False
    if not adapter_defines_hook(adapter_name, "get_relation_name"):
        return False
    return any(
        normalized_place(getattr(rec, "relation_name", None), getattr(rec, "source_digest", None))[
            0
        ]
        is not None
        for rec in before.values()
    )


def absent_recommendations(
    recommendations: RecommendationService,
    adapter: str,
    table: str,
    *,
    current_run_id: str | None = None,
) -> list[Recommendation]:
    """Collect latest recommendations absent from the latest scan.

    Emitted-then-dropped columns report only on the first scan that
    observes the absence; all other absences report every scan.

    Args:
        recommendations: Recommendation service to read from.
        adapter: Adapter name.
        table: Table to list for.
        current_run_id: Run id of the scan observing the absence.

    Returns:
        Absent recommendations, by column.
    """
    try:
        latest = recommendations.latest_by_column(adapter, table)
    except Exception as exc:
        logger.warning("Failed to list recommendations for '%s': %s", table, exc)
        return []
    absent = []
    for column in sorted(latest):
        rec = latest[column]
        if getattr(rec, "absent_since_run_id", None) is None:
            continue
        if (
            rec.state == RecommendationState.EMITTED
            and current_run_id is not None
            and rec.absent_since_run_id != current_run_id
        ):
            continue
        absent.append(rec)
    return absent


class ScanReporter(Protocol):
    """Per-table scan events, rendered by the CLI.

    The service reports raw values and structured payloads; the CLI owns
    all wording, escaping, and formatting. The header and the final
    summaries are not reporter methods: the CLI prints those itself.
    """

    def schema_warning(self, table: str, message: str) -> None:
        """Report one adapter schema warning.

        Args:
            table: Table the warning is about.
            message: Warning text, unescaped.
        """

    def done_fixup_failed(self, table: str, error: str) -> None:
        """Report a failed done-fixup step-row append.

        Args:
            table: Table whose step row was not appended.
            error: Error text.
        """

    def pipeline_failed(self, table: str, error: str, *, show_traceback: bool) -> None:
        """Report a failed table, with a traceback for unexpected errors.

        Args:
            table: Table the pipeline failed for.
            error: Error text.
            show_traceback: Print the traceback for an unexpected error.
        """

    def crash_record_unsaved(
        self, table: str, error: str, latest_run: RunRecord | None, latest_run_read: bool
    ) -> None:
        """Report a failed table whose crash record was not saved.

        Args:
            table: Table the pipeline failed for.
            error: Record-write failure, as ``"Type: message"``.
            latest_run: Latest stored run emit will use, or None when
                no stored run exists or the read failed.
            latest_run_read: False when the latest-run read itself failed.
        """

    def render_table(
        self,
        result: PipelineResult,
        card: EvidenceCard | None,
        *,
        synthetic: bool,
        person_resolver: Callable[[str], str | None] | None,
    ) -> None:
        """Render one table's result: one card when given, else the funnel.

        Args:
            result: Pipeline result to render.
            card: Evidence card to render alone, or None for the funnel.
            synthetic: Whether the scan is synthetic demo data.
            person_resolver: Live person resolver, or None.
        """

    def report_written(self, path: Path) -> None:
        """Report that the markdown report was written.

        Args:
            path: Report path written.
        """

    def report_failed(self, table: str, error: str) -> None:
        """Report a failed report write for a table: the result still saves.

        Args:
            table: Table whose report was not written.
            error: Error text.
        """

    def report_warning(self, table: str, message: str) -> None:
        """Report a warning from a landed report write for a table.

        Args:
            table: Table whose report landed with a warning.
            message: Warning text.
        """

    def notify_failed(self, table: str, error: str) -> None:
        """Report a failed notification for a table.

        Args:
            table: Table whose notification failed.
            error: Error text.
        """

    def no_notify_note(self) -> None:
        """Note that notifications were skipped by flag."""

    def nothing_new_note(self, table: str) -> None:
        """Note that a table's notification was skipped: it flags nothing new.

        Args:
            table: Table whose notification was skipped.
        """

    def table_resumed(self, table: str, run_id: str) -> None:
        """Report a table resuming from stored evidence.

        Args:
            table: Table resuming.
            run_id: Run id whose stored evidence resumes.
        """

    def table_inputs_changed(self, table: str, run_id: str) -> None:
        """Report a table scanning fresh because its scan inputs changed.

        Args:
            table: Table scanning fresh.
            run_id: Run id whose stored evidence no longer matches.
        """

    def table_evidence_unusable(
        self, table: str, run_id: str, kind: Literal["newer", "corrupt"], detail: str
    ) -> None:
        """Report a table rescanning because its stored evidence cannot be decoded.

        Args:
            table: Table rescanning.
            run_id: Run id whose stored evidence is unusable.
            kind: Why it cannot be decoded: ``newer`` or ``corrupt``.
            detail: Payload version for ``newer``, decode error for ``corrupt``.
        """

    def save_failed(
        self,
        table: str,
        step: Literal["build-run", "save-run", "evidence", "proposals", "notify"],
        error: str,
        *,
        record_invalid: bool = False,
    ) -> None:
        """Report a failed save step for a table.

        Args:
            table: Table whose save failed.
            step: Save step lost: building the run record, saving the
                run row, saving evidence, or proposing recommendations.
            error: Error text.
            record_invalid: True when the failure is a record the
                strict reader rejects, which recurs on every scan.
        """

    def table_saved(self, table: str, saved: SavedTableInfo) -> None:
        """Report one table's save outcome: counts and state changes.

        The absent list is reported separately, after it is computed:
        computing it may warn, and that warning must fall between the
        state-change notes and the absent notes.

        Args:
            table: Table saved.
            saved: Structured save outcome to render.
        """

    def table_saved_absent(
        self, table: str, saved: SavedTableInfo, absent: list[Recommendation]
    ) -> None:
        """Report the absent columns and append the report note sections.

        Args:
            table: Table saved.
            saved: Structured save outcome the sections build from.
            absent: Latest recommendations absent from the latest scan.
        """

    def keep_alive_expired(self, count: int) -> None:
        """Report columns whose keep-alive expired, back to review.

        This reports before the rejection re-entry runs: the rejection
        check may warn, and that warning must follow this line.

        Args:
            count: Columns whose keep-alive expired.
        """

    def reentry_notes(self, table: str, notes: list[ReentryNote]) -> None:
        """Report expired rejections returning to review.

        Args:
            table: Table re-entered.
            notes: Re-entry notes for expired rejections.
        """

    def rejection_expired(self, count: int) -> None:
        """Report columns whose rejection expired, back to review.

        Args:
            count: Columns whose rejection expired.
        """


@dataclass(frozen=True)
class ScanRequest:
    """What the user asked the scan to do, plus startup findings.

    Args:
        column_filter: Column to render alone, or None for the funnel.
        no_notify: Skip notifications.
        output: Markdown report path, or None.
        read_only: Do not write run records or the store.
        show_notify_note: Print the `--no-notify` note.
        candidate_commit: Working-tree commit recorded on each run.
        card_budget: Non-review evidence cards in the report, or None.
        cfg: Resolved scan config.
        options: Resolved adapter options, for the evidence fingerprint.
        adapter_name: Normalized adapter name.
        run_id: Run id reused across retries, or None.
        is_synthetic: Whether the scan is synthetic demo data.
        config_label: Config file for printed commands, or None.
        latency_note_error: Latency-note failure the header already
            hit, recorded on each result instead of re-reading the
            note, or None when the header read succeeded.
        hook_options: Offline hook options the adapter was built
            with, for canonicalizing tables the way the offline
            commands do, or None.
        protected_output_files: (label, path) pairs the per-table
            report must never overwrite.
        clock: The scan's clock, or None to capture one when the
            scan starts.
        remedy_options: Flag/env offline options.
    """

    column_filter: str | None
    no_notify: bool
    output: str | None
    read_only: bool
    show_notify_note: bool
    candidate_commit: str | None
    card_budget: int | None
    cfg: DataPruneConfig
    options: dict[str, str]
    adapter_name: str
    run_id: str | None
    is_synthetic: bool
    config_label: str | None = None
    latency_note_error: str | None = None
    hook_options: Mapping[str, str | None] | None = None
    protected_output_files: tuple[tuple[str, str], ...] = ()
    clock: ScanClock | None = None
    remedy_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScanDependencies:
    """The scan's collaborators: pipeline, services, and readers.

    Args:
        pipeline: Pipeline running each table.
        services: Services bundle for the store, or None without a store.
        keep_alive_provider: Keep-alive provider for tag warnings.
        adapter_instance: Adapter under scan.
        notify: Notify for one pipeline result and its due columns (None: all).
        decision_recommendations: Read-only decision reader for a
            store-less scan, or None. Its rows get the same
            old-spelling checks as the recording store's, so a
            keep recorded under another spelling refuses instead
            of reading as no hold. Nothing writes through it.
        decision_runs: That store's run reader, or None. With the
            decision reader it says whether the store knows a
            tag key, so a recorded adapter is honoured only
            when it has nothing for the key.
        decision_store_path: Store label naming that reader's
            store in refusal commands, or None.
    """

    pipeline: DataPrunePipeline
    services: Services | None
    keep_alive_provider: KeepAliveReader | None
    adapter_instance: Any
    notify: Callable[[PipelineResult, frozenset[str] | None], None]
    decision_recommendations: Any | None = None
    decision_runs: Any | None = None
    decision_store_path: str | None = None


class ScanAbort(Exception):
    """Abort the scan with one of the exits that bypass the outcome.

    The CLI maps the kind to the matching exit helper; the service never
    prints or exits itself.

    Args:
        kind: ``contract`` for a malformed adapter hook, ``no_evidence_card``
            for a column-filter column with no evidence card.
        message: Detail for the contract error.
        column: Column with no evidence card.
        table: Table of the column with no evidence card.
    """

    def __init__(
        self,
        kind: Literal["contract", "no_evidence_card"],
        message: str = "",
        column: str | None = None,
        table: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.column = column
        self.table = table


@dataclass(frozen=True)
class TableRunOutcome:
    """One table's run phase: skipped, failed, or ran with its result.

    Args:
        kind: ``skipped`` for a done or superseded table, ``failed`` for
            a table the pipeline failed, ``ran`` for a table that ran.
        table: Canonical table name.
        skip_reason: Why a skipped table was skipped, or None.
        error: Error a failed table hit, or None.
        result: Pipeline result for a ran table, or None.
        resumed: Stored run and evidence for a resumed table, or None.
        notify_error: Notification error recorded on the run, or None.
        notify_undelivered: Flagged columns still owed a notification, recorded on the run.
        notify_failed: Notification error for the outcome list, or None.
        notify_sent: True when a notification send was attempted.
        report_path: Report written for a ran table, or None.
        report_text: Exact report text written, or None when none was.
        report_write_path: Resolved path the report was written to, or None.
        report_written: Identity of the node the report went to, or None.
        report_error: Report-write error for a ran table, or None.
        crash_record_failure: Crash-record write failure for a failed
            table, as ``"Type: message"``, or None when the record
            saved or was never attempted.
    """

    kind: Literal["skipped", "failed", "ran"]
    table: str
    skip_reason: str | None = None
    error: str | None = None
    crash_record_failure: str | None = None
    result: PipelineResult | None = None
    resumed: tuple[StoredRun, StoredEvidence] | None = None
    notify_error: str | None = None
    notify_undelivered: list[str] = field(default_factory=list)
    notify_failed: str | None = None
    notify_sent: bool = False
    report_path: Path | None = None
    report_text: str | None = None
    report_write_path: Path | None = None
    report_written: NodeIdentity | None = None
    report_error: str | None = None


def _report_pending_schema_warnings(
    adapter_instance: Any,
    printed: set[tuple[str, str]],
    reporter: ScanReporter,
) -> None:
    """Report adapter schema warnings not yet printed."""
    if not provides_protocol(adapter_instance, SchemaWarningsProvider):
        return
    try:
        for warn_table, warn_msg in call_hook(
            adapter_instance, "get_schema_warnings", error_type=None
        ).items():
            if (warn_table, warn_msg) not in printed:
                reporter.schema_warning(warn_table, str(warn_msg))
                printed.add((warn_table, warn_msg))
    except Exception as exc:
        # Log and continue; silent schema narrowing would hide the failure.
        logger.warning("Failed to retrieve adapter schema warnings: %s", exc)


def _report_table_slug(table: str, used: set[str] | None) -> str:
    """File-name-safe, collision-free slug for a table's report file.

    Table labels may contain path separators (a legitimate label like
    ``folder/orders``); separators become underscores. A slug already
    used by an earlier table in this scan gains a numeric suffix, so
    two labels never share one report file. Uniqueness is
    case-insensitive: names differing only in case share one file on
    case-insensitive file systems. ``used`` holds lowercased slugs.
    """
    slugs = used if used is not None else set()
    base = table.replace("/", "_").replace("\\", "_")
    if base in ("", ".", ".."):
        base = "_"
    slug = base
    suffix = 2
    while slug.lower() in slugs:
        slug = f"{base}_{suffix}"
        suffix += 1
    slugs.add(slug.lower())
    return slug


def _report_table_slugs(tables: list[str]) -> list[str]:
    """Slugs for all configured tables, in config order.

    Computed once, before the scan loop, so every table keeps its
    name across runs and resumes: a skipped table still holds its
    slug, and a retried table does not take an earlier table's name.
    """
    used: set[str] = set()
    return [_report_table_slug(table, used) for table in tables]


def _flag_unsafe_names(result: PipelineResult) -> None:
    """Flag names that cannot be emitted, at the source, in place.

    A terminal-active identifier (column, table or relation) gets
    verdict KEEP with blocker ``unsafe_name`` and a reason naming
    the revealed name, so nothing about it can be approved into an
    emission. A hidden or non-breaking-space identifier — column,
    table or relation — on a prunable column routes to REVIEW
    with blocker ``hidden_name`` and a reason naming the revealed
    name, so an approval given before the flip does not survive
    it. Columns already kept or scheduled stay as they are,
    except a terminal-active name, which always keeps.

    Only flagged columns move between the verdict lists, and only
    from their current list to the target, appended at the end:
    every other list keeps its original order and members, and a
    list member with no evidence card is never touched. When
    nothing is flagged the lists — and the funnel — are left
    exactly as the pipeline set them, so a healthy scan stores
    and prints the same order it always did.
    """
    table_refuse = has_refuse_chars(result.table) or has_refuse_chars(result.relation_name or "")
    table_hidden = has_hidden_chars(result.table) or has_hidden_chars(result.relation_name or "")
    moved: list[tuple[str, Verdict]] = []
    for card in result.evidence_cards:
        name = card.column.name
        previous = card.verdict
        if has_refuse_chars(name) or table_refuse:
            offender = name if has_refuse_chars(name) else (result.relation_name or result.table)
            if "unsafe_name" not in {check.guard for check in card.checks}:
                card.checks.append(
                    GuardCheckDetail(
                        guard="unsafe_name",
                        passed=False,
                        reason=(
                            f"{reveal_text(offender)} cannot be emitted by DataPrune; drop by hand"
                        ),
                        metadata={"evaluated": True},
                    )
                )
            card.verdict = Verdict.KEEP
        elif (has_hidden_chars(name) or table_hidden) and card.verdict == Verdict.PRUNE:
            offender = name if has_hidden_chars(name) else (result.relation_name or result.table)
            if "hidden_name" not in {check.guard for check in card.checks}:
                card.checks.append(
                    GuardCheckDetail(
                        guard="hidden_name",
                        passed=False,
                        reason=(
                            f"{reveal_text(offender)} cannot be seen exactly; "
                            "review it before approving"
                        ),
                        metadata={"evaluated": True},
                    )
                )
            card.verdict = Verdict.REVIEW
        if card.verdict != previous:
            moved.append((name, card.verdict))
    if result.halted or not moved:
        # A halted run's lists stay as the pipeline set them (empty
        # prunable): flagging marks the cards only. With nothing
        # flagged, there is nothing to move at all.
        return
    lists = {
        Verdict.PRUNE: result.prunable,
        Verdict.KEEP: result.kept,
        Verdict.REVIEW: result.needs_review,
        Verdict.ALREADY_SCHEDULED: result.already_scheduled,
    }
    prunable_before = list(result.prunable)
    for name, verdict in moved:
        if not any(name in members for members in lists.values()):
            continue
        for members in lists.values():
            members[:] = [member for member in members if member != name]
        lists[verdict].append(name)
    if result.prunable != prunable_before:
        prunable = set(result.prunable)
        for stage in result.funnel:
            if stage.name == "final_prunable":
                stage.count = len(result.prunable)
                stage.columns = [c for c in stage.columns if c in prunable]


def _last_completed_run(services: Services, adapter_name: str, table: str) -> StoredRun | None:
    """The table's last completed run; None when the table has no runs.

    A crashed latest run never reached notify, so it is passed over
    for the newest completed one rather than read as delivered. The
    helper raises what the reads raise: the callers decide how a
    newer, corrupt, or busy store reads.
    """
    last = services.runs.latest_run(adapter_name, table)
    if last is not None and last.record.error is not None:
        runs = services.runs.list_runs(adapter=adapter_name, table=table)
        last = next((run for run in runs if run.record.error is None), None)
    return last


def _refuse_newer_stored_runs(
    services: Services | None,
    adapter_name: str,
    adapter_instance: Any,
    tables: list[str],
    hook_options: Mapping[str, str | None] | None = None,
) -> None:
    """Refuse before the table loop when any listed table's stored run is newer.

    Every table is checked before the first one runs, so a newer run
    anywhere refuses with nothing fetched, scanned, printed as a
    report, written, or recorded. Each listed name is checked as
    written and, when canonicalization succeeds and differs, under
    its canonical spelling too: runs are stored under the canonical
    name, and the `table:` shorthand is never canonicalized before
    the loop.
    """
    if services is None:
        return
    for table in tables:
        try:
            canonical = _canonical_table_name(adapter_instance, adapter_name, table, hook_options)
        except Exception:
            # A name that cannot be canonicalized checks raw only;
            # the table loop still fails that table cleanly, as
            # today.
            canonical = None
        names = [table]
        if canonical is not None and canonical != table:
            names.append(canonical)
        for name in names:
            try:
                _last_completed_run(services, adapter_name, name)
            except RunRecordTooNewError:
                raise
            except Exception as exc:
                # Any other read failure is left for later: the same
                # reads run again in _undelivered_columns, which keeps
                # today's warning-and-proceed handling for corrupt or
                # busy reads, so the gate changes nothing but the
                # newer case.
                logger.debug("Pre-loop run read deferred for '%s': %s", name, exc)
                continue


def _undelivered_columns(
    services: Services | None, adapter_name: str, table: str
) -> frozenset[str] | None:
    """Columns the table's last completed run failed to notify about; None when unreadable.

    A crashed run never reached notify, so it is passed over rather than read as delivered.
    A newer run record propagates: it refuses with an upgrade line, never a warning.
    """
    if services is None:
        return frozenset()
    try:
        last = _last_completed_run(services, adapter_name, table)
    except RunRecordTooNewError:
        raise
    except Exception as exc:
        logger.warning("Failed to read the last run for '%s': %s", table, exc)
        return None
    return frozenset(last.notify_owed) if last is not None else frozenset()


def _due_columns(
    result: PipelineResult,
    services: Services | None,
    adapter_name: str,
    table: str,
    cfg: DataPruneConfig,
    undelivered: frozenset[str] | None,
) -> frozenset[str] | None:
    """Flagged columns a notification is due for under ``notification.notify_on``.

    A column is due when its newest stored row was not flagged (no row, or a verdict other
    than prune or review) or the table's last completed run failed to notify about it, so a
    failed send is retried and a delivered one is not.

    Returns:
        Due columns, or None when the whole table is due: the run halted, ``notify_on`` is
        ``every_scan``, there is no store, or the store cannot be read.
    """
    if (
        result.halted
        or cfg.notification.notify_on == "every_scan"
        or services is None
        or undelivered is None
    ):
        return None
    try:
        known = services.recommendations.latest_by_column(adapter_name, table)
    except Exception as exc:
        # An unreadable store must not silence the notification: send it.
        logger.warning("Failed to read recommendations for '%s': %s", table, exc)
        return None
    # New means not flagged before: no stored row, or the newest row's scan verdict was
    # neither prune nor review. A schema change, a moved table, or a returning column
    # re-proposes without notifying. Exact newness is known only after the save, which
    # runs after notify so the run row's notify step can carry the outcome.
    flagged = {
        name
        for name, rec in known.items()
        if (rec.scan_verdict or "").strip().lower() in ("prune", "review")
    }
    return frozenset(
        column
        for column in (*result.prunable, *result.needs_review)
        if column not in flagged or column in undelivered
    )


@dataclass(frozen=True)
class _TableRun:
    """Invariant per-table inputs for one table's run.

    Args:
        table: Table to run, as configured.
        pipeline: Pipeline running each table.
        services: Services bundle for the store, or None without a store.
        keep_alive_provider: Keep-alive provider for tag warnings.
        adapter_instance: Adapter under scan.
        adapter_name: Normalized adapter name.
        cfg: Resolved scan config.
        run_id: Run id reused across retries, or None.
        read_only: Do not write run records or the store.
        no_notify: Skip notifications.
        show_notify_note: Print the `--no-notify` note.
        output: Markdown report path, or None.
        card_budget: Non-review evidence cards in the report, or None.
        column_filter: Column to render alone, or None for the funnel.
        is_synthetic: Whether the scan is synthetic demo data.
        notify: Notify for one pipeline result and its due columns (None: all).
        printed_schema_warnings: Schema warnings already printed.
        reporter: Reporter for per-table events.
        latency_note_error: Latency-note failure the scan header
            already hit, recorded on this result instead of
            re-reading the note, or None to read it here.
        report_slug: Precomputed report slug for this table, or None
            for a single-table scan (the output path is used as-is).
        config_label: Config file for printed commands, or None.
        options: Resolved adapter options, or None.
        decision_recommendations: Read-only decision reader for a
            store-less scan, or None (see ``ScanDependencies``).
        decision_runs: That store's run reader, or None.
        decision_store_path: Store label naming that reader's
            store in refusal commands, or None.
        protected_output_files: (label, path) pairs the report
            must never overwrite.
        clock: The scan's clock, shared by every table.
        remedy_options: Flag/env offline options.
    """

    table: str
    pipeline: DataPrunePipeline
    services: Services | None
    keep_alive_provider: KeepAliveReader | None
    adapter_instance: Any
    adapter_name: str
    cfg: DataPruneConfig
    run_id: str | None
    read_only: bool
    no_notify: bool
    show_notify_note: bool
    output: str | None
    card_budget: int | None
    column_filter: str | None
    is_synthetic: bool
    notify: Callable[[PipelineResult, frozenset[str] | None], None]
    printed_schema_warnings: set[tuple[str, str]]
    reporter: ScanReporter
    latency_note_error: str | None
    report_slug: str | None
    config_label: str | None
    options: Mapping[str, str | None] | None
    clock: ScanClock
    decision_recommendations: Any | None = None
    decision_runs: Any | None = None
    decision_store_path: str | None = None
    hook_options: Mapping[str, str | None] | None = None
    protected_output_files: tuple[tuple[str, str], ...] = ()
    remedy_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SpellingCheck:
    """Pre-run decision-row findings.

    Args:
        stale_decisions: Stale decision rows for other tables, as
            ``(kind, table, column)`` items.
    """

    stale_decisions: frozenset[tuple[str, str, str]] = frozenset()


def _canonical_table_name(
    adapter_instance: Any,
    adapter_name: str,
    table: str,
    hook_options: Mapping[str, str | None] | None = None,
) -> str:
    """Canonical spelling of one table.

    Canonicalize so every spelling resolves to one table; a bad name fails
    this table, not the run. A hook raise that is not a
    contract error fails the table cleanly as an adapter
    error, never as a traceback.
    """
    try:
        canonical = resolve_table(
            adapter_name, table, hook_options, adapter_instance=adapter_instance
        ).key
    except (AdapterError, AdapterContractError):
        raise
    except ValueError as exc:
        raise AdapterError(str(exc)) from exc
    if canonical is None:
        # A declining hook reads as fail-closed, never as a
        # table named None: spelling sets and reporters would
        # crash on it. Fail this table cleanly instead.
        raise AdapterError(
            f"Adapter {adapter_name!r}: hook 'canonical_table' declined "
            f"to canonicalize table {table!r} (returned None); refusing "
            "to scan an uncanonicalized table"
        )
    return canonical


def _canonicalize_table(run: _TableRun) -> str:
    """Canonical spelling of one table.

    Canonicalize so every spelling resolves to one table; a bad name fails
    this table, not the run. A hook raise that is not a
    contract error fails the table cleanly as an adapter
    error, never as a traceback.
    """
    return _canonical_table_name(
        run.adapter_instance, run.adapter_name, run.table, run.hook_options
    )


def _probe_current_relation(
    adapter_instance: Any, table: str, adapter_name: str = "adapter"
) -> str | None:
    """Current warehouse relation for the spelling check, or None when unknown.

    Lazy: some adapters resolve relations with a warehouse
    query, so the spelling check calls this only when a stale
    item needs the relation rule to be placed, at most once
    per table. A raise or a non-string answer reads as
    unknown here, because the pipeline's own relation lookup
    records that failure later.
    """
    return adapter_values.probe_relation(adapter_instance, table, adapter_name)


def _check_table_spellings(run: _TableRun, tbl: str) -> _SpellingCheck:
    """Refuse spellings recorded elsewhere for one canonical table."""
    # Old spellings refuse: a hold or decision recorded under
    # another spelling of this table is never treated as a
    # hold, and the scan refuses instead of silently
    # ignoring it. The store is checked; the refusal names
    # the re-record and retire commands.
    detector_options = run.hook_options if run.hook_options is not None else run.options
    spelling_set = spelling_set_for_adapter(
        run.adapter_name, tbl, options=detector_options, adapter_instance=run.adapter_instance
    )
    # The instance path always returns a set (the manifest is loaded).
    assert spelling_set is not None
    old: list[Any] = []
    # Decision rows are checked against the recording store,
    # or, for a store-less scan, the read-only default store
    # whose keeps hold columns: a keep under another spelling
    # refuses either way instead of reading as no hold.
    decision_reader = (
        run.services.recommendations if run.services is not None else run.decision_recommendations
    )
    configured_store = str(run.cfg.store.path) if run.cfg.store.path else None
    decision_store = (
        configured_store
        if run.services is not None
        else (run.decision_store_path or configured_store)
    )
    rows_by_table: dict[str, Any] = {}
    if decision_reader is not None:
        listing = getattr(decision_reader, "list", None)
        tables = getattr(decision_reader, "recommendation_tables", None)
        if callable(listing) and callable(tables):
            try:
                stored_tables = tables(adapter=run.adapter_name)
            except StorageError as exc:
                raise AdapterError(f"store {decision_store} could not be read: {exc}") from exc
            for stored in stored_tables:
                try:
                    rows_by_table[stored] = listing(adapter=run.adapter_name, table=stored)
                except StorageError as exc:
                    raise AdapterError(f"store {decision_store} could not be read: {exc}") from exc
    # Relations from the rows just read (no extra reads),
    # plus the adapter's current relation when a stale item
    # the old rules cannot place has recorded relations.
    base_relations = build_recorded_relations(rows_by_table, tbl)
    # Other-table items under the old rules: they decide the
    # probe, and the decision rows among them feed the warning
    # below. When the scan proceeds, the relation rule related
    # nothing, so this partition equals the with-relations one.
    other_decisions: list[Any] = []
    needs_probe = False
    for rows in rows_by_table.values():
        other_decisions.extend(
            other_table_stale_decision_rows(
                rows,
                adapter=run.adapter_name,
                options=detector_options,
                table=tbl,
                adapter_instance=run.adapter_instance,
            )
        )
    if not needs_probe:
        needs_probe = any(base_relations.by_table.get(item.table) for item in other_decisions)
    if needs_probe:
        probed = _probe_current_relation(run.adapter_instance, tbl, run.adapter_name)
        relations = build_recorded_relations(
            rows_by_table,
            tbl,
            extra_relations=(probed,),
            source_time=source_time_for_adapter(run.adapter_name, detector_options),
        )
    else:
        relations = base_relations
    for stored, rows in rows_by_table.items():
        old.extend(
            find_stale_decision_rows(
                rows,
                adapter=run.adapter_name,
                options=detector_options,
                table=tbl,
                adapter_instance=run.adapter_instance,
                relations=relations,
            )
        )
        if not is_old_spelling(stored, tbl, spelling_set):
            continue
        old.extend(
            find_old_decision_rows(
                tbl,
                rows,
                spelling_set=spelling_set,
            )
        )
    if old:
        raise AdapterError(
            old_spelling_refusal_message(
                run.adapter_name,
                tbl,
                old,
                store_path=decision_store,
                config=run.config_label,
                relations=relations,
                adapter_options=run.remedy_options,
            )
        )
    return _SpellingCheck(
        stale_decisions=frozenset((item.kind, item.table, item.column) for item in other_decisions),
    )


@dataclass(frozen=True)
class _RetryRun:
    """Retry-plan decision and the result it produced.

    Args:
        outcome: Early skipped or failed outcome, or None when the
            table ran and produced a result.
        resumed: Stored run and evidence for a resumed table, or None.
        result: Pipeline result for a table that ran, or None with
            an early outcome.
    """

    outcome: TableRunOutcome | None = None
    resumed: tuple[StoredRun, StoredEvidence] | None = None
    result: PipelineResult | None = None


def evidence_fingerprint_for(
    adapter_name: str,
    table: str,
    options: Mapping[str, str | None] | None,
    cfg: DataPruneConfig,
) -> str:
    """Evidence fingerprint for one table's verdict inputs.

    The record-time save and the retry freshness check both call
    this helper, so the two computations cannot drift apart: a
    drift would make every retry rescan instead of resuming.

    Args:
        adapter_name: Adapter holding the table.
        table: Canonical table name.
        options: Adapter option values; unset (None) values drop out.
        cfg: Scan config; verdict-affecting values feed the hash.

    Returns:
        The evidence fingerprint.
    """
    values: dict[str, str] = {}
    for key, value in (options or {}).items():
        if value is not None:
            values[key] = value
    return compute_evidence_fingerprint(
        adapter=adapter_name,
        table=table,
        adapter_options=values,
        config_values=evidence_config_values(cfg.to_dict()),
    )


def _run_retry_plan(run: _TableRun, tbl: str) -> _RetryRun:
    """Decide the retry plan and run or resume one table."""
    # Retry plan, only with an explicit run id. Done and skip read nothing
    # from the warehouse; resume applies the stored proposals; anything else rescans.
    resumed: tuple[StoredRun, StoredEvidence] | None = None
    if run.run_id is not None and run.services is not None and not run.read_only:
        _plan = retry_plan(
            run.services.runs,
            run.services.recommendations,
            run.run_id,
            run.adapter_name,
            tbl,
            current_fingerprint=evidence_fingerprint_for(
                run.adapter_name, tbl, run.options, run.cfg
            ),
        )
        if _plan.action == "done":
            # Append the step to the attempt that refreshed, so the run reads
            # consistently.
            try:
                refreshed_seq = run.services.recommendations.refreshed_run_seq(
                    RunKey(run.run_id, run.adapter_name, tbl)
                )
                refreshed = (
                    run.services.runs.run_by_seq(refreshed_seq)
                    if refreshed_seq is not None
                    else None
                )
                if (
                    refreshed is not None
                    and refreshed.evidence_status == "saved"
                    and refreshed.proposals_status in ("pending", "failed")
                ):
                    run.services.runs.record_step(refreshed, "recommendations", "saved")
            except Exception as e:
                run.reporter.done_fixup_failed(tbl, str(e))
                return _RetryRun(outcome=TableRunOutcome(kind="failed", table=tbl, error=str(e)))
            return _RetryRun(
                outcome=TableRunOutcome(
                    kind="skipped",
                    table=tbl,
                    skip_reason=f"already recorded for run '{run.run_id}'",
                )
            )
        if _plan.action == "skip":
            return _RetryRun(
                outcome=TableRunOutcome(kind="skipped", table=tbl, skip_reason="a newer run stands")
            )
        if _plan.action == "resume" and _plan.stored is not None and _plan.evidence is not None:
            run.reporter.table_resumed(tbl, run.run_id)
            resumed = (_plan.stored, _plan.evidence)
        elif _plan.inputs_changed:
            run.reporter.table_inputs_changed(tbl, run.run_id)
        elif _plan.evidence_unusable is not None:
            run.reporter.table_evidence_unusable(
                tbl, run.run_id, _plan.evidence_unusable, _plan.evidence_detail or ""
            )
        # A resume plan without stored evidence falls through to a fresh scan.
    if resumed is not None:
        result = pipeline_result_from_record(resumed[0].record, resumed[1].payload)
    else:
        result = run.pipeline.run(tbl, clock=run.clock)
    return _RetryRun(outcome=None, resumed=resumed, result=result)


def _stale_item_label(kind: str, table: str, column: str) -> str:
    """One stale item as ``table.column (kind)``, revealed for display."""
    shown = {"rejected": "rejection", "approved": "approval"}.get(kind, kind)
    return f"{reveal_text(f'{table}.{column}')} ({shown})"


def _stale_decision_remove_clause(items: set[tuple[str, str, str]]) -> str:
    """Deleted-table remedy for the decision kinds present.

    A reopen lifts a keep-alive hold only when it directly
    follows it, so holds go through ``hold remove``; rejections and
    approvals go through ``reopen``. With both kinds present,
    each command is named for its own kind.
    """
    clauses = []
    if any(kind == "hold" for kind, _table, _column in items):
        clauses.append(
            "lift each hold with "
            "`dataprune hold remove --table <table> --column <column> "
            "--store <store> --reason <reason>`"
        )
    if any(kind != "hold" for kind, _table, _column in items):
        clauses.append(
            "retire each rejection or approval with "
            "`dataprune reopen --table <table> --column <column> "
            "--store <store> --reason <reason>`"
        )
    return ", and ".join(clauses)


def _other_table_stale_warning(
    new_items: set[tuple[str, str, str]],
    *,
    adapter_name: str,
    subject: str,
    entry_word: str,
    remove_clause: str,
) -> str:
    """Warning naming stale items for other tables, with the remedy.

    Names each item, at most ten, then "and N more". A renamed
    table's entries map with an explicit rekey; a deleted
    table's entries go through the removal command for the
    kind. Names are revealed, as in the other name-bearing
    warnings.
    """
    ordered = sorted(new_items, key=lambda item: (item[1], item[2], item[0]))
    shown = ", ".join(_stale_item_label(*item) for item in ordered[:10])
    if len(ordered) > 10:
        shown += f"; and {len(ordered) - 10} more"
    return (
        f"Stale {subject} for other tables were skipped: {shown}. "
        f"For a renamed table, map each {entry_word} with "
        f"`dataprune hold rekey --adapter {adapter_name} "
        "--from <old table> --to <current table>`; "
        f"for a deleted table, {remove_clause}."
    )


def _apply_drift_warnings(
    run: _TableRun,
    tbl: str,
    result: PipelineResult,
    stale_decisions: frozenset[tuple[str, str, str]],
    seen_stale_items: set[tuple[str, str, str]],
    schema_warnings_before: set[str],
) -> None:
    """Warn once about stale items for other tables, then record drift warnings."""
    # Stale items for other tables were read past above; say so
    # once per scan, on the first result that reads each item,
    # so they are not silent until their own table is scanned.
    # This never refuses and changes no verdict.
    new_decisions = set(stale_decisions) - seen_stale_items
    if new_decisions:
        seen_stale_items.update(new_decisions)
        result.warnings.setdefault(
            "stale_decisions",
            _other_table_stale_warning(
                new_decisions,
                adapter_name=run.adapter_name,
                subject="store decisions",
                entry_word="entry",
                remove_clause=_stale_decision_remove_clause(new_decisions),
            ),
        )

    # Drift warnings populate during resolution, so check after, not before.
    if provides_protocol(run.adapter_instance, SchemaWarningsProvider):
        _report_pending_schema_warnings(
            run.adapter_instance, run.printed_schema_warnings, run.reporter
        )
        try:
            artifact_warnings = adapter_artifact_warnings(run.adapter_instance, tbl)
            if artifact_warnings is not None:
                for art_key, art_msg in artifact_warnings.items():
                    result.warnings.setdefault(art_key, art_msg)
        except AdapterContractError as exc:
            # A malformed artifact-warnings hook fails the scan; a dropped warning would hide it.
            raise ScanAbort("contract", message=str(exc)) from exc
        except Exception as exc:
            # These warnings caveat partial evidence: losing them must show on the result.
            logger.warning("Failed to retrieve adapter artifact warnings: %s", exc)
            result.warnings.setdefault(
                "artifact_warnings_error",
                f"Failed to retrieve adapter artifact warnings: {exc}",
            )
        # Record warnings on the result: this table's own, or new ones.
        try:
            for warn_table, warn_msg in call_hook(
                run.adapter_instance, "get_schema_warnings", error_type=None
            ).items():
                if warn_table != tbl and warn_msg in schema_warnings_before:
                    continue
                warn_key = adapter_scan_warning_key(run.adapter_name, warn_msg)
                if warn_key is not None:
                    result.warnings.setdefault(warn_key, warn_msg)
        except AdapterContractError as exc:
            # A malformed warning-key hook fails the scan; a dropped warning would hide it.
            raise ScanAbort("contract", message=str(exc)) from exc
        except Exception as exc:
            # A failure here must surface like a warning, not only in
            # the log: the scan output and report carry it, while the
            # verdicts stand (the warnings never decided them).
            logger.warning("Failed to retrieve adapter schema warnings: %s", exc)
            result.warnings.setdefault(
                "schema_warnings_error",
                f"Failed to retrieve adapter schema warnings: {exc}",
            )
        # Record usage latency on the result, not just the header.
        # When the header already hit the failure, record its
        # message without re-reading the note: one failure, one
        # warning, and no second log line.
        if run.latency_note_error is not None:
            result.warnings.setdefault("usage_latency_error", run.latency_note_error)
        else:
            try:
                latency_note = adapter_usage_latency_note(run.adapter_instance)
                if latency_note is not None:
                    result.warnings.setdefault("usage_latency", latency_note)
            except Exception as exc:
                logger.warning("Failed to retrieve adapter latency note: %s", exc)
                result.warnings.setdefault(
                    "usage_latency_error",
                    f"Failed to retrieve adapter latency note: {exc}",
                )


@dataclass(frozen=True)
class _ReportOutcome:
    """Report write and notification results for one table.

    Args:
        report_path: Report written, or None when no report was written.
        report_text: Exact report text written, or None when none was.
        report_write_path: Resolved path the report was written to, or None.
        report_written: Identity of the node the report went to, or None.
        report_error: Report-write error, or None when the write succeeded.
        notify_error: Notification error recorded on the run, or None.
        notify_undelivered: Flagged columns still owed a notification, recorded on the run.
        notify_failed: Notification error for the outcome list, or None.
        notify_sent: True when a notification send was attempted.
    """

    report_path: Path | None = None
    report_text: str | None = None
    report_write_path: Path | None = None
    report_written: NodeIdentity | None = None
    report_error: str | None = None
    notify_error: str | None = None
    notify_undelivered: list[str] = field(default_factory=list)
    notify_failed: str | None = None
    notify_sent: bool = False


class _ProtectedReportPath(Exception):
    """A per-table report path names a protected file; the report is refused."""


def _write_report_and_notify(
    run: _TableRun,
    tbl: str,
    result: PipelineResult,
    resumed: tuple[StoredRun, StoredEvidence] | None,
) -> _ReportOutcome:
    """Write one table's report, then notify for it."""
    report_path: Path | None = None
    report_text: str | None = None
    report_write_path: Path | None = None
    report_written: NodeIdentity | None = None
    report_error: str | None = None
    if run.output:
        try:
            # All report path preparation lives inside the boundary:
            # a label the file system rejects must fail like any
            # other report failure, never discard the result.
            out_path = Path(run.output)
            if run.report_slug is not None:
                out_path = out_path.with_name(
                    f"{out_path.stem}_{run.report_slug}{out_path.suffix or '.md'}"
                )
            # Judge before resolving: a link through the device directory
            # or a kernel tree refuses instead of reaching its end. A link
            # to an ordinary file is never followed: the checks and the
            # write share the spelling, and the writer replaces the link.
            resolved = resolve_output_path(str(out_path))
            label = overwritten_file(str(resolved), run.protected_output_files)
            if label is None:
                label = protected_content(str(resolved))
            if label is not None:
                raise _ProtectedReportPath(
                    f"Refusing to write the report to {out_path}: it would overwrite {label}"
                )
            written = write_report(
                result, resolved, is_synthetic_demo=run.is_synthetic, card_budget=run.card_budget
            )
        except _ProtectedReportPath as e:
            report_error = str(e)
            run.reporter.report_failed(tbl, report_error)
        except Exception as e:
            # The report is a side output: a failed write must not
            # discard the completed result. The caller still saves
            # it, and the failure fails the scan at the end. This
            # line claims nothing about the save: the save has not
            # happened yet, and it may still fail or be skipped
            # without a store. An empty message prints the class
            # alone, never a dangling colon.
            message = str(e)
            report_error = f"{e.__class__.__name__}: {message}" if message else e.__class__.__name__
            run.reporter.report_failed(tbl, report_error)
        else:
            # A not-durable write counts as written: the bytes
            # are in place, and its warnings reach stderr
            # through the reporter.
            report_path = out_path
            report_write_path = resolved
            report_written = written.result.written if written is not None else None
            report_text = written.text if written is not None else None
            run.reporter.report_written(out_path)
            if written is not None:
                for warning in written.result.warnings:
                    run.reporter.report_warning(tbl, warning)

    # Notify failure exits 3, not 1: results exist, so the scheduler sees
    # failure without discarding them.
    # The run row is written after notify, so its notify step captures the outcome.
    notify_error: str | None = None
    notify_failed: str | None = None
    notify_sent = False
    flagged = [*result.prunable, *result.needs_review]
    undelivered = _undelivered_columns(run.services, run.adapter_name, tbl)
    # Without a send, columns still owed a notification carry over to this run's record.
    notify_undelivered = [column for column in flagged if column in (undelivered or ())]
    # A resumed table notifies again only when the original notification failed.
    if not run.no_notify and (resumed is None or resumed[0].notify_status == "failed"):
        due = _due_columns(result, run.services, run.adapter_name, tbl, run.cfg, undelivered)
        if due is not None and not due:
            run.reporter.nothing_new_note(tbl)
        else:
            try:
                notify_sent = True
                run.notify(result, due)
                # A halted run reaches only the top-level destination, never a team route, so
                # routed teams' columns stay owed until a scan that does not halt sends them.
                routed = bool(run.cfg.notification.routes) or (
                    run.cfg.notification.default_route is not None
                )
                notify_undelivered = flagged if result.halted and routed else []
            except Exception as e:
                notify_error = f"{e.__class__.__name__}: {e}"
                notify_failed = str(e)
                # Routed sends name the columns of the sends that failed; read by name, as
                # services never import notifiers. Any other failure owes every column.
                failed_columns = getattr(e, "undelivered", None)
                notify_undelivered = (
                    flagged
                    if failed_columns is None
                    else [column for column in flagged if column in failed_columns]
                )
                run.reporter.notify_failed(tbl, str(e))
                # Continue to RECORD — do not discard results.
    elif run.no_notify:
        # Not sent this scan: what would have been due stays owed for the next one.
        due = _due_columns(result, run.services, run.adapter_name, tbl, run.cfg, undelivered)
        notify_undelivered = [column for column in flagged if due is None or column in due]
        if run.show_notify_note:
            run.reporter.no_notify_note()

    return _ReportOutcome(
        report_path=report_path,
        report_text=report_text,
        report_write_path=report_write_path,
        report_written=report_written,
        report_error=report_error,
        notify_error=notify_error,
        notify_undelivered=notify_undelivered,
        notify_failed=notify_failed,
        notify_sent=notify_sent,
    )


def _best_effort_latest_run(run: _TableRun, tbl: str) -> tuple[bool, StoredRun | None]:
    """Latest stored run for the crash-record warning, and whether it read.

    Best-effort: the read only feeds the warning, so a failure
    reports unreadable instead of failing the table it reports
    on. Without a store there is genuinely no stored run.
    """
    if run.services is None:
        return True, None
    try:
        return True, run.services.runs.latest_run(run.adapter_name, tbl)
    except Exception:  # noqa: BLE001 - best-effort warning read: any failure reports unreadable
        logger.debug("Could not read the latest stored run for '%s'", tbl)
        return False, None


def run_table(
    *,
    table: str,
    pipeline: DataPrunePipeline,
    services: Services | None,
    keep_alive_provider: KeepAliveReader | None,
    adapter_instance: Any,
    adapter_name: str,
    cfg: DataPruneConfig,
    run_id: str | None,
    read_only: bool,
    no_notify: bool,
    show_notify_note: bool,
    output: str | None,
    card_budget: int | None,
    column_filter: str | None,
    is_synthetic: bool,
    notify: Callable[[PipelineResult, frozenset[str] | None], None],
    printed_schema_warnings: set[tuple[str, str]],
    reporter: ScanReporter,
    seen_other_table_stale_items: set[tuple[str, str, str]] | None = None,
    latency_note_error: str | None = None,
    report_slug: str | None = None,
    config_label: str | None = None,
    options: Mapping[str, str | None] | None = None,
    decision_recommendations: Any | None = None,
    decision_runs: Any | None = None,
    decision_store_path: str | None = None,
    hook_options: Mapping[str, str | None] | None = None,
    protected_output_files: tuple[tuple[str, str], ...] = (),
    clock: ScanClock | None = None,
    remedy_options: tuple[str, ...] = (),
) -> TableRunOutcome:
    """Run one table: retry plan, pipeline run or resume, render, notify.

    A failed table returns a failed outcome; the caller keeps scanning
    the remaining tables.

    Args:
        table: Table to run, as configured.
        pipeline: Pipeline running each table.
        services: Services bundle for the store, or None without a store.
        keep_alive_provider: Keep-alive provider for tag warnings.
        adapter_instance: Adapter under scan.
        adapter_name: Normalized adapter name.
        cfg: Resolved scan config.
        run_id: Run id reused across retries, or None.
        read_only: Do not write run records or the store.
        no_notify: Skip notifications.
        show_notify_note: Print the `--no-notify` note.
        output: Markdown report path, or None.
        card_budget: Non-review evidence cards in the report, or None.
        column_filter: Column to render alone, or None for the funnel.
        is_synthetic: Whether the scan is synthetic demo data.
        notify: Notify for one pipeline result and its due columns (None: all).
        printed_schema_warnings: Schema warnings already printed.
        reporter: Reporter for per-table events.
        seen_other_table_stale_items: Stale items for other tables
            already warned about in this scan, as ``(kind, table,
            column)``; items recorded here are warned about once,
            on the first result that reads them, and never again
            in the same scan.
        latency_note_error: Latency-note failure the scan header
            already hit, recorded on this result instead of
            re-reading the note, or None to read it here.
        report_slug: Precomputed report slug for this table, or None
            for a single-table scan (the output path is used as-is).
        config_label: Config file for printed commands, or None.
        options: Resolved adapter options, or None.
        decision_recommendations: Read-only decision reader for a
            store-less scan, or None (see ``ScanDependencies``).
        decision_runs: That store's run reader, or None.
        decision_store_path: Store label naming that reader's
            store in refusal commands, or None.
        hook_options: Offline hook options, or None.
        protected_output_files: (label, path) pairs the report
            must never overwrite.
        clock: The scan's clock, or None to capture one for this
            table's run.
        remedy_options: Flag/env offline options.

    Returns:
        The table's run outcome.

    Raises:
        ScanAbort: A malformed warning-key hook, or a column-filter
            column with no evidence card.
    """
    if clock is None:
        clock = ScanClock.capture()
    run = _TableRun(
        table=table,
        pipeline=pipeline,
        services=services,
        keep_alive_provider=keep_alive_provider,
        adapter_instance=adapter_instance,
        adapter_name=adapter_name,
        cfg=cfg,
        run_id=run_id,
        read_only=read_only,
        no_notify=no_notify,
        show_notify_note=show_notify_note,
        output=output,
        card_budget=card_budget,
        column_filter=column_filter,
        is_synthetic=is_synthetic,
        notify=notify,
        printed_schema_warnings=printed_schema_warnings,
        reporter=reporter,
        latency_note_error=latency_note_error,
        report_slug=report_slug,
        config_label=config_label,
        options=options,
        clock=clock,
        decision_recommendations=decision_recommendations,
        decision_runs=decision_runs,
        decision_store_path=decision_store_path,
        hook_options=hook_options,
        protected_output_files=protected_output_files,
        remedy_options=remedy_options,
    )
    tbl = run.table
    seen_stale_items: set[tuple[str, str, str]] = (
        seen_other_table_stale_items if seen_other_table_stale_items is not None else set()
    )
    schema_warnings_before: set[str] = set()
    if provides_protocol(run.adapter_instance, SchemaWarningsProvider):
        try:
            schema_warnings_before = set(
                call_hook(run.adapter_instance, "get_schema_warnings", error_type=None).values()
            )
        except Exception:
            schema_warnings_before = set()
    try:
        # Canonicalize in this scope, so a raise in a later step
        # reaches the handler with the canonical table, not the
        # configured spelling.
        tbl = _canonicalize_table(run)
        spelling = _check_table_spellings(run, tbl)
        stale_decisions = spelling.stale_decisions
        retry = _run_retry_plan(run, tbl)
        if retry.outcome is not None:
            return retry.outcome
        resumed = retry.resumed
        assert retry.result is not None
        result = retry.result
        _flag_unsafe_names(result)
    except Exception as e:
        # One bad table must not discard scans that already succeeded.
        # The failure is not swallowed: the exit code still reports it.
        run.reporter.pipeline_failed(
            tbl,
            str(e),
            show_traceback=not isinstance(
                e,
                (
                    AdapterError,
                    AdapterContractError,
                    RunRecordTooNewError,
                ),
            )
            and not is_busy_error(e),
        )
        _report_pending_schema_warnings(
            run.adapter_instance, run.printed_schema_warnings, run.reporter
        )
        record_failure = crash_record_failure(e)
        if record_failure is not None:
            read_ok, latest = _best_effort_latest_run(run, tbl)
            run.reporter.crash_record_unsaved(
                tbl,
                record_failure,
                latest.record if latest is not None else None,
                read_ok,
            )
        return TableRunOutcome(
            kind="failed",
            table=tbl,
            error=str(e),
            crash_record_failure=record_failure,
        )

    _apply_drift_warnings(
        run,
        tbl,
        result,
        stale_decisions,
        seen_stale_items,
        schema_warnings_before,
    )
    # Bind the current table so the live hint resolves through the same entry.
    if provides_protocol(run.adapter_instance, OwnerContactProvider):
        person_resolver = adapter_values.owner_contact_resolver(
            run.adapter_instance, tbl, run.adapter_name
        )
    else:
        person_resolver = None
    if run.column_filter is not None:
        card = next(
            (c for c in result.evidence_cards if c.column.name == run.column_filter),
            None,
        )
        if card is None:
            raise ScanAbort("no_evidence_card", column=run.column_filter, table=tbl)
    else:
        card = None
    run.reporter.render_table(
        result, card, synthetic=run.is_synthetic, person_resolver=person_resolver
    )

    report = _write_report_and_notify(run, tbl, result, resumed)
    return TableRunOutcome(
        kind="ran",
        table=tbl,
        result=result,
        resumed=resumed,
        notify_error=report.notify_error,
        notify_undelivered=report.notify_undelivered,
        notify_failed=report.notify_failed,
        notify_sent=report.notify_sent,
        report_path=report.report_path,
        report_text=report.report_text,
        report_write_path=report.report_write_path,
        report_written=report.report_written,
        report_error=report.report_error,
    )


def _build_run_record_for_save(
    request: ScanRequest,
    deps: ScanDependencies,
    table: str,
    result: PipelineResult,
    notify_error: str | None,
    notify_undelivered: list[str],
    is_synthetic: bool,
    reporter: ScanReporter,
    *,
    now: datetime | None = None,
) -> TableSaveOutcome | PersistenceNote | None:
    """Build and save one new run record, reporting a failed step.

    Returns a persistence note when the lost record is one the
    strict reader rejects, so the summary names the bug.
    """
    services = deps.services
    assert services is not None
    try:
        run_rec = deps.pipeline.build_run_record(
            result,
            # The digest binds the record to the warehouse source:
            # the resolved options carry the profile's values too,
            # so two profiles naming one account digest the same.
            source_digest=source_identity_digest(
                adapter_option_specs(request.adapter_name), request.options
            ),
            # The fingerprint pins verdict inputs so stored cards are reused only
            # when inputs match.
            evidence_fingerprint=evidence_fingerprint_for(
                request.adapter_name, table, request.options, request.cfg
            ),
            synthetic_data=is_synthetic,
            candidate_commit=request.candidate_commit,
            adapter_data=adapter_run_record_data(deps.adapter_instance, result.table),
        )
    except Exception as e:
        reporter.save_failed(table, "build-run", str(e))
        return None
    try:
        notify_status: WriteStepStatus
        if request.no_notify:
            notify_status = "skipped"
        elif notify_error is not None:
            notify_status = "failed"
        else:
            notify_status = "saved"
        outcome = save_table_scan(
            services.runs,
            services.recommendations,
            run_rec,
            notify_status=notify_status,
            notify_error=notify_error,
            notify_owed=notify_undelivered,
            now=now,
        )
    except RecordInvalidError as e:
        # A record the strict reader rejects recurs on every scan: it is
        # a bug to report, not a transient failure to retry.
        reporter.save_failed(table, "save-run", str(e), record_invalid=True)
        return record_invalid_message("run record", e)
    except Exception as e:
        # The run-row step propagates without an outcome.
        reporter.save_failed(table, "save-run", str(e))
        return None
    return outcome


class PersistenceNote(str):
    """A save failure that carries its own complete message.

    The final summary prints it as is, instead of the generic
    "not written … scan again" line, which would loop.
    """


def _id_clash(exc: BaseException | None) -> RecommendationIdClashError | None:
    """The id clash behind a save failure, or None."""
    for candidate in (exc, getattr(exc, "wrapped", None), getattr(exc, "__cause__", None)):
        if isinstance(candidate, RecommendationIdClashError):
            return candidate
    return None


def record_invalid_message(what: str, exc: RecordInvalidError) -> PersistenceNote:
    """What the summary says when a record the strict reader rejects is lost."""
    return PersistenceNote(
        f"{what} not saved: a bug in DataPrune or a plugin (field {exc.field!r}); report it"
    )


def id_clash_message(clash: RecommendationIdClashError) -> PersistenceNote:
    """What a scan says when a row's id is held by a row an earlier rekey left."""
    return PersistenceNote(
        f"recommendation id {clash.rec_id} for {clash.table}.{clash.column} is already "
        f"used by the row stored under {clash.holder_table}.{clash.column}, which an "
        "earlier DataPrune build rekeyed without changing its id. No recommendations were "
        f"recorded for {clash.table}. This store cannot be repaired automatically: move it "
        "aside and rescan (its decisions are not carried over)."
    )


def _report_saved_table(
    request: ScanRequest,
    deps: ScanDependencies,
    table: str,
    result: PipelineResult,
    outcome: TableSaveOutcome,
    before: dict[str, Any],
    report_path: Path | None,
    reporter: ScanReporter,
    report_text: str | None = None,
    report_write_path: Path | None = None,
    report_written: NodeIdentity | None = None,
    *,
    now: datetime | None = None,
) -> str | None:
    """Report one saved table: failed step, outcome kind, counts, re-entry.

    ``now`` is the scan instant the re-entry judges expiry at;
    None reads the live clock.
    """
    services = deps.services
    assert services is not None
    if outcome.failed_step is not None:
        if outcome.failed_step == "evidence":
            if isinstance(outcome.error, RecordInvalidError):
                reporter.save_failed(table, "evidence", str(outcome.error), record_invalid=True)
                return record_invalid_message("evidence", outcome.error)
            reporter.save_failed(table, "evidence", str(outcome.error))
        else:
            clash = _id_clash(outcome.error)
            if clash is not None:
                note = id_clash_message(clash)
                reporter.save_failed(table, "proposals", note)
                return note
            reporter.save_failed(table, "proposals", str(outcome.error))
        return outcome.failed_step
    # Re-scanning never resets a decided state; a lost recommendations save
    # fails the scan like a lost record.
    proposed = outcome.proposals
    count = len(proposed) if proposed is not None else 0
    if isinstance(proposed, ObservationResult):
        # Count inside the write transaction: an earlier snapshot would count
        # racing scans' columns as new.
        new_count, unchanged_count = (
            proposed.new_count,
            proposed.unchanged_count,
        )
    else:
        new_count, unchanged_count = recommendation_counts(before, proposed)
    outcome_kind: Literal[
        "proposed",
        "not-refreshed-usage",
        "not-refreshed-relation",
        "superseded",
        "already-applied",
    ]
    if proposed is None and any(f.check == "usage" for f in result.data_source_failures):
        outcome_kind = "not-refreshed-usage"
    elif proposed is None and outcome.superseded:
        # The step recorded superseded and wrote nothing: either a newer run
        # already saved recommendations, or this run's own key was already
        # refreshed (a concurrent same-run attempt applied first).
        # The read only picks the wording: a busy store falls back
        # to "superseded" instead of failing a scan whose earlier
        # tables already recorded. Both wordings mean this run
        # wrote nothing and another attempt's recommendations
        # stand; approve and emit read the store, never this label.
        try:
            refreshed = services.recommendations.recommendations_refreshed(
                RunKey(deps.pipeline.run_id, request.adapter_name, table)
            )
        except StoreBusyError as exc:
            logger.warning(
                "Could not label the superseded save for '%s' (store busy); "
                "reporting it as superseded: %s",
                table,
                exc,
            )
            refreshed = False
        except StorageError as exc:
            logger.warning(
                "Could not label the superseded save for '%s' (%s); reporting it as superseded: %s",
                table,
                type(exc).__name__,
                exc,
            )
            refreshed = False
        outcome_kind = "already-applied" if refreshed else "superseded"
    elif proposed is None and relation_refresh_skipped(result, before, request.adapter_name):
        outcome_kind = "not-refreshed-relation"
    else:
        outcome_kind = "proposed"
    resets = reset_approvals(before, proposed)
    saved = SavedTableInfo(
        outcome_kind=outcome_kind,
        new_count=new_count,
        unchanged_count=unchanged_count,
        total=count,
        store_path=str(request.cfg.store.path),
        revoked=revoked_approvals(before, proposed),
        resets=resets,
        schema_reset_columns=[reset.column for reset in resets if reset.cause == "schema-change"],
        report_path=report_path,
        report_text=report_text,
        report_write_path=report_write_path,
        report_written=report_written,
        run_id=deps.pipeline.run_id,
    )
    reporter.table_saved(table, saved)
    absent = absent_recommendations(
        services.recommendations,
        request.adapter_name,
        table,
        current_run_id=deps.pipeline.run_id,
    )
    reporter.table_saved_absent(table, saved, absent)
    # Expired keep-alive decisions return to review via an idempotent PROPOSED event.
    reentry_columns = list(result.prunable) + list(result.kept) + list(result.needs_review)
    keep_alives = services.recommendations.reenter_expired_keep_alives(
        request.adapter_name,
        table,
        reentry_columns,
        now=now,
    )
    # A rejection check's warning must print after the keep-alive line.
    reporter.keep_alive_expired(keep_alives.reentered)
    rejections = services.recommendations.reenter_expired_rejections(
        request.adapter_name,
        table,
        reentry_columns,
        now=now,
    )
    reporter.reentry_notes(table, rejections.notes)
    reporter.rejection_expired(keep_alives.reject_credited + rejections.reject_credited)
    return None


def save_table(
    *,
    request: ScanRequest,
    deps: ScanDependencies,
    table: str,
    result: PipelineResult,
    resumed: tuple[StoredRun, StoredEvidence] | None,
    notify_error: str | None,
    notify_undelivered: list[str],
    notify_sent: bool,
    report_path: Path | None,
    report_text: str | None,
    report_write_path: Path | None,
    report_written: NodeIdentity | None,
    is_synthetic: bool,
    reporter: ScanReporter,
    clock: ScanClock | None = None,
) -> str | None:
    """Save one table's run: run row, evidence, proposals, re-entry.

    A record failure fails the scan: emit reads the record back. A
    failed step means later steps are not attempted for this table.

    Args:
        request: What the user asked the scan to do.
        deps: The scan's collaborators.
        table: Canonical table name.
        result: Pipeline result to save.
        resumed: Stored run and evidence for a resumed table, or None.
        notify_error: Notification error recorded on the run, or None.
        notify_undelivered: Flagged columns still owed a notification, recorded on the run.
        notify_sent: True when a notification send was attempted.
        report_path: Report written, spelled as the user asked, or None.
        report_text: Exact report text written, or None when none was.
        report_write_path: Resolved path the note sections append to, or None.
        report_written: Identity of the node the report went to, or None.
        is_synthetic: Whether the scan is synthetic demo data.
        reporter: Reporter for per-table events.
        clock: The scan's clock; carried holds and rejections are
            judged at its instant. None reads the live clock.

    Returns:
        Failed step, or None when every attempted step finished.
    """
    services = deps.services
    if services is None or request.read_only:
        return None
    now = clock.now if clock is not None else None
    # Snapshot before the save: per-step saves do not touch recommendations.
    before: dict[str, Any] = {}
    try:
        before = services.recommendations.latest_by_column(request.adapter_name, table)
    except Exception as exc:
        logger.warning("Failed to snapshot recommendations for '%s': %s", table, exc)
    outcome: TableSaveOutcome | PersistenceNote | None = None
    if resumed is not None:
        # Resume finishes the stored attempt; a newer run's refresh is never rolled back.
        if notify_sent:
            # The re-send happened before the save: record it first,
            # so a later proposals failure cannot leave it unrecorded.
            try:
                services.runs.record_step(
                    resumed[0],
                    "notify",
                    "saved" if notify_error is None else "failed",
                    error=notify_error,
                    columns=notify_undelivered,
                )
            except Exception as e:
                reporter.save_failed(table, "notify", str(e))
                return "notify"
        try:
            status, proposals = save_proposals_step(
                services.runs,
                services.recommendations,
                resumed[0],
                resumed[1].payload.evidence_cards,
                now=now,
            )
        except Exception as e:
            clash = _id_clash(e)
            if clash is not None:
                note = id_clash_message(clash)
                reporter.save_failed(table, "proposals", note)
                return note
            reporter.save_failed(table, "proposals", str(e))
            return "recommendations"
        outcome = TableSaveOutcome(
            run=resumed[0],
            failed_step=None,
            proposals=proposals,
            superseded=status == "superseded",
        )
    else:
        outcome = _build_run_record_for_save(
            request,
            deps,
            table,
            result,
            notify_error,
            notify_undelivered,
            is_synthetic,
            reporter,
            now=now,
        )
        if outcome is None:
            return "run"
        if isinstance(outcome, PersistenceNote):
            return outcome
    if outcome is not None:
        failed_step = _report_saved_table(
            request,
            deps,
            table,
            result,
            outcome,
            before,
            report_path,
            reporter,
            report_text,
            report_write_path=report_write_path,
            report_written=report_written,
            now=now,
        )
        if failed_step is not None:
            return failed_step
    return None


def run_scan(request: ScanRequest, deps: ScanDependencies, reporter: ScanReporter) -> ScanOutcome:
    """Run the per-table loop: run, save, and collect the outcome.

    Args:
        request: What the user asked the scan to do.
        deps: The scan's collaborators.
        reporter: Reporter for per-table events.

    Returns:
        The scan's outcome.

    Raises:
        ScanAbort: A malformed warning-key hook, or a column-filter
            column with no evidence card.
        ValueError: No table to scan.
        RunRecordTooNewError: A listed table's stored run is newer
            than this build reads.
    """
    cfg = request.cfg
    clock = request.clock if request.clock is not None else ScanClock.capture()
    results: list[PipelineResult] = []
    failed_tables: list[tuple[str, str]] = []
    skipped_tables: list[tuple[str, str]] = []
    notify_failed: list[tuple[str, str]] = []
    persistence_failed: list[tuple[str, str]] = []
    report_failed: list[tuple[str, str, bool]] = []
    printed: set[tuple[str, str]] = set()
    seen_stale_items: set[tuple[str, str, str]] = set()
    tables = list(cfg.resolved_tables())
    if not tables:
        # The CLI refuses first; the service refuses too, so a library
        # caller with no table fails closed instead of silently
        # returning an empty outcome with exit code 0.
        raise ValueError(
            "run_scan requires at least one table: name a table with --table or tables: in config"
        )
    _refuse_newer_stored_runs(
        deps.services, request.adapter_name, deps.adapter_instance, tables, request.hook_options
    )
    pairs: list[tuple[str, str | None]]
    if len(tables) > 1:
        pairs = list(zip(tables, _report_table_slugs(tables)))
    else:
        pairs = [(table, None) for table in tables]
    for table, slug in pairs:
        run_outcome = run_table(
            table=table,
            pipeline=deps.pipeline,
            services=deps.services,
            keep_alive_provider=deps.keep_alive_provider,
            adapter_instance=deps.adapter_instance,
            adapter_name=request.adapter_name,
            cfg=cfg,
            run_id=request.run_id,
            read_only=request.read_only,
            no_notify=request.no_notify,
            show_notify_note=request.show_notify_note,
            output=request.output,
            card_budget=request.card_budget,
            column_filter=request.column_filter,
            is_synthetic=request.is_synthetic,
            notify=deps.notify,
            printed_schema_warnings=printed,
            reporter=reporter,
            seen_other_table_stale_items=seen_stale_items,
            latency_note_error=request.latency_note_error,
            report_slug=slug,
            config_label=request.config_label,
            options=request.options,
            decision_recommendations=deps.decision_recommendations,
            decision_runs=deps.decision_runs,
            decision_store_path=deps.decision_store_path,
            hook_options=request.hook_options,
            protected_output_files=request.protected_output_files,
            clock=clock,
            remedy_options=request.remedy_options,
        )
        if run_outcome.kind == "skipped":
            skipped_tables.append((run_outcome.table, run_outcome.skip_reason or ""))
            continue
        if run_outcome.kind == "failed":
            failed_tables.append((run_outcome.table, run_outcome.error or ""))
            continue
        assert run_outcome.result is not None, "a ran outcome carries a result"
        tbl = run_outcome.table
        result = run_outcome.result
        if run_outcome.notify_failed is not None:
            notify_failed.append((tbl, run_outcome.notify_failed))
        results.append(result)
        failed_step = save_table(
            request=request,
            deps=deps,
            table=tbl,
            result=result,
            resumed=run_outcome.resumed,
            notify_error=run_outcome.notify_error,
            notify_undelivered=run_outcome.notify_undelivered,
            notify_sent=run_outcome.notify_sent,
            report_path=run_outcome.report_path,
            report_text=run_outcome.report_text,
            report_write_path=run_outcome.report_write_path,
            report_written=run_outcome.report_written,
            is_synthetic=request.is_synthetic,
            reporter=reporter,
            clock=clock,
        )
        if failed_step is not None:
            persistence_failed.append((tbl, failed_step))
        if run_outcome.report_error is not None:
            # Saved only when the save ran and finished: a missing
            # store or read-only mode saves nothing, and a failed
            # step means the result is not on disk.
            saved = failed_step is None and deps.services is not None and not request.read_only
            report_failed.append((tbl, run_outcome.report_error, saved))
    return ScanOutcome(
        results=results,
        failed_tables=failed_tables,
        skipped_tables=skipped_tables,
        notify_failed=notify_failed,
        persistence_failed=persistence_failed,
        report_failed=report_failed,
        halted=any(r.halted for r in results),
    )


#: Exit code for a scan halted by the circuit breaker, distinct from
#: the usage/config exit 2: ``scan_exit_code`` and ``evidence`` both
#: use it, so the halt's code changes in one place.
SCAN_HALT_EXIT_CODE = 4


def scan_exit_code(outcome: ScanOutcome) -> int:
    """Map a scan outcome to its exit code, highest precedence first.

    Breaker halt beats per-table errors; a data-source failure beats a
    notify failure. The data-source check uses the same collection rule
    as the CLI summary: a result counts when its failures survive
    ``DataSourceFailure.from_metadata``, so malformed metadata counts as
    no failure in both places.

    Args:
        outcome: Scan outcome to map.

    Returns:
        SCAN_HALT_EXIT_CODE for a breaker halt, 1 for a failed table, a persistence
        failure, a report failure, or a data-source failure, 3 for
        a notify failure, 0 otherwise.
    """
    if outcome.halted:
        return SCAN_HALT_EXIT_CODE
    if outcome.failed_tables:
        return 1
    if outcome.persistence_failed:
        return 1
    if outcome.report_failed:
        return 1
    if any(
        DataSourceFailure.from_metadata(result.data_source_failures) for result in outcome.results
    ):
        return 1
    if outcome.notify_failed:
        return 3
    return 0


def check_run_id_mismatch(
    runs: RunService,
    run_id: str,
    adapter_name: str,
    tables: Collection[str],
) -> str | None:
    """Check a run id against another adapter or table set.

    A stored set that is a subset of the requested set passes.

    Args:
        runs: Run service holding prior attempts for the run id.
        run_id: Run id to check.
        adapter_name: Adapter the scan runs.
        tables: Tables the scan runs.

    Returns:
        Refusal reason, or None when the run id may be reused.
    """
    try:
        prior = runs.runs_for_id(run_id)
    except StoredRunError as exc:
        return f"--run-id {run_id!r} has a corrupt stored run: {exc}"
    if not prior:
        return None
    adapters = {normalize_adapter_name(stored.record.adapter) for stored in prior}
    if adapters - {adapter_name}:
        return (
            f"--run-id {run_id!r} belongs to adapter "
            f"{sorted(adapters - {adapter_name})[0]!r}, not {adapter_name!r}"
        )
    prior_tables = {stored.record.table for stored in prior}
    if not prior_tables.issubset(set(tables)):
        return (
            f"--run-id {run_id!r} belongs to a different table set: "
            f"stored {sorted(prior_tables)!r} vs requested {sorted(tables)!r}"
        )
    return None


def recommendation_counts(
    before: dict[str, Any],
    proposed: list[Any] | None,
) -> tuple[int, int]:
    """Count new and unchanged recommendations.

    A new generation counts as new; a returned row counts as unchanged.

    Args:
        before: Recommendations stored before this scan, by column.
        proposed: Proposed recommendations, or None when none were saved.

    Returns:
        Tuple of (new, unchanged) counts.
    """
    if not proposed:
        return 0, 0
    known_ids = {rec.id for rec in before.values()}
    new = sum(1 for rec in proposed if rec.id not in known_ids)
    return new, len(proposed) - new

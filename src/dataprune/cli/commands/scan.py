# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan command: per-table pipeline runs, notifications, run records, and expiry re-entry."""

from __future__ import annotations

import logging
import os
import re
import stat
import sys
import traceback

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX
    fcntl = None  # type: ignore[assignment]
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import click
from rich.text import Text

from dataprune.adapters._accessors import (
    adapter_close,
    adapter_describe_connection,
    adapter_display_name,
    adapter_scan_source_lines,
    adapter_set_scan_context,
    adapter_synthetic_data,
    adapter_usage_latency_note,
    call_hook,
)
from dataprune.adapters._contract import (
    SYNTHETIC_DATA_NOTE,
    AdapterContractError,
    provides_protocol,
)
from dataprune.adapters.options import ConnectionReport, ResolvedOptions, render_connection_line
from dataprune.adapters.protocols import (
    CleanupListProvider,
    DescribedAdapter,
    LineageProvider,
    OwnerProvider,
    ScanContext,
)
from dataprune.cli.commands._protected_outputs import protected_output_files
from dataprune.cli.config import (
    apply_lineage_guard_default,
    apply_overrides,
    configured_store,
    load_config_auto,
    refuse_adapter_block_mismatch,
)
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    adapter_name_option,
    config_option,
    max_prune_fraction_option,
    run_id_option,
    store_option,
    table_filter_option,
)
from dataprune.cli.output import (
    best_effort_stdout,
    console,
    exit_adapter_instantiation_error,
    exit_contract_error,
    exit_message,
    exit_no_evidence_card,
    exit_usage,
    literal_text,
    stderr_status,
    stdout_cut_error,
    summarize_data_source_failures,
    write_to_descriptor,
)
from dataprune.cli.store import (
    BUSY_MESSAGE,
    DEFAULT_STORE,
    exit_store_read_only,
    open_services_or_exit,
    resolve_store,
    schema_reset_line,
)
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig, TableConfig
from dataprune.core.evidence import (
    DEFAULT_CARD_BUDGET,
    render_funnel_console,
    render_single_card_console,
)
from dataprune.core.file_output import (
    NodeIdentity,
    is_temp_sibling,
    open_report_for_append,
    overwritten_file,
    protected_content,
    stream_output_descriptor,
    write_atomically,
)
from dataprune.core.keep_alive.holds import (
    RemedyContext,
    lift_hint,
    remedy_args,
    remedy_context,
    until_phrase,
)
from dataprune.core.keep_alive.providers import (
    DecisionKeepAliveProvider,
    adapter_keep_alive_provider,
)
from dataprune.core.models import EvidenceCard, PipelineResult
from dataprune.core.paths import probe_path
from dataprune.core.pipeline import DataPrunePipeline, validate_usage_window
from dataprune.core.recommendations import (
    Recommendation,
    describe_absence,
    normalize_adapter_name,
    resolve_candidate_commit,
)
from dataprune.core.runs import (
    EVIDENCE_VERSION,
    RunRecord,
    StoredRun,
    StoredRunError,
)
from dataprune.core.table_identity import probe_table
from dataprune.core.text import (
    display_path,
    escape_comment_text,
    escape_markdown_text,
)
from dataprune.notifiers.builtins import NotifyError, get_notifier, notify_all
from dataprune.services.bundle import Services
from dataprune.services.recommendations import ReentryNote
from dataprune.services.scan import (
    PersistenceNote,
    ResetApproval,
    RevokedApproval,
    SavedTableInfo,
    ScanAbort,
    ScanDependencies,
    ScanOutcome,
    ScanRequest,
    check_run_id_mismatch,
    run_scan,
    scan_exit_code,
)
from dataprune.services.scan_save import (
    save_table_scan,
)
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreUnavailableError,
)
from dataprune.storage.keep_alive.contract import KeepAliveReader

logger = logging.getLogger(__name__)


def _format_reentry_note(
    note: ReentryNote,
    *,
    table: str,
    store_path: str | None,
    remedy: RemedyContext | None = None,
) -> str:
    """Format one re-entry note's line from the scan's store path."""
    return (
        f"Rejection expired for {note.column} but a live keep-alive hold by "
        f"{note.owner or 'unknown'} {until_phrase(note.expires_at)} remains. "
        f"To lift it: {lift_hint(table, note.column, remedy or store_path or '<store>')}"
    )


def _revocation_lines(revoked: list[RevokedApproval]) -> list[str]:
    """Approval-revocation lines for verdicts that turned KEEP/scheduled or left scheduled."""
    lines: list[str] = []
    for rev in revoked:
        detail = ", ".join(rev.blockers) if rev.blockers else "guard evidence"
        lines.append(
            f"Approval revoked for {rev.column}: verdict changed "
            f"{rev.old_verdict} -> {rev.new_verdict} ({detail})",
        )
    return lines


def _reset_lines(resets: list[ResetApproval]) -> list[str]:
    """Lines for approvals a new generation reset: schema, place, or reappearance."""
    lines: list[str] = []
    for reset in resets:
        cause = {
            "reappearance": "reappearance after absence",
            "place-change": "physical place changed",
        }.get(reset.cause, "schema change")
        lines.append(
            f"Approval reset for {reset.column}: {cause} "
            f"(generation {reset.prior_generation} -> {reset.generation})",
        )
    return lines


def _print_scan_note(line: str) -> None:
    """Scan note to stderr as literal text; controls escaped."""
    stderr_status(line)


def _names_the_report(name: object, actual: Path) -> bool:
    """Whether an error's file name is the report or a temp file made for it."""
    if not isinstance(name, (str, bytes, os.PathLike)):
        return False
    spelled = os.fsdecode(os.fspath(name))
    return spelled == str(actual) or is_temp_sibling(spelled, actual)


def _named_as_shown(exc: Exception, actual: Path, shown: str | None) -> Exception:
    """The error with the resolved report path named as the user spelled it.

    An ``OSError`` naming ``actual`` or a temp file the writer
    made beside it (a temp it could not create), or naming
    ``actual`` second (a replace onto the report that failed),
    comes back as the same type, errno and text naming ``shown``
    alone; any other error is returned as it is.
    """
    if shown is None or not isinstance(exc, OSError):
        return exc
    if not (_names_the_report(exc.filename, actual) or _names_the_report(exc.filename2, actual)):
        return exc
    try:
        return type(exc)(exc.errno, exc.strerror, shown)
    except TypeError:
        return exc


def _append_failure(exc: Exception, report_path: Path, shown_path: str | None) -> str:
    """Log and describe a failed notes append, naming the report as given.

    Returns:
        The failure as ``"Type: message"``, or the class name alone
        when the message is empty.
    """
    named = _named_as_shown(exc, report_path, shown_path)
    shown = shown_path if shown_path is not None else report_path
    logger.warning("Failed to append scan notes to %s: %s", shown, named)
    message = str(named)
    return f"{type(named).__name__}: {message}" if message else type(named).__name__


def _append_report_notes(
    report_path: Path,
    sections: list[tuple[str, list[str]]],
    *,
    report_text: str | None,
    report_written: NodeIdentity | None = None,
    shown_path: str | None = None,
) -> tuple[str | None, tuple[str, ...]]:
    """Append note sections to a written scan report.

    A regular-file report is rewritten atomically with the
    written text plus the notes, using exactly the bytes the
    append writes, and the file is never read back. A stream
    report appends through its descriptor. Any other target (a
    FIFO, a device, a missing path) keeps the streaming append:
    only the notes go out, prefixed with one newline as the
    separator, and only to the very node the report was written
    to (``report_written``), judged before the open: a path
    swapped for a link or another node since refuses. The
    non-blocking flag that lets the open fail fast clears before
    writing, so a live reader receives the notes with ordinary
    blocking writes.

    Every failure names the report as ``shown_path`` (the
    ``--output`` as given) when it is set, never the resolved path.

    Returns:
        The failure as ``"Type: message"`` (the class name alone
        when the message is empty), or None on success or when
        there are no notes to append, with the rewrite's
        warnings.
    """
    lines = [line for _, section in sections for line in section]
    if not lines:
        return None, ()
    notes = "\n"
    for heading, section in sections:
        if not section:
            continue
        notes += f"\n## {heading}\n\n"
        for line in section:
            notes += f"- {escape_markdown_text(line)}\n"
    descriptor = stream_output_descriptor(str(report_path))
    if descriptor is not None:
        # A stream report appends its notes through the same open
        # descriptor, never a reopen: an appended file keeps its
        # earlier bytes and a redirected stdin is never written.
        try:
            write_to_descriptor(descriptor, notes.encode("utf-8"))
        except Exception as exc:
            return _append_failure(exc, report_path, shown_path), ()
        return None, ()
    try:
        existing = os.lstat(report_path)
    except OSError:
        existing = None
    if existing is not None and stat.S_ISREG(existing.st_mode) and report_text is not None:
        try:
            result = write_atomically(
                report_path, report_text + notes, allow_in_place=True, expected=report_written
            )
        except Exception as exc:
            return _append_failure(exc, report_path, shown_path), ()
        return None, result.warnings

    def opener(_path: str, _flags: int) -> int:
        # The written node again, or nothing: a path swapped for a
        # link or another node after the write refuses, a FIFO with
        # no reader fails at once, and a deleted report fails
        # instead of being recreated with notes only.
        return open_report_for_append(report_path, report_written, shown=shown_path)

    try:
        with open(report_path, "a", encoding="utf-8", opener=opener) as report:
            if fcntl is not None:
                flags = fcntl.fcntl(report.fileno(), fcntl.F_GETFL)
                fcntl.fcntl(report.fileno(), fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
            report.write(notes)
    except Exception as exc:
        return _append_failure(exc, report_path, shown_path), ()
    return None, ()


def warn_if_critical_guard_empty(cfg: DataPruneConfig) -> None:
    """Warn when the critical guard protects nothing.

    Args:
        cfg: Resolved scan config.

    An unprotected scan is a visible choice, not a silent default.
    """
    critical = cfg.critical_guard
    if not (critical.protected_columns or critical.protected_patterns):
        stderr_status(
            "Warning: critical guard protects nothing — no "
            "protected_columns or protected_patterns are set, so no column "
            "is protected by this guard. Set "
            "critical_guard.protected_columns or "
            "critical_guard.protected_patterns in the config."
        )


def apply_lineage_default(cfg: DataPruneConfig, adapter_name: str) -> DataPruneConfig:
    """Apply the adapter's lineage-guard default and print the outcome.

    Args:
        cfg: Resolved scan config.
        adapter_name: Normalized adapter name.

    Returns:
        The config with the lineage default applied.

    Default on so the scan routes through REVIEW; an explicit setting wins.
    """
    cfg, lineage_default_enabled, lineage_default_reason, lineage_switched = (
        apply_lineage_guard_default(cfg, adapter_name)
    )
    if lineage_default_enabled:
        if lineage_switched:
            suffix = (
                f" — {escape_comment_text(lineage_default_reason)}"
                if lineage_default_reason
                else ""
            )
            console.print(
                Text(
                    f"{escape_comment_text(adapter_display_name(adapter_name))} scan: lineage guard enabled{suffix}",
                    style="dim",
                ),
            )
        elif not cfg.lineage_guard.enabled:
            stderr_status(
                f"{escape_comment_text(adapter_display_name(adapter_name))} scan: lineage guard explicitly disabled — "
                "REVIEW cannot be produced; lineage-unknown columns stay kept"
            )
    return cfg


def warn_if_lineage_not_evaluated(
    cfg: DataPruneConfig, adapter_name: str, adapter_instance: Any
) -> None:
    """Warn when the adapter implements lineage but the guard is off.

    Args:
        cfg: Resolved scan config.
        adapter_name: Normalized adapter name.
        adapter_instance: Adapter under scan.

    The guard is off, so lineage is NOT EVALUATED.
    """
    if (
        not cfg.lineage_guard.enabled
        and provider_or_none(adapter_instance, LineageProvider) is not None
    ):
        stderr_status(
            f"Warning: adapter '{escape_comment_text(adapter_display_name(adapter_name))}' "
            "implements lineage, but "
            "lineage_guard is disabled — lineage NOT EVALUATED. Set "
            "lineage_guard.enabled: true in the config to evaluate it."
        )


def hand_scan_context_to_adapter(
    cfg: DataPruneConfig, adapter_name: str, adapter_instance: Any, *, clock: ScanClock
) -> None:
    """Hand resolved scan facts and the scan clock to the adapter.

    Args:
        cfg: Resolved scan config.
        adapter_name: Normalized adapter name.
        adapter_instance: Adapter under scan.
        clock: The scan's clock, captured once for the whole scan.

    Exits with status 1 when the hook result is malformed or the hook raises.
    """
    try:
        adapter_set_scan_context(
            adapter_instance,
            ScanContext(
                tables=tuple(cfg.resolved_tables()),
                usage_window_days=cfg.usage_guard.window_days,
                min_age_days=cfg.recency_guard.min_age_days,
                lineage_enabled=bool(cfg.lineage_guard.enabled),
                now=clock.now,
                today=clock.today,
            ),
        )
    except AdapterContractError as exc:
        # A malformed hook result refuses cleanly, never as a traceback.
        exit_contract_error(exc)
    except Exception as exc:
        # An adapter bug in the hook is a contract failure too.
        exit_contract_error(
            AdapterContractError(f"Adapter {adapter_name!r}: hook 'set_scan_context' failed: {exc}")
        )


def preflight_notifier(cfg: DataPruneConfig, no_notify: bool) -> None:
    """Fail fast when notification cannot send.

    Args:
        cfg: Resolved scan config.
        no_notify: Whether notifications are skipped.

    Exits with status 2 when the notification config cannot build a notifier.
    """
    if not no_notify:
        try:
            get_notifier(cfg.notification)
        except Exception as e:
            exit_usage(f"Notification config could not be used: {e}")


def provider_or_none(obj: object, protocol: Any) -> Any:
    """Return obj if it declares the protocol capability, else None.

    ``Any`` signatures are deliberate: mypy rejects abstract protocols in
    ``type[T]`` positions. The check is strict all-or-nothing: a
    non-callable attribute with a protocol method's name fails closed at
    call time, never reading as unprotected.

    Args:
        obj: Object to test for the protocol capability.
        protocol: Runtime-checkable protocol to test against.

    Returns:
        The object when it declares the protocol, else None.
    """
    return obj if provides_protocol(obj, protocol) else None


def _store_line(
    label: str,
    enabled: bool,
    path: str | None,
    source: str,
    read_only: bool = False,
    *,
    existed_before_open: bool | None = None,
) -> Text:
    """Build one scan-header line naming the store file actually in use."""
    if not enabled:
        return Text(f"{label}: not enabled")
    if not path:
        return Text(f"{label}: enabled but no path set — not used")

    # ``existed_before_open`` predates the open: probing now would say
    # "found" for a store this scan just created.
    if existed_before_open is not None:
        present, err = existed_before_open, None
    else:
        present, err = probe_path(path)
    if present:
        state = "found"
    elif err is not None:
        state = f"could not be opened: {err}"
    elif read_only:
        state = "not found — not written in read-only mode"
    else:
        state = "will be created"
    return Text(
        f"{label}: {escape_comment_text(display_path(path))} "
        f"({source}; {escape_comment_text(display_path(state))})"
    )


def print_scan_header(
    *,
    cfg: DataPruneConfig,
    adapter_name: str,
    adapter_instance: Any,
    connection_report: ConnectionReport | None,
    first_table: str,
    resolved_store: str | None,
    store_source: str,
    recommendation_existed: bool | None,
    read_only: bool,
    config_label: str,
) -> str | None:
    """Print the scan header: title, context, and file lines.

    Args:
        cfg: Resolved scan config.
        adapter_name: Normalized adapter name.
        adapter_instance: Adapter under scan.
        connection_report: Connection line to show, or None.
        first_table: First table, for the header line.
        resolved_store: Resolved store path, or None.
        store_source: Where the store path came from.
        recommendation_existed: Whether the store existed before opening.
        read_only: Whether the scan writes nothing.
        config_label: Config label to show.

    Returns:
        The latency-note failure the header hit, for the
        scan to record on each result, or None when the
        header read the note (or there was none).
    """
    console.print(
        Text.assemble(
            Text.from_markup("[bold]DataPrune scan[/bold] — adapter="),
            literal_text(adapter_name, "cyan"),
            Text(" table="),
            literal_text(first_table, "cyan"),
        )
    )
    if connection_report is not None:
        # Escape the whole line so a profile name holding markup prints literally.
        console.print(literal_text(render_connection_line(connection_report)))
    # A synthetic scan names its table after --table, so label the header itself.
    try:
        is_synthetic = adapter_synthetic_data(adapter_name)
    except AdapterContractError as exc:
        # A malformed synthetic-data hook fails the scan, never a traceback.
        exit_contract_error(exc)
    if is_synthetic:
        stderr_status(SYNTHETIC_DATA_NOTE)
    console.print(f"Max prune fraction: {cfg.circuit_breaker.max_prune_fraction}")
    # A raising latency note must not crash the scan with a
    # traceback: record the failure on the result instead, via
    # the returned message, the same path the table run uses.
    latency_note_error: str | None = None
    try:
        latency_note = adapter_usage_latency_note(adapter_instance)
    except Exception as exc:
        latency_note_error = f"Failed to retrieve adapter latency note: {exc}"
        logger.warning("Failed to retrieve adapter latency note: %s", exc)
        latency_note = None
    if latency_note is not None:
        console.print(Text(latency_note, style="dim"))
    if read_only:
        console.print(Text("Read-only — run records and the store are not written", style="dim"))
    # Name every file resolved from the working directory, in one place.
    # A file present in one directory and absent in another flips verdicts.
    console.print(Text(f"Config: {escape_comment_text(display_path(config_label))}"))
    console.print(
        _store_line(
            "Store",
            resolved_store is not None,
            resolved_store,
            store_source,
            read_only,
            existed_before_open=recommendation_existed,
        ),
    )
    console.print("")
    return latency_note_error


def _stderr_section(message: str) -> None:
    """A summary section header on stderr, preceded by a blank line.

    The blank line is its own status line: the stderr helper
    escapes a leading newline inside the message, so embedding
    the blank line in the header would print a literal
    backslash-n.
    """
    stderr_status("")
    stderr_status(message)


def render_final_summaries(outcome: ScanOutcome, total_tables: int) -> None:
    """Print the scan's final summaries and data-source lines.

    The persistence summary prints only when no table failed and the
    scan did not halt on the breaker, or when the scan halted and a
    record was lost: a failed table suppresses it.

    Args:
        outcome: Scan outcome to summarize.
        total_tables: Tables the scan ran over.
    """
    failed_tables = outcome.failed_tables
    if failed_tables:
        _stderr_section(f"{len(failed_tables)} of {total_tables} table(s) failed:")
        for tbl, err in failed_tables:
            stderr_status(f"  {escape_comment_text(tbl)}: {escape_comment_text(err)}")
        if outcome.results:
            console.print(
                Text(
                    f"{len(outcome.results)} table(s) completed and were reported above.",
                    style="yellow",
                ),
            )

    if outcome.skipped_tables:
        console.print(
            Text(
                f"\n{len(outcome.skipped_tables)} table(s) skipped:",
                style="dim",
            ),
        )
        for tbl, reason in outcome.skipped_tables:
            console.print(
                Text.assemble(
                    Text("  "),
                    literal_text(tbl, "dim"),
                    Text(f": {reason}"),
                )
            )

    if outcome.notify_failed:
        _stderr_section(f"{len(outcome.notify_failed)} table(s) had notification failures:")
        for tbl, err in outcome.notify_failed:
            stderr_status(f"  {escape_comment_text(tbl)}: {escape_comment_text(err)}")

    if outcome.report_failed:
        # The saved claim lands here, after every save: the per-table
        # line prints before the save and cannot know its outcome.
        for saved, label in (
            (True, "results saved"),
            (False, "results not saved"),
        ):
            group = [
                (tbl, err) for tbl, err, was_saved in outcome.report_failed if was_saved == saved
            ]
            if not group:
                continue
            _stderr_section(f"{len(group)} table(s) had report failures ({label}):")
            for tbl, err in group:
                stderr_status(f"  {escape_comment_text(tbl)}: {escape_comment_text(err)}")

    def _print_persistence_summary() -> None:
        _stderr_section("Scan could not persist what emit reads back:")
        for tbl, what in outcome.persistence_failed:
            stderr_status(
                f"  {escape_comment_text(tbl)}: {escape_comment_text(what)}"
                if isinstance(what, PersistenceNote)
                else f"  {escape_comment_text(tbl)}: {what} not written; "
                "emit would otherwise read the previous run — scan again"
            )

    # Data-source failures print even when a higher-precedence exit fires.
    failure_lines = summarize_data_source_failures(outcome.results)
    for line in failure_lines:
        stderr_status(line)

    # A breaker halt takes precedence over per-table errors.
    # The persistence summary prints first, so a halt never hides a lost record.
    if outcome.halted:
        _stderr_section("Scan halted due to circuit breaker")
        if outcome.persistence_failed:
            _print_persistence_summary()
    elif outcome.persistence_failed and not failed_tables:
        _print_persistence_summary()


class CliScanReporter:
    """Print per-table scan events to the console.

    Args:
        store_path: Resolved store path, for re-entry note formatting.
    """

    def __init__(
        self,
        *,
        store_path: str | None,
        remedy: RemedyContext | None = None,
    ) -> None:
        self._store_path = store_path
        self._remedy = remedy
        # Report-note appends that failed, as (table, error): the
        # scan command folds them into the outcome's report
        # failures once the scan returns.
        self.note_append_failures: list[tuple[str, str]] = []

    def schema_warning(self, table: str, message: str) -> None:
        """Implement ``ScanReporter.schema_warning``."""
        stderr_status(f"Warning: {escape_comment_text(str(message))}")

    def done_fixup_failed(self, table: str, error: str) -> None:
        """Implement ``ScanReporter.done_fixup_failed``."""
        stderr_status(
            "Failed to append the recommendations step for "
            f"'{escape_comment_text(table)}': "
            f"{escape_comment_text(error)}. Scan again."
        )

    def pipeline_failed(self, table: str, error: str, *, show_traceback: bool) -> None:
        """Implement ``ScanReporter.pipeline_failed``."""
        if error.startswith("Refusing:"):
            # A refusal prints one physical line per line, unwrapped:
            # its commands stay copy-pasteable instead of being
            # hard-wrapped mid-command (its newlines are structural;
            # user data inside is already escaped to literal \n).
            lines = error.split("\n")
            stderr_status(
                "Pipeline failed for table "
                f"'{escape_comment_text(table)}': "
                f"{escape_comment_text(lines[0])}"
            )
            for line in lines[1:]:
                stderr_status(line)
        else:
            stderr_status(
                "Pipeline failed for table "
                f"'{escape_comment_text(table)}': "
                f"{escape_comment_text(error)}"
            )
        # Expected errors already carry a user-facing message; a traceback
        # would only repeat it.
        if show_traceback:
            traceback.print_exc()

    def crash_record_unsaved(
        self, table: str, error: str, latest_run: RunRecord | None, latest_run_read: bool
    ) -> None:
        """Implement ``ScanReporter.crash_record_unsaved``."""
        head = (
            "Warning: the crash of table "
            f"'{escape_comment_text(table)}' was not recorded "
            f"({escape_comment_text(error)})"
        )
        if not latest_run_read:
            stderr_status(f"{head}.")
        elif latest_run is None:
            stderr_status(f"{head}; the store holds no run for it.")
        else:
            stderr_status(
                f"{head}; the store's latest run for it is still "
                f"{escape_comment_text(latest_run.run_id)} "
                f"(recorded {latest_run.recorded_at}), "
                "so emit and evidence will use that run."
            )

    def render_table(
        self,
        result: PipelineResult,
        card: EvidenceCard | None,
        *,
        synthetic: bool,
        person_resolver: Callable[[str], str | None] | None,
    ) -> None:
        """Implement ``ScanReporter.render_table``."""
        if card is not None:
            parts = render_single_card_console(card, result, synthetic_data=synthetic)
        else:
            parts = render_funnel_console(
                result,
                person_resolver=person_resolver,
                synthetic_data=synthetic,
            )
        for part in parts:
            console.print(part)

    def report_written(self, path: Path) -> None:
        """Implement ``ScanReporter.report_written``."""
        console.print(Text(f"\nReport written to {escape_comment_text(str(path))}", style="green"))

    def report_warning(self, table: str, message: str) -> None:
        """Implement ``ScanReporter.report_warning``."""
        stderr_status(f"Warning: {escape_comment_text(str(message))}")

    def report_failed(self, table: str, error: str) -> None:
        """Implement ``ScanReporter.report_failed``."""
        stderr_status(
            "Failed to write report for table "
            f"'{escape_comment_text(table)}': "
            f"{escape_comment_text(error)}. "
            "Fix the report output and scan again; a rerun with "
            "the same --run-id skips an already-saved table and "
            "writes no report."
        )

    def notify_failed(self, table: str, error: str) -> None:
        """Implement ``ScanReporter.notify_failed``."""
        stderr_status(
            "Notification failed for table "
            f"'{escape_comment_text(table)}': "
            f"{escape_comment_text(error)}"
        )

    def no_notify_note(self) -> None:
        """Implement ``ScanReporter.no_notify_note``."""
        console.print(Text("--no-notify — skipping notifications", style="dim"))

    def nothing_new_note(self, table: str) -> None:
        """Implement ``ScanReporter.nothing_new_note``."""
        console.print(
            Text(
                f"No new recommendations for table '{escape_comment_text(table)}': "
                "notification skipped (notification.notify_on: new_recommendations)",
                style="dim",
            )
        )

    def table_resumed(self, table: str, run_id: str) -> None:
        """Implement ``ScanReporter.table_resumed``."""
        console.print(
            Text(
                f"Resuming table '{escape_comment_text(table)}' from stored "
                f"evidence for run '{escape_comment_text(run_id)}': inputs "
                "unchanged, no warehouse reads.",
                style="dim",
            )
        )

    def table_inputs_changed(self, table: str, run_id: str) -> None:
        """Implement ``ScanReporter.table_inputs_changed``."""
        console.print(
            Text(
                f"Inputs changed for table '{escape_comment_text(table)}' "
                f"(run '{escape_comment_text(run_id)}'); scanning fresh "
                "instead of resuming stored evidence.",
                style="dim",
            )
        )

    def table_evidence_unusable(
        self, table: str, run_id: str, kind: Literal["newer", "corrupt"], detail: str
    ) -> None:
        """Implement ``ScanReporter.table_evidence_unusable``."""
        head = (
            f"Stored evidence for table '{escape_comment_text(table)}' "
            f"in run '{escape_comment_text(run_id)}'"
        )
        if kind == "newer":
            stderr_status(
                f"{head} was written by a newer DataPrune (evidence version "
                f"{detail}; this DataPrune reads version {EVIDENCE_VERSION}); "
                "re-scanned"
            )
        else:
            stderr_status(
                f"{head} is unreadable (corrupt: {escape_comment_text(detail)}); re-scanned"
            )

    def save_failed(
        self,
        table: str,
        step: Literal["build-run", "save-run", "evidence", "proposals", "notify"],
        error: str,
        *,
        record_invalid: bool = False,
    ) -> None:
        """Implement ``ScanReporter.save_failed``."""
        invalid_tail = (
            "This is a bug in DataPrune or a plugin and recurs on every scan; "
            "report it with this message."
        )
        if step == "notify":
            message = (
                "Failed to record the re-sent notification for "
                f"'{escape_comment_text(table)}': "
                f"{escape_comment_text(error)}. Scan again."
            )
        elif step == "build-run":
            message = (
                f"Failed to record run for '{escape_comment_text(table)}': "
                f"{escape_comment_text(error)}. "
                "emit would otherwise read the previous run; failing the scan."
            )
        elif step == "save-run":
            tail = invalid_tail if record_invalid else "Scan again."
            message = (
                "Failed to save run record for "
                f"'{escape_comment_text(table)}': "
                f"{escape_comment_text(error)}. {tail}"
            )
        elif step == "evidence":
            tail = invalid_tail if record_invalid else "Scan again."
            message = (
                "Failed to save evidence for "
                f"'{escape_comment_text(table)}': "
                f"{escape_comment_text(error)}. {tail}"
            )
        elif isinstance(error, PersistenceNote):
            message = (
                "Failed to propose recommendations for "
                f"'{escape_comment_text(table)}': {escape_comment_text(error)}"
            )
        else:
            message = (
                "Failed to propose recommendations for "
                f"'{escape_comment_text(table)}': "
                f"{escape_comment_text(error)}. "
                "emit would otherwise read the previous run; "
                "failing the scan."
            )
        stderr_status(message)

    def table_saved(self, table: str, saved: SavedTableInfo) -> None:
        """Implement ``ScanReporter.table_saved``."""
        if saved.outcome_kind == "not-refreshed-usage":
            # Usage supplies the column types the fingerprint is built from, so
            # unknown usage skips recommendations.
            console.print(
                Text(
                    f"Recommendations for '{escape_comment_text(table)}' not refreshed:"
                    " usage source failed — approvals unchanged",
                    style="dim",
                )
            )
        elif saved.outcome_kind == "not-refreshed-relation":
            # The relation lookup left the place unknown after a known
            # place, so the refresh was skipped rather than risking a
            # new generation on an unanswered lookup.
            console.print(
                Text(
                    f"Recommendations for '{escape_comment_text(table)}' not refreshed:"
                    " the relation lookup returned no relation, so the "
                    "previous place could not be confirmed — approvals unchanged",
                    style="dim",
                )
            )
        elif saved.outcome_kind == "superseded":
            # The step recorded superseded and wrote nothing: a newer run
            # already saved recommendations, or this run's own key was
            # already refreshed.
            console.print(
                Text(
                    f"Recommendations for '{escape_comment_text(table)}' superseded "
                    "by a newer run — the newer run's recommendations stand",
                    style="dim",
                )
            )
        elif saved.outcome_kind == "already-applied":
            console.print(
                Text(
                    f"Recommendations for '{escape_comment_text(table)}' "
                    f"already applied for run '{escape_comment_text(saved.run_id or '')}'",
                    style="dim",
                )
            )
        else:
            console.print(
                Text(
                    f"Proposed {saved.new_count} new, {saved.unchanged_count} unchanged "
                    f"recommendation(s) ({saved.total} total) to "
                    f"{escape_comment_text(display_path(saved.store_path))}",
                    style="dim",
                )
            )
        revocations = _revocation_lines(saved.revoked)
        resets = _reset_lines(saved.resets)
        reset_summary = schema_reset_line(saved.schema_reset_columns)
        if reset_summary is not None:
            _print_scan_note(reset_summary)
        for line in revocations + resets:
            _print_scan_note(line)

    def table_saved_absent(
        self, table: str, saved: SavedTableInfo, absent: list[Recommendation]
    ) -> None:
        """Implement ``ScanReporter.table_saved_absent``."""
        revocations = _revocation_lines(saved.revoked)
        resets = _reset_lines(saved.resets)
        reset_summary = schema_reset_line(saved.schema_reset_columns)
        absent_lines = [f"{rec.column} {describe_absence(rec)}" for rec in absent]
        for line in absent_lines:
            _print_scan_note(line)
        sections: list[tuple[str, list[str]]] = []
        if revocations or resets:
            state_lines = ([reset_summary] if reset_summary is not None else []) + (
                revocations + resets
            )
            sections.append(("Recommendation state changes", state_lines))
        if absent_lines:
            sections.append(("Columns not in latest scan", absent_lines))
        if sections and saved.report_write_path is not None:
            append_error, append_warnings = _append_report_notes(
                saved.report_write_path,
                sections,
                report_text=saved.report_text,
                report_written=saved.report_written,
                shown_path=str(saved.report_path) if saved.report_path is not None else None,
            )
            if append_error is not None:
                self.note_append_failures.append((table, append_error))
            for warning in append_warnings:
                self.report_warning(table, warning)

    def keep_alive_expired(self, count: int) -> None:
        """Implement ``ScanReporter.keep_alive_expired``."""
        if count:
            console.print(
                Text(
                    f"Keep-alive expired for {count} column(s): back to review",
                    style="dim",
                ),
            )

    def reentry_notes(self, table: str, notes: list[ReentryNote]) -> None:
        """Implement ``ScanReporter.reentry_notes``."""
        for note in notes:
            _print_scan_note(
                _format_reentry_note(
                    note,
                    table=table,
                    store_path=self._store_path,
                    remedy=self._remedy,
                )
            )

    def rejection_expired(self, count: int) -> None:
        """Implement ``ScanReporter.rejection_expired``."""
        if count:
            console.print(
                Text(
                    f"Rejection expired for {count} column(s): back to review",
                    style="dim",
                ),
            )


class _TableSaveSink:
    """Record through ``save_table_scan`` on the pipeline's crash path.

    A failed step raises, so the crash handler logs it without masking
    the original exception.
    """

    def __init__(self, services: Services) -> None:
        self._services = services

    def record(self, rec: RunRecord) -> None:
        """Implement ``RunRecorder.record`` through the per-table save."""
        outcome = save_table_scan(self._services.runs, self._services.recommendations, rec)
        if outcome.failed_step is not None:
            error = outcome.error
            if error is not None:
                raise error
            raise StoredRunError(f"step {outcome.failed_step} failed")

    def run_by_id(
        self, run_id: str, *, adapter: str | None = None, table: str | None = None
    ) -> StoredRun | None:
        """Newest stored run with the id, for the crash path's landed check.

        Implements the ``RunQuery.run_by_id`` read through the run
        service, so the pipeline's retry skips when the row landed.
        """
        return self._services.runs.run_by_id(run_id, adapter=adapter, table=table)


def _refuse_run_id_mismatch(
    services: Services,
    run_id: str,
    adapter_name: str,
    tables: Collection[str],
) -> None:
    """Refuse a run id that belongs to another adapter or table set.

    A stored set that is a subset of the requested set is fine.
    """
    reason = check_run_id_mismatch(services.runs, run_id, adapter_name, tables)
    if reason is not None:
        raise click.UsageError(reason)


@dataclass(frozen=True)
class _ScanStore:
    """Opened store for one scan."""

    services: Services | None
    resolved_store: str | None
    store_source: str
    recommendation_existed: bool | None
    cfg: DataPruneConfig


@dataclass(frozen=True)
class _ScanKeepAlive:
    """Keep-alive provider for one scan."""

    provider: KeepAliveReader | None


def _validate_scan_flags(run_id: str | None, all_cards: bool, max_cards: int | None) -> int | None:
    """Validate scan flags and resolve the card budget."""
    # Validate before any I/O: a run id names one scan job across retries.
    if run_id is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", run_id):
        raise click.UsageError(
            f"--run-id {run_id!r} is invalid: use 1-128 characters from "
            "A-Z, a-z, 0-9, '.', '_', ':', '-'"
        )
    if all_cards and max_cards is not None:
        raise click.UsageError("--all-cards cannot be combined with --max-cards")
    return None if all_cards else (max_cards if max_cards is not None else DEFAULT_CARD_BUDGET)


def _load_scan_config(
    config_path: str | None, store_path: str | None
) -> tuple[DataPruneConfig, str | None]:
    """Load the scan config."""
    cfg, config_source = load_config_auto(config_path)
    return cfg, config_source


def _apply_scan_overrides(
    cfg: DataPruneConfig,
    adapter: str | None,
    table: str | None,
    max_prune_fraction: float | None,
) -> tuple[DataPruneConfig, list[TableConfig]]:
    """Apply flag overrides to the config; return it and the tables as written."""
    if adapter:
        # A block typed for another adapter with settings never applies
        # to this one; a block that only sets `type` is just overridden.
        refuse_adapter_block_mismatch(adapter_flag=adapter, cfg=cfg)
    # Entries as written, before --table replaces the list: the owner-team
    # resolution below matches them through canonicalization, so a --table
    # replacement still finds its entry.
    original_tables = list(cfg.tables)
    # CLI beats file. The demo fixture trips the 0.2 production
    # default, so the quickstart passes 0.5 inline rather than requiring
    # a config file the wheel does not ship. An explicit --table
    # overrides any multi-table config as a one-element list.
    cfg = apply_overrides(
        cfg,
        adapter_type=adapter or None,
        max_prune_fraction=max_prune_fraction,
        table=table or None,
    )
    return cfg, original_tables


def _warn_if_example_config(example_adapter: str | None, adapter_name: str) -> None:
    """Warn when the example config was auto-loaded for another adapter."""
    # The adapter the example file itself declares (its config default
    # when the file omits it): the warning below fires when the run's
    # adapter differs from it.
    if example_adapter is not None and adapter_name != example_adapter.lower():
        stderr_status(
            "Warning: dataprune.yml.example was auto-loaded from the working "
            f"directory; it is a {escape_comment_text(adapter_display_name(example_adapter))}-tuned demo config, "
            f"now applied to adapter '{escape_comment_text(adapter_name)}'. Pass --config "
            "with adapter-appropriate settings instead."
        )


def _print_adapter_source_lines(adapter_instance: Any, adapter_name: str) -> None:
    """Print the adapter's source facts from describe()."""
    # The adapter renders its own source facts from describe():
    # core never interprets the described dict's keys. A describe()
    # failure fails the same way a construction failure does: one
    # clean message, no traceback.
    try:
        # The protocol check reads the members directly and never
        # hashes the adapter, so a broken plugin reads as undescribed:
        # warn and skip the lines, never a traceback.
        is_described = provides_protocol(adapter_instance, DescribedAdapter)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # noqa: BLE001 - plugin code; only Ctrl-C propagates
        stderr_status(
            f"Warning: could not check whether adapter "
            f"'{escape_comment_text(adapter_name)}' describes its source "
            f"({escape_comment_text(str(exc))}); no source lines shown"
        )
        return
    if is_described:
        try:
            described = call_hook(adapter_instance, "describe", error_type=None)
            for line_text, line_style in adapter_scan_source_lines(adapter_name, described):
                console.print(Text(line_text, style=line_style))
        except Exception as e:
            exit_adapter_instantiation_error(adapter_name, e)


def _describe_connection(adapter_instance: Any) -> ConnectionReport | None:
    """Describe the connection for the header; warn, never fail, on error."""
    # The connection line is display only: a malformed report warns, never fails the scan.
    try:
        return adapter_describe_connection(adapter_instance)
    except Exception as exc:
        stderr_status(
            "Warning: could not describe the connection "
            f"({escape_comment_text(str(exc))}); no connection line shown"
        )
        return None


def _canonical_name(
    adapter_instance: Any,
    adapter_name: str,
    name: str,
    hook_options: Mapping[str, str | None] | None = None,
) -> str | None:
    """Canonical table name through the scan loop's canonicalization, or None.

    Shared by table dedupe and the cleanup-list spellings map, so both
    key tables the same way the scan loop scans them.
    """
    try:
        return probe_table(adapter_name, name, hook_options, adapter_instance=adapter_instance).key
    except Exception:
        # Dedupe only: the run loop's input-role call fails that
        # table cleanly.
        return None


def _cleanup_table_spellings(
    adapter_instance: Any,
    adapter_name: str,
    original_tables: list[TableConfig],
    table_shorthand: str | None,
    table_flag: str | None,
    hook_options: Mapping[str, str | None] | None = None,
) -> dict[str, frozenset[str]]:
    """Folded configured spellings per scanned table, keyed by canonical name.

    Each original config entry (plus the `table:` shorthand and the
    `--table` spelling) lands under its canonical table, canonicalized
    with the same function the scan loop uses. The guard matches
    qualified cleanup-list entries against these spellings, so an
    entry written with the listed name matches the canonical scanned
    table. The guard config itself is untouched: it is part of the
    evidence fingerprint.
    """
    names = [entry.name for entry in original_tables]
    if table_shorthand and table_shorthand.strip():
        names.append(table_shorthand)
    if table_flag and table_flag.strip():
        names.append(table_flag)
    grouped: dict[str, set[str]] = {}
    for name in names:
        canonical = _canonical_name(adapter_instance, adapter_name, name, hook_options)
        if canonical is None:
            continue
        grouped.setdefault(canonical, set()).add(name.strip().casefold())
    return {canonical: frozenset(spellings) for canonical, spellings in grouped.items()}


def _dedupe_scan_tables(
    cfg: DataPruneConfig,
    adapter_instance: Any,
    adapter_name: str,
    original_tables: list[TableConfig],
    hook_options: Mapping[str, str | None] | None = None,
) -> DataPruneConfig:
    """Canonicalize, dedupe, and resolve owner teams in the config."""
    # Dedupe by canonical name: the first listing wins; uncanonicalizable names are kept.
    seen_tables: dict[str, str] = {}
    deduped_tables: list[TableConfig] = []
    entries = list(cfg.tables) or ([TableConfig(name=cfg.table)] if cfg.table else [])
    for _entry in entries:
        _canonical = _canonical_name(adapter_instance, adapter_name, _entry.name, hook_options)
        if _canonical is None:
            deduped_tables.append(_entry)
            continue
        if _canonical in seen_tables:
            stderr_status(
                f"Warning: dropping duplicate table "
                f"'{escape_comment_text(_entry.name)}' "
                f"(already listed as '{escape_comment_text(seen_tables[_canonical])}')"
            )
            continue
        seen_tables[_canonical] = _entry.name
        deduped_tables.append(_entry)

    # Owner teams resolve through the same canonicalization, so a
    # --table replacement still finds its entry; ambiguous owners
    # stay unset, never a guess.
    canonical_originals = [
        (canonical, entry.owner_team.strip())
        for entry in original_tables
        if (canonical := _canonical_name(adapter_instance, adapter_name, entry.name, hook_options))
        is not None
        and entry.owner_team
        and entry.owner_team.strip()
    ]
    resolved_tables: list[TableConfig] = []
    for entry in deduped_tables:
        canonical = _canonical_name(adapter_instance, adapter_name, entry.name, hook_options)
        if canonical is None:
            resolved_tables.append(entry)
            continue
        teams = {team for name, team in canonical_originals if name == canonical}
        owner_team = teams.pop() if len(teams) == 1 else None if teams else entry.owner_team
        resolved_tables.append(TableConfig(name=canonical, owner_team=owner_team))
    return apply_overrides(cfg, tables=resolved_tables)


def _make_close_adapter(adapter_instance: Any) -> Callable[[], None]:
    """Close the adapter, never letting cleanup fail the scan."""

    def close_adapter() -> None:
        try:
            adapter_close(adapter_instance)
        except Exception as exc:
            logger.warning("Failed to close adapter connection: %s", exc)

    return close_adapter


def _open_scan_store(
    command_ctx: CommandContext,
    store_path: str | None,
    cfg: DataPruneConfig,
    config_source: str | None,
    read_only: bool,
) -> _ScanStore:
    """Resolve, open, and preflight the store for one scan."""
    # The store is opt-in: the shared resolver
    # (flag, env, config, no default) picks the store, and with
    # nothing resolved nothing is recorded.
    resolved_store, store_source = resolve_store(
        store_path, config=cfg, config_source=config_source, default=None
    )
    if resolved_store is not None:
        cfg = apply_overrides(cfg, store_path=resolved_store)
    services: Services | None = None
    # Existence before the open below: opening creates the store, so
    # the header must use this, not a later probe, for "found" vs
    # "will be created". The path is the CLI stack's resolved store
    # (== cfg.store.path here).
    recommendation_existed: bool | None = None
    configured_store_path = configured_store(cfg)
    if configured_store_path:
        store_present, store_err = probe_path(configured_store_path)
        recommendation_existed = store_present
        if store_err is not None:
            stderr_status(
                "Store at "
                f"{escape_comment_text(display_path(configured_store_path))} "
                "could not be opened: "
                f"{escape_comment_text(str(store_err))}"
            )
            sys.exit(1)
        if read_only:
            # A missing store reads as absent in read-only mode: the scan runs without recording.
            if store_present:
                services = open_services_or_exit(
                    configured_store_path,
                    read_only=True,
                    open_services=command_ctx.open_services,
                    busy_timeout_seconds=cfg.store.busy_timeout_seconds,
                )
        else:
            services = open_services_or_exit(
                configured_store_path,
                open_services=command_ctx.open_services,
                busy_timeout_seconds=cfg.store.busy_timeout_seconds,
            )
    try:
        if services is not None and not read_only and configured_store_path is not None:
            # Fail before scanning: a scan that cannot write its recommendations must not run.
            store_path = configured_store_path
            try:
                services.check_writable()
            except StoreBusyError:
                stderr_status(
                    "Store at "
                    f"{escape_comment_text(str(store_path))} "
                    f"could not be opened: {BUSY_MESSAGE}"
                )
                sys.exit(1)
            except StoreReadOnlyError:
                exit_store_read_only(store_path)
            except StoreUnavailableError as exc:
                stderr_status(
                    "Store at "
                    f"{escape_comment_text(str(store_path))} "
                    f"could not be opened: {escape_comment_text(str(exc))}"
                )
                sys.exit(1)
    except BaseException:
        # The preflight refused the scan before the caller ever saw
        # the services: close the just-opened store here.
        if services is not None:
            services.close()
        raise
    return _ScanStore(
        services=services,
        resolved_store=resolved_store,
        store_source=store_source,
        recommendation_existed=recommendation_existed,
        cfg=cfg,
    )


def _build_scan_keep_alive(
    command_ctx: CommandContext,
    cfg: DataPruneConfig,
    adapter_instance: Any,
    adapter_name: str,
    services: Services | None,
    read_only: bool,
    options: Mapping[str, str | None] | None = None,
    *,
    clock: ScanClock,
) -> _ScanKeepAlive:
    """Build the keep-alive provider for one scan."""
    # With a store, its keep-alive decisions are canonical, ahead of the adapter fallback,
    # so a column stays protected after a successful decision.
    # Absence of a capability is not a transient provider error.
    try:
        provider: KeepAliveReader | None = adapter_keep_alive_provider(
            adapter_instance, adapter_name
        )
    except AdapterContractError as exc:
        stderr_status(escape_comment_text(str(exc)))
        sys.exit(1)
    if services is not None:
        provider = DecisionKeepAliveProvider(
            services.recommendations,
            adapter_name,
            fallback_provider=provider,
            now=clock.now,
        )
    return _ScanKeepAlive(provider=provider)


def _build_scan_pipeline(
    adapter_instance: Any,
    keep_alive_provider: KeepAliveReader | None,
    cfg: DataPruneConfig,
    services: Services | None,
    run_id: str | None,
    table_spellings: Mapping[str, frozenset[str]],
    decision_services: Services | None = None,
    read_only: bool = False,
) -> DataPrunePipeline:
    """Build the pipeline for one scan, with the crash-path save sink.

    A store-less scan still reads the default store's keep
    and reject decisions through ``decision_services``: both
    apply. Run records stay unwritten: the reader is not a
    RunRecorder, so run_store stays None. A read-only scan
    writes nothing, so it gets no crash sink either.
    """
    if services is not None:
        recommendation_store = services.recommendations
    elif decision_services is not None:
        recommendation_store = decision_services.recommendations
    else:
        recommendation_store = None
    run_store = None if read_only or services is None else _TableSaveSink(services)
    return DataPrunePipeline(
        usage_provider=adapter_instance,
        schema_provider=adapter_instance,
        lineage_provider=provider_or_none(adapter_instance, LineageProvider),
        owner_provider=provider_or_none(adapter_instance, OwnerProvider),
        keep_alive_provider=keep_alive_provider,
        cleanup_list_provider=provider_or_none(adapter_instance, CleanupListProvider),
        config=cfg,
        run_store=run_store,
        recommendation_store=recommendation_store,
        run_id=run_id,
        table_spellings=table_spellings,
    )


@dataclass(frozen=True)
class _ScanSetup:
    """Resolved scan setup: config, adapter, and close callback."""

    card_budget: int | None
    cfg: DataPruneConfig
    config_source: str | None
    config_label: str
    original_tables: list[TableConfig]
    table_shorthand: str | None
    table_flag: str | None
    adapter_name: str
    adapter_instance: Any
    close_adapter: Callable[[], None]
    options: dict[str, str]
    first_table: str
    hook_options: dict[str, str | None]
    remedy_options: tuple[str, ...] = ()


@dataclass
class _ScanCollaborators:
    """Collaborators opened for one scan, recorded as they open."""

    services: Services | None = None
    # Read-only bundle over ./dataprune.db for a store-less scan:
    # its keep and reject decisions hold columns, and nothing records to it.
    decision_services: Services | None = None
    resolved_store: str | None = None
    store_source: str = ""
    recommendation_existed: bool | None = None
    candidate_commit: str | None = None
    keep_alive: _ScanKeepAlive | None = None
    pipeline: DataPrunePipeline | None = None
    connection_report: ConnectionReport | None = None
    # The config as resolved here: deduped tables, store, lineage default.
    cfg: DataPruneConfig | None = None
    # The scan's clock, captured once before the handoff to the adapter.
    clock: ScanClock | None = None


@dataclass(frozen=True)
class _ScanAssembly:
    """Assembled scan request, collaborators, and reporter."""

    request: ScanRequest
    deps: ScanDependencies
    reporter: CliScanReporter


def _resolve_scan_setup(
    command_ctx: CommandContext,
    *,
    adapter: str | None,
    config_path: str | None,
    table: str | None,
    adapter_options: tuple[str, ...],
    max_prune_fraction: float | None,
    max_cards: int | None,
    all_cards: bool,
    run_id: str | None,
    resolved_options: ResolvedOptions | dict[str, str] | None,
    store_path: str | None = None,
) -> _ScanSetup:
    """Validate flags, load config, and build the adapter, closing it on refusal."""
    card_budget = _validate_scan_flags(run_id, all_cards, max_cards)
    cfg, config_source = _load_scan_config(config_path, store_path)
    # Capture before overrides: the flag override rewrites cfg.adapter.type.
    example_adapter: str | None = (
        cfg.adapter.type if config_source == "dataprune.yml.example" else None
    )
    if config_path:
        config_label = config_path
    elif config_source is not None:
        config_label = f"{config_source} (auto-loaded from working directory)"
    else:
        config_label = "built-in defaults (no dataprune.yml found in working directory)"
    # The `table:` shorthand, before the --table override clears it: the
    # cleanup-list spellings map still counts it as a configured spelling.
    table_shorthand = cfg.table
    cfg, original_tables = _apply_scan_overrides(cfg, adapter, table, max_prune_fraction)
    adapter_name = normalize_adapter_name(cfg.adapter.type)
    _warn_if_example_config(example_adapter, adapter_name)
    # build_adapter parses options once, after the adapter lookup; reuse its mapping.
    hook_options: dict[str, str | None] = {}
    remedy_options: list[str] = []
    adapter_instance, first_table, options, cfg = command_ctx.build_adapter(
        cfg,
        adapter_name,
        adapter_options,
        config_label=config_path or config_source,
        resolved_options=resolved_options,
        hook_options=hook_options,
        remedy_options=remedy_options,
    )
    close_adapter = _make_close_adapter(adapter_instance)
    # Validate the window before the store opens: a refusal is one
    # clean config error, before any table or record write, so the
    # scan never creates a store file for it.
    try:
        validate_usage_window(cfg, adapter_instance)
    except AdapterContractError as exc:
        close_adapter()
        exit_contract_error(exc)
    return _ScanSetup(
        card_budget=card_budget,
        cfg=cfg,
        config_source=config_source,
        config_label=config_label,
        original_tables=original_tables,
        table_shorthand=table_shorthand,
        table_flag=table,
        adapter_name=adapter_name,
        adapter_instance=adapter_instance,
        close_adapter=close_adapter,
        options=options,
        first_table=first_table,
        hook_options=hook_options,
        remedy_options=tuple(remedy_options),
    )


def _exit_default_store_unreadable(err: BaseException) -> None:
    """Refuse (exit 1): the default store's keep and reject decisions could not be read.

    One refusal for every unreadable default store: a probe
    error (a dangling symlink, an unsearchable directory)
    and a store that opens but cannot be read refuse the
    same way, before any table runs.
    """
    exit_message(
        f"Refusing: the default store {DEFAULT_STORE} exists, but its "
        f"keep and reject decisions could not be read: "
        f"{escape_comment_text(str(err))}. "
        "Fix or move the store, or pass --store.",
        stderr=True,
    )


def _open_scan_collaborators(
    command_ctx: CommandContext,
    collaborators: _ScanCollaborators,
    *,
    cfg: DataPruneConfig,
    adapter_name: str,
    adapter_instance: Any,
    options: dict[str, str],
    original_tables: list[TableConfig],
    table_shorthand: str | None,
    table_flag: str | None,
    store_path: str | None,
    config_source: str | None,
    read_only: bool,
    run_id: str | None,
    no_notify: bool,
    hook_options: Mapping[str, str | None] | None = None,
) -> _ScanCollaborators:
    """Open the scan's store, keep-alive source and pipeline, recording the store as it opens."""
    _print_adapter_source_lines(adapter_instance, adapter_name)
    connection_report = _describe_connection(adapter_instance)
    # The spellings map reads the entries as written, before dedupe
    # resolves the tables the scan runs.
    cleanup_spellings = _cleanup_table_spellings(
        adapter_instance, adapter_name, original_tables, table_shorthand, table_flag, hook_options
    )
    cfg = _dedupe_scan_tables(cfg, adapter_instance, adapter_name, original_tables, hook_options)

    store = _open_scan_store(command_ctx, store_path, cfg, config_source, read_only)
    cfg = store.cfg
    collaborators.services = store.services
    services = store.services
    resolved_store = store.resolved_store
    decision_services = services
    if resolved_store is None:
        # No store resolved: the decision commands default to
        # ./dataprune.db, so a store-less scan reads that
        # store's keep and reject decisions read-only instead
        # of proposing columns it holds. It records nothing
        # to it: the recording services stay None. An
        # unreadable default store refuses the scan: silently
        # proposing its held columns is the failure this closes.
        present, probe_err = probe_path(DEFAULT_STORE)
        if probe_err is not None:
            # A dangling symlink or an unprobeable path names
            # a store that cannot be read, never no store:
            # refuse like an unreadable store.
            _exit_default_store_unreadable(probe_err)
        if present:
            # An empty file holds no decisions: skip the read
            # and say so. Anything else unreadable could be,
            # or hide, a store that holds keeps or rejections,
            # so it refuses below as before.
            try:
                empty = os.stat(DEFAULT_STORE).st_size == 0
            except OSError:
                empty = False
            if empty:
                stderr_status(
                    f"Keep and reject decisions: {DEFAULT_STORE} is empty; "
                    "there are no decisions to read."
                )
            else:
                try:
                    decision_services = command_ctx.open_services(
                        DEFAULT_STORE,
                        read_only=True,
                        busy_timeout_seconds=cfg.store.busy_timeout_seconds,
                    )
                    # Force the read now: opening is lazy, and a
                    # failure per column would hide behind a report.
                    decision_services.recommendations.list(adapter=adapter_name)
                except Exception as exc:
                    if decision_services is not None:
                        decision_services.close()
                    _exit_default_store_unreadable(exc)
                collaborators.decision_services = decision_services
                stderr_status(
                    f"Keep and reject decisions: read from {DEFAULT_STORE} "
                    "(read-only); this scan records nothing to it."
                )
    store_source = store.store_source
    recommendation_existed = store.recommendation_existed
    candidate_commit = (
        resolve_candidate_commit() if services is not None and not read_only else None
    )

    # The scan's clock, captured once before the keep-alive build and
    # the handoff to the adapter: durable decisions are judged at it.
    clock = ScanClock.capture()
    collaborators.clock = clock
    keep_alive = _build_scan_keep_alive(
        command_ctx,
        cfg,
        adapter_instance,
        adapter_name,
        decision_services,
        read_only,
        options,
        clock=clock,
    )
    # The scan drives the per-table save through save_table_scan;
    # the pipeline's crash path records through the sink.
    if run_id is not None and services is None:
        # A run id names a stored job: without a store there is nothing to retry against.
        raise click.UsageError("--run-id needs a store (--store, DATAPRUNE_STORE, or store.path)")
    if run_id is not None and services is not None:
        # A run id belongs to one adapter and one table set; reuse across jobs is a usage error.
        _refuse_run_id_mismatch(services, run_id, adapter_name, cfg.resolved_tables())
    warn_if_critical_guard_empty(cfg)
    # Before the pipeline: it captures the guard sections it is built with.
    cfg = apply_lineage_default(cfg, adapter_name)
    try:
        pipeline = _build_scan_pipeline(
            adapter_instance,
            keep_alive.provider,
            cfg,
            services,
            run_id,
            cleanup_spellings,
            decision_services=decision_services,
            read_only=read_only,
        )
    except AdapterContractError as exc:
        # A half cleanup-list coverage adapter, for one: registration
        # normally refuses it, and the pipeline refuses an instance
        # that bypassed registration. One line, never a traceback.
        exit_contract_error(exc)
    warn_if_lineage_not_evaluated(cfg, adapter_name, adapter_instance)
    hand_scan_context_to_adapter(cfg, adapter_name, adapter_instance, clock=clock)
    preflight_notifier(cfg, no_notify)
    collaborators.resolved_store = resolved_store
    collaborators.store_source = store_source
    collaborators.recommendation_existed = recommendation_existed
    collaborators.candidate_commit = candidate_commit
    collaborators.keep_alive = keep_alive
    collaborators.pipeline = pipeline
    collaborators.connection_report = connection_report
    collaborators.cfg = cfg
    return collaborators


def _assemble_scan_request(
    setup: _ScanSetup,
    collaborators: _ScanCollaborators,
    *,
    output: str | None,
    column_filter: str | None,
    no_notify: bool,
    show_notify_note: bool,
    read_only: bool,
    run_id: str | None,
    config_path: str | None,
    protected_output_files: tuple[tuple[str, str], ...],
) -> _ScanAssembly:
    """Print the header and assemble the scan request and collaborators."""
    keep_alive = collaborators.keep_alive
    assert keep_alive is not None
    pipeline = collaborators.pipeline
    assert pipeline is not None
    cfg = collaborators.cfg
    assert cfg is not None
    clock = collaborators.clock
    assert clock is not None
    latency_note_error = print_scan_header(
        cfg=cfg,
        adapter_name=setup.adapter_name,
        adapter_instance=setup.adapter_instance,
        connection_report=collaborators.connection_report,
        first_table=setup.first_table,
        resolved_store=collaborators.resolved_store,
        store_source=collaborators.store_source,
        recommendation_existed=collaborators.recommendation_existed,
        read_only=read_only,
        config_label=setup.config_label,
    )
    # Recompute for the loop: the header already validated the hook.
    try:
        is_synthetic = adapter_synthetic_data(setup.adapter_name)
    except AdapterContractError as exc:
        exit_contract_error(exc)
    scan_remedy = remedy_context(
        config=config_path,
        store=collaborators.resolved_store or "<store>",
        store_source=collaborators.store_source if collaborators.resolved_store else "flag",
    )
    reporter = CliScanReporter(
        store_path=collaborators.resolved_store,
        remedy=scan_remedy,
    )

    def _notify(result: PipelineResult, due: frozenset[str] | None) -> None:
        try:
            text = notify_all(result, cfg.notification, due, remedy_args=remedy_args(scan_remedy))
        except NotifyError as e:
            if e.print_text:
                print(e.print_text, end="")
            raise
        if text:
            print(text, end="")

    request = ScanRequest(
        column_filter=column_filter,
        no_notify=no_notify,
        output=output,
        read_only=read_only,
        show_notify_note=show_notify_note,
        candidate_commit=collaborators.candidate_commit,
        card_budget=setup.card_budget,
        cfg=cfg,
        config_label=config_path or setup.config_source,
        options=setup.options,
        adapter_name=setup.adapter_name,
        run_id=run_id,
        is_synthetic=is_synthetic,
        latency_note_error=latency_note_error,
        hook_options=setup.hook_options,
        protected_output_files=protected_output_files,
        clock=clock,
        remedy_options=setup.remedy_options,
    )
    deps = ScanDependencies(
        pipeline=pipeline,
        services=collaborators.services,
        keep_alive_provider=keep_alive.provider,
        adapter_instance=setup.adapter_instance,
        notify=_notify,
        # A store-less scan reads keep and reject decisions from
        # the default store read-only; its rows get the same
        # old-spelling refusal the recording store's rows get.
        decision_recommendations=(
            collaborators.decision_services.recommendations
            if collaborators.decision_services is not None
            else None
        ),
        decision_runs=(
            collaborators.decision_services.runs
            if collaborators.decision_services is not None
            else None
        ),
        decision_store_path=(
            DEFAULT_STORE if collaborators.decision_services is not None else None
        ),
    )
    return _ScanAssembly(request=request, deps=deps, reporter=reporter)


def _refuse_output_over_protected_files(
    output: str | None, protected: list[tuple[str, str]]
) -> None:
    """Refuse a scan --output that would overwrite a protected file (exit 2)."""
    if output is None:
        return
    label = overwritten_file(output, protected)
    if label is None:
        label = protected_content(output)
    if label is not None:
        raise click.UsageError(
            f"--output {escape_comment_text(output)} would overwrite "
            f"{escape_comment_text(label)} — choose a different output file"
        )


def scan_tables(
    command_ctx: CommandContext,
    *,
    adapter: str | None,
    config_path: str | None,
    table: str | None,
    output: str | None,
    no_notify: bool,
    adapter_options: tuple[str, ...],
    max_prune_fraction: float | None,
    store_path: str | None,
    max_cards: int | None = None,
    all_cards: bool = False,
    column_filter: str | None = None,
    read_only: bool = False,
    show_notify_note: bool = True,
    resolved_options: ResolvedOptions | dict[str, str] | None = None,
    run_id: str | None = None,
) -> None:
    """Run the scan command from flags.

    Reuses ``resolved_options`` when given, so the profile is read once.
    """
    setup = _resolve_scan_setup(
        command_ctx,
        adapter=adapter,
        config_path=config_path,
        table=table,
        adapter_options=adapter_options,
        max_prune_fraction=max_prune_fraction,
        max_cards=max_cards,
        all_cards=all_cards,
        run_id=run_id,
        resolved_options=resolved_options,
        store_path=store_path,
    )
    close_adapter = setup.close_adapter
    collaborators = _ScanCollaborators()
    try:
        protected_files = protected_output_files(
            store_path=store_path,
            cfg=setup.cfg,
            config_path=config_path,
            config_source=setup.config_source,
            options=setup.options,
        )
        _refuse_output_over_protected_files(output, protected_files)
        _open_scan_collaborators(
            command_ctx,
            collaborators,
            cfg=setup.cfg,
            adapter_name=setup.adapter_name,
            adapter_instance=setup.adapter_instance,
            options=setup.options,
            original_tables=setup.original_tables,
            table_shorthand=setup.table_shorthand,
            table_flag=setup.table_flag,
            store_path=store_path,
            config_source=setup.config_source,
            read_only=read_only,
            run_id=run_id,
            no_notify=no_notify,
            hook_options=setup.hook_options,
        )
        assembly = _assemble_scan_request(
            setup,
            collaborators,
            output=output,
            column_filter=column_filter,
            no_notify=no_notify,
            show_notify_note=show_notify_note,
            read_only=read_only,
            run_id=run_id,
            config_path=config_path,
            protected_output_files=tuple(protected_files),
        )
        try:
            scan_outcome = run_scan(assembly.request, assembly.deps, assembly.reporter)
            if assembly.reporter.note_append_failures:
                # A notes append that could not land is a report
                # failure for a table whose results were saved:
                # the summary names it and the scan exits 1.
                scan_outcome = replace(
                    scan_outcome,
                    report_failed=[
                        *scan_outcome.report_failed,
                        *(
                            (table, error, True)
                            for table, error in assembly.reporter.note_append_failures
                        ),
                    ],
                )
        except ScanAbort as abort:
            if abort.kind == "contract":
                exit_contract_error(AdapterContractError(abort.message))
            else:
                exit_no_evidence_card(abort.column or "", abort.table or "")
        total_tables = len(assembly.request.cfg.resolved_tables())
        render_final_summaries(scan_outcome, total_tables=total_tables)
        exit_code = scan_exit_code(scan_outcome)
        cut = stdout_cut_error()
        if cut is not None:
            # A cut stdout never ends the scan: every table ran,
            # reported, notified and saved. Only the scan command
            # arms the latch, so other callers never reach here.
            failed = {table for table, _step in scan_outcome.persistence_failed}
            saved = sum(1 for result in scan_outcome.results if result.table not in failed)
            store = assembly.request.cfg.store.path
            if store is not None:
                stderr_status(
                    f"Could not write scan output to stdout: {escape_comment_text(str(cut))}. "
                    f"The scan ran to the end: {saved} of {total_tables} table(s) "
                    f"saved to {escape_comment_text(display_path(store))}."
                )
            else:
                stderr_status(
                    f"Could not write scan output to stdout: {escape_comment_text(str(cut))}. "
                    "The scan ran to the end; no store was given, so nothing was recorded."
                )
            sys.exit(exit_code if exit_code != 0 else 1)
        if exit_code != 0:
            # Exit 3: results are on disk, so the operator can still find the report.
            sys.exit(exit_code)
    finally:
        # Close the store, then the adapter: the adapter close
        # always runs, each close runs exactly once, and an error
        # closing the store still propagates.
        try:
            if collaborators.services is not None:
                collaborators.services.close()
            if collaborators.decision_services is not None:
                collaborators.decision_services.close()
        finally:
            close_adapter()


@click.command(name="scan", context_settings=HELP_CONTEXT_SETTINGS)
@adapter_name_option(
    help="Adapter name (see `dataprune list-adapters`). Default: the config's adapter, else the default adapter."
)
@config_option
@table_filter_option(help="Override table name")
@run_id_option(
    "Reuse one run id across retries: a retry with the same id "
    "resumes or skips finished tables instead of rescanning them."
)
@click.option(
    "--output",
    "-o",
    default=None,
    type=click.Path(path_type=str, readable=False, exists=False),
    help="Output markdown report path",
)
@click.option("--no-notify", "no_notify", is_flag=True, default=False, help="Skip notifications")
@click.option(
    "--adapter-option",
    "adapter_options",
    multiple=True,
    default=(),
    help="Adapter option as key=value, repeatable "
    "(e.g. --adapter-option manifest=./target/manifest.json). "
    "Core never interprets them; adapters that declare their options "
    "refuse unknown keys, adapters that take no options refuse the flag, "
    "and the rest ignore keys they do not use.",
)
@store_option(
    help="Record the full column inventory as runs, evidence, and "
    "recommendations in the SQLite store at PATH (overrides store: in config)"
)
@max_prune_fraction_option(
    "Circuit-breaker threshold as a fraction 0-1 "
    "(overrides circuit_breaker.max_prune_fraction from config). "
    "The DuckDB demo fixture needs 0.5; the production default is 0.2."
)
@click.option(
    "--max-cards",
    "max_cards",
    type=click.IntRange(min=0),
    default=None,
    help=f"Non-review evidence cards in the markdown report, with --output "
    f"(default: {DEFAULT_CARD_BUDGET}).",
)
@click.option(
    "--all-cards",
    "all_cards",
    is_flag=True,
    default=False,
    help="Include every non-review evidence card in the markdown report, with --output.",
)
@pass_command_context
def scan(
    command_ctx: CommandContext,
    adapter: str | None,
    config_path: str | None,
    table: str | None,
    output: str | None,
    no_notify: bool,
    adapter_options: tuple[str, ...],
    max_prune_fraction: float | None,
    store_path: str | None,
    max_cards: int | None = None,
    all_cards: bool = False,
    run_id: str | None = None,
):
    """Scan table(s) for prunable columns."""
    # Stdout is a best-effort sink for this command only: a cut
    # latches instead of ending the scan, and the tail below
    # reports it. Evidence and other scan_tables callers never
    # enter the context, so they keep today's behaviour.
    with best_effort_stdout():
        return scan_tables(
            command_ctx,
            adapter=adapter,
            config_path=config_path,
            table=table,
            output=output,
            no_notify=no_notify,
            adapter_options=adapter_options,
            max_prune_fraction=max_prune_fraction,
            store_path=store_path,
            max_cards=max_cards,
            all_cards=all_cards,
            run_id=run_id,
        )

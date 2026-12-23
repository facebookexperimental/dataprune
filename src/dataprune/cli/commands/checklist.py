# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Checklist command: removal review checklist for a stored scan."""

from __future__ import annotations

import sys
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, NoReturn

import click

from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.cli.commands._emit_context import (
    EmitContext,
    RunSelectionError,
    is_force_guidance_allowed,
    is_withheld_only,
    kept_on_request_lines,
    load_emit_context,
    newer_store_run_ids,
    open_run_services,
    refuse_place_mismatch,
    refuse_stale_record,
    refuse_unfinished_or_unreadable_run,
    schema_reset_columns_from_history,
    select_store_run,
    withheld_only_output,
)
from dataprune.cli.commands._old_spellings import recorded_adapter_notes, undeclared_spelling_notes
from dataprune.cli.config import load_config_auto
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    config_option,
    run_id_option,
    store_option,
    table_filter_option,
)
from dataprune.cli.output import (
    exit_message,
    exit_usage,
    stderr_status,
)
from dataprune.cli.protocols import RecommendationReader
from dataprune.cli.store import (
    BUSY_READ_MESSAGE,
    exit_store_busy,
    exit_store_read_only,
    resolve_store,
    schema_reset_line,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.emit import emit as emit_record
from dataprune.core.emit import refusal_explanation
from dataprune.core.recommendations import (
    DecisionAction,
    UnevaluatedAcknowledgement,
)
from dataprune.core.runs import RunRecord, StoredRunError
from dataprune.core.text import display_path, escape_comment_text, escape_markdown_text
from dataprune.services.bundle import Services, ServicesFactory
from dataprune.services.emit_readiness import (
    EmitRefusal,
    recommendations_read_refusal,
    store_read_refusal,
)
from dataprune.services.errors import DecisionTargetReadError
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import (
    StorageError,
    StoreBusyError,
    StoreReadOnlyError,
    StoreUnavailableError,
)


def _exit_emit_refusal(refusal: EmitRefusal) -> NoReturn:
    """Exit 1 on an emit refusal value, on stderr, never a traceback."""
    exit_message(refusal.message, stderr=True)


def _latest_approval_seq(
    store: RecommendationReader, adapter: str, table: str, column: str
) -> int | None:
    """Seq of the column's latest APPROVE event; None when never approved or unreadable.

    Only the latest approval is inspected: a corrupted latest approval
    must fail closed, never fall back to an older one (which would revive
    a voided acknowledgement). Any read failure also fails closed.
    """
    try:
        events = store.events(adapter, table, column)
    except (ValueError, TypeError, KeyError, StorageError):
        return None
    for event in reversed(events):
        if event.action != DecisionAction.APPROVE:
            continue
        seq = event.seq
        if isinstance(seq, bool) or not isinstance(seq, int):
            return None
        return seq
    return None


def _stored_acknowledgements_for_record(
    store: RecommendationReader, rec: RunRecord
) -> list[UnevaluatedAcknowledgement]:
    """Stored acknowledgements covering a column of this record, oldest first.

    Read-only: the checklist uses these to show an acknowledged record
    instead of the blocked line. Matched on adapter/table/run and on
    columns the record actually proposes, so an acknowledgement for another
    run or for unrelated columns never leaks into this record's checklist.
    Several emits for one run can each acknowledge different columns, so
    the caller unions the covered columns across all of them.
    A reopen is an explicit pull-back: an acknowledgement counts for a
    column only when its recorded seq is at least that column's latest
    APPROVE seq in the store's decision order — seqs are unique per event,
    so that means the approval preceded the ack — and a later approval
    voids it until a new acknowledged emit. Timestamps stay for display
    only — a skewed clock cannot revive a voided ack. A missing seq, no
    approval, or unreadable approval data fails closed.
    """
    candidates = set(rec.prunable) | set(rec.needs_review)
    approval_seqs: dict[str, int | None] = {}
    out: list[UnevaluatedAcknowledgement] = []
    for ack in store.unevaluated_acknowledgements(
        adapter=rec.adapter, table=rec.table, run_id=rec.run_id
    ):
        if ack.guard != "lineage":
            continue
        ack_seq = ack.max_decision_seq
        covered = []
        for column in ack.columns:
            if column not in candidates:
                continue
            if column not in approval_seqs:
                approval_seqs[column] = _latest_approval_seq(store, rec.adapter, rec.table, column)
            latest_approval = approval_seqs[column]
            if ack_seq is None or latest_approval is None or ack_seq < latest_approval:
                continue
            covered.append(column)
        if covered:
            out.append(
                UnevaluatedAcknowledgement(
                    guard=ack.guard,
                    reason=ack.reason,
                    actor=ack.actor,
                    run_id=ack.run_id,
                    adapter=ack.adapter,
                    table=ack.table,
                    columns=covered,
                    recorded_at=ack.recorded_at,
                    max_decision_seq=ack_seq,
                )
            )
    return out


@dataclass(frozen=True)
class _ChecklistResolved:
    """Resolved inputs for the checklist: config, store and record."""

    cfg: DataPruneConfig
    store_path: str
    rec: RunRecord
    raw: dict[str, Any]
    config_label: str | None = None


def _resolve_checklist(
    *,
    store_path: str | None,
    config_path: str | None,
    table: str | None,
    run_id: str | None,
    open_services: ServicesFactory,
) -> _ChecklistResolved:
    """Resolve the checklist's config, store and record.

    Exits non-zero when no store resolves or the record cannot load.
    """
    cfg, config_source = load_config_auto(config_path)
    resolved_store, store_source = resolve_store(
        store_path, config=cfg, config_source=config_source, default=None
    )
    if resolved_store is None:
        raise click.UsageError(
            "checklist needs a store: pass --store, set DATAPRUNE_STORE, "
            "or set store.path in the config"
        )
    selection = open_run_services(
        resolved_store,
        open_services=open_services,
        busy_timeout_seconds=cfg.store.busy_timeout_seconds,
    )
    try:
        rec, raw, _selected_seq = select_store_run(
            selection.runs,
            table=table,
            run_id=run_id,
            require_latest=False,
            store_path=resolved_store,
            cfg=cfg,
            config_label=config_path or config_source,
        )
    except StoreBusyError:
        exit_store_busy(read_only=True)
    except StoreReadOnlyError:
        exit_store_read_only(resolved_store)
    except AmbiguousTableError as exc:
        exit_usage(escape_comment_text(str(exc)))
    except RunSelectionError as e:
        # A selection the caller must fix, not a corrupt record: the
        # message is the refusal and names its own remedy.
        exit_message(str(e), stderr=True)
    except Exception as e:  # noqa: BLE001 - the selection reads an untrusted stored record
        # A malformed row, or a store failure mid-selection, refuses
        # with one line, never a traceback.
        exit_message(
            f"The stored scan record in {display_path(resolved_store)} could not be "
            f"loaded: {e}. Re-run the scan.",
            stderr=True,
        )
    finally:
        selection.close()
    if resolved_store is not None and store_source != "flag":
        # Stdout is the checklist payload: the source line goes to stderr.
        stderr_status(f"Store: {display_path(resolved_store)} ({store_source})")
    return _ChecklistResolved(
        cfg=cfg,
        store_path=resolved_store,
        rec=rec,
        raw=raw,
        config_label=config_path or config_source,
    )


def _render_checklist(
    ctx: EmitContext,
    *,
    rec: RunRecord,
    raw: dict[str, Any],
    store_path: str,
    acknowledgement: UnevaluatedAcknowledgement | None,
    acknowledgements: list[UnevaluatedAcknowledgement] | None,
    force_guidance_allowed: bool,
    run_id: str | None,
    store_latest_run_id: str | None,
    store_newer: list[str],
    reset_line: str | None,
) -> None:
    """Render the checklist: refusal or instructions, banner, print.

    Closes the services. Exits 1 on a refusal.
    """
    services = ctx.services
    try:
        refusal = refusal_explanation(
            ctx.emit_rec,
            raw,
            ctx.approved,
            fmt="markdown",
            keep_verdict_columns=ctx.keep,
            column_states=ctx.states,
            store_path=store_path,
            scheduled_verdict_columns=ctx.scheduled,
            acknowledgement=acknowledgement,
            force_guidance_allowed=force_guidance_allowed,
            rejected_columns=ctx.rejected,
            approved_keep_columns=ctx.approved_keep,
        )
        if is_withheld_only(ctx.kept_on_request, ctx.emit_rec, refusal):
            refusal = f"{len(ctx.kept_on_request)} withheld by live holds"
            output = withheld_only_output("markdown", ctx.kept_on_request)
        else:
            try:
                output = emit_record(
                    ctx.emit_rec,
                    raw,
                    fmt="markdown",
                    approved_columns=ctx.approved,
                    keep_verdict_columns=ctx.keep,
                    column_states=ctx.states,
                    store_path=store_path,
                    already_emitted=ctx.emitted_info,
                    scheduled_verdict_columns=ctx.scheduled,
                    acknowledgement=acknowledgement,
                    acknowledgements=acknowledgements,
                    force_guidance_allowed=force_guidance_allowed,
                    rejected_columns=ctx.rejected,
                    approved_keep_columns=ctx.approved_keep,
                )
            except Exception as e:
                exit_message(f"Failed to render checklist: {e}", stderr=True)
    finally:
        if services is not None:
            services.close()
    banner = ""
    if run_id is not None:
        latest = store_latest_run_id
        if latest is not None and rec.run_id != latest:
            banner = (
                f"> This run is superseded: {escape_markdown_text(rec.run_id)} "
                f"is not the latest run for table {escape_markdown_text(rec.table)}; "
                f"the latest run is {escape_markdown_text(latest)}.\n\n"
            )
        if store_newer:
            banner += (
                "> This record is superseded by run "
                f"{escape_markdown_text(', '.join(store_newer))} in the store; "
                f"this checklist is read-only and reflects run "
                f"{escape_markdown_text(rec.run_id)}.\n\n"
            )
    if reset_line is not None:
        banner += f"> {escape_markdown_text(reset_line)}\n\n"

    # Blockquotes (banner, kept-on-request lines) go below the title, never above
    # it: a redirected .md file must start with the title. The payload
    # is byte-exact apart from that reordering: the title line, then
    # banner and kept-on-request lines, then the rest.
    inserts = ""
    if banner:
        inserts += banner
    stored_notes = rec.warnings.get("recorded_adapter_keys", "")
    inserts += "".join(
        f"> {escape_markdown_text(note)}\n"
        for note in recorded_adapter_notes()
        if note.split(": recorded for adapter", 1)[0] + ":" not in stored_notes
    )
    # A note the scan already recorded prints once, in its Warnings.
    stored_undeclared = rec.warnings.get("undeclared_spelling_keys", "")
    inserts += "".join(
        f"> {escape_markdown_text(note)}\n"
        for note in undeclared_spelling_notes()
        if note.split(" does not hold ", 1)[0] + " does not hold " not in stored_undeclared
    )
    inserts += "".join(
        line + "\n" for line in kept_on_request_lines("markdown", ctx.kept_on_request)
    )
    if inserts and "\n" in output:
        title, rest = output.split("\n", 1)
        click.echo(title + "\n" + inserts + rest, nl=False, color=True)
    else:
        if inserts:
            click.echo(inserts, nl=False, color=True)
        click.echo(output, nl=False, color=True)
    if refusal is not None:
        sys.exit(1)


def _latest_run_id_for_banner(
    *,
    run_id: str | None,
    services: Services | None,
    rec: RunRecord,
) -> str | None:
    """Latest run id for the superseded banner, or None when unavailable."""
    if run_id is None or services is None:
        return None
    try:
        latest_rows = services.runs.list_runs(table=rec.table, limit=1)
    except StoredRunError:
        # A corrupt later run row hides the banner, not the checklist.
        return None
    return latest_rows[0].record.run_id if latest_rows else None


def _store_newer_or_refuse_stale(
    *,
    run_id: str | None,
    recommendations: RecommendationService | None,
    rec: RunRecord,
    approved: Collection[str] | None,
) -> list[str]:
    """Newer run ids for an explicit run, else refuse a superseded record."""
    # Same column set as the currency check below: with nothing
    # approved, the superseded banner must still be computed over
    # the record's own candidates, or an explicitly requested
    # older run renders as a normal checklist with no banner.
    candidates = approved or list(rec.prunable) + list(rec.needs_review)
    if run_id is not None:
        # An explicitly requested older run renders read-only with a
        # superseded banner instead of refusing; without --run-id a
        # superseded record still refuses. Emit always refuses.
        return newer_store_run_ids(recommendations, rec, candidates)
    # With nothing approved, the currency check must still run —
    # over the record's own candidates, not the empty approval
    # list. Otherwise a superseded record renders as a normal
    # checklist: the check would see no approved columns and
    # conclude nothing is newer. An explicit --run-id keeps its
    # banner rendering (above), as designed.
    refuse_stale_record(recommendations, rec, candidates)
    return []


def _checklist_acknowledgement(
    *,
    recommendations: RecommendationService | None,
    emit_rec: RunRecord,
    approved: Collection[str] | None,
) -> tuple[UnevaluatedAcknowledgement | None, list[UnevaluatedAcknowledgement] | None]:
    """Acknowledgement covering every approved column, else no waiver."""
    # Read-only lookup: an acknowledged record shows the acknowledgements
    # instead of the blocked line. Nothing is recorded or changed here.
    # The waiver is per-column, unioned across every stored acknowledgement
    # for this run: any approved column no acknowledgement covers keeps the
    # blocked line, exactly as without one — otherwise the checklist would
    # present an unacknowledged column as cleared.
    try:
        stored_acks = (
            _stored_acknowledgements_for_record(recommendations, emit_rec)
            if recommendations is not None
            else []
        )
    except StoreUnavailableError as e:
        detail = BUSY_READ_MESSAGE if isinstance(e, StoreBusyError) else str(e)
        _exit_emit_refusal(recommendations_read_refusal(detail))
    if stored_acks and approved is not None:
        covered = set().union(*(set(a.columns) for a in stored_acks))
        candidates = set(emit_rec.prunable) | set(emit_rec.needs_review)
        if not any(c in candidates and c not in covered for c in approved):
            return stored_acks[-1], stored_acks
    return None, None


def show_checklist(
    *,
    store_path: str | None,
    config_path: str | None,
    table: str | None,
    run_id: str | None,
    open_services: ServicesFactory,
) -> None:
    """Print the removal review checklist for a stored scan.

    Read-only: never records anything or changes state. Exits
    non-zero on a refusal.

    Args:
        store_path: Store file, or None to resolve it.
        config_path: Config file, or None to auto-load it.
        table: Table to show, or None for the store's only table.
        run_id: Run to show, or None for the latest run.
        open_services: Factory opening the services bundle.
    """
    resolved = _resolve_checklist(
        store_path=store_path,
        config_path=config_path,
        table=table,
        run_id=run_id,
        open_services=open_services,
    )
    cfg = resolved.cfg
    store_path = resolved.store_path
    rec = resolved.rec
    raw = resolved.raw
    ctx = load_emit_context(
        rec,
        store_path,
        read_only=True,
        cfg=cfg,
        open_services=open_services,
        config_label=resolved.config_label,
    )
    services = ctx.services
    try:
        recommendations = services.recommendations if services is not None else None
        refuse_unfinished_or_unreadable_run(
            services.runs if services is not None else None,
            rec,
            allow_superseded=run_id is not None,
        )
        # The banner below runs after the store closes, so capture the
        # store's latest run id for the table while it is still open.
        store_latest_run_id = _latest_run_id_for_banner(run_id=run_id, services=services, rec=rec)
        store_newer = _store_newer_or_refuse_stale(
            run_id=run_id,
            recommendations=recommendations,
            rec=rec,
            approved=ctx.approved,
        )
        # The same place check emit uses: a cross-place approval must never
        # render as ready to emit, even for an explicitly requested older run.
        refuse_place_mismatch(recommendations, rec, ctx.approved)
        force_guidance_allowed = is_force_guidance_allowed(recommendations, rec, ctx.keep or [])
        # Computed while the store is still open (it closes before the banner prints).
        reset_line = schema_reset_line(
            schema_reset_columns_from_history(recommendations, rec.adapter, rec.table)
        )
        checklist_acknowledgement, checklist_acknowledgements = _checklist_acknowledgement(
            recommendations=recommendations,
            emit_rec=ctx.emit_rec,
            approved=ctx.approved,
        )
        _render_checklist(
            ctx,
            rec=rec,
            raw=raw,
            store_path=store_path,
            acknowledgement=checklist_acknowledgement,
            acknowledgements=checklist_acknowledgements,
            force_guidance_allowed=force_guidance_allowed,
            run_id=run_id,
            store_latest_run_id=store_latest_run_id,
            store_newer=store_newer,
            reset_line=reset_line,
        )
    except DecisionTargetReadError as exc:
        # A listing failure in the post-load reads (stale/place/
        # force-guidance/schema-reset): one escaped line naming
        # the table and the failure, exit 1, nothing recorded.
        # The finally below closes the services exactly once.
        _exit_emit_refusal(store_read_refusal(table=exc.table, exc=exc.wrapped))
    except StoreBusyError:
        # Busy keeps the group mapping (the busy read line).
        raise
    except StoreReadOnlyError:
        # Read-only keeps the group mapping (the read-only line).
        raise
    except StoreUnavailableError as e:
        # A plain unavailable store in the post-load reads: the
        # load path's recommendations-read line, exit 1,
        # nothing recorded.
        _exit_emit_refusal(recommendations_read_refusal(str(e)))
    finally:
        # A refusal above exits before the render closes the store;
        # closing twice is safe: the render closes it first.
        if services is not None:
            services.close()


@click.command(name="checklist", context_settings=HELP_CONTEXT_SETTINGS)
@store_option(
    help="SQLite store: lists PRUNE columns gated on approval plus approved REVIEW columns; resolved by flag, DATAPRUNE_STORE, or store.path in the config"
)
@config_option
@table_filter_option(
    help="Table to show; required when the store holds more than one table (default: latest record for the only table)"
)
@run_id_option("Run to show; default: latest run for the table")
@pass_command_context
def checklist(
    command_ctx: CommandContext,
    store_path: str | None,
    config_path: str | None,
    table: str | None,
    run_id: str | None,
):
    """Print the removal review checklist for a stored scan.

    Read-only: it never records anything or changes state. It prints
    the review checklist for the record emit would act on; emit
    itself prints DDL or a cleanup list, not the checklist. EMITTED
    means removal instructions were produced, not that anything was
    deleted; DataPrune never deletes.
    """
    return show_checklist(
        store_path=store_path,
        config_path=config_path,
        table=table,
        run_id=run_id,
        open_services=command_ctx.open_services,
    )

    # A DatabaseError (refused store, corrupt data) is a refusal, not
    # a fallback: it propagates so the caller refuses first, with no
    # "running a fresh scan" note.

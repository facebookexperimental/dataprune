# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Markdown renderer: removal checklists and refusal pages."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from dataprune.core.emit.gating import (
    _apply_approval,
    _command_spans,
    _emit_refusal,
    _funnel_lines,
    _keep_state_groups,
    _should_refuse,
    _synthetic_markdown_lines,
    acknowledgement_covers,
    not_applicable_warning,
)
from dataprune.core.emit.withheld import (
    _WITHHELD_PREVIEW,
    _grouped_scheduled,
    _partition_blocked,
    _split_emitted,
)
from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.core.runs import RunRecord
from dataprune.core.text import (
    code_span,
    escape_markdown_text,
    has_refuse_chars,
    needs_reveal,
    placeholder_exact_note,
    reveal_text,
)
from dataprune.core.text import neutralize_coding_cookie as _neutralize_coding_cookie


def _withheld_pending_lines(pending: Collection[str]) -> list[str]:
    """Withheld-pending-approval section."""
    lines = [
        "",
        "## Withheld Pending Approval",
        "",
        "These columns were prunable but have no APPROVED recommendation and are withheld:",
        "",
    ]
    for c in pending:
        lines.append(f"- {code_span(c)}")
    return lines


def _withheld_rejected_lines(
    rejected: Collection[str],
    rejected_columns: Mapping[str, str | None] | None,
) -> list[str]:
    """Withheld-rejected section."""
    lines = [
        "",
        "## Rejected",
        "",
        "These columns were explicitly rejected and are withheld until "
        "the rejection expires (or permanently):",
        "",
    ]
    for c in rejected:
        expiry = (rejected_columns or {}).get(c)
        suffix = f" (until {escape_markdown_text(expiry)})" if expiry else " (permanent)"
        lines.append(f"- {code_span(c)}{suffix}")
    return lines


def _withheld_review_lines(review: Collection[str]) -> list[str]:
    """Withheld-needs-review section."""
    lines = [
        "",
        "## Withheld: Needs Review",
        "",
        "These columns need review — they are not prunable — and have "
        "no APPROVED recommendation, so they are withheld:",
        "",
    ]
    for c in review:
        lines.append(f"- {code_span(c)}")
    return lines


def _withheld_keep_lines(
    keep: list[str],
    table: str,
    column_states: dict[str, str] | None,
    store_path: str | None,
    force_guidance_allowed: bool,
) -> list[str]:
    """Withheld-latest-verdict-KEEP section."""
    reopen_first, direct, unknown = _keep_state_groups(keep, column_states)
    _, force_cmd, reopen_cmd = _command_spans(table, store_path)
    lines = [
        "",
        "## Withheld: Latest Verdict KEEP",
        "",
        "These columns were withheld because the latest scan verdict is KEEP:",
        "",
    ]
    for c in keep:
        lines.append(f"- {code_span(c)}")
    lines.append("")
    if not force_guidance_allowed and (direct or reopen_first or unknown):
        stale = sorted(set(direct) | set(reopen_first) | set(unknown))
        lines.append(
            "These columns have a KEEP verdict from a newer scan than this "
            "record: rescan and re-approve instead of forcing an override "
            "on this stale record."
        )
        for c in stale:
            lines.append(f"- {code_span(c)}")
        lines.append("")
    else:
        if direct:
            lines.append(
                f"PROPOSED or REJECTED columns override the KEEP verdict with {force_cmd}:"
            )
            for c in direct:
                lines.append(f"- {code_span(c)}")
            lines.append("")
        if reopen_first:
            lines.append(
                "APPROVED or EMITTED columns run "
                f"{reopen_cmd} first, then {force_cmd} "
                "to override the KEEP verdict:"
            )
            for c in reopen_first:
                lines.append(f"- {code_span(c)}")
            lines.append("")
        if unknown:
            lines.append(
                f"Override the KEEP verdict with {force_cmd} (after {reopen_cmd} "
                "if the column is APPROVED or EMITTED):"
            )
            for c in unknown:
                lines.append(f"- {code_span(c)}")
            lines.append("")
        if needs_reveal(table):
            # The force/reopen spans above carry a <TABLE> placeholder:
            # name the exact table here, once.
            lines.append(placeholder_exact_note("Table", table))
            lines.append("")
    return lines


def _withheld_scheduled_lines(scheduled: Collection[str]) -> list[str]:
    """Withheld-already-scheduled section."""
    lines = [
        "",
        "## Withheld: Already Scheduled",
        "",
        "These columns were withheld because the latest scan verdict is "
        "ALREADY_SCHEDULED (already scheduled for removal). No approval "
        "can emit them; a rescan after the list entry goes away "
        "re-enables emission:",
        "",
    ]
    for c in scheduled:
        lines.append(f"- {code_span(c)}")
    lines.append("")
    return lines


def _withheld_approved_keep_lines(
    approved_keep_columns: Collection[str] | None,
) -> list[str]:
    """Approved-but-KEEP-in-latest-scan section."""
    approved_keep = sorted(approved_keep_columns or ())
    if not approved_keep:
        return []
    lines = [
        "",
        "## Approved but KEEP in Latest Scan",
        "",
        "These columns have an APPROVED recommendation but the latest "
        "scan verdict is KEEP, so they are not emitted:",
        "",
    ]
    for c in approved_keep:
        lines.append(f"- {code_span(c)}")
    lines.append("")
    return lines


def _withheld_markdown_sections(
    rec: RunRecord,
    blocked: Collection[str],
    keep_verdict_columns: Collection[str] | None = None,
    scheduled_verdict_columns: Collection[str] | None = None,
    rejected_columns: Mapping[str, str | None] | None = None,
    column_states: dict[str, str] | None = None,
    store_path: str | None = None,
    force_guidance_allowed: bool = True,
    approved_keep_columns: Collection[str] | None = None,
) -> list[str]:
    """Markdown withheld sections for blocked columns, by reason."""
    lines: list[str] = []
    pending, rejected, review, keep, scheduled = _partition_blocked(
        blocked,
        keep_verdict_columns,
        scheduled_verdict_columns,
        rejected_columns,
        rec.needs_review,
    )
    if pending:
        lines.extend(_withheld_pending_lines(pending))
    if rejected:
        lines.extend(_withheld_rejected_lines(rejected, rejected_columns))
    if review:
        lines.extend(_withheld_review_lines(review))
    if keep:
        lines.extend(
            _withheld_keep_lines(keep, rec.table, column_states, store_path, force_guidance_allowed)
        )
    if scheduled:
        lines.extend(_withheld_scheduled_lines(scheduled))
    lines.extend(_withheld_approved_keep_lines(approved_keep_columns))
    return lines


def _scheduled_markdown_lines(rec: RunRecord) -> list[str]:
    """Checklist section for record-scheduled columns, grouped by source."""
    groups = _grouped_scheduled(rec)
    if not groups:
        return []
    lines = [
        "",
        "## Already Scheduled for Removal",
        "",
        "These columns are already scheduled for removal and are never emitted:",
        "",
    ]
    for source, names in groups:
        shown = names[:_WITHHELD_PREVIEW]
        cols = ", ".join(code_span(c) for c in shown)
        if len(names) > _WITHHELD_PREVIEW:
            rest = len(names) - _WITHHELD_PREVIEW
            if source is None:
                pointer = "(full list in the run record)"
            else:
                pointer = f"(full list: {escape_markdown_text(source)})"
            cols = (
                f"{len(names)} column(s); first {_WITHHELD_PREVIEW}: {cols}; {rest} more {pointer}"
            )
        if source is None:
            lines.append(f"- already scheduled: {cols}")
        else:
            lines.append(f"- already scheduled by {escape_markdown_text(source)}: {cols}")
    return lines


def _blocked_markdown(rec: RunRecord, explanation: str) -> str:
    """The "Removal Blocked" page: a refusal renders as a block, never a checklist."""
    banner = "".join(line + "\n" for line in _synthetic_markdown_lines(rec))
    return (
        f"# Removal Blocked — {escape_markdown_text(rec.table)}\n\n"
        f"{banner}"
        f"**Run ID:** {escape_markdown_text(rec.run_id)}\n"
        f"**Table:** {escape_markdown_text(rec.table)}\n"
        f"**Halted:** {rec.halted}\n"
        f"**Not evaluated:** {', '.join(escape_markdown_text(g) for g in rec.not_evaluated) if rec.not_evaluated else 'none'}\n"
        f"**Not applicable:** {', '.join(escape_markdown_text(g) for g in rec.not_applicable) if rec.not_applicable else 'none'}\n\n"
        f"## Why no removal instructions were emitted\n\n"
        f"{escape_markdown_text(explanation)}\n"
    )


def _markdown_empty_checklist(
    rec: RunRecord,
    approved_columns: Collection[str] | None,
) -> str:
    """Checklist for a record with no approved and no blocked columns."""
    if rec.needs_review:
        if approved_columns is None:
            checked = "approvals were not checked; pass --store to check them"
        else:
            checked = "none was approved"
        body = (
            f"{len(rec.needs_review)} column(s) need review and {checked}, "
            "so this record is not clean. Nothing was emitted."
        )
    else:
        body = "No prunable columns in this clean record. Nothing to remove."
    lines = [
        f"# Removal Checklist — {escape_markdown_text(rec.table)}",
        "",
        *_synthetic_markdown_lines(rec),
        f"**Run ID:** {escape_markdown_text(rec.run_id)}",
        f"**Recorded at:** {escape_markdown_text(rec.recorded_at)}",
        f"**Table:** {escape_markdown_text(rec.table)}",
        "",
        f"{body}",
    ]
    lines.extend(_scheduled_markdown_lines(rec))
    return "\n".join(lines) + "\n"


def _markdown_ack_lines(
    rec: RunRecord,
    acknowledgement: UnevaluatedAcknowledgement | None,
    acknowledgements: Collection[UnevaluatedAcknowledgement] | None,
) -> list[str]:
    """Rendered acknowledgement lines, plus a trailing blank when any."""
    # One line per acknowledgement: several emits for one run can each
    # acknowledge different columns. Without an explicit list, the single
    # acknowledgement (the emit-time path) renders its one line.
    ack_lines = (
        list(acknowledgements)
        if acknowledgements is not None
        else ([acknowledgement] if acknowledgement is not None else [])
    )
    rendered_acks: list[str] = []
    for ack in ack_lines:
        if not acknowledgement_covers(rec, ack) or not ack.columns:
            continue
        reason = escape_markdown_text(_neutralize_coding_cookie(ack.reason))
        actor = escape_markdown_text(_neutralize_coding_cookie(ack.actor or "unknown"))
        date = (ack.recorded_at or "")[:10] or "unknown"
        cols_text = ", ".join(escape_markdown_text(c) for c in sorted(ack.columns))
        rendered_acks.append(
            f"lineage NOT EVALUATED — acknowledged for {cols_text} by {actor} on {date}: {reason}"
        )
    if rendered_acks:
        return rendered_acks + [""]
    return []


def _cannot_emit_lines(refused: Collection[str]) -> list[str]:
    """Approved columns DDL cannot emit: shown revealed, never as droppable."""
    lines = [
        "",
        "## Cannot Be Emitted",
        "",
        "These approved columns cannot be emitted as DDL: their names "
        "contain terminal-active characters. Rename the column, or drop "
        "it by hand and rescan. The names below are shown revealed, so "
        "what is shown cannot silently differ from the stored name:",
        "",
    ]
    for c in refused:
        lines.append(f"- {code_span(reveal_text(c))}")
    return lines


def _markdown_emitted_lines(
    skipped: Collection[str],
    already_emitted: dict[str, tuple[str, str]] | None,
) -> list[str]:
    """Already-emitted section."""
    if not skipped:
        return []
    lines = [
        "",
        "## Already Emitted",
        "",
        "These columns were already emitted and print no new instructions:",
        "",
    ]
    for c in sorted(skipped):
        line = f"- {code_span(c)}"
        info = (already_emitted or {}).get(c)
        if info is not None:
            date, actor = info
            line += f" (emitted {escape_markdown_text(date)} UTC by {escape_markdown_text(actor)})"
        lines.append(line)
    return lines


def _markdown_lineage_item(
    rec: RunRecord,
    acknowledgement: UnevaluatedAcknowledgement | None,
    acknowledgements: Collection[UnevaluatedAcknowledgement] | None,
) -> str:
    """Checklist-before-DROP lineage item for the record."""
    if "lineage" in rec.not_applicable:
        return (
            "- [ ] Lineage was NOT APPLICABLE to this run — confirm no downstream "
            "consumers another way before DROP"
        )
    if "lineage" in rec.not_evaluated:
        # Acknowledged, not evaluated: never claim the guard ran.
        ack_covers = acknowledgement_covers(rec, acknowledgement) or any(
            acknowledgement_covers(rec, other) for other in (acknowledgements or [])
        )
        if ack_covers:
            return (
                "- [ ] Lineage was NOT EVALUATED (acknowledged) — confirm no "
                "downstream consumers another way before DROP"
            )
        return (
            "- [ ] Lineage was NOT EVALUATED — confirm no downstream "
            "consumers another way before DROP"
        )
    return "- [ ] Verified column has no downstream consumers — lineage guard was evaluated in this record"


def _markdown_tail_lines(rec: RunRecord, lineage_item: str) -> list[str]:
    """Checklist-before-DROP, funnel, and warnings sections."""
    lines = [
        "",
        "## Checklist Before DROP",
        "",
        lineage_item,
        "- [ ] Confirmed with column owner",
        "- [ ] Checked no keep-alive hold protects it",
        "- [ ] Confirmed not already in cleanup config",
        "",
        "## Guard Evidence (from funnel)",
        "",
        "Funnel:",
        "",
        *_funnel_lines(rec.funnel),
        "",
    ]
    if rec.warnings:
        lines.append("## Warnings")
        lines.append("")
        for k, v in rec.warnings.items():
            lines.append(f"- **{escape_markdown_text(str(k))}**: {escape_markdown_text(str(v))}")
        lines.append("")
    return lines


def emit_markdown(
    rec: RunRecord,
    raw: dict[str, Any],
    *,
    approved_columns: Collection[str] | None,
    keep_verdict_columns: Collection[str] | None = None,
    column_states: dict[str, str] | None = None,
    store_path: str | None = None,
    already_emitted: dict[str, tuple[str, str]] | None = None,
    scheduled_verdict_columns: Collection[str] | None = None,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
    acknowledgements: Collection[UnevaluatedAcknowledgement] | None = None,
    force_guidance_allowed: bool = True,
    rejected_columns: Mapping[str, str | None] | None = None,
    approved_keep_columns: Collection[str] | None = None,
) -> str:
    """Emit the removal checklist for a record, as markdown.

    Approval-blocked records render the review checklist, never a
    refusal; only evidence, adapter, and unregistered-adapter refusals
    render the "Removal Blocked" page. Passing
    ``approved_columns=None`` blocks everything; the CLI
    never passes None.

    Args:
        rec: Run record the output is emitted from.
        raw: Stored record dict, unused by the markdown renderer.
        approved_columns: Approved columns; required keyword. None blocks everything.
        keep_verdict_columns: Columns whose latest scan verdict is KEEP.
        column_states: Recommendation state per column, for KEEP guidance.
        store_path: Store path rendered in approval hint commands.
        already_emitted: Columns already emitted, keyed to (date, actor).
        scheduled_verdict_columns: Columns whose latest verdict is ALREADY_SCHEDULED.
        acknowledgement: Unevaluated-lineage acknowledgement waiving the lineage gate.
        acknowledgements: Acknowledgements to render, defaulting to the single acknowledgement.
        force_guidance_allowed: False when the record is older than the store KEEP verdict.
        rejected_columns: Rejected columns keyed to their rejection expiry.
        approved_keep_columns: Approved columns the latest scan kept.

    Returns:
        Markdown checklist text, or the "Removal Blocked" page when emit refuses.
    """
    refuse, explanation = _should_refuse(rec, acknowledgement)
    if refuse:
        return _blocked_markdown(rec, explanation)
    md_refusal = _emit_refusal(rec, "markdown", {})
    if md_refusal is not None:
        return _blocked_markdown(rec, md_refusal)
    approved, blocked = _apply_approval(rec, approved_columns)
    # No blocked branch: approval-blocked renders the review checklist
    # below (candidates, evidence, withheld reasons), exit 0. Only real
    # safety refusals — evidence, adapter, unregistered adapter, handled
    # above — render "Removal Blocked". The synthetic-data banner
    # stays in the checklist rendering below and in _blocked_markdown.

    if not approved and not blocked:
        return _markdown_empty_checklist(rec, approved_columns)

    cols = sorted(approved)
    todo, skipped = _split_emitted(cols, already_emitted, include_emitted=False)
    refused = [c for c in todo if has_refuse_chars(c)]
    todo = [c for c in todo if c not in refused]
    if skipped or refused:
        notes = []
        if skipped:
            notes.append(f"{len(skipped)} already emitted")
        if refused:
            notes.append(f"{len(refused)} cannot be emitted")
        approved_line = f"**Approved columns:** {len(todo)} ({'; '.join(notes)})"
    else:
        approved_line = f"**Approved columns:** {len(cols)}"
    lines = [
        f"# Removal Review Checklist — {escape_markdown_text(rec.table)}",
        "",
        *_synthetic_markdown_lines(rec),
        f"**Run ID:** {escape_markdown_text(rec.run_id)}",
        f"**Recorded at:** {escape_markdown_text(rec.recorded_at)}",
        f"**Table:** {escape_markdown_text(rec.table)}",
        f"**Adapter:** {escape_markdown_text(rec.adapter)}",
        f"**Prunable columns:** {len(rec.prunable)}",
        approved_line,
        f"**Not applicable:** {', '.join(escape_markdown_text(g) for g in rec.not_applicable) if rec.not_applicable else 'none'}",
        "",
        "DataPrune never deletes — it emits instructions a human executes.",
        "",
    ]
    lines.extend(_markdown_ack_lines(rec, acknowledgement, acknowledgements))
    na_warning = not_applicable_warning(rec)
    if na_warning:
        lines += [f"> {escape_markdown_text(na_warning)}", ""]
    lines += [
        "## Columns to Review",
        "",
    ]
    if todo:
        for c in todo:
            lines.append(f"- [ ] {code_span(c)}")
    else:
        lines.append("- None")

    if refused:
        lines.extend(_cannot_emit_lines(refused))

    lines.extend(_markdown_emitted_lines(skipped, already_emitted))

    lines.extend(
        _withheld_markdown_sections(
            rec,
            blocked,
            keep_verdict_columns,
            scheduled_verdict_columns,
            rejected_columns,
            column_states,
            store_path,
            force_guidance_allowed,
            approved_keep_columns,
        )
    )

    lines.extend(_scheduled_markdown_lines(rec))

    lines.extend(
        _markdown_tail_lines(rec, _markdown_lineage_item(rec, acknowledgement, acknowledgements))
    )

    return "\n".join(lines)

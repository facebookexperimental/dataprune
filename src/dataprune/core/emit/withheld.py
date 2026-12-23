# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Withheld and scheduled-column helpers shared by the emit renderers."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from dataprune.core.runs import RunRecord
from dataprune.core.text import (
    comment_line,
    escape_comment_text,
    needs_reveal,
    placeholder_exact_note,
    reveal_text,
    shell_command,
    substitute_placeholders,
)

_WITHHELD_PREVIEW = 10


def _full_list_pointer(table: str) -> str:
    """Pointer to the full withheld list: checklist for this table."""
    command = shell_command(
        substitute_placeholders(["dataprune", "checklist", "--store", "<store>", "--table", table])
    )
    pointer = f"(full list: `{command}`)"
    if needs_reveal(table):
        pointer += f" {placeholder_exact_note('Table', table)}"
    return pointer


def _withheld_summary(blocked: Collection[str], table: str) -> str:
    """Truncated withheld-column list, with a pointer to the full list."""
    ordered = [escape_comment_text(name) for name in sorted(blocked)]
    if len(ordered) <= _WITHHELD_PREVIEW:
        return ", ".join(ordered)
    rest = len(ordered) - _WITHHELD_PREVIEW
    return (
        f"{len(ordered)} column(s); first {_WITHHELD_PREVIEW}: "
        f"{', '.join(ordered[:_WITHHELD_PREVIEW])}; {rest} more {_full_list_pointer(table)}"
    )


def _grouped_scheduled(rec: RunRecord) -> list[tuple[str | None, list[str]]]:
    """Record-scheduled columns grouped by source, sorted for output."""
    scheduled = list(getattr(rec, "already_scheduled", []) or [])
    if not scheduled:
        return []
    raw_sources = getattr(rec, "already_scheduled_sources", {}) or {}
    sources = raw_sources if isinstance(raw_sources, dict) else {}
    by_source: dict[str | None, list[str]] = {}
    for name in scheduled:
        source = sources.get(name)
        key = source if isinstance(source, str) and source.strip() else None
        by_source.setdefault(key, []).append(name)
    return [
        (source, sorted(by_source[source]))
        for source in sorted(by_source, key=lambda s: (s is None, s or ""))
    ]


def _split_emitted(
    approved: list[str],
    already_emitted: dict[str, tuple[str, str]] | None,
    include_emitted: bool,
) -> tuple[list[str], list[str]]:
    """Approved columns split into (new, skipped): skipped reprint only flagged."""
    if include_emitted or not already_emitted:
        return list(approved), []
    skipped = [c for c in approved if c in already_emitted]
    return [c for c in approved if c not in already_emitted], skipped


def _emitted_comment_texts(
    skipped: list[str],
    already_emitted: dict[str, tuple[str, str]] | None,
    *,
    table: str,
) -> list[str]:
    """One comment text per (date, actor) group of skipped columns.

    Column names use their revealed form: the caller routes the whole
    line through the shared comment writer, which escapes controls
    exactly once but leaves hidden characters raw.
    """
    if not skipped or not already_emitted:
        return []
    groups: dict[tuple[str, str], list[str]] = {}
    for col in skipped:
        groups.setdefault(already_emitted[col], []).append(col)
    texts = []
    for date, actor in sorted(groups, reverse=True)[:_WITHHELD_PREVIEW]:
        cols = sorted(groups[(date, actor)])
        shown = [reveal_text(c) for c in cols]
        if len(cols) <= _WITHHELD_PREVIEW:
            listed = ", ".join(shown)
        else:
            rest = len(cols) - _WITHHELD_PREVIEW
            listed = (
                f"{len(cols)} column(s); first {_WITHHELD_PREVIEW}: "
                f"{', '.join(shown[:_WITHHELD_PREVIEW])}; {rest} more {_full_list_pointer(table)}"
            )
        texts.append(
            f"Already emitted ({date} UTC by {actor}): {listed} — pass --include-emitted to reprint"
        )
    overflow = len(groups) - _WITHHELD_PREVIEW
    if overflow > 0:
        texts.append(
            f"Already emitted: {overflow} more (date, actor) groups {_full_list_pointer(table)}"
        )
    return texts


def _partition_blocked(
    blocked: Collection[str],
    keep_verdict_columns: Collection[str] | None = None,
    scheduled_verdict_columns: Collection[str] | None = None,
    rejected_columns: Mapping[str, str | None] | None = None,
    needs_review_columns: Collection[str] | None = None,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    """Split blocked columns into (pending, rejected, review, keep, scheduled).

    Membership only: a column lands in exactly one bucket, in the order
    keep, scheduled, rejected, review, pending. Rejected columns were
    explicitly declined (not merely unapproved), and review columns
    are not prunable, so neither may read as "pending approval" for a
    prunable column.
    """
    keep_set = set(keep_verdict_columns or ())
    scheduled_set = set(scheduled_verdict_columns or ())
    rejected_set = set(rejected_columns or ())
    review_set = set(needs_review_columns or ())
    keep = sorted(c for c in blocked if c in keep_set)
    scheduled = sorted(c for c in blocked if c in scheduled_set and c not in keep_set)
    rejected = sorted(
        c for c in blocked if c in rejected_set and c not in keep_set and c not in scheduled_set
    )
    review = sorted(
        c
        for c in blocked
        if c in review_set
        and c not in keep_set
        and c not in scheduled_set
        and c not in rejected_set
    )
    pending = sorted(
        c
        for c in blocked
        if c not in keep_set
        and c not in scheduled_set
        and c not in rejected_set
        and c not in review_set
    )
    return pending, rejected, review, keep, scheduled


def _rejected_parts(
    rejected_columns: Mapping[str, str | None] | None, names: Collection[str], table: str
) -> list[str]:
    """Per-expiry rejected lines: "Rejected (until <date>): <cols>"."""
    by_expiry: dict[str | None, list[str]] = {}
    for name in sorted(names):
        by_expiry.setdefault((rejected_columns or {}).get(name), []).append(name)
    parts = []
    for expiry in sorted(by_expiry, key=lambda e: (e is None, e or "")):
        label = f"until {expiry}" if expiry else "permanent"
        parts.append(f"Rejected ({label}): {_withheld_summary(by_expiry[expiry], table)}")
    return parts


def _approved_keep_line(approved_keep_columns: Collection[str] | None, *, table: str) -> str | None:
    """Line for approved columns the latest scan kept: reported, not emitted."""
    names = sorted(approved_keep_columns or ())
    if not names:
        return None
    return f"Approved but KEEP in the latest scan — not emitted: {_withheld_summary(names, table)}"


def _withheld_line(
    blocked: Collection[str],
    keep_verdict_columns: Collection[str] | None = None,
    scheduled_verdict_columns: Collection[str] | None = None,
    rejected_columns: Mapping[str, str | None] | None = None,
    needs_review_columns: Collection[str] | None = None,
    *,
    table: str,
) -> str:
    """Withheld comment split by reason: pending vs rejected vs review vs KEEP vs scheduled."""
    pending, rejected, review, keep, scheduled = _partition_blocked(
        blocked,
        keep_verdict_columns,
        scheduled_verdict_columns,
        rejected_columns,
        needs_review_columns,
    )
    parts = []
    if pending:
        parts.append(f"Withheld pending approval: {_withheld_summary(pending, table)}")
    parts.extend(_rejected_parts(rejected_columns, rejected, table))
    if review:
        parts.append(f"Withheld, needs review: {_withheld_summary(review, table)}")
    if keep:
        parts.append(f"Withheld, latest scan verdict KEEP: {_withheld_summary(keep, table)}")
    if scheduled:
        parts.append(
            f"Withheld, already scheduled for removal: {_withheld_summary(scheduled, table)}"
        )
    return "; ".join(parts)


def _scheduled_comment_lines(rec: RunRecord, prefix: str) -> list[str]:
    """Comment lines for record-scheduled columns, grouped by source."""
    lines = []
    for source, names in _grouped_scheduled(rec):
        summary = _withheld_summary(names, rec.table)
        if source is None:
            lines.append(comment_line(prefix, f"already scheduled: {summary}"))
        else:
            lines.append(comment_line(prefix, f"already scheduled by {source}: {summary}"))
    return lines


def _nothing_to_emit_line(rec: RunRecord, *, approvals_checked: bool) -> str:
    """Nothing-to-emit line for a clean or review-blocked record."""
    if rec.needs_review:
        if approvals_checked:
            checked = "none was approved"
        else:
            checked = "approvals were not checked; pass --store to check them"
        return (
            f"Nothing to emit for table {escape_comment_text(rec.table)}: "
            f"{len(rec.needs_review)} column(s) need review and {checked}, "
            "so this record is not clean"
        )
    return (
        f"No prunable columns for table {escape_comment_text(rec.table)} "
        "(clean record, nothing to emit)"
    )

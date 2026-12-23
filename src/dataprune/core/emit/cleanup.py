# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list snippet renderer: approved columns as a JSON payload."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any

from dataprune.adapters._accessors import adapter_cleanup_snippet_data
from dataprune.adapters._contract import AdapterContractError
from dataprune.core.emit.ddl import _table_parts_refusal
from dataprune.core.emit.gating import (
    _acknowledgement_header,
    _adapter_header_notes,
    _apply_approval,
    _approval_blocked_explanation,
    _emit_refusal,
    _run_header_line,
    _should_refuse,
    acknowledgement_covers,
    not_applicable_warning,
)
from dataprune.core.emit.plan import EmitPlan, _refused_plan
from dataprune.core.emit.withheld import (
    _approved_keep_line,
    _emitted_comment_texts,
    _nothing_to_emit_line,
    _scheduled_comment_lines,
    _split_emitted,
    _withheld_line,
)
from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.core.runs import RunRecord
from dataprune.core.text import comment_line, escape_comment_text
from dataprune.core.text import neutralize_coding_cookie as _neutralize_coding_cookie


class _CleanupSnippetRefusal(Exception):
    """No snippet for a named cleanup list: refuse, never guess."""


def _cleanup_snippet_data(
    rec: RunRecord,
    columns: Collection[str],
) -> dict[str, Any]:
    """Snippet payload: the adapter hook's, else the flat ``index``.

    A record that names a cleanup list needs the adapter's snippet:
    a flat entry applies to every table the list feeds, so core
    never guesses a shape for it or synthesizes a table-qualified
    payload. The adapter keeps any scan-time facts its shape needs
    in ``adapter_data`` and refuses its own unsafe shapes. A record
    that names no list keeps the flat default. Callers check the
    adapter's refusal first, and turn a malformed hook result
    (``AdapterContractError``) and this refusal into a refusal.

    Raises:
        _CleanupSnippetRefusal: The record names a cleanup list
            and the adapter supplies no snippet.
    """
    hooked = adapter_cleanup_snippet_data(rec.adapter, rec, columns)
    if hooked is not None:
        return hooked
    if rec.cleanup_list_path is not None:
        raise _CleanupSnippetRefusal(
            "Refusing: cleanup-list snippet for table "
            f"'{escape_comment_text(rec.table)}': the record names a cleanup "
            "list, but the adapter supplies no cleanup-list snippet; "
            "use an adapter that supplies one for this list"
        )
    return {"index": sorted(columns)}


# Fixed first two lines of every cleanup-list snippet. The snippet is
# comment lines (each starting with `#`), then one JSON document.
# Line 1 is the encoding cookie, so tools that honor it read the file
# as UTF-8; line 2 declares the format. Lines 1-2 carry no user text
# at all, so a hostile table or path cannot plant an encoding
# declaration there: the table, cleanup path, and nothing-to-emit
# text live on line 3 or later, with their encoding-cookie tokens
# neutralized as defense-in-depth.
_CLEANUP_SNIPPET_FIXED_LINES = (
    "# -*- coding: utf-8 -*-",
    "# DataPrune cleanup-list snippet: comment lines, then one JSON document",
)


def _cleanup_blocked_text(rec: RunRecord, blocked_refusal: str) -> str:
    """Snippet text when blocked columns leave nothing approved."""
    out = blocked_refusal + "\n"
    for line in _scheduled_comment_lines(rec, "#"):
        out += line + "\n"
    return out


def _cleanup_empty_text(
    rec: RunRecord,
    approved_columns: Collection[str] | None,
    approved_keep_columns: Collection[str] | None,
    held_lines: list[str],
    empty_data: dict[str, Any],
) -> str:
    """Snippet text when nothing is approved and nothing is blocked."""
    lines = list(_CLEANUP_SNIPPET_FIXED_LINES)
    lines.append(_run_header_line(rec, "#"))
    lines.append(
        comment_line(
            "#",
            _neutralize_coding_cookie(
                _nothing_to_emit_line(rec, approvals_checked=approved_columns is not None)
            ),
        )
    )
    approved_keep_line = _approved_keep_line(approved_keep_columns, table=rec.table)
    if approved_keep_line is not None:
        lines.append(comment_line("#", _neutralize_coding_cookie(approved_keep_line)))
    lines.extend(held_lines)
    lines.extend(_neutralize_coding_cookie(line) for line in _scheduled_comment_lines(rec, "#"))
    return "\n".join(lines) + "\n" + json.dumps(empty_data, indent=2, sort_keys=False) + "\n"


def _cleanup_header_lines(
    rec: RunRecord,
    header_notes: Collection[str],
) -> list[str]:
    """Snippet header: fixed lines, run header, path, table, adapter notes."""
    # Path the scan was configured with, carried on the record; the
    # literal is the live default when no path is configured.
    header_path = rec.cleanup_list_path or "column_cleanup"
    header_lines = list(_CLEANUP_SNIPPET_FIXED_LINES)
    header_lines.append(_run_header_line(rec, "#"))
    header_lines.append(
        comment_line("#", _neutralize_coding_cookie(f"Cleanup-list snippet for {header_path}"))
    )
    header_lines.append(
        comment_line(
            "#",
            _neutralize_coding_cookie(f"Table: {rec.table}, run: {rec.run_id}"),
        )
    )
    for note in header_notes:
        header_lines.append(comment_line("#", _neutralize_coding_cookie(note)))
    return header_lines


def _cleanup_header_tail_lines(
    rec: RunRecord,
    acknowledgement: UnevaluatedAcknowledgement | None,
    newly: Collection[str],
    skipped: list[str],
    already_emitted: dict[str, tuple[str, str]] | None,
    blocked: Collection[str],
    keep_verdict_columns: Collection[str] | None,
    scheduled_verdict_columns: Collection[str] | None,
    rejected_columns: Mapping[str, str | None] | None,
    approved_keep_columns: Collection[str] | None,
    held_lines: list[str],
) -> list[str]:
    """Snippet header tail: ack, emitted, withheld, kept, warning, held."""
    tail: list[str] = []
    if acknowledgement is not None and acknowledgement_covers(rec, acknowledgement) and newly:
        tail.append(comment_line("#", _acknowledgement_header(acknowledgement, newly)))
    for text in _emitted_comment_texts(skipped, already_emitted, table=rec.table):
        tail.append(comment_line("#", _neutralize_coding_cookie(text)))
    if blocked:
        tail.append(
            comment_line(
                "#",
                _neutralize_coding_cookie(
                    _withheld_line(
                        blocked,
                        keep_verdict_columns,
                        scheduled_verdict_columns,
                        rejected_columns,
                        rec.needs_review,
                        table=rec.table,
                    )
                ),
            )
        )
    approved_keep_line = _approved_keep_line(approved_keep_columns, table=rec.table)
    if approved_keep_line is not None:
        tail.append(comment_line("#", _neutralize_coding_cookie(approved_keep_line)))
    na_warning = not_applicable_warning(rec)
    if na_warning:
        tail.append(comment_line("#", _neutralize_coding_cookie(na_warning)))
    tail.extend(_neutralize_coding_cookie(line) for line in _scheduled_comment_lines(rec, "#"))
    # Held comments sit in the header, before the JSON — never after it,
    # and never on the two fixed leading lines (encoding safety).
    tail.extend(held_lines)
    return tail


def plan_cleanup_list(
    rec: RunRecord,
    raw: dict[str, Any],
    *,
    approved_columns: Collection[str] | None,
    keep_verdict_columns: Collection[str] | None = None,
    column_states: dict[str, str] | None = None,
    store_path: str | None = None,
    already_emitted: dict[str, tuple[str, str]] | None = None,
    include_emitted: bool = False,
    scheduled_verdict_columns: Collection[str] | None = None,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
    force_guidance_allowed: bool = True,
    rejected_columns: Mapping[str, str | None] | None = None,
    approved_keep_columns: Collection[str] | None = None,
    kept_on_request_columns: Mapping[str, str] | None = None,
) -> EmitPlan:
    """Plan a cleanup-list emit: refusal, or snippet text and its columns.

    The adapter hooks run with the record and the columns the
    snippet prints, so the refusal decision and the printed
    snippet cannot disagree. Held columns render as comments,
    never as entries.

    Args:
        rec: Run record the output is emitted from.
        raw: Stored record dict, unused by the cleanup-list planner.
        approved_columns: Approved columns; required keyword. None blocks everything.
        keep_verdict_columns: Columns whose latest scan verdict is KEEP.
        column_states: Recommendation state per column, for KEEP guidance.
        store_path: Store path rendered in approval hint commands.
        already_emitted: Columns already emitted, keyed to (date, actor).
        include_emitted: Reprint already-emitted columns instead of noting them.
        scheduled_verdict_columns: Columns whose latest verdict is ALREADY_SCHEDULED.
        acknowledgement: Unevaluated-lineage acknowledgement waiving the lineage gate.
        force_guidance_allowed: False when the record is older than the store KEEP verdict.
        rejected_columns: Rejected columns keyed to their rejection expiry.
        approved_keep_columns: Approved columns the latest scan kept.
        kept_on_request_columns: Columns held on request, keyed to their hold detail.

    Returns:
        The emit plan: a refusal with no columns, or the snippet
        text with the columns to record.
    """
    refuse, explanation = _should_refuse(rec, acknowledgement)
    if refuse:
        return _refused_plan(explanation, explanation + "\n")
    cfg_refusal = _emit_refusal(rec, "cleanup-list", {})
    if cfg_refusal is not None:
        return _refused_plan(cfg_refusal, cfg_refusal + "\n")
    parts_refusal = _table_parts_refusal(rec)
    if parts_refusal is not None:
        return _refused_plan(parts_refusal, parts_refusal + "\n")
    approved, blocked = _apply_approval(rec, approved_columns)
    if blocked and not approved:
        blocked_refusal = _approval_blocked_explanation(
            rec,
            blocked,
            keep_verdict_columns,
            column_states,
            store_path=store_path,
            scheduled_verdict_columns=scheduled_verdict_columns,
            force_guidance_allowed=force_guidance_allowed,
            rejected_columns=rejected_columns,
            needs_review_columns=rec.needs_review,
            approved_keep_columns=approved_keep_columns,
        )
        return _refused_plan(blocked_refusal, _cleanup_blocked_text(rec, blocked_refusal))
    held_lines = [
        comment_line(
            "#",
            _neutralize_coding_cookie(f"Withheld {column}: {detail}"),
        )
        for column, detail in sorted((kept_on_request_columns or {}).items())
    ]
    if not approved and not blocked:
        try:
            empty_data = _cleanup_snippet_data(rec, [])
        except (AdapterContractError, _CleanupSnippetRefusal) as exc:
            return _refused_plan(str(exc), f"{exc}\n")
        return EmitPlan(
            refusal=None,
            text=_cleanup_empty_text(
                rec, approved_columns, approved_keep_columns, held_lines, empty_data
            ),
        )
    new, skipped = _split_emitted(approved, already_emitted, include_emitted)
    try:
        data = _cleanup_snippet_data(rec, new)
    except (AdapterContractError, _CleanupSnippetRefusal) as exc:
        return _refused_plan(str(exc), f"{exc}\n")
    try:
        header_notes = _adapter_header_notes(rec)
    except AdapterContractError as exc:
        return _refused_plan(str(exc), f"{exc}\n")
    snippet = json.dumps(data, indent=2, sort_keys=False)
    header_lines = _cleanup_header_lines(rec, header_notes)
    newly = [c for c in sorted(new) if c not in (already_emitted or {})]
    header_lines.extend(
        _cleanup_header_tail_lines(
            rec,
            acknowledgement,
            newly,
            skipped,
            already_emitted,
            blocked,
            keep_verdict_columns,
            scheduled_verdict_columns,
            rejected_columns,
            approved_keep_columns,
            held_lines,
        )
    )
    return EmitPlan(
        refusal=None,
        text="\n".join(header_lines) + "\n" + snippet + "\n",
        record_columns=tuple(c for c in new if c not in (already_emitted or {})),
    )


def emit_cleanup_list(
    rec: RunRecord,
    raw: dict[str, Any],
    *,
    approved_columns: Collection[str] | None,
    keep_verdict_columns: Collection[str] | None = None,
    column_states: dict[str, str] | None = None,
    store_path: str | None = None,
    already_emitted: dict[str, tuple[str, str]] | None = None,
    include_emitted: bool = False,
    scheduled_verdict_columns: Collection[str] | None = None,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
    force_guidance_allowed: bool = True,
    rejected_columns: Mapping[str, str | None] | None = None,
    approved_keep_columns: Collection[str] | None = None,
    kept_on_request_columns: Mapping[str, str] | None = None,
) -> str:
    """Emit the cleanup-list snippet for a record.

    The snippet is comment lines (each starting with ``#``), then
    one JSON document. Consumers strip the comment lines and parse
    the rest as JSON, never as a Python literal: non-ASCII is
    escaped as JSON unicode escapes, and a non-BMP name is a
    surrogate pair that only a JSON parser joins. Held columns
    render as comments, never as entries. Passing
    ``approved_columns=None`` blocks everything; the CLI
    never passes None.

    Args:
        rec: Run record the output is emitted from.
        raw: Stored record dict, unused by the cleanup-list renderer.
        approved_columns: Approved columns; required keyword. None blocks everything.
        keep_verdict_columns: Columns whose latest scan verdict is KEEP.
        column_states: Recommendation state per column, for KEEP guidance.
        store_path: Store path rendered in approval hint commands.
        already_emitted: Columns already emitted, keyed to (date, actor).
        include_emitted: Reprint already-emitted columns instead of noting them.
        scheduled_verdict_columns: Columns whose latest verdict is ALREADY_SCHEDULED.
        acknowledgement: Unevaluated-lineage acknowledgement waiving the lineage gate.
        force_guidance_allowed: False when the record is older than the store KEEP verdict.
        rejected_columns: Rejected columns keyed to their rejection expiry.
        approved_keep_columns: Approved columns the latest scan kept.
        kept_on_request_columns: Columns held on request, keyed to their hold detail.

    Returns:
        Cleanup-list snippet text, or plain refusal text when emit refuses.
    """
    return plan_cleanup_list(
        rec,
        raw,
        approved_columns=approved_columns,
        keep_verdict_columns=keep_verdict_columns,
        column_states=column_states,
        store_path=store_path,
        already_emitted=already_emitted,
        include_emitted=include_emitted,
        scheduled_verdict_columns=scheduled_verdict_columns,
        acknowledgement=acknowledgement,
        force_guidance_allowed=force_guidance_allowed,
        rejected_columns=rejected_columns,
        approved_keep_columns=approved_keep_columns,
        kept_on_request_columns=kept_on_request_columns,
    ).text

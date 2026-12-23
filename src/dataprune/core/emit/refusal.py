# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Refusal explanations: why emit refuses, across all formats."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from dataprune.adapters._contract import AdapterContractError
from dataprune.core.emit.cleanup import plan_cleanup_list
from dataprune.core.emit.ddl import DdlHooks, _relation_refusal, _table_parts_refusal
from dataprune.core.emit.gating import (
    _adapter_header_notes,
    _apply_approval,
    _approval_blocked_explanation,
    _emit_refusal,
    _should_refuse,
)
from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.core.runs import RunRecord


def refusal_explanation(
    rec: RunRecord,
    raw: dict[str, Any],
    approved_columns: Collection[str] | None = None,
    fmt: str | None = None,
    keep_verdict_columns: Collection[str] | None = None,
    column_states: dict[str, str] | None = None,
    store_path: str | None = None,
    scheduled_verdict_columns: Collection[str] | None = None,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
    force_guidance_allowed: bool = True,
    rejected_columns: Mapping[str, str | None] | None = None,
    approved_keep_columns: Collection[str] | None = None,
    already_emitted: dict[str, tuple[str, str]] | None = None,
    include_emitted: bool = False,
    refusal_context: Mapping[str, str | None] | None = None,
    dialect: str | None = None,
    ddl_hooks: DdlHooks | None = None,
) -> str | None:
    """Explanation when emit refuses, else None.

    Mirrors the gates emit() applies: evidence refusal first, then the
    approval gate, then the relation gate for DDL. For cleanup-list
    the explanation is the emit plan's refusal, computed from the
    same inputs the snippet renders from, so the two cannot
    disagree. A clean record with nothing emittable is a valid
    no-op, not a refusal. ``approved_columns=None`` blocks
    everything.

    Args:
        rec: Run record the output is emitted from.
        raw: Stored record dict, passed through to the planner.
        approved_columns: Approved columns; None blocks everything.
        fmt: Output format, or None for the format-free gates.
        keep_verdict_columns: Columns whose latest scan verdict is KEEP.
        column_states: Recommendation state per column, for KEEP guidance.
        store_path: Store path rendered in approval hint commands.
        scheduled_verdict_columns: Columns whose latest verdict is ALREADY_SCHEDULED.
        acknowledgement: Unevaluated-lineage acknowledgement waiving the lineage gate.
        force_guidance_allowed: False when the record is older than the store KEEP verdict.
        rejected_columns: Rejected columns keyed to their rejection expiry.
        approved_keep_columns: Approved columns the latest scan kept.
        already_emitted: Columns already emitted, keyed to (date, actor).
        include_emitted: Reprint already-emitted columns instead of noting them.
        refusal_context: Offline adapter options for the DDL refusal hook, or None.
        dialect: Explicit SQL dialect for the DDL target hook, or None.
        ddl_hooks: DDL hook answers shared with the renderer, or None to ask here.

    Returns:
        The refusal explanation, or None when emit proceeds.
    """
    if fmt == "cleanup-list":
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
        ).refusal
    refuse, explanation = _should_refuse(rec, acknowledgement)
    if refuse:
        return explanation
    if fmt == "markdown":
        md_refusal = _emit_refusal(rec, "markdown", {})
        if md_refusal is not None:
            return md_refusal
    if fmt == "ddl":
        relation_refusal = _relation_refusal(rec)
        if relation_refusal is not None:
            return relation_refusal
    ddl_table_name: str | None = None
    target_refusal: str | None = None
    hooks: DdlHooks | None = None
    if fmt == "ddl":
        hooks = ddl_hooks if ddl_hooks is not None else DdlHooks(rec, dialect, refusal_context)
        # Resolved here so the parts check reads the target relation,
        # but a refusal from it returns after the adapter's own emit
        # checks below, mirroring emit_ddl.
        _ddl_target, target_refusal = hooks.target
        if _ddl_target is not None:
            ddl_table_name = _ddl_target.relation
    if fmt == "ddl":
        parts_refusal = _table_parts_refusal(rec, ddl_table_name)
        if parts_refusal is not None:
            return parts_refusal
    if hooks is not None:
        ddl_refusal = hooks.emit_refusal
        if ddl_refusal is not None:
            return ddl_refusal
    if fmt == "ddl" and target_refusal is not None:
        return target_refusal
    approved, blocked = _apply_approval(rec, approved_columns)
    if blocked and not approved and fmt != "markdown":
        # The checklist (markdown) renders the review checklist even
        # when nothing is approved yet — that is exactly when a
        # reviewer needs it. Real safety refusals (evidence, adapter,
        # unregistered adapter) already returned above and stay refused.
        return _approval_blocked_explanation(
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
    if fmt == "ddl" and approved:
        # Mirror emit_ddl: header notes are read only when something is
        # emitted (the nothing-to-emit branch returns before them).
        try:
            _adapter_header_notes(rec)
        except AdapterContractError as exc:
            return str(exc)
    return None

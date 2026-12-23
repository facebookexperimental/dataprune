# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Removal emitter: turns a RunRecord into human-executable instructions.

Ambiguous state refuses with explanation instead of emitting; only approved
columns emit; DDL quoting is dialect-driven via sqlglot.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from dataprune.core.emit.cleanup import emit_cleanup_list
from dataprune.core.emit.cleanup import (
    plan_cleanup_list as plan_cleanup_list,
)
from dataprune.core.emit.ddl import (
    DdlHooks as DdlHooks,
)
from dataprune.core.emit.ddl import (
    UnsafeOutputError as UnsafeOutputError,
)
from dataprune.core.emit.ddl import emit_ddl
from dataprune.core.emit.ddl import (
    validate_dialect as validate_dialect,
)
from dataprune.core.emit.gating import (
    _apply_approval,
    _should_refuse,
)
from dataprune.core.emit.gating import (
    acknowledgement_covers as acknowledgement_covers,
)
from dataprune.core.emit.gating import (
    ddl_refusal_text as ddl_refusal_text,
)
from dataprune.core.emit.gating import (
    ddl_refused_items as ddl_refused_items,
)
from dataprune.core.emit.gating import (
    emittable_columns as emittable_columns,
)
from dataprune.core.emit.gating import (
    not_applicable_warning as not_applicable_warning,
)
from dataprune.core.emit.markdown import emit_markdown
from dataprune.core.emit.refusal import refusal_explanation as refusal_explanation
from dataprune.core.emit.withheld import (
    _split_emitted,
)
from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.core.runs import RunRecord
from dataprune.core.text import code_span as code_span
from dataprune.core.text import comment_line as comment_line
from dataprune.core.text import escape_comment_text as escape_comment_text
from dataprune.core.text import escape_markdown_text as escape_markdown_text
from dataprune.core.text import shell_command as shell_command


def emit(
    rec: RunRecord,
    raw: dict[str, Any],
    fmt: str,
    dialect: str | None = None,
    *,
    approved_columns: Collection[str] | None,
    keep_verdict_columns: Collection[str] | None = None,
    column_states: dict[str, str] | None = None,
    store_path: str | None = None,
    already_emitted: dict[str, tuple[str, str]] | None = None,
    include_emitted: bool = False,
    scheduled_verdict_columns: Collection[str] | None = None,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
    acknowledgements: Collection[UnevaluatedAcknowledgement] | None = None,
    force_guidance_allowed: bool = True,
    rejected_columns: Mapping[str, str | None] | None = None,
    approved_keep_columns: Collection[str] | None = None,
    kept_on_request_columns: Mapping[str, str] | None = None,
    refusal_context: Mapping[str, str | None] | None = None,
    ddl_hooks: DdlHooks | None = None,
) -> str:
    """Emit removal instructions for a record in the requested format.

    Dispatches to the DDL, cleanup-list, or markdown renderer.
    Passing ``approved_columns=None`` blocks everything; the CLI
    never passes None.

    Args:
        rec: Run record the output is emitted from.
        raw: Stored record dict, passed through to the renderer.
        fmt: Output format: `ddl`, `cleanup-list`, or `markdown`.
        dialect: SQL dialect for quoting; validated when given, else the adapter hook decides.
        approved_columns: Approved columns; required keyword. None blocks everything.
        keep_verdict_columns: Columns whose latest scan verdict is KEEP.
        column_states: Recommendation state per column, for KEEP guidance.
        store_path: Store path rendered in approval hint commands.
        already_emitted: Columns already emitted, keyed to (date, actor).
        include_emitted: Reprint already-emitted columns instead of noting them.
        scheduled_verdict_columns: Columns whose latest verdict is ALREADY_SCHEDULED.
        acknowledgement: Unevaluated-lineage acknowledgement waiving the lineage gate.
        acknowledgements: Acknowledgements to render, defaulting to the single acknowledgement.
        force_guidance_allowed: False when the record is older than the store KEEP verdict.
        rejected_columns: Rejected columns keyed to their rejection expiry.
        approved_keep_columns: Approved columns the latest scan kept.
        kept_on_request_columns: Columns held on request, keyed to their hold detail.
        refusal_context: Offline adapter options for the DDL refusal hook, or None.
        ddl_hooks: DDL hook answers shared with the refusal gate, or None to ask here.

    Returns:
        Removal instructions in the requested format.

    Raises:
        ValueError: The format is not `ddl`, `cleanup-list`, or `markdown`.
    """
    if dialect is not None:
        # Validated (and normalized) here, so a bogus --dialect fails for
        # every format; emit_ddl resolves the adapter default itself, after
        # the DDL target hook has seen the explicit value.
        dialect = validate_dialect(dialect)
    if fmt == "ddl":
        return emit_ddl(
            rec,
            raw,
            dialect=dialect,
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
            refusal_context=refusal_context,
            ddl_hooks=ddl_hooks,
        )
    if fmt == "cleanup-list":
        return emit_cleanup_list(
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
        )
    if fmt == "markdown":
        return emit_markdown(
            rec,
            raw,
            approved_columns=approved_columns,
            keep_verdict_columns=keep_verdict_columns,
            column_states=column_states,
            store_path=store_path,
            already_emitted=already_emitted,
            scheduled_verdict_columns=scheduled_verdict_columns,
            acknowledgement=acknowledgement,
            acknowledgements=acknowledgements,
            force_guidance_allowed=force_guidance_allowed,
            rejected_columns=rejected_columns,
            approved_keep_columns=approved_keep_columns,
        )
    raise ValueError(f"unknown format {fmt!r}, expected ddl|cleanup-list|markdown")


def rendered_columns(
    rec: RunRecord,
    approved_columns: Collection[str] | None,
    already_emitted: dict[str, tuple[str, str]] | None,
    *,
    include_emitted: bool,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
    exclude: Collection[str] | None = None,
) -> list[str]:
    """Columns emit renders DROP statements for.

    Mirrors the renderer's own gating exactly: evidence refusal,
    then approval, then the already-emitted split. The CLI's
    pre-output recheck covers exactly these columns: a hold
    landing on a withheld column cannot leak a DROP, so withheld
    columns are not rechecked.

    Args:
        rec: Run record the output is emitted from.
        approved_columns: Approved columns; None blocks everything.
        already_emitted: Columns already emitted, keyed to (date, actor).
        include_emitted: Reprint already-emitted columns instead of noting them.
        acknowledgement: Unevaluated-lineage acknowledgement waiving the lineage gate.
        exclude: Columns to leave out of the rendered set, or None.

    Returns:
        Columns the render prints DROPs for, empty when refused.
    """
    refuse, _ = _should_refuse(rec, acknowledgement)
    if refuse:
        return []
    approved, _blocked = _apply_approval(rec, approved_columns)
    rendered, _skipped = _split_emitted(approved, already_emitted, include_emitted)
    if exclude:
        excluded = set(exclude)
        rendered = [c for c in rendered if c not in excluded]
    return rendered

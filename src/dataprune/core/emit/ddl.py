# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DDL renderer: approved columns as DROP COLUMN statements."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from functools import cached_property
from typing import Any

from sqlglot import Dialect, exp

from dataprune.adapters._accessors import (
    DEFAULT_DIALECT,
    adapter_ddl_target,
    adapter_defines_hook,
    adapter_emit_dialect,
)
from dataprune.adapters._contract import AdapterContractError, DdlTarget
from dataprune.core.emit.gating import (
    _acknowledgement_header,
    _adapter_header_notes,
    _apply_approval,
    _approval_blocked_explanation,
    _emit_refusal,
    _run_header_line,
    _should_refuse,
    acknowledgement_covers,
    ddl_refusal_text,
    ddl_refused_items,
    not_applicable_warning,
)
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
from dataprune.core.text import (
    comment_line,
    escape_comment_text,
    has_refuse_chars,
    needs_reveal,
    reveal_text,
)
from dataprune.errors import DataPruneError


class UnsafeOutputError(DataPruneError):
    """A rendered exact line still carries a terminal-active name.

    Backstop for the refusal partition: a refused item reaching the
    renderer means the partition missed it, so rendering fails
    cleanly instead of printing the name raw.
    """


def validate_dialect(dialect: str) -> str:
    """Validate an explicit dialect, matching case-insensitively.

    Returns the normalized (lowercase) dialect. sqlglot's error keeps
    its "Did you mean ...?" suggestion for near misses. A blank value
    is an error, never a silent default: ``Dialect.get_or_raise("")``
    would accept it as the base dialect.
    """
    normalized = dialect.strip().lower()
    if not normalized:
        raise ValueError(f"Unknown dialect {dialect!r}.")
    Dialect.get_or_raise(normalized)
    return normalized


def _infer_dialect(adapter: str | None, explicit: str | None) -> str | None:
    """Dialect from the record's adapter hook, or None when unresolved.

    An explicit dialect is validated (and normalized) here, so a bogus
    dialect fails even when nothing new renders — DDL rendering is
    not the only place the dialect is touched.
    """
    if explicit:
        return validate_dialect(explicit)
    return adapter_emit_dialect(adapter)


def _split_table_parts(name: str) -> list[str]:
    """Dotted parts of a table name; dots inside double quotes stay in the part."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    i = 0
    while i < len(name):
        ch = name[i]
        if ch == '"':
            if in_quotes and i + 1 < len(name) and name[i + 1] == '"':
                # Keep the escape verbatim: the strip below is the one
                # decode, so decoding here would decode it twice.
                current.append('""')
                i += 2
                continue
            in_quotes = not in_quotes
            current.append(ch)
            i += 1
            continue
        if ch == "." and not in_quotes:
            parts.append("".join(current))
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    parts.append("".join(current))
    out = []
    for part in parts:
        stripped = part.strip()
        if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
            stripped = stripped[1:-1].replace('""', '"')
        out.append(stripped)
    return out


def _effective_table_name(rec: RunRecord) -> str:
    """Warehouse relation when known, else the scan table name."""
    return (rec.relation_name or "").strip() or rec.table


def _relation_refusal(rec: RunRecord) -> str | None:
    """Refusal when the DDL target is unknown for an adapter that resolves it.

    An adapter that declares a relation lookup names the warehouse
    relation in every run; when a run records none, the place was
    never established, and the scan table name is only a lookup key,
    never a guessed DDL target. Adapters without the hook keep the
    scan name: for them the scan name is the target.
    """
    if (rec.relation_name or "").strip():
        return None
    if not adapter_defines_hook(rec.adapter, "get_relation_name"):
        return None
    return (
        f"Cannot emit DDL for table {escape_comment_text(rec.table)}: the warehouse "
        "relation is unknown. The adapter declares a relation lookup, but this run "
        "recorded no relation name, so the physical place was never established. "
        "Retry the scan; refusing to guess the target from the scan name."
    )


def _table_parts_refusal(rec: RunRecord, table_name: str | None = None) -> str | None:
    """Refusal when the DDL table name has more than three dotted parts.

    The DDL target hook may resolve a relation of its own; that name is
    checked, else the effective table name.
    """
    name = table_name if table_name is not None else _effective_table_name(rec)
    parts = _split_table_parts(name)
    if len(parts) <= 3:
        return None
    return (
        f"Cannot emit for table {escape_comment_text(rec.table)}: table name "
        f'"{escape_comment_text(name)}" has '
        f"{len(parts)} dotted parts; at most 3 are supported "
        f"(catalog, database, table). Refusing to drop leading parts silently."
    )


def _make_table_exp(table_name: str) -> exp.Table:
    """Make a Table expression with each part quoted=True for dialect-driven quoting."""
    parts = _split_table_parts(table_name)
    if len(parts) > 3:
        raise ValueError(
            f"table name {table_name!r} has {len(parts)} dotted parts; "
            "at most 3 are supported (catalog, database, table)"
        )
    quoted = [exp.to_identifier(p, quoted=True) for p in parts]
    if len(quoted) == 1:
        return exp.Table(this=quoted[0])
    if len(quoted) == 2:
        return exp.Table(this=quoted[1], db=quoted[0])
    tbl = quoted[-1]
    db = quoted[-2]
    catalog = quoted[-3]
    return exp.Table(this=tbl, db=db, catalog=catalog)


def _ddl_for_column(table: str, column: str, dialect: str) -> str:
    """DDL dropping one column from a table, in the given dialect."""
    col_ident = exp.to_identifier(column, quoted=True)
    table_exp = _make_table_exp(table)
    # Set both keys across the sqlglot rename (30.18 renders `tables`, 26.7.0 renders `this`).
    drop = exp.Drop(this=col_ident, tables=[exp.column(column, quoted=True)], kind="COLUMN")
    alter = exp.Alter(this=table_exp, kind="TABLE", actions=[drop])
    return str(alter.sql(dialect=dialect))


def _ddl_comment_lines(text: str) -> list[str]:
    """Non-blank lines of text as `--` comment lines."""
    return [comment_line("--", line) for line in text.splitlines() if line.strip()]


def _ddl_blocked_text(
    rec: RunRecord,
    blocked: list[str],
    keep_verdict_columns: Collection[str] | None,
    column_states: dict[str, str] | None,
    store_path: str | None,
    scheduled_verdict_columns: Collection[str] | None,
    force_guidance_allowed: bool,
    rejected_columns: Mapping[str, str | None] | None,
    approved_keep_columns: Collection[str] | None,
) -> str:
    """DDL text when blocked columns leave nothing approved."""
    lines = _ddl_comment_lines(
        _approval_blocked_explanation(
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
    )
    lines.extend(_scheduled_comment_lines(rec, "--"))
    return "\n".join(lines) + "\n"


def _ddl_empty_text(
    rec: RunRecord,
    approved_columns: Collection[str] | None,
    approved_keep_columns: Collection[str] | None,
) -> str:
    """DDL text when nothing is approved and nothing is blocked."""
    lines = [
        _run_header_line(rec, "--"),
        comment_line(
            "--",
            _nothing_to_emit_line(rec, approvals_checked=approved_columns is not None),
        ),
    ]
    approved_keep_line = _approved_keep_line(approved_keep_columns, table=rec.table)
    if approved_keep_line is not None:
        lines.append(comment_line("--", approved_keep_line))
    lines.extend(_scheduled_comment_lines(rec, "--"))
    return "\n".join(lines) + "\n"


def _ddl_drop_lines(
    table_name: str,
    new: Collection[str],
    dialect: str,
) -> list[str]:
    """DROP statements for the newly emitted columns, sorted.

    A column whose revealed form differs gets a `-- Column:` comment
    showing the revealed name above its statement, so what a human
    reads cannot silently differ from what drops.
    """
    lines: list[str] = []
    for col in sorted(new):
        if needs_reveal(col):
            lines.append(comment_line("--", f"Column: {reveal_text(col)}"))
        lines.append(_ddl_for_column(table_name, col, dialect) + ";")
    return lines


def _ddl_refusal_lines(
    refused: Collection[str],
    already_emitted: dict[str, tuple[str, str]] | None = None,
) -> list[str]:
    """Comment lines naming refused DDL columns and the way back."""
    lines: list[str] = []
    emitted = already_emitted or {}
    for name in refused:
        lines.extend(
            _ddl_comment_lines(ddl_refusal_text(name, table=False, emitted=name in emitted))
        )
    return lines


def _ddl_with_header_notes(
    stmts: list[str],
    header_notes: Sequence[str],
) -> list[str]:
    """Statements with adapter header notes prepended in order."""
    for header_note in reversed(header_notes):
        stmts.insert(0, comment_line("--", header_note))
    return stmts


def _ddl_tail_lines(
    rec: RunRecord,
    skipped: list[str],
    already_emitted: dict[str, tuple[str, str]] | None,
    blocked: Collection[str],
    keep_verdict_columns: Collection[str] | None,
    scheduled_verdict_columns: Collection[str] | None,
    rejected_columns: Mapping[str, str | None] | None,
    approved_keep_columns: Collection[str] | None,
) -> list[str]:
    """Emitted, withheld, kept, warning, and scheduled lines."""
    tail = [
        comment_line("--", text)
        for text in _emitted_comment_texts(skipped, already_emitted, table=rec.table)
    ]
    if blocked:
        tail.append(
            comment_line(
                "--",
                _withheld_line(
                    blocked,
                    keep_verdict_columns,
                    scheduled_verdict_columns,
                    rejected_columns,
                    rec.needs_review,
                    table=rec.table,
                ),
            ),
        )
    approved_keep_line = _approved_keep_line(approved_keep_columns, table=rec.table)
    if approved_keep_line is not None:
        tail.append(comment_line("--", approved_keep_line))
    na_warning = not_applicable_warning(rec)
    if na_warning:
        tail.append(comment_line("--", na_warning))
    tail.extend(_scheduled_comment_lines(rec, "--"))
    return tail


def _ddl_with_run_header(
    stmts: list[str],
    rec: RunRecord,
    header_notes: Sequence[str],
) -> list[str]:
    """Statements with the run header first, adapter notes ahead of it."""
    # The run header heads the output, except adapter header notes stay
    # first: their consumers check the first line(s) for them.
    stmts.insert(0, _run_header_line(rec, "--"))
    if header_notes:
        note_lines = [comment_line("--", note) for note in header_notes]
        for note_line in note_lines:
            if note_line in stmts:
                stmts.remove(note_line)
        stmts = note_lines + stmts
    return stmts


def _ddl_target_step(rec: RunRecord, explicit: str | None) -> tuple[DdlTarget | None, str | None]:
    """(target, refusal) from the DDL target hook for a record.

    The hook sees the explicit dialect before any adapter-default
    resolution. A hook that raises, or answers malformed, refuses
    with the contract error's text, like a malformed header-notes
    hook: emit refuses, never tracebacks.
    """
    try:
        target = adapter_ddl_target(rec.adapter, rec, explicit)
    except AdapterContractError as exc:
        return None, str(exc)
    if isinstance(target, str):
        return None, target
    return target, None


class DdlHooks:
    """The adapter's DDL hook answers for one emit, each hook asked at most once.

    The refusal gate and the renderer share one instance, so what
    the gate judges, what prints and what records follow the same
    answers.
    """

    def __init__(
        self,
        rec: RunRecord,
        dialect: str | None,
        refusal_context: Mapping[str, str | None] | None,
    ) -> None:
        self._rec = rec
        self._dialect = dialect
        self._context = dict(refusal_context or {})

    @cached_property
    def emit_refusal(self) -> str | None:
        """The adapter's refusal to emit DDL, or None."""
        return _emit_refusal(self._rec, "ddl", self._context)

    @cached_property
    def target(self) -> tuple[DdlTarget | None, str | None]:
        """(target, refusal) from the DDL target hook."""
        return _ddl_target_step(self._rec, self._dialect)


def emit_ddl(
    rec: RunRecord,
    raw: dict[str, Any],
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
    force_guidance_allowed: bool = True,
    rejected_columns: Mapping[str, str | None] | None = None,
    approved_keep_columns: Collection[str] | None = None,
    refusal_context: Mapping[str, str | None] | None = None,
    ddl_hooks: DdlHooks | None = None,
) -> str:
    """Emit DDL dropping the approved columns of a record.

    Refusals, approval blocks, and nothing-to-emit render as comment
    lines, never as DROP statements. Passing
    ``approved_columns=None`` blocks everything; the CLI
    never passes None.

    Args:
        rec: Run record the output is emitted from.
        raw: Stored record dict, unused by the DDL renderer.
        dialect: SQL dialect for quoting; validated when given, else the hooks decide.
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
        refusal_context: Offline adapter options for the DDL refusal hook, or None.
        ddl_hooks: DDL hook answers shared with the refusal gate, or None to ask here.

    Returns:
        DDL text, or comment lines when nothing emits or emit refuses.

    Raises:
        ValueError: The dialect is blank or unknown.
    """
    if dialect is not None:
        dialect = validate_dialect(dialect)
    hooks = ddl_hooks if ddl_hooks is not None else DdlHooks(rec, dialect, refusal_context)
    refuse, explanation = _should_refuse(rec, acknowledgement)
    if refuse:
        return "\n".join(_ddl_comment_lines(explanation)) + "\n"
    ddl_refusal = hooks.emit_refusal
    if ddl_refusal is not None:
        return "\n".join(_ddl_comment_lines(ddl_refusal)) + "\n"
    # The DDL target hook resolves the dialect and relation after the
    # adapter's own emit checks. The target's relation then replaces
    # the effective table name for the DROP lines, the parts check and
    # the table-level refusal text.
    ddl_target, target_refusal = hooks.target
    if target_refusal is not None:
        return "\n".join(_ddl_comment_lines(target_refusal)) + "\n"
    table_name = _effective_table_name(rec)
    if ddl_target is not None:
        dialect = ddl_target.dialect
        table_name = ddl_target.relation
    elif dialect is None:
        # No dialect given: the record's adapter hook decides; a resolved
        # adapter without the hook gets the default dialect.
        dialect = _infer_dialect(rec.adapter, None) or DEFAULT_DIALECT
    relation_refusal = _relation_refusal(rec)
    if relation_refusal is not None:
        return "\n".join(_ddl_comment_lines(relation_refusal)) + "\n"
    parts_refusal = _table_parts_refusal(rec, table_name)
    if parts_refusal is not None:
        return "\n".join(_ddl_comment_lines(parts_refusal)) + "\n"
    approved, blocked = _apply_approval(rec, approved_columns)
    table_refused, refused = ddl_refused_items(
        rec,
        approved_columns,
        already_emitted=already_emitted,
        include_emitted=include_emitted,
    )
    if table_refused:
        table_emitted = (
            include_emitted
            and bool(approved)
            and all(c in (already_emitted or {}) for c in approved)
        )
        return (
            "\n".join(
                _ddl_comment_lines(ddl_refusal_text(table_name, table=True, emitted=table_emitted))
            )
            + "\n"
        )
    kept = [c for c in approved if c not in refused]
    refusal_lines = _ddl_refusal_lines(refused, already_emitted)
    if blocked and not kept:
        text = _ddl_blocked_text(
            rec,
            blocked,
            keep_verdict_columns,
            column_states,
            store_path,
            scheduled_verdict_columns,
            force_guidance_allowed,
            rejected_columns,
            approved_keep_columns,
        )
        if refusal_lines:
            lines = text.rstrip("\n").split("\n")
            lines.extend(refusal_lines)
            text = "\n".join(lines) + "\n"
        return text
    if not kept and not blocked:
        if refused:
            return "\n".join(refusal_lines) + "\n"
        return _ddl_empty_text(rec, approved_columns, approved_keep_columns)
    new, skipped = _split_emitted(kept, already_emitted, include_emitted)
    stmts = _ddl_drop_lines(table_name, new, dialect)
    try:
        header_notes = _adapter_header_notes(rec)
    except AdapterContractError as exc:
        # A malformed header-notes hook is a refusal, never a TypeError:
        # callers that skip refusal_explanation still refuse cleanly.
        return "\n".join(_ddl_comment_lines(str(exc))) + "\n"
    stmts = _ddl_with_header_notes(stmts, header_notes)
    # The header lists exactly the columns this emit newly acknowledges —
    # the list the store records. With --include-emitted, `new` holds
    # reprinted columns too; they were acknowledged (and recorded) on their
    # first emit, so they drop out here. No new columns, no header.
    newly = [c for c in sorted(new) if c not in (already_emitted or {})]
    if acknowledgement is not None and acknowledgement_covers(rec, acknowledgement) and newly:
        stmts.insert(0, comment_line("--", _acknowledgement_header(acknowledgement, newly)))
    stmts.extend(
        _ddl_tail_lines(
            rec,
            skipped,
            already_emitted,
            blocked,
            keep_verdict_columns,
            scheduled_verdict_columns,
            rejected_columns,
            approved_keep_columns,
        )
    )
    stmts.extend(refusal_lines)
    stmts = _ddl_with_run_header(stmts, rec, header_notes)
    if needs_reveal(table_name):
        stmts.insert(1, comment_line("--", f"Table: {reveal_text(table_name)}"))
    for line in stmts:
        if has_refuse_chars(line):
            raise UnsafeOutputError(
                "a rendered DDL line still carries a terminal-active name; "
                "the refusal partition missed it"
            )
    return "\n".join(stmts) + "\n"

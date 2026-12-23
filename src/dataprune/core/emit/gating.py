# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Guard display helpers and emit-gating leaves shared by the emit renderers."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any

from dataprune.adapters._accessors import (
    adapter_emit_header_notes,
    adapter_emit_refusal,
    adapter_synthetic_data,
)
from dataprune.adapters._contract import SYNTHETIC_DATA_NOTE, AdapterContractError
from dataprune.adapters._registry import lookup_adapter_class
from dataprune.core.config import GUARD_SECTION_NAMES, DataPruneConfig
from dataprune.core.emit.withheld import (
    _approved_keep_line,
    _partition_blocked,
    _rejected_parts,
)
from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.core.runs import RunRecord
from dataprune.core.text import (
    code_span,
    comment_line,
    escape_comment_text,
    escape_markdown_text,
    has_refuse_chars,
    needs_reveal,
    placeholder_exact_note,
    shell_command,
    substitute_placeholders,
)
from dataprune.core.text import neutralize_coding_cookie as _neutralize_coding_cookie


def not_applicable_warning(rec: RunRecord) -> str | None:
    """Visible warning naming NOT APPLICABLE guards; None when all guards applied."""
    if not rec.not_applicable:
        return None
    sentences: list[str] = []
    if "circuit_breaker" in rec.not_applicable:
        # The breaker records not applicable only when disabled in
        # config: name that choice, not a missing capability.
        # Plain text, no code span: comment sinks escape it as
        # before, and the checklist's markdown escape leaves the
        # underscores alone, so every sink prints it cleanly.
        sentences.append(
            "WARNING: the circuit breaker was disabled in config "
            "(circuit_breaker.enabled: false), so the halt check "
            f"did not run for table {escape_comment_text(rec.table)}, "
            f"run {escape_comment_text(rec.run_id)}. Reviewer: confirm "
            "pruning without the halt check is expected before removing."
        )
    others = sorted(g for g in rec.not_applicable if g != "circuit_breaker")
    if others:
        guards = ", ".join(escape_comment_text(g) for g in others)
        sentences.append(
            f"WARNING: guards not applicable to this run, checks did not run: {guards}. "
            f"For table {escape_comment_text(rec.table)}, "
            f"run {escape_comment_text(rec.run_id)}, these guards had no capability "
            f"to check against (nothing to check, not a skipped check). Reviewer: "
            f"confirm the omission is expected for adapter "
            f"{escape_comment_text(rec.adapter)} before removing."
        )
    return " ".join(sentences)


def _guard_config_key(guard: str) -> str | None:
    """Config section key for a guard name, from the declared sections."""
    for key in GUARD_SECTION_NAMES:
        if key == guard or key == f"{guard}_guard":
            return key
    return None


def _enable_hint(guards: Collection[str], *, has_warnings: bool) -> str:
    """Enable hint for unevaluated guards: config keys plus caveats."""
    names = {g[:-6] if g.endswith("_guard") else g for g in guards}
    enable_keys = set()
    for guard in guards:
        key = _guard_config_key(guard)
        model = DataPruneConfig.model_fields[key].annotation if key else None
        if key and "enabled" in getattr(model, "model_fields", {}):
            enable_keys.add(f"{key}.enabled: true")
    hint = ""
    if enable_keys:
        hint += (
            " If one of these guards was disabled, set "
            + ", ".join(sorted(enable_keys))
            + " in dataprune.yml and re-run the scan."
        )
    if has_warnings:
        hint += (
            " If a guard was already enabled, it did not evaluate for another reason: see Warnings."
        )
    else:
        hint += " If a guard was already enabled, it did not evaluate for another reason."
    caveats = []
    if "lineage" in names:
        caveats.append(
            "lineage also needs a validated lineage provider; "
            "enabling alone fails closed when no provider is available"
        )
    if "cleanup_list" in names:
        key = _guard_config_key("cleanup_list") or "cleanup_list_guard"
        caveats.append(
            "cleanup_list also needs a provider or "
            f"{key}.columns; enabling alone "
            "with no source leaves it NOT EVALUATED"
        )
    if caveats:
        hint += " " + "; ".join(caveats) + "."
    return hint


def _show_items(items: list[str], markdown_fields: bool) -> str:
    """Column names listed readably: comma-joined, never a Python list.

    ``items`` are raw names. In markdown each name is a code span, so
    brackets stay literal inside the span instead of needing entities;
    elsewhere names are comment-escaped.
    """
    if markdown_fields:
        return ", ".join(code_span(item) for item in items)
    return ", ".join(escape_comment_text(item) for item in items)


def _readable_names(names: Collection[str]) -> str:
    """Comma-joined escaped names; an empty list reads as "none"."""
    joined = ", ".join(escape_comment_text(name) for name in names)
    return joined or "none"


# Pipeline stage order for Guard Evidence: the funnel dict on a record
# carries no order of its own, so stages sort by their base name here
# (guard stages by pipeline order, then the final stages). Unknown
# stages sort after the known ones, keeping their stored order.
_FUNNEL_STAGE_ORDER = [
    "discovered",
    "keep_alive",
    "cleanup_list",
    "already_scheduled",
    "column_kind",
    "usage",
    "recency",
    "lineage",
    "critical",
    "pii",
    "final_needs_review",
    "human_decision_rejected",
    "final_prunable",
    "circuit_breaker_tripped",
]

_FUNNEL_SUFFIXES = ("_passed", "_not_applicable", "_not_evaluated")


def _funnel_stage_key(stage: str) -> int:
    """Pipeline position of a stage's base name; unknown stages sort last."""
    base = stage
    for suffix in _FUNNEL_SUFFIXES:
        if stage.endswith(suffix):
            base = stage[: -len(suffix)]
            break
    if base in _FUNNEL_STAGE_ORDER:
        return _FUNNEL_STAGE_ORDER.index(base)
    return len(_FUNNEL_STAGE_ORDER)


def _funnel_lines(funnel: dict[str, int]) -> list[str]:
    """Guard Evidence lines in funnel order, one per stage, no dict repr.

    Stored order breaks ties, so unknown stages keep the order the
    record stored them in instead of sorting alphabetically.
    """
    indexed = list(enumerate(funnel.items()))
    ordered = sorted(indexed, key=lambda pair: (_funnel_stage_key(pair[1][0]), pair[0]))
    return [f"- {escape_markdown_text(name)}: {count}" for _, (name, count) in ordered]


def acknowledgement_covers(
    rec: RunRecord, acknowledgement: UnevaluatedAcknowledgement | None
) -> bool:
    """True when the acknowledgement waives this record's lineage gate.

    Only the ``lineage`` guard is acknowledgable, only with a non-empty
    reason, and only when lineage is in fact unevaluated for this record.
    Any other guard name, or a lineage acknowledgement on a record whose
    lineage was evaluated, covers nothing.
    """
    return (
        acknowledgement is not None
        and acknowledgement.guard == "lineage"
        and bool(acknowledgement.reason.strip())
        and "lineage" in rec.not_evaluated
    )


def _sanitize_acknowledgement_text(text: str) -> str:
    """Output-safe acknowledgement text: one line, no comment terminator.

    ``comment_line`` already escapes newlines and control characters, but a
    ``*/`` or ``/*`` would survive it verbatim — harmless inside a ``--`` /
    ``#`` line comment, but the acknowledgement header must never carry a
    comment terminator at all, so split both pairs. The store keeps the
    verbatim reason; only the printed form is sanitized.
    """
    sanitized = escape_comment_text(text)
    sanitized = _neutralize_coding_cookie(sanitized)
    return sanitized.replace("*/", "* /").replace("/*", "/ *")


def _run_header_line(rec: RunRecord, prefix: str) -> str:
    """Header comment naming the record this output came from.

    The run id and recorded_at make staleness visible: an output printed
    from an older record names the older run instead of the latest one.
    Sanitized like acknowledgement text, so a hostile run id or
    recorded_at cannot break out of the comment or plant an encoding cookie.
    """
    run = _sanitize_acknowledgement_text(rec.run_id)
    recorded_at = _sanitize_acknowledgement_text(rec.recorded_at)
    return comment_line(prefix, f"Run: {run}, recorded_at: {recorded_at}")


def _acknowledgement_header(
    acknowledgement: UnevaluatedAcknowledgement, columns: Collection[str]
) -> str:
    """Header text for an acknowledgement: guard, reason, actor, run, columns."""
    reason = _sanitize_acknowledgement_text(acknowledgement.reason)
    actor = _sanitize_acknowledgement_text(acknowledgement.actor or "unknown")
    run = _sanitize_acknowledgement_text(acknowledgement.run_id or "unknown")
    cols = ", ".join(_sanitize_acknowledgement_text(c) for c in sorted(columns))
    return f"Acknowledged unevaluated lineage: {reason} (actor {actor}, run {run}, columns: {cols})"


def _should_refuse(
    rec: RunRecord,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
) -> tuple[bool, str]:
    """Return (should_refuse, explanation)."""
    # -1. Crashed run: its prunable list is not a recommendation,
    # whatever the funnel holds. First, before every other gate.
    if rec.error is not None:
        if rec.failed_stage:
            failed = f"failed at {escape_comment_text(rec.failed_stage)}"
        else:
            failed = "failed"
        return True, (
            f"Crashed run: the scan of table {escape_comment_text(rec.table)} "
            f"(run {escape_comment_text(rec.run_id)}) {failed}: "
            f"{escape_comment_text(rec.error)}. A crashed run's prunable "
            "list is not a recommendation. Refusing to emit removal "
            "instructions."
        )

    # 0. Unknown adapter: its emit rules are unavailable; refuse before
    # any hook default could read as permission.
    unknown = _unknown_adapter_refusal(rec)
    if unknown is not None:
        return True, unknown

    # 1. Halted
    if rec.halted:
        reason = rec.halt_reason or "circuit breaker tripped"
        return True, (
            f"Halted run: {escape_comment_text(reason)}. "
            "The circuit breaker tripped, so the prunable list "
            f"{_readable_names(rec.prunable)} "
            "is not a recommendation. Refusing to emit removal instructions for "
            f"table {escape_comment_text(rec.table)}."
        )

    # 2. Empty funnel → never ran / no evidence
    if not rec.funnel:
        return True, (
            f"Ambiguous record: empty funnel for table {escape_comment_text(rec.table)}, "
            f"run {escape_comment_text(rec.run_id)}. "
            f"An empty prunable list {_readable_names(rec.prunable)} is not the same "
            f"as a record that never ran. Refusing to emit removal instructions."
        )

    # 3. not_evaluated non-empty → cannot trust prunable. NOT APPLICABLE
    # guards (rec.not_applicable) are allowed past this gate: they had no
    # capability to check against, and every emit output below carries a
    # visible warning naming them. An acknowledgement waives lineage only:
    # any remaining guard still refuses, exactly as without it.
    effective_not_evaluated = rec.not_evaluated
    if acknowledgement_covers(rec, acknowledgement):
        effective_not_evaluated = [g for g in rec.not_evaluated if g != "lineage"]
    if effective_not_evaluated:
        guards = ", ".join(escape_comment_text(g) for g in sorted(effective_not_evaluated))
        warnings_text = ""
        if rec.warnings:
            warnings_text = " Warnings: " + "; ".join(
                f"{escape_comment_text(str(k))}: {escape_comment_text(str(v))}"
                for k, v in rec.warnings.items()
            )
        na_text = ""
        if rec.not_applicable:
            na_text = (
                f" Separately not applicable (allowed with warnings, not a "
                f"refusal reason): "
                f"{', '.join(escape_comment_text(g) for g in sorted(rec.not_applicable))}."
            )
        return True, (
            f"Cannot emit removal instructions: guards not evaluated: {guards}. "
            f"For table {escape_comment_text(rec.table)}, "
            f"run {escape_comment_text(rec.run_id)}, "
            f"not_evaluated={_readable_names(effective_not_evaluated)} "
            f"means columns may have been unchecked — a runnable check was "
            f"skipped or its provider failed, so the correct behaviour is to "
            f"emit nothing and explain why, not to treat unchecked columns as "
            f"cleared.{warnings_text}{na_text}"
            f"{_enable_hint(effective_not_evaluated, has_warnings=bool(rec.warnings))} Refusing to emit."
        )

    # Empty prunable is a valid no-op, distinct from ambiguous.
    return False, ""


def _apply_approval(
    rec: RunRecord,
    approved_columns: Collection[str] | None,
) -> tuple[list[str], list[str]]:
    """Split candidates into (approved, blocked).

    None blocks everything, as does an explicit empty selection.
    With an approval list, review columns are candidates too: an
    approved REVIEW column emits, an unapproved one is withheld.
    """
    if approved_columns is None:
        candidates = list(dict.fromkeys(rec.prunable))
        return [], candidates
    candidates = list(dict.fromkeys(rec.prunable))
    for column in rec.needs_review:
        if column not in candidates:
            candidates.append(column)
    approved_set = set(approved_columns)
    approved = [c for c in candidates if c in approved_set]
    blocked = [c for c in candidates if c not in approved_set]
    return approved, blocked


def _emit_refusal(
    rec: RunRecord,
    fmt: str,
    context: dict[str, Any] | None = None,
) -> str | None:
    """Refusal from the record's adapter for emitting in format ``fmt``.

    A refusal hook that raises, or answers malformed, refuses
    with the contract error's text, like a malformed
    header-notes hook: emit refuses, never tracebacks.
    """
    try:
        return adapter_emit_refusal(rec.adapter, rec, fmt, context)
    except AdapterContractError as exc:
        return str(exc)


def _adapter_header_notes(rec: RunRecord) -> list[str]:
    """Header notes atop emitted DDL and the cleanup snippet.

    The adapter's declared ``emit_header_notes``, plus the synthetic-data
    note first when the adapter declares ``synthetic_data`` — so a
    synthetic adapter needs no per-format hook to label its output, and
    an adapter that also declares the note in its own hook is not doubled.
    Looked up through the registry without instantiating the adapter, so
    emit stays offline.
    """
    notes = list(adapter_emit_header_notes(rec.adapter, rec))
    if adapter_synthetic_data(rec.adapter) and SYNTHETIC_DATA_NOTE not in notes:
        notes.insert(0, SYNTHETIC_DATA_NOTE)
    return notes


def _synthetic_markdown_lines(rec: RunRecord) -> list[str]:
    """Synthetic-data banner for checklist output, or nothing for real data."""
    if not adapter_synthetic_data(rec.adapter):
        return []
    return [f"> **{SYNTHETIC_DATA_NOTE}**", ""]


def _unknown_adapter_refusal(rec: RunRecord) -> str | None:
    """Refusal when the record's adapter class is not registered.

    Fail closed: no hook default may be more permissive than the old
    behavior for a record whose adapter cannot be resolved (an
    uninstalled adapter, a missing plugin, a renamed adapter). Callers
    check this before any hook lookup.
    """
    if lookup_adapter_class(rec.adapter) is None:
        return (
            f"Cannot emit removal instructions for table "
            f"{escape_comment_text(rec.table)}: adapter "
            f"{escape_comment_text(rec.adapter)} is not installed; its emit "
            "rules are unavailable. Refusing to emit."
        )
    return None


def emittable_columns(
    rec: RunRecord,
    raw: dict[str, Any],
    approved_columns: Collection[str] | None,
    acknowledgement: UnevaluatedAcknowledgement | None = None,
) -> list[str]:
    """Columns this record would emit after evidence then approval gates.

    Empty when refused or nothing emittable.
    """
    refuse, _ = _should_refuse(rec, acknowledgement)
    if refuse:
        return []
    approved, _blocked = _apply_approval(rec, approved_columns)
    return approved


def ddl_refused_items(
    rec: RunRecord,
    approved_columns: Collection[str] | None,
    *,
    already_emitted: Mapping[str, Any] | None = None,
    include_emitted: bool = False,
) -> tuple[bool, list[str]]:
    """DDL items a terminal-active name refuses, before any recording.

    Only items that would render refuse: an already-emitted column
    refuses only when ``include_emitted`` reprints it, and the
    effective table refuses only when at least one approved column
    would render. A store emitted before this refusal existed keeps
    exiting 0 on a plain emit, with its columns still listed under
    "Already emitted". The effective table name is the relation name
    when recorded, else the scan table name (the same resolution the
    DDL renderer uses). Returns (table refused, refused approved
    columns), in approval order. The cleanup list and markdown are
    not refused: this is DDL-only, since only DDL prints the exact
    name raw.
    """
    name = (rec.relation_name or "").strip() or rec.table
    approved, _blocked = _apply_approval(rec, approved_columns)
    emitted = already_emitted or {}
    renderable = [c for c in approved if include_emitted or c not in emitted]
    return has_refuse_chars(name) and bool(renderable), [
        c for c in renderable if has_refuse_chars(c)
    ]


def ddl_refusal_text(name: str, *, table: bool, emitted: bool = False) -> str:
    """Refusal for one DDL item, naming the exact name and the way back.

    An already-emitted item was emitted before this refusal existed,
    so its remedy says so instead of naming a rejection that is
    illegal from the emitted state. A refused table names renaming,
    not rejecting a column.
    """
    kind = "table" if table else "column"
    if emitted:
        remedy = "It was already emitted earlier and needs no action."
    elif table:
        remedy = "Rename the table, or drop it by hand and rescan."
    else:
        remedy = "Reject the column, or drop it by hand and rescan."
    return (
        f"Refusing to emit a DROP for {kind} {json.dumps(name, ensure_ascii=True)}: "
        f"the name contains terminal-active characters. {remedy}"
    )


def _keep_state_groups(
    keep: list[str], column_states: dict[str, str] | None
) -> tuple[list[str], list[str], list[str]]:
    """KEEP columns split into (reopen_first, direct, unknown) by recommendation state."""
    states = {c: (s or "").upper() for c, s in (column_states or {}).items()}
    reopen_first = [c for c in keep if states.get(c) in ("APPROVED", "EMITTED")]
    direct = [c for c in keep if states.get(c) in ("PROPOSED", "REJECTED")]
    unknown = [c for c in keep if c not in reopen_first and c not in direct]
    return reopen_first, direct, unknown


def _command_spans(table: str, store_path: str | None) -> tuple[str, str, str]:
    """Approve/force/reopen hint commands as code spans for a table."""
    store_args = ["--store", store_path] if store_path else []

    def _span(argv: list[str]) -> str:
        return code_span(shell_command(substitute_placeholders(argv)))

    approve_cmd = _span(
        ["dataprune", "approve", "--table", table, "--column", "<name>", "--reason", "<why>"]
        + store_args
    )
    force_cmd = _span(
        [
            "dataprune",
            "approve",
            "--force",
            "--table",
            table,
            "--column",
            "<name>",
            "--reason",
            "<why>",
        ]
        + store_args
    )
    reopen_cmd = _span(
        ["dataprune", "reopen", "--table", table, "--column", "<name>", "--reason", "<why>"]
        + store_args
    )
    return approve_cmd, force_cmd, reopen_cmd


def _approval_blocked_explanation(
    rec: RunRecord,
    blocked: list[str],
    keep_verdict_columns: Collection[str] | None = None,
    column_states: dict[str, str] | None = None,
    markdown_fields: bool = False,
    store_path: str | None = None,
    scheduled_verdict_columns: Collection[str] | None = None,
    force_guidance_allowed: bool = True,
    rejected_columns: Mapping[str, str | None] | None = None,
    needs_review_columns: Collection[str] | None = None,
    approved_keep_columns: Collection[str] | None = None,
) -> str:
    """Blocked-column explanation for a record whose columns are withheld.

    ``force_guidance_allowed=False`` means the record is older than the
    store's KEEP verdict for these columns, so the force-override
    guidance is withheld and a rescan is pointed at instead. A forced
    approval on a stale record would emit from that stale record.
    """
    esc = escape_markdown_text if markdown_fields else escape_comment_text
    # Names stay raw here: _show_items escapes each one for its sink.
    # The five-bucket split keeps rejected/review out of "pending".
    pending_raw, raw_rejected, raw_review, raw_keep, raw_scheduled = _partition_blocked(
        blocked,
        keep_verdict_columns,
        scheduled_verdict_columns,
        rejected_columns,
        needs_review_columns,
    )
    pending = sorted(pending_raw)
    rejected = sorted(raw_rejected)
    review = sorted(raw_review)
    table = esc(rec.table)
    run = esc(rec.run_id)
    keep = sorted(raw_keep)
    scheduled = sorted(raw_scheduled)
    reopen_first, direct, unknown = _keep_state_groups(keep, column_states)
    # Hint commands are code spans: brackets stay raw inside them.
    approve_cmd, force_cmd, reopen_cmd = _command_spans(rec.table, store_path)

    def show(items: list[str]) -> str:
        return _show_items(items, markdown_fields)

    head = "Cannot emit removal instructions: "
    if pending:
        head += f"{len(pending)} column(s) pending human approval: {show(pending)}. "
    if rejected:
        for part in _rejected_parts(rejected_columns, raw_rejected, table):
            head += f"{part}. "
    if review:
        head += f"{len(review)} column(s) need review and are pending approval: {show(review)}. "
    if keep:
        head += f"{len(keep)} column(s) withheld because the latest scan verdict is KEEP: {show(keep)}. "
    if scheduled:
        head += (
            f"{len(scheduled)} column(s) withheld because the latest scan verdict is "
            f"ALREADY_SCHEDULED (already scheduled for removal): {show(scheduled)}. "
        )
    guidance = f"For table {table}, run {run}" + (", " if pending or rejected or review else ". ")
    if pending:
        guidance += (
            "only recommendations in APPROVED state emit (already-EMITTED "
            "columns print only with `emit --include-emitted`) — proposed "
            "columns are withheld. "
            f"Run {approve_cmd} first. "
        )
    if rejected:
        guidance += (
            f"Rejected columns {show(rejected)} stay withheld until the rejection "
            f"expires; run {reopen_cmd} to return them to review. "
        )
    if review:
        guidance += (
            f"Columns {show(review)} need review — they are not prunable: "
            f"approve them with {approve_cmd} to emit. "
        )
    if direct or reopen_first or unknown:
        if not force_guidance_allowed:
            stale = sorted(set(direct) | set(reopen_first) | set(unknown))
            guidance += (
                f"Columns {show(stale)} have a KEEP verdict from a newer scan "
                "than this record: rescan and re-approve instead of forcing "
                "an override on this stale record. "
            )
        else:
            if direct:
                guidance += (
                    f"Columns {show(direct)} are PROPOSED or REJECTED: run {force_cmd} "
                    f"to override the KEEP verdict. "
                )
            if reopen_first:
                guidance += (
                    f"Columns {show(reopen_first)} are APPROVED or EMITTED: run {reopen_cmd}, "
                    f"then {force_cmd} to override the KEEP verdict. "
                )
            if unknown:
                guidance += (
                    f"Columns {show(unknown)} have a KEEP verdict: run {force_cmd} (after "
                    f"{reopen_cmd} if the column is APPROVED or EMITTED) to override "
                    f"the KEEP verdict. "
                )
    if scheduled:
        guidance += (
            f"Columns {show(scheduled)} are already scheduled for removal: no "
            "approval can emit them. A rescan after the list entry goes away "
            "re-enables emission. "
        )
    approved_keep_line = _approved_keep_line(approved_keep_columns, table=rec.table)
    if approved_keep_line is not None:
        guidance += f"{approved_keep_line}. "
    if needs_reveal(rec.table):
        # The approve/force/reopen spans above carry a <TABLE>
        # placeholder: name the exact table here, once.
        guidance += f"{esc(placeholder_exact_note('Table', rec.table))} "
    return head + guidance + "Refusing to emit."

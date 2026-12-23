# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit readiness decisions as values, for the emit and checklist adapters.

The command layer renders an ``EmitRefusal`` and exits; this module
imports no Click, prints nothing and never exits. Refusal messages
are already-escaped rendering text, built exactly as the exiting
helpers built them. Store reads that fail reach the caller as the
errors they raised: a storage failure propagates for the caller's
store-error mapping, and a listing failure in the decision-spelling
check surfaces as ``DecisionTargetReadError`` for the refusal.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dataprune.core.emit import acknowledgement_covers, ddl_refused_items, emittable_columns
from dataprune.core.recommendations import (
    IllegalTransitionError,
    RecommendationNotFoundError,
    UnevaluatedAcknowledgement,
    resolve_actor,
)
from dataprune.core.runs import RunRecord
from dataprune.core.text import escape_comment_text
from dataprune.services.errors import (
    DecisionRecordedUnconfirmedError,
    DecisionTargetReadError,
    EmitRecheckRefusalError,
)
from dataprune.storage.contracts import StorageError, StoreBusyError


@dataclass(frozen=True)
class EmitRefusal:
    """Why emit refuses, as a value: the CLI prints it and exits.

    Args:
        kind: Stable refusal name, for example ``"stale_record"``.
        message: Already-escaped rendering text.
        exit_code: 1 for a refusal, 2 for a usage error.
    """

    kind: str
    message: str
    exit_code: int = 1


@dataclass(frozen=True)
class EmitLoaded:
    """Exactly the data ``load_emit_context`` assembles for a record.

    ``services`` itself, the selected attempt seq and the
    matcher context stay with the CLI adapter that owns them.

    Args:
        approved: Approved columns, or None when there is no store.
        keep: KEEP-verdict columns, or None when there is no store.
        scheduled: Scheduled-verdict columns, or None when there is no store.
        states: Latest recommendation state per column, or None.
        emitted_info: Latest EMIT (date, actor) per EMITTED column, or None.
        kept_on_request: Live holds, by column.
        emit_rec: Record with kept-on-request columns removed.
        rejected: Operative rejections, with expiry, by column.
        approved_keep: Approved columns the latest scan kept.
        versions: Expected version per column.
    """

    approved: Collection[str] | None
    keep: Collection[str] | None
    scheduled: Collection[str] | None
    states: dict[str, str] | None
    emitted_info: dict[str, tuple[str, str]] | None
    kept_on_request: dict[str, str]
    emit_rec: RunRecord
    rejected: dict[str, str | None]
    approved_keep: Collection[str]
    versions: dict[str, tuple[int, int | None]]


def check_old_spellings(
    *,
    tag_spelling_checks: Sequence[Callable[[], str | None]],
    decision_spelling_check: Callable[[], str | None] | None,
) -> EmitRefusal | None:
    """Old-spelling checks, tag sources first, then decision rows.

    A ``StorageError`` from the decision-spelling check propagates
    for the caller's store-error mapping; an unreadable tag
    listing propagates the same way.

    Args:
        tag_spelling_checks: One old-tag-spelling check per tag
            source, each returning a refusal message or None.
        decision_spelling_check: Old-decision-row check, or None
            when there is no store; it returns a refusal message
            or None, and raises ``DecisionTargetReadError`` when
            a listing fails.

    Returns:
        The first refusal, or None when every check passes.

    Raises:
        StorageError: A storage failure in the decision-spelling check.
    """
    for check in tag_spelling_checks:
        message = check()
        if message is not None:
            return EmitRefusal(kind="old_tag_spellings", message=message)
    if decision_spelling_check is not None:
        try:
            message = decision_spelling_check()
        except DecisionTargetReadError as exc:
            return EmitRefusal(kind="old_decision_rows", message=str(exc))
        if message is not None:
            return EmitRefusal(kind="old_decision_rows", message=message)
    return None


def emit_recorded_summary(recorded_cols: list[str], *, acknowledgement: bool, run_id: str) -> str:
    """'Already recorded in this emit: ...' or '' when nothing was recorded.

    The emit record loop names what committed before a mid-loop
    failure, so its error never claims "nothing was recorded" after
    earlier columns (or the acknowledgement) already landed.
    """
    parts = [f"EMIT for {escape_comment_text(c)}" for c in recorded_cols]
    if acknowledgement:
        parts.append(f"unevaluated-lineage acknowledgement for run {escape_comment_text(run_id)}")
    if not parts:
        return ""
    return "Already recorded in this emit: " + "; ".join(parts)


def ack_record_failure_message(detail: str) -> str:
    """Acknowledgement-record failure line: the detail, nothing recorded."""
    return (
        "Error: could not record unevaluated-lineage "
        f"acknowledgement: {detail}; nothing was recorded as emitted"
    )


def recheck_refusal_message(
    col: str,
    reason: str,
    *,
    recorded_cols: list[str],
    acknowledgement: bool,
    run_id: str,
) -> str:
    """Recheck-refusal line: the column, reason, recorded summary, recovery line."""
    message = f"Refusing: cannot emit {escape_comment_text(col)}: {reason}"
    if recorded_cols:
        message += (
            f". {emit_recorded_summary(recorded_cols, acknowledgement=acknowledgement, run_id=run_id)}"
            "; nothing was printed — re-run emit with --include-emitted "
            "to print the recorded statements."
        )
    return message


def unrecorded_column_message(col: str, exc: BaseException) -> str:
    """Per-column unrecorded line, before the caller's escaping."""
    return f"Error: could not record emission for {col}: {exc}; nothing was printed."


def unconfirmed_emit_message(
    col: str,
    *,
    recorded_cols: list[str],
    acknowledgement: bool,
    run_id: str,
    rest: list[str],
    recorded_message: str,
) -> str:
    """Unconfirmed-EMIT line: recorded line, previous summary, remainder, recovery line."""
    recorded_line = (
        f"Error: could not confirm EMIT for {escape_comment_text(col)}: {recorded_message}"
    )
    previous = emit_recorded_summary(
        [*recorded_cols, col],
        acknowledgement=acknowledgement,
        run_id=run_id,
    )
    if previous:
        recorded_line += f". {previous}"
    if rest:
        remaining = ", ".join(escape_comment_text(c) for c in rest)
        recorded_line = (
            f"{recorded_line}. Columns not recorded: "
            f"{remaining} — they stay APPROVED and the "
            "next emit will print them"
        )
    recorded_line += (
        "; nothing was printed — re-run emit with "
        "--include-emitted to print the recorded statements."
    )
    return recorded_line


def store_unavailable_message(
    *,
    blocked: str,
    summary: str,
    recovery: str,
    busy: bool,
    error: str,
    busy_message: str,
) -> str:
    """Store-unavailable line: blocked list, recorded summary, retry line."""
    if busy:
        if summary:
            # Something already committed in this emit, so the generic
            # "nothing was recorded" line would be false. Name what was
            # recorded and what was not.
            return (
                "Error: could not record emission for "
                f"{blocked}: store is busy "
                "(another DataPrune process is writing to it). "
                f"{summary}{recovery} "
                f"{blocked} stay APPROVED and the next emit "
                "will print them — retry."
            )
        return (
            "Error: could not record emission for "
            f"{blocked}: {busy_message}; they stay "
            "APPROVED and the next emit will print them"
        )
    parts = [f"Error: could not record emission for {blocked}: {error}"]
    if summary:
        # The disk-I/O branch must name the recorded columns too, not
        # just the blocked ones.
        parts.append(f"{summary}{recovery}")
    parts.append("They stay APPROVED and the next emit will print them")
    # Each part may already end with a period (the error text, the
    # recovery line); join with exactly one period between sentences.
    return ". ".join(part.rstrip(".") for part in parts) + "."


def stranded_recorded_message(
    recorded_cols: list[str], *, acknowledgement: bool, run_id: str
) -> str:
    """Stranded-recorded line: the recorded summary plus the recovery line."""
    return (
        f"{emit_recorded_summary(recorded_cols, acknowledgement=acknowledgement, run_id=run_id)}"
        "; nothing was printed — re-run emit with --include-emitted "
        "to print the recorded statements."
    )


def unexpected_record_message(
    col: str,
    exc: Exception,
    *,
    recorded_cols: list[str],
    acknowledgement: bool,
    run_id: str,
) -> str:
    """Unexpected-record line: the column, the error, and the recovery line."""
    try:
        detail = str(exc)
    except Exception:
        detail = ""
    error = type(exc).__name__
    if detail:
        error += f": {escape_comment_text(detail)}"
    message = f"Error: could not record emission for {escape_comment_text(col)}: {error}"
    if not message.endswith("."):
        message += "."
    return (
        f"{message} "
        f"{stranded_recorded_message(recorded_cols, acknowledgement=acknowledgement, run_id=run_id)}"
    )


@dataclass(frozen=True)
class RecordFailure:
    """A recording failure, as a value: the CLI renders it and exits.

    Args:
        kind: ``"ack_failure"``, ``"recheck_refusal"``, ``"unrecorded"``,
            ``"unconfirmed"``, ``"store_unavailable"``,
            ``"interrupted"`` or ``"unexpected"``.
        message: Already-escaped rendering text. For ``"unrecorded"``
            it is the stranded-recorded line, or ``""`` when nothing
            was recorded; the per-column lines travel separately in
            ``RecordEmitOutcome.unrecorded_messages``.
    """

    kind: str
    message: str


@dataclass(frozen=True)
class RecordEmitOutcome:
    """Outcome of recording the EMIT events: what landed, and any failure.

    Args:
        recorded_cols: Columns recorded in this emit, in order.
        ack_recorded: Whether the acknowledgement was recorded.
        failure: The failure that stopped recording, or None.
        unrecorded_messages: Per-column unrecorded lines, in column
            order, unescaped: the CLI escapes them as it prints them.
    """

    recorded_cols: list[str]
    ack_recorded: bool
    failure: RecordFailure | None
    unrecorded_messages: list[str]


def record_emit_events(
    *,
    emit_rec: RunRecord,
    raw: dict[str, Any],
    approved: Collection[str] | None,
    emitted_info: Mapping[str, Any] | None,
    acknowledgement: UnevaluatedAcknowledgement | None,
    actor: str | None,
    output_format: str,
    record_ack: Callable[[UnevaluatedAcknowledgement], None],
    record_once: Callable[[str, str], bool],
    busy_message: str,
    recorded_message: str,
    actor_resolver: Callable[[str | None], str] | None = None,
    planned_columns: Sequence[str] | None = None,
) -> RecordEmitOutcome:
    """Record the EMIT events for the emitted columns, in order.

    Recording runs first and each column is rechecked inside its
    own recording transaction, so a hold landing after selection
    refuses before any statement prints. The acknowledgement
    records before the EMIT events; refused DDL columns and
    already-EMITTED columns never record; nothing is printed by
    this function. A store failure stops recording at once, a
    per-column mutation failure errors per column and the outcome
    carries every unrecorded line for the caller to print after
    the loop. An unexpected error after something recorded (a
    column, or the acknowledgement) returns a failure naming it;
    before anything records, it propagates.

    Args:
        emit_rec: Record with kept-on-request columns removed.
        raw: Raw record dict for the emittable-column gates.
        approved: Approved columns, or None.
        emitted_info: Already-EMITTED columns, or None.
        acknowledgement: Unevaluated acknowledgement, or None.
        actor: Who is emitting, or None to resolve it.
        output_format: Output format, carried in the EMIT reason.
        record_ack: Records the acknowledgement; it receives the
            acknowledgement to store and raises the store errors.
        record_once: Records one column's EMIT event for the
            resolved actor and returns True when it recorded; it
            raises the recheck, mutation, unconfirmed and store
            errors.
        busy_message: The CLI's busy-store wording, for the
            no-summary store failure.
        recorded_message: The CLI's recorded-but-unconfirmed
            wording, for the unconfirmed line.
        actor_resolver: Resolves the actor, or None to use
            ``resolve_actor``. The CLI adapter injects its own
            resolver so actor resolution stays at the adapter's
            call point, exactly where it ran before extraction.
        planned_columns: Columns the emit plan decided to record,
            in order, or None to derive them from the gates here.
            When given, exactly those columns record.

    Returns:
        The recorded columns, whether the acknowledgement was
        recorded, and the failure, if any.
    """
    # EMIT is the emission event: record it per emitted column so
    # APPROVED advances to EMITTED. A planned column list records
    # exactly as planned: the plan already applied the gates, so
    # recomputing them here could record columns the printed
    # output does not cover. Without a plan, emittable_columns()
    # mirrors the gates the renderer just applied, so a refused
    # record records nothing. Already-EMITTED columns record
    # nothing further, even when --include-emitted reprints them.
    # A per-column mutation failure errors per column and the
    # outcome carries it after the loop; a store failure stops
    # recording at once.
    if planned_columns is not None:
        emitted = list(planned_columns)
    else:
        emitted = emittable_columns(emit_rec, raw, approved, acknowledgement)
        if output_format == "ddl":
            # Refused columns never record: the renderer already withholds
            # their DROP lines, so recording them would strand an EMIT
            # event for a statement that never printed.
            _table_refused, refused_cols = ddl_refused_items(
                emit_rec, approved, already_emitted=emitted_info
            )
            refused_set = set(refused_cols)
            emitted = [c for c in emitted if c not in refused_set]
        if emitted_info:
            emitted = [c for c in emitted if c not in emitted_info]
    recorded_cols: list[str] = []
    ack_recorded = False
    unrecorded_messages: list[str] = []
    if not emitted:
        return RecordEmitOutcome(
            recorded_cols=recorded_cols,
            ack_recorded=ack_recorded,
            failure=None,
            unrecorded_messages=unrecorded_messages,
        )
    actor = (actor_resolver or resolve_actor)(actor)
    if acknowledgement is not None and acknowledgement_covers(emit_rec, acknowledgement):
        # Record the acknowledgement BEFORE the EMIT events: a
        # store failure here aborts with nothing recorded as
        # emitted, so an emit never stands without its ack. The
        # store stamps the ack's max seq inside the ack's own
        # write transaction.
        try:
            record_ack(
                UnevaluatedAcknowledgement(
                    guard=acknowledgement.guard,
                    reason=acknowledgement.reason,
                    actor=actor,
                    run_id=emit_rec.run_id,
                    adapter=emit_rec.adapter,
                    table=emit_rec.table,
                    columns=emitted,
                )
            )
            ack_recorded = True
        except (StorageError, ValueError) as e:
            detail = busy_message if isinstance(e, StoreBusyError) else str(e)
            return RecordEmitOutcome(
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                failure=RecordFailure(
                    kind="ack_failure", message=ack_record_failure_message(detail)
                ),
                unrecorded_messages=unrecorded_messages,
            )
        except KeyboardInterrupt:
            return RecordEmitOutcome(
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                failure=RecordFailure(
                    kind="interrupted",
                    message=("Interrupted while recording the emission; nothing was printed."),
                ),
                unrecorded_messages=unrecorded_messages,
            )
    unrecorded: list[str] = []
    # Columns this loop actually recorded (a True return from
    # record_once). Slicing emitted would also count columns that
    # went to unrecorded (IllegalTransition) or returned False
    # (already EMITTED for this run): the summary must name only
    # what this emit recorded.
    for index, col in enumerate(emitted):
        try:
            if record_once(col, actor):
                recorded_cols.append(col)
        except EmitRecheckRefusalError as e:
            # Nothing printed yet (record-first), so the refusal
            # names what was already recorded: the operator
            # re-prints it with --include-emitted.
            return RecordEmitOutcome(
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                failure=RecordFailure(
                    kind="recheck_refusal",
                    message=recheck_refusal_message(
                        col,
                        e.reason,
                        recorded_cols=recorded_cols,
                        acknowledgement=ack_recorded,
                        run_id=emit_rec.run_id,
                    ),
                ),
                unrecorded_messages=unrecorded_messages,
            )
        except (RecommendationNotFoundError, IllegalTransitionError) as e:
            # The whole line is escaped by the caller: the error
            # repeats the raw adapter.table.column after the name.
            unrecorded_messages.append(unrecorded_column_message(col, e))
            unrecorded.append(col)
        except DecisionRecordedUnconfirmedError:
            # The EMIT landed; only the confirmation read failed.
            # Name it, the columns already recorded (including
            # this one, whose event landed), and the columns after
            # it that were never attempted: they stay APPROVED and
            # the next emit prints them, like the record-failure
            # path. Nothing was printed, so the exit names the
            # recorded columns plus the recovery line.
            return RecordEmitOutcome(
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                failure=RecordFailure(
                    kind="unconfirmed",
                    message=unconfirmed_emit_message(
                        col,
                        recorded_cols=recorded_cols,
                        acknowledgement=ack_recorded,
                        run_id=emit_rec.run_id,
                        rest=emitted[index + 1 :],
                        recorded_message=recorded_message,
                    ),
                ),
                unrecorded_messages=unrecorded_messages,
            )
        except StorageError as e:
            blocked = ", ".join(escape_comment_text(c) for c in emitted[index:])
            summary = emit_recorded_summary(
                recorded_cols,
                acknowledgement=ack_recorded,
                run_id=emit_rec.run_id,
            )
            recovery = (
                "; nothing was printed — re-run emit with "
                "--include-emitted to print the recorded statements."
                if summary
                else ""
            )
            return RecordEmitOutcome(
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                failure=RecordFailure(
                    kind="store_unavailable",
                    message=store_unavailable_message(
                        blocked=blocked,
                        summary=summary,
                        recovery=recovery,
                        busy=isinstance(e, StoreBusyError),
                        error=str(e),
                        busy_message=busy_message,
                    ),
                ),
                unrecorded_messages=unrecorded_messages,
            )
        except KeyboardInterrupt:
            # Columns recorded before the interrupt are stranded
            # (recorded, unprinted): name them with the recovery
            # line, then let the caller re-raise the interrupt.
            summary = emit_recorded_summary(
                recorded_cols,
                acknowledgement=ack_recorded,
                run_id=emit_rec.run_id,
            )
            message = (
                stranded_recorded_message(
                    recorded_cols, acknowledgement=ack_recorded, run_id=emit_rec.run_id
                )
                if summary
                else "Interrupted while recording the emission; nothing was printed."
            )
            return RecordEmitOutcome(
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                failure=RecordFailure(kind="interrupted", message=message),
                unrecorded_messages=unrecorded_messages,
            )
        except Exception as e:  # noqa: BLE001 - unexpected errors name what recorded
            summary = emit_recorded_summary(
                recorded_cols,
                acknowledgement=ack_recorded,
                run_id=emit_rec.run_id,
            )
            if not summary:
                raise
            # What already landed is stranded (recorded,
            # unprinted): a bare error would hide it, so name it
            # with the recovery line.
            return RecordEmitOutcome(
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                failure=RecordFailure(
                    kind="unexpected",
                    message=unexpected_record_message(
                        col,
                        e,
                        recorded_cols=recorded_cols,
                        acknowledgement=ack_recorded,
                        run_id=emit_rec.run_id,
                    ),
                ),
                unrecorded_messages=unrecorded_messages,
            )
    if unrecorded:
        # A column that could not be recorded stops the emit:
        # nothing was printed, so automation must see failure.
        # Columns recorded before the failure are stranded
        # (recorded, unprinted): name them so the operator
        # re-prints them with --include-emitted.
        message = (
            stranded_recorded_message(
                recorded_cols, acknowledgement=ack_recorded, run_id=emit_rec.run_id
            )
            if recorded_cols
            else ""
        )
        return RecordEmitOutcome(
            recorded_cols=recorded_cols,
            ack_recorded=ack_recorded,
            failure=RecordFailure(kind="unrecorded", message=message),
            unrecorded_messages=unrecorded_messages,
        )
    return RecordEmitOutcome(
        recorded_cols=recorded_cols,
        ack_recorded=ack_recorded,
        failure=None,
        unrecorded_messages=unrecorded_messages,
    )


def batch_refusal(
    reason: str,
    *,
    recorded_cols: list[str],
    acknowledgement: bool,
    run_id: str,
) -> EmitRefusal:
    """Batch refusal value: the reason plus the already-recorded line."""
    message = f"Refusing: {reason}"
    summary = emit_recorded_summary(recorded_cols, acknowledgement=acknowledgement, run_id=run_id)
    if summary:
        message = message.rstrip(".") + (
            f". {summary}; nothing was printed — re-run emit with "
            "--include-emitted to print the recorded statements."
        )
    return EmitRefusal(kind="batch_refusal", message=message)


def batch_busy(
    *,
    recorded_cols: list[str],
    acknowledgement: bool,
    run_id: str,
) -> EmitRefusal:
    """Batch busy-store refusal value, with the already-recorded line."""
    message = (
        "Error: could not publish the emission: store is busy "
        "(another DataPrune process is writing to it)"
    )
    summary = emit_recorded_summary(recorded_cols, acknowledgement=acknowledgement, run_id=run_id)
    if summary:
        message += f". {summary}"
    message += (
        "; nothing was printed — re-run emit with "
        "--include-emitted to print the recorded statements."
    )
    return EmitRefusal(kind="batch_busy", message=message)


def stale_print_warning_message(stale: list[tuple[str, str]], *, table: str, hint: str) -> str:
    """One stderr warning naming the stale printed columns."""
    hold = sorted({column for column, cause in stale if cause == "hold"})
    unapproved = sorted({column for column, cause in stale if cause == "unapproved"})

    def _idents(columns: list[str]) -> str:
        return ", ".join(f"`{escape_comment_text(f'{table}.{column}')}`" for column in columns)

    parts = []
    if hold:
        parts.append(f"a hold landed on {_idents(hold)}")
    if unapproved:
        parts.append(f"{_idents(unapproved)} stopped being approved for emission")
    return (
        "Warning: the statements above were printed before "
        + " and ".join(parts)
        + "; do not run them; re-run "
        + hint
        + " to check."
    )


def store_read_refusal(*, table: str, exc: BaseException) -> EmitRefusal:
    """Store-read refusal value: one escaped line naming the table and the failure.

    The wording follows ``DecisionTargetReadError`` (table, failure
    type and message); nothing is recorded on this path.
    """
    return EmitRefusal(
        kind="store_read",
        message=escape_comment_text(str(DecisionTargetReadError(table, exc))),
    )


def recommendations_read_refusal(detail: str) -> EmitRefusal:
    """Recommendations-read refusal value: one escaped line naming the failure."""
    return EmitRefusal(
        kind="recommendations_read",
        message=escape_comment_text(f"Could not read recommendations: {detail}"),
    )

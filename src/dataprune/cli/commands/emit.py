# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit command: removal instructions from a stored scan."""

from __future__ import annotations

import contextlib
import errno
import os
import select
import shlex
import stat
import sys
from collections.abc import Callable, Collection, Mapping

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX
    fcntl = None  # type: ignore[assignment]
from typing import Any, NamedTuple, NoReturn

import click

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import AmbiguousTableError
from dataprune.cli.commands._emit_context import (
    EmitContext,
    RunSelectionError,
    hold_publication_boundary,
    is_force_guidance_allowed,
    is_withheld_only,
    kept_on_request_lines,
    load_emit_context,
    open_run_services,
    refuse_place_mismatch,
    refuse_stale_record,
    refuse_unfinished_or_unreadable_run,
    schema_reset_columns_from_history,
    select_store_run,
    withheld_only_output,
)
from dataprune.cli.commands._old_spellings import (
    recorded_adapter_notes,
    undeclared_spelling_notes,
)
from dataprune.cli.config import load_config_auto
from dataprune.cli.context import CommandContext, pass_command_context
from dataprune.cli.options import (
    HELP_CONTEXT_SETTINGS,
    actor_option,
    config_option,
    run_id_option,
    store_option,
    table_filter_option,
    validate_stored_text,
)
from dataprune.cli.output import (
    exact,
    exit_after_output_failure,
    exit_message,
    exit_usage,
    silence_broken_stderr,
    stderr_status,
    stdout_is_usable,
)
from dataprune.cli.output import (
    silence_broken_stdout as _silence_broken_stdout,
)
from dataprune.cli.store import (
    BUSY_MESSAGE,
    RECORDED_MESSAGE,
    exit_store_busy,
    exit_store_read_only,
    resolve_store,
    schema_reset_line,
)
from dataprune.core.config import DataPruneConfig
from dataprune.core.emit import (
    DdlHooks,
    acknowledgement_covers,
    ddl_refusal_text,
    ddl_refused_items,
    plan_cleanup_list,
    refusal_explanation,
    rendered_columns,
    validate_dialect,
)
from dataprune.core.emit import emit as emit_record
from dataprune.core.hold_resolver import decision_hold_event
from dataprune.core.recommendations import (
    UnevaluatedAcknowledgement,
    resolve_actor,
)
from dataprune.core.runs import RunRecord
from dataprune.core.text import (
    code_span,
    comment_line,
    display_path,
    escape_comment_text,
    neutralize_coding_cookie,
)
from dataprune.services.bundle import Services, ServicesFactory
from dataprune.services.emit_readiness import (
    EmitRefusal,
    batch_busy,
    batch_refusal,
    recommendations_read_refusal,
    record_emit_events,
    stale_print_warning_message,
    store_read_refusal,
    stranded_recorded_message,
)
from dataprune.services.errors import (
    DecisionTargetReadError,
    EmitRecheckRefusalError,
    RunRecordTooNewError,
)
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def _echo_kept_on_request(
    output_format: str, kept_on_request: dict[str, str], *, err: bool = False
) -> None:
    """Withheld lines through the shared comment writer, via click.echo.

    color=True keeps the bytes exact instead of stripping ANSI on
    non-TTY output; the writer escapes the whole line. Comment formats
    (DDL, cleanup-list) also neutralize the encoding-cookie token: a
    kept-on-request column name or hold detail must never plant a ``coding:``
    declaration, wherever the line lands.
    """
    for line in kept_on_request_lines(output_format, kept_on_request):
        click.echo(line, color=True, err=err)


def _render_emit_output(
    ctx: EmitContext,
    *,
    raw: dict[str, Any],
    store_path: str,
    acknowledgement: UnevaluatedAcknowledgement | None,
    force_guidance_allowed: bool,
    output_format: str,
    dialect: str | None,
    include_emitted: bool,
) -> tuple[str | None, str, dict[str, str] | None, bool, tuple[str, ...] | None]:
    """Render the emit output: refusal or instructions, buffered, not printed.

    Recording runs first: the caller records the EMIT events (each
    rechecked inside its transaction) and only then prints this
    buffered output, so a statement can never escape for a column
    whose hold landed after selection. Returns (refusal, output,
    kept-on-request lines for the snippet header, whether the
    refusal is a whole-record refusal: any refusal, since a
    refusal means nothing was emitted, and the columns the
    cleanup-list plan decided to record, or None for DDL, whose
    recording derives its columns as before).
    """
    planned_columns: tuple[str, ...] | None = None
    ddl_hooks: DdlHooks | None = None
    if output_format == "cleanup-list":
        # One plan decides the refusal, the snippet text and the
        # recorded columns, so the gate, the printer and the
        # recorder cannot disagree. The plan uses the held
        # columns only in non-refused snippet text, so passing
        # them always is equivalent to passing them on success.
        try:
            plan = plan_cleanup_list(
                ctx.emit_rec,
                raw,
                approved_columns=ctx.approved,
                keep_verdict_columns=ctx.keep,
                column_states=ctx.states,
                store_path=store_path,
                already_emitted=ctx.emitted_info,
                include_emitted=include_emitted,
                scheduled_verdict_columns=ctx.scheduled,
                acknowledgement=acknowledgement,
                force_guidance_allowed=force_guidance_allowed,
                rejected_columns=ctx.rejected,
                approved_keep_columns=ctx.approved_keep,
                kept_on_request_columns=ctx.kept_on_request,
            )
        except Exception as e:
            exit_message(f"Failed to emit {output_format}: {e}", stderr=True)
        refusal = plan.refusal
        output = plan.text
        planned_columns = plan.record_columns
        # A successful snippet carries its kept-on-request lines
        # in the header, before the JSON; refusals and the
        # withheld-only payload keep them after the output.
        kept_on_request_for_snippet = ctx.kept_on_request if plan.refusal is None else None
    else:
        # The adapter's DDL hooks answer once per emit: the gate, the
        # printed statements and the recorded columns share them.
        ddl_hooks = (
            DdlHooks(ctx.emit_rec, dialect, ctx.matcher_context) if output_format == "ddl" else None
        )
        refusal = refusal_explanation(
            ctx.emit_rec,
            raw,
            ctx.approved,
            fmt=output_format,
            keep_verdict_columns=ctx.keep,
            column_states=ctx.states,
            store_path=store_path,
            scheduled_verdict_columns=ctx.scheduled,
            acknowledgement=acknowledgement,
            force_guidance_allowed=force_guidance_allowed,
            rejected_columns=ctx.rejected,
            approved_keep_columns=ctx.approved_keep,
            already_emitted=ctx.emitted_info,
            include_emitted=include_emitted,
            refusal_context=ctx.matcher_context,
            dialect=dialect,
            ddl_hooks=ddl_hooks,
        )
        kept_on_request_for_snippet = None
        output = ""
    if is_withheld_only(ctx.kept_on_request, ctx.emit_rec, refusal):
        refusal = f"{len(ctx.kept_on_request)} withheld by live holds"
        output = withheld_only_output(output_format, ctx.kept_on_request)
        kept_on_request_for_snippet = None
    elif output_format != "cleanup-list":
        try:
            output = emit_record(
                ctx.emit_rec,
                raw,
                fmt=output_format,
                dialect=dialect,
                approved_columns=ctx.approved,
                keep_verdict_columns=ctx.keep,
                column_states=ctx.states,
                store_path=store_path,
                already_emitted=ctx.emitted_info,
                include_emitted=include_emitted,
                scheduled_verdict_columns=ctx.scheduled,
                acknowledgement=acknowledgement,
                force_guidance_allowed=force_guidance_allowed,
                rejected_columns=ctx.rejected,
                approved_keep_columns=ctx.approved_keep,
                kept_on_request_columns=kept_on_request_for_snippet,
                refusal_context=ctx.matcher_context,
                ddl_hooks=ddl_hooks,
            )
        except Exception as e:
            exit_message(f"Failed to emit {output_format}: {e}", stderr=True)
    if output_format == "ddl" and refusal is None:
        # A refused effective table refuses the whole emit, like any
        # record-level refusal: nothing records, and the caller exits 1.
        table_name = (ctx.emit_rec.relation_name or "").strip() or ctx.emit_rec.table
        table_refused, _refused_cols = ddl_refused_items(
            ctx.emit_rec,
            ctx.approved,
            already_emitted=ctx.emitted_info,
            include_emitted=include_emitted,
        )
        if table_refused:
            table_emitted = (
                include_emitted
                and ctx.approved is not None
                and all(c in (ctx.emitted_info or {}) for c in ctx.approved)
            )
            refusal = ddl_refusal_text(table_name, table=True, emitted=table_emitted)
    whole_record = refusal is not None
    return refusal, output, kept_on_request_for_snippet, whole_record, planned_columns


def _emit_output_lines(text: str) -> list[str]:
    """Split emit output into lines, each ending at a line boundary."""
    lines: list[str] = []
    parts = text.split("\n")
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            lines.append(part + "\n")
        elif part:
            lines.append(part)
    return lines


def _check_emit_statement_lines(text: str, *, output_format: str) -> None:
    """Refuse DDL before recording when stdout cannot carry whole statements.

    A socket is refused outright: a socket write can be cut
    mid-statement and form a valid DROP of a different column.
    On a pipe or FIFO, each statement line of at most PIPE_BUF
    bytes goes out atomically, so a kill mid-write cannot cut
    it; a longer statement line could be cut inside an escaped
    identifier and form a valid DROP of a different column.
    Only DDL statement lines are checked: comment lines
    (including the acknowledgement header) are exempt, since a
    cut comment is harmless, and cleanup-list snippets are
    exempt, since a cut snippet is invalid Python and fails
    safe. Regular files and ttys get no check: output emit
    writes directly to them ends with a completion line
    instead, so such a file without that exact last line was
    cut short. Output through a pipe carries no completion
    line. Runs before anything is recorded, so this refusal
    records nothing.

    Raises:
        EmitRecheckRefusalError: Stdout is a socket, or a statement
            line exceeds the pipe limit.
    """
    if output_format != "ddl":
        return
    # PIPE_BUF is Unix-only; 512 is the POSIX minimum.
    pipe_buf = getattr(select, "PIPE_BUF", 512)
    try:
        fd = sys.stdout.fileno()
        mode = os.fstat(fd).st_mode
    except (AttributeError, ValueError, OSError):
        return
    is_sock = getattr(stat, "S_ISSOCK", None)
    if is_sock is not None and is_sock(mode):
        raise EmitRecheckRefusalError(
            "emit refuses DDL output to a socket: a socket write can be cut "
            "mid-statement; write to a pipe or redirect to a file (> file) instead"
        )
    is_fifo = getattr(stat, "S_ISFIFO", None)
    if is_fifo is None or not is_fifo(mode):
        return
    for line in _emit_output_lines(text):
        stripped = line.strip()
        if not stripped or stripped.startswith("--") or stripped.startswith("#"):
            continue
        size = len(line.encode("utf-8"))
        if size > pipe_buf:
            raise EmitRecheckRefusalError(
                f"emit output statement line of {size} bytes exceeds the atomic-write limit "
                f"of {pipe_buf} bytes for a pipe; emit refuses rather than risk "
                "printing a partial statement"
            )


def _write_emit_output_lines(lines: list[str]) -> None:
    """Write the assembled emit lines with ordinary blocking writes.

    Each line goes out with one logical write (the loop only
    continues a long line the kernel split), so a pipe receives
    whole lines whenever a line fits in PIPE_BUF, and a kill between
    writes cannot cut a statement. No deadline, no refusal: a long
    line is written whole. The caller holds no locks: a stalled
    stdout blocks here without holding anything. The fd's flags
    are never touched. Falls back to click.echo when stdout has
    no fd (captured output).
    """
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, ValueError, OSError):
        # No fd (captured output): exact bytes through the guard's
        # inner stream, never through the guard's escape.
        exact(lines)
        return
    # Flush any buffered bytes first, so the direct writes land
    # after them, not before. A flush failure surfaces through
    # the writes below.
    with contextlib.suppress(AttributeError, OSError, ValueError):
        sys.stdout.flush()
    # Append-mode files do not belong to emit: an append-mode
    # write lands at end of file, while lseek(SEEK_CUR) is 0
    # before the first write, so truncating back to it would wipe
    # bytes another writer appended. Never truncate them, and
    # never trust the offset. Without fcntl the mode cannot be
    # checked, so the rollback is skipped there too.
    append_mode = False
    if fcntl is not None:
        try:
            append_mode = bool(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND)
        except OSError:
            append_mode = True
    # Always UTF-8, like click.echo: a non-ASCII column prints as
    # UTF-8 bytes even when the stream reports an ASCII encoding.
    for line in lines:
        data = line.encode("utf-8")
        start: int | None = None
        size_before: int | None = None
        if not append_mode:
            try:
                # Start of this line, when the fd is seekable (a
                # regular file): a failed line is rolled back to
                # it, so a disk-full write never leaves a partial
                # statement behind. Pipes, ttys and sockets are
                # not seekable, so the offset stays unknown and no
                # rollback is attempted. The file size beside it
                # says whether the line appends at end of file:
                # only then are the bytes after the start emit's
                # own to roll back.
                start = os.lseek(fd, 0, os.SEEK_CUR)
                size_before = os.fstat(fd).st_size
            except OSError:
                start = None
                size_before = None
        written_total = 0
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written == 0:
                    raise OSError("stdout closed during write")
                written_total += written
                view = view[written:]
        except (OSError, KeyboardInterrupt):
            if start is not None and size_before is not None and start == size_before:
                # Roll back only emit's own bytes. The line
                # started at end of file, so the bytes after its
                # start are emit's; a line that started inside
                # the file (a read-write redirect) overwrites
                # the user's bytes there, and truncating would
                # delete everything after it. The offsets must
                # also still agree: another writer on the same
                # descriptor moves the offset past the line's
                # bytes, and one on another descriptor grows the
                # file past them. Leave the file untouched then.
                try:
                    current = os.lseek(fd, 0, os.SEEK_CUR)
                    size_now = os.fstat(fd).st_size
                except OSError:
                    current = None
                    size_now = None
                if current == start + written_total and size_now == start + written_total:
                    try:
                        os.ftruncate(fd, start)
                    except OSError:
                        # ftruncate failed: do not reset the
                        # offset either; leave it where it is.
                        pass
                    else:
                        # Roll back the partial line, then put the
                        # shared description's offset back at the
                        # line's start: otherwise the next writer
                        # sharing this description leaves a NUL gap
                        # before its bytes.
                        with contextlib.suppress(OSError):
                            os.lseek(fd, start, os.SEEK_SET)
            raise


def _emit_output_text(
    *,
    output_format: str,
    output: str,
    kept_on_request_for_snippet: dict[str, str] | None,
    kept_on_request: dict[str, str],
) -> str:
    """Full emit stdout text: skip notes, kept lines and output, in print order.

    DDL carries each recorded-adapter skip as a comment before
    the kept-on-request lines and statements, so a redirected
    document names a hold its DROP was allowed past. Cleanup-list
    never carries them: its first lines are fixed.
    """
    if output_format == "cleanup-list" and kept_on_request_for_snippet is not None:
        return output
    kept_text = "".join(
        f"{line}\n" for line in kept_on_request_lines(output_format, kept_on_request)
    )
    if output_format == "cleanup-list":
        return output + kept_text
    notes_text = (
        "".join(
            comment_line("--", neutralize_coding_cookie(note)) + "\n"
            for note in recorded_adapter_notes() + undeclared_spelling_notes()
        )
        if output_format == "ddl"
        else ""
    )
    return notes_text + kept_text + output


def _ddl_refusal_line_texts(
    refused: Collection[str],
    already_emitted: Mapping[str, Any] | None,
) -> set[str]:
    """Comment texts for refused DDL columns, without trailing newlines.

    Mirrors the renderer's refusal lines (``ddl_refusal_text``
    through the comment writer): the printed lines are split on
    these texts, so a per-column refusal goes to stderr while the
    statements beside it stay on stdout.
    """
    emitted = already_emitted or {}
    texts: set[str] = set()
    for name in refused:
        text = ddl_refusal_text(name, table=False, emitted=name in emitted)
        for line in text.splitlines():
            if line.strip():
                texts.add(f"-- {escape_comment_text(line)}")
    return texts


def _ddl_completion_line(count: int) -> str:
    """The cut-detection trailer ending DDL output on a real descriptor."""
    noun = "statement." if count == 1 else "statements."
    return f"-- End of DataPrune DDL output: {count} {noun}\n"


def _maybe_append_completion_line(output_format: str, stdout_lines: list[str]) -> list[str]:
    """Append the DDL completion line on a real descriptor (file, terminal).

    Only DDL emit writes directly to a regular file or character
    device get the line: output through a pipe carries no line
    even when it lands in a file, and the pipe keeps atomic
    whole lines instead. Captured streams with no descriptor
    stay byte-identical. The count is the number of statement
    lines (non-blank, non-comment) written to stdout. The line
    goes last, so a failed statement write never leaves it
    behind.
    """
    if output_format != "ddl":
        return stdout_lines
    try:
        mode = os.fstat(sys.stdout.fileno()).st_mode
    except (AttributeError, ValueError, OSError):
        return stdout_lines
    is_reg = getattr(stat, "S_ISREG", None)
    is_chr = getattr(stat, "S_ISCHR", None)
    if not ((is_reg is not None and is_reg(mode)) or (is_chr is not None and is_chr(mode))):
        return stdout_lines
    count = 0
    for line in stdout_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("--") and not stripped.startswith("#"):
            count += 1
    return [*stdout_lines, _ddl_completion_line(count)]


def _print_emit_output(
    *,
    output_format: str,
    output: str,
    kept_on_request_for_snippet: dict[str, str] | None,
    kept_on_request: dict[str, str],
    lines: list[str] | None = None,
    to_stderr: bool = False,
    refusal_texts: Collection[str] | None = None,
) -> None:
    """Print buffered emit output.

    color=True keeps the bytes exact instead of stripping ANSI on
    non-TTY output. Cleanup-list output is a Python snippet, so its
    first two lines must be the snippet's fixed lines:
    kept-on-request lines ride in the snippet header (before the
    JSON) on a successful emit, and print after the output only for
    refusals / withheld-only.

    A print failure after the EMIT events committed exits non-zero
    with one stderr line: the emission is recorded, and re-running
    emit with --include-emitted prints the statements again.
    With ``to_stderr`` (a refusal with nothing recorded), the
    output itself goes to stderr and stdout stays empty. The
    kept-on-request lines follow the output: they are part of
    the refusal explanation, on the same stream.
    When ``lines`` is given, they were assembled under the
    publication boundary (after the recheck) and the locks are
    already released: they go out with ordinary blocking writes,
    one per line, on the existing stdout, except the lines in
    ``refusal_texts``, which print to stderr: a line explaining
    why an approved column was not emitted, where that reason
    makes the exit non-zero. Informational lines stay on stdout.
    When DDL stdout is a real descriptor (file, terminal), it
    ends with a completion line naming the statement count, so
    such a file without that exact last line was cut short.
    Output through a pipe carries no line even when it lands
    in a file; captured streams get no line either.
    """
    try:
        if lines is not None:
            if refusal_texts:
                stdout_lines = [
                    line for line in lines if line.removesuffix("\n") not in refusal_texts
                ]
                stderr_lines = [line for line in lines if line.removesuffix("\n") in refusal_texts]
                _write_emit_output_lines(_maybe_append_completion_line(output_format, stdout_lines))
                for line in stderr_lines:
                    click.echo(line, nl=False, color=True, err=True)
            else:
                _write_emit_output_lines(_maybe_append_completion_line(output_format, lines))
        elif not to_stderr:
            click.echo(
                _emit_output_text(
                    output_format=output_format,
                    output=output,
                    kept_on_request_for_snippet=kept_on_request_for_snippet,
                    kept_on_request=kept_on_request,
                ),
                nl=False,
                color=True,
            )
        elif output_format == "cleanup-list":
            click.echo(output, nl=False, color=True, err=to_stderr)
            if kept_on_request_for_snippet is None:
                _echo_kept_on_request(output_format, kept_on_request, err=to_stderr)
        else:
            _echo_kept_on_request(output_format, kept_on_request, err=to_stderr)
            click.echo(output, nl=False, color=True, err=to_stderr)
    except BrokenPipeError:
        # A refusal print writes to stderr, where nothing was
        # recorded: a broken stderr exits 1 silently, without
        # claiming an emission.
        if to_stderr:
            silence_broken_stderr()
            sys.exit(1)
        # A real broken pipe: silence stdout before the stderr line,
        # so the shutdown flush cannot fail again and turn exit 1
        # into exit 120. Other OSErrors take the generic path below.
        _silence_broken_stdout()
        exit_after_output_failure(
            "Emission recorded, but the output could not be printed "
            "(Broken pipe); re-run emit with "
            "--include-emitted to print the statements again."
        )
    except OSError as e:
        if to_stderr:
            silence_broken_stderr()
            sys.exit(1)
        # The write failed, not the emission: the events are already
        # committed. One line only; stderr is a separate stream from
        # the broken stdout. The caller closes the services.
        # A full device fails the shutdown flush the same way a
        # broken pipe does, so it gets the same silencing.
        if e.errno == errno.ENOSPC:
            _silence_broken_stdout(force=True)
        exit_after_output_failure(
            "Emission recorded, but the output could not be printed "
            f"({escape_comment_text(str(e))}); re-run emit with "
            "--include-emitted to print the statements again."
        )
    except KeyboardInterrupt:
        if to_stderr:
            sys.exit(130)
        # Ctrl-C during the print, now the main way out of a
        # stalled print: the emission stands. One line only, the
        # same recovery line as every other print failure, and
        # exit 130 (128 + SIGINT).
        exit_after_output_failure(
            "Emission recorded, but the output could not be printed "
            "(Interrupted); re-run emit with "
            "--include-emitted to print the recorded statements again.",
            code=130,
        )
    except Exception as e:
        if to_stderr:
            silence_broken_stderr()
            sys.exit(1)
        # A non-OSError print failure (for example writing to a
        # closed file object): the events are already committed,
        # so it takes the same recovery line as an OSError.
        exit_after_output_failure(
            "Emission recorded, but the output could not be printed "
            f"({escape_comment_text(str(e))}); re-run emit with "
            "--include-emitted to print the statements again."
        )


def _record_emit(
    ctx: EmitContext,
    *,
    raw: dict[str, Any],
    acknowledgement: UnevaluatedAcknowledgement | None,
    actor: str | None,
    output_format: str,
    planned_columns: tuple[str, ...] | None = None,
) -> tuple[list[str], bool]:
    """Record the EMIT events for the emitted columns, then the caller prints.

    Recording runs first, each column rechecked inside its own
    transaction, so a hold landing after selection refuses
    before any statement prints. Exits non-zero when a recording
    fails; nothing is printed on any failure path here.
    ``planned_columns`` carries the cleanup-list plan's record
    list; DDL passes None and derives its columns as before.

    Returns:
        (Recorded columns, whether the acknowledgement was recorded).
    """
    services = ctx.services
    if services is None:
        return [], False
    recommendations = services.recommendations

    def _record_ack(ack: UnevaluatedAcknowledgement) -> None:
        recommendations.record_unevaluated_acknowledgement(ack)

    def _record_once(col: str, actor: str) -> bool:
        recorded = recommendations.record_emit_once(
            ctx.emit_rec.adapter,
            ctx.emit_rec.table,
            col,
            actor=actor,
            reason=f"emitted {output_format}",
            run_id=ctx.emit_rec.run_id,
            expected_version=ctx.versions.get(col),
            run_currency_check=_run_currency_check(ctx),
        )
        return recorded is not None

    outcome = record_emit_events(
        emit_rec=ctx.emit_rec,
        raw=raw,
        approved=ctx.approved,
        emitted_info=ctx.emitted_info,
        acknowledgement=acknowledgement,
        actor=actor,
        output_format=output_format,
        record_ack=_record_ack,
        record_once=_record_once,
        busy_message=BUSY_MESSAGE,
        recorded_message=RECORDED_MESSAGE,
        actor_resolver=resolve_actor,
        planned_columns=planned_columns,
    )
    for line in outcome.unrecorded_messages:
        stderr_status(escape_comment_text(line))
    if outcome.failure is not None:
        if outcome.failure.kind == "interrupted":
            stderr_status(outcome.failure.message)
            raise KeyboardInterrupt
        if outcome.failure.kind == "unrecorded":
            if outcome.failure.message:
                stderr_status(outcome.failure.message)
            sys.exit(1)
        exit_message(outcome.failure.message, stderr=True)
    return outcome.recorded_cols, outcome.ack_recorded


def _run_currency_check(ctx: EmitContext) -> Callable[[], int | None]:
    """Check the selected attempt is still the latest run for the table.

    Compares the attempt seq, not just the run id: a newer attempt
    may share the run id (a re-run with the same --run-id), so run_id
    alone cannot tell whether the selected attempt is still the
    latest. Runs inside the recording transaction (and again in the
    pre-output recheck): a newer attempt committing in between — a
    newer crashed scan, or a newer successful one — must refuse
    the emit instead of printing the old run's DROP. Refuses
    cleanly, pointing at a rescan. A busy store propagates as
    StoreBusyError (the caller refuses with the busy line); any
    other read failure refuses here, with the recovery line.

    Returns the latest attempt seq, for the snapshot fingerprint.
    """
    services = ctx.services
    emit_rec = ctx.emit_rec
    selected_seq = ctx.selected_seq

    def _check() -> int | None:
        if services is None:
            return None
        if selected_seq is None:
            raise EmitRecheckRefusalError("no selected attempt recorded for this emit; re-run emit")
        try:
            latest = services.runs.latest_run(emit_rec.adapter, emit_rec.table)
        except StoreBusyError:
            raise
        except RunRecordTooNewError:
            raise
        except Exception as e:  # noqa: BLE001 - storage read: an unreadable run store fails closed
            raise EmitRecheckRefusalError(
                f"could not confirm run {emit_rec.run_id} is still the latest run "
                f"for table {emit_rec.table}: {e}"
            ) from e
        if latest is None or latest.seq != selected_seq:
            raise EmitRecheckRefusalError(
                f"run {emit_rec.run_id} is no longer the latest run for table "
                f"{emit_rec.table} (latest attempt seq "
                f"{latest.seq if latest is not None else 'gone'}, "
                f"selected {selected_seq}); re-scan to emit from the latest run"
            )
        return latest.seq

    return _check


def _exit_emit_refusal(refusal: EmitRefusal) -> NoReturn:
    """Exit 1 on an emit refusal value, on stderr, never a traceback."""
    exit_message(refusal.message, stderr=True)


def _refuse_if_stdout_unusable(ctx: EmitContext) -> None:
    """Refuse before recording when stdout cannot carry the instructions.

    With fd 1 closed at start there is nowhere for the removal
    instructions to go, so recording the emission would strand
    it: refuse with nothing recorded, on stderr when it exists.
    """
    if stdout_is_usable():
        return
    _exit_emit_refusal(
        batch_refusal(
            "stdout is closed or not writable, so the removal instructions cannot be printed",
            recorded_cols=[],
            acknowledgement=False,
            run_id=ctx.emit_rec.run_id,
        )
    )


def _recheck_rendered_before_output(
    ctx: EmitContext,
    *,
    recorded_cols: list[str],
    ack_recorded: bool,
    columns: Collection[str],
) -> None:
    """Validate rendered columns against one consistent snapshot, then re-verify it.

    Runs after the recording loop, immediately before the buffered
    output prints, in two steps. First, one consistent snapshot
    (decisions via ``latest_by_column``, run currency once) is
    validated: a hold landing after a column's own recording
    transaction, a reopen, an absence, or a newer attempt refuses
    the whole batch. Then, immediately before printing, decisions
    and run currency are re-read and the fingerprint compared:
    anything that moved in between refuses too. The refusal names
    what was already recorded plus the recovery line, like the
    per-column refusals: the emission stands, and re-running emit
    with ``--include-emitted`` prints it again once the hold is
    lifted.
    """
    services = ctx.services
    if services is None:
        return
    try:
        fingerprint = services.recommendations.snapshot_emit_batch(
            ctx.emit_rec.adapter,
            ctx.emit_rec.table,
            columns,
            run_currency_check=_run_currency_check(ctx),
        )
        services.recommendations.verify_emit_snapshot(
            ctx.emit_rec.adapter,
            ctx.emit_rec.table,
            columns,
            run_currency_check=_run_currency_check(ctx),
            fingerprint=fingerprint,
        )
    except EmitRecheckRefusalError as e:
        _exit_emit_refusal(
            batch_refusal(
                e.reason,
                recorded_cols=recorded_cols,
                acknowledgement=ack_recorded,
                run_id=ctx.emit_rec.run_id,
            )
        )


def _emit_include_emitted_hint(
    *,
    output_format: str,
    table: str,
    store_path: str,
    config_path: str | None,
    dialect: str | None,
) -> str:
    """Re-run hint for re-checking printed output, shell-quoted."""
    parts = [
        "dataprune",
        "emit",
        "--format",
        shlex.quote(escape_comment_text(output_format)),
        "--table",
        shlex.quote(escape_comment_text(table)),
        "--store",
        shlex.quote(escape_comment_text(store_path)),
    ]
    if config_path is not None:
        parts += ["--config", shlex.quote(escape_comment_text(config_path))]
    if dialect is not None:
        parts += ["--dialect", shlex.quote(escape_comment_text(dialect))]
    parts.append("--include-emitted")
    return code_span(" ".join(parts))


def _stale_printed_columns(
    ctx: EmitContext,
    columns: Collection[str],
) -> list[tuple[str, str]]:
    """Rendered columns whose protection changed since verification, read live.

    Returns [(column, cause)] with cause "hold" (a decision hold
    landed) or "unapproved" (the column is no longer EMITTED for
    its current approval, or its state could not be confirmed).
    The same validation the snapshot applied is re-applied per
    column against live reads, so a hold or reopen landing while
    the output prints is reported with the column that moved.
    """
    services = ctx.services
    if services is None:
        return []
    try:
        latest = services.recommendations.latest_by_column(ctx.emit_rec.adapter, ctx.emit_rec.table)
    except Exception:
        # Protection can no longer be proven absent: report every
        # rendered column, so the warning names them all.
        return [(column, "unapproved") for column in columns]
    stale: list[tuple[str, str]] = []
    for column in columns:
        try:
            current = latest.get(column)
            if current is not None and decision_hold_event(current) is not None:
                stale.append((column, "hold"))
                continue
            services.recommendations.snapshot_emit_batch(
                ctx.emit_rec.adapter,
                ctx.emit_rec.table,
                [column],
                run_currency_check=_run_currency_check(ctx),
            )
        except Exception:
            stale.append((column, "unapproved"))
    return stale


def _recheck_after_print(
    ctx: EmitContext,
    *,
    columns: Collection[str],
    output_format: str,
    store_path: str,
    config_path: str | None,
    dialect: str | None,
) -> None:
    """Re-check printed output against live protection; warn and exit 1 when stale.

    The transaction released before printing, so a hold landing
    while output prints is invisible to the verified snapshot.
    Re-read protection live once the output is written: when a
    rendered column became held or unapproved, print one stderr
    warning naming it and exit 1, so the printed statements are
    not run silently. Healthy output prints nothing extra and
    exits 0.
    """
    columns = list(columns)
    if not columns:
        return
    stale = _stale_printed_columns(ctx, columns)
    if not stale:
        return
    hint = _emit_include_emitted_hint(
        output_format=output_format,
        table=ctx.emit_rec.table,
        store_path=store_path,
        config_path=config_path,
        dialect=dialect,
    )
    stderr_status(stale_print_warning_message(stale, table=ctx.emit_rec.table, hint=hint))
    sys.exit(1)


class ResolvedEmitRequest(NamedTuple):
    """Resolved emit request: dialect, config, store and run."""

    dialect: str | None
    cfg: DataPruneConfig
    config_source: str | None
    store_path: str
    rec: RunRecord
    raw: dict[str, Any]
    selected_seq: int


def _resolve_emit_request(
    *,
    dialect: str | None,
    store_path: str | None,
    config_path: str | None,
    table: str | None,
    run_id: str | None,
    include_emitted: bool,
    acknowledge_unevaluated: str | None,
    reason: str | None,
    open_services: ServicesFactory,
) -> ResolvedEmitRequest:
    """Resolve the emit request, or exit on a validation or selection refusal."""
    # The dialect is validated at command start, even when nothing new
    # will render: a bogus dialect must fail here, not be silently
    # ignored (or surface only when DDL happens to render).
    if dialect is not None:
        try:
            dialect = validate_dialect(dialect)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from None
    cfg, config_source = load_config_auto(config_path)
    resolved_store, store_source = resolve_store(
        store_path, config=cfg, config_source=config_source, default=None
    )
    if include_emitted and resolved_store is None:
        raise click.UsageError(
            "--include-emitted requires a store: pass "
            "--store, set DATAPRUNE_STORE, "
            "or set store.path in the config"
        )
    if resolved_store is None:
        raise click.UsageError(
            "emit requires a store: it emits instructions "
            "only for approved columns. Pass --store, set "
            "DATAPRUNE_STORE, or set store.path "
            "in the config. Run `dataprune scan --store "
            "PATH`, approve with `dataprune approve --store PATH`, then "
            "emit with the same store."
        )
    if store_source != "flag":
        # Stdout is the DDL payload: the source line goes to stderr.
        stderr_status(f"Store: {display_path(resolved_store)} ({store_source})")
    store_path = resolved_store
    if acknowledge_unevaluated is not None and (reason is None or not reason.strip()):
        raise click.UsageError("--acknowledge-unevaluated requires a non-empty --reason")
    if acknowledge_unevaluated is None and reason is not None:
        raise click.UsageError("--reason requires --acknowledge-unevaluated")
    if acknowledge_unevaluated is not None and reason is not None:
        if len(reason) > 500:
            raise click.UsageError("--reason must be at most 500 characters")
        try:
            reason.encode("utf-8")
        except UnicodeEncodeError:
            raise click.UsageError("--reason must be valid UTF-8 text") from None

    selection = open_run_services(
        store_path, open_services=open_services, busy_timeout_seconds=cfg.store.busy_timeout_seconds
    )
    try:
        rec, raw, selected_seq = select_store_run(
            selection.runs,
            table=table,
            run_id=run_id,
            require_latest=True,
            store_path=store_path,
            cfg=cfg,
            config_label=config_path or config_source,
        )
    except StoreBusyError:
        exit_store_busy(read_only=True)
    except StoreReadOnlyError:
        exit_store_read_only(store_path)
    except AmbiguousTableError as exc:
        exit_usage(escape_comment_text(str(exc)))
    except AdapterContractError as exc:
        # An adapter contract failure (an unreadable manifest, a
        # malformed hook answer) is not a corrupt stored record:
        # refuse with the adapter's own words.
        exit_message(f"Refusing: {escape_comment_text(str(exc))}", stderr=True)
    except RunSelectionError as e:
        # A selection the caller must fix, not a corrupt record: the
        # message is the refusal and names its own remedy.
        exit_message(str(e), stderr=True)
    except Exception as e:  # noqa: BLE001 - the selection reads an untrusted stored record
        # A malformed row, or a store failure mid-selection, refuses
        # with one line, never a traceback.
        exit_message(
            f"The stored scan record in {store_path} could not be loaded: {e}. Re-run the scan.",
            stderr=True,
        )
    finally:
        selection.close()

    return ResolvedEmitRequest(
        dialect=dialect,
        cfg=cfg,
        config_source=config_source,
        store_path=store_path,
        rec=rec,
        raw=raw,
        selected_seq=selected_seq,
    )


def _publish_emit(
    ctx: EmitContext,
    *,
    services: Services,
    output: str,
    kept_on_request_for_snippet: dict[str, str] | None,
    refused_cols: list[str],
    acknowledgement: UnevaluatedAcknowledgement | None,
    actor: str | None,
    output_format: str,
    dialect: str | None,
    store_path: str,
    config_path: str | None,
    include_emitted: bool,
    raw: dict[str, Any],
    planned_columns: tuple[str, ...] | None = None,
) -> None:
    """Pre-record checks, recording, boundary recheck, print, post-print recheck.

    Records first, so a hold landing after selection refuses before
    any statement prints; the transaction releases before printing,
    and protection is re-read live once the output is written.
    """
    # A statement line longer than the pipe atomic-write limit
    # is checked before recording anything: this refusal
    # records nothing.
    try:
        _check_emit_statement_lines(
            _emit_output_text(
                output_format=output_format,
                output=output,
                kept_on_request_for_snippet=kept_on_request_for_snippet,
                kept_on_request=ctx.kept_on_request,
            ),
            output_format=output_format,
        )
    except EmitRecheckRefusalError as e:
        _exit_emit_refusal(
            batch_refusal(
                e.reason,
                recorded_cols=[],
                acknowledgement=False,
                run_id=ctx.emit_rec.run_id,
            )
        )
    # Record first: a statement must never escape for a column
    # whose hold landed after selection. The recheck and the
    # render into lines run inside the publication boundary,
    # so no decision can commit between the check and the
    # assembled lines. The transaction then releases, and the
    # lines go out with ordinary blocking writes: a stalled
    # stdout blocks without holding anything. A boundary
    # acquisition failure (busy store) refuses with the
    # already-recorded line, like a recheck refusal.
    _refuse_if_stdout_unusable(ctx)
    recorded_cols, ack_recorded = _record_emit(
        ctx,
        raw=raw,
        acknowledgement=acknowledgement,
        actor=actor,
        output_format=output_format,
        planned_columns=planned_columns,
    )

    # Every rendered column, reprints included: reprinted
    # columns leave the recording loop, so the rechecks
    # must cover them too. Duplicate-event suppression
    # stays separate: not recording a second EMIT event
    # never skips the hold check. Withheld columns are
    # not rendered, so they are not rechecked: a hold
    # landing on one cannot leak a DROP.
    rendered_cols = rendered_columns(
        ctx.emit_rec,
        ctx.approved,
        ctx.emitted_info,
        include_emitted=include_emitted,
        acknowledgement=acknowledgement,
        exclude=refused_cols or None,
    )
    try:
        with hold_publication_boundary(services):
            _recheck_rendered_before_output(
                ctx,
                recorded_cols=recorded_cols,
                ack_recorded=ack_recorded,
                columns=rendered_cols,
            )
            lines = _emit_output_lines(
                _emit_output_text(
                    output_format=output_format,
                    output=output,
                    kept_on_request_for_snippet=kept_on_request_for_snippet,
                    kept_on_request=ctx.kept_on_request,
                )
            )
    except EmitRecheckRefusalError as e:
        # A recheck refusal: refuse with the already-recorded
        # line, like a recording refusal.
        _exit_emit_refusal(
            batch_refusal(
                e.reason,
                recorded_cols=recorded_cols,
                acknowledgement=ack_recorded,
                run_id=ctx.emit_rec.run_id,
            )
        )
    except StoreBusyError:
        # The store was held by another writer past the busy
        # timeout when the boundary opened: refuse with the
        # already-recorded line, like a recheck refusal.
        _exit_emit_refusal(
            batch_busy(
                recorded_cols=recorded_cols,
                acknowledgement=ack_recorded,
                run_id=ctx.emit_rec.run_id,
            )
        )
    except (StoreReadOnlyError, StoreTooNewError):
        # Read-only and too-new stores keep their group mapping
        # (the writable / upgrade lines): name the recorded
        # columns first, then let the error propagate.
        if recorded_cols:
            stderr_status(
                stranded_recorded_message(
                    recorded_cols, acknowledgement=ack_recorded, run_id=ctx.emit_rec.run_id
                )
            )
        raise
    except (StoreUnavailableError, StoreUnreadableError) as e:
        # A non-busy store failure at the boundary: the EMIT
        # events already landed, so refuse with the
        # already-recorded line instead of stranding them
        # behind a bare error.
        _exit_emit_refusal(
            batch_refusal(
                f"could not publish the emission: {e}",
                recorded_cols=recorded_cols,
                acknowledgement=ack_recorded,
                run_id=ctx.emit_rec.run_id,
            )
        )
    except KeyboardInterrupt:
        # Ctrl-C after recording: name the recorded columns
        # with the recovery line, then keep the interrupt.
        stderr_status(
            batch_refusal(
                "interrupted while publishing the emission",
                recorded_cols=recorded_cols,
                acknowledgement=ack_recorded,
                run_id=ctx.emit_rec.run_id,
            ).message
        )
        raise
    except Exception as e:
        # Any other boundary failure after recording refuses
        # the same way: nothing printed, recorded columns named.
        _exit_emit_refusal(
            batch_refusal(
                f"could not publish the emission: {type(e).__name__}: {e}",
                recorded_cols=recorded_cols,
                acknowledgement=ack_recorded,
                run_id=ctx.emit_rec.run_id,
            )
        )
    else:
        # The boundary has released the transaction: the lines
        # go out now, with ordinary blocking writes. Once they
        # are written, protection is re-read live: a hold
        # landing while the output prints warns and exits 1
        # instead of leaving the statements to run silently.
        _print_emit_output(
            output_format=output_format,
            output=output,
            kept_on_request_for_snippet=kept_on_request_for_snippet,
            kept_on_request=ctx.kept_on_request,
            lines=lines,
            refusal_texts=(
                _ddl_refusal_line_texts(refused_cols, ctx.emitted_info)
                if output_format == "ddl" and refused_cols
                else set()
            ),
        )
        _recheck_after_print(
            ctx,
            columns=rendered_cols,
            output_format=output_format,
            store_path=store_path,
            config_path=config_path,
            dialect=dialect,
        )


def emit_removal_instructions(
    *,
    output_format: str,
    dialect: str | None,
    store_path: str | None,
    config_path: str | None,
    table: str | None,
    run_id: str | None,
    include_emitted: bool,
    acknowledge_unevaluated: str | None,
    reason: str | None,
    open_services: ServicesFactory,
    actor: str | None = None,
) -> None:
    """Emit removal instructions from a RunRecord.

    Records the EMIT events, then prints the instructions. Each
    recording rechecks holds, state, and version inside its
    transaction, so a hold landing after selection refuses before
    any statement prints. After the loop, every rendered column
    (recorded and reprinted) is validated against one consistent
    snapshot (decisions, run currency), then the snapshot
    fingerprint is re-verified immediately before the buffered
    output prints, so anything moving in between refuses the
    whole batch. The transaction releases before printing: once
    the output is written, protection is re-read live, and a
    hold or reopen landing while it printed warns on stderr
    naming the columns and exits 1, so the printed statements
    are not run silently.
    A print failure after
    commit exits non-zero: the emission stands, and re-running emit
    with --include-emitted prints the statements again. Exits
    non-zero on a refusal or a recording failure.

    Args:
        output_format: Output format: ddl or cleanup-list.
        dialect: SQL dialect for DDL quoting, or None to infer it.
        store_path: Store file, or None to resolve it.
        config_path: Config file, or None to auto-load it.
        table: Table to emit for, or None for the store's only table.
        run_id: Run to emit for, or None for the latest run.
        include_emitted: Reprint already-EMITTED columns.
        acknowledge_unevaluated: Guard to acknowledge, or None.
        reason: Reason for the acknowledgement, or None.
        open_services: Factory opening the services bundle.
        actor: Who is emitting, or None to resolve it.
    """
    request = _resolve_emit_request(
        dialect=dialect,
        store_path=store_path,
        config_path=config_path,
        table=table,
        run_id=run_id,
        include_emitted=include_emitted,
        acknowledge_unevaluated=acknowledge_unevaluated,
        reason=reason,
        open_services=open_services,
    )
    dialect = request.dialect
    cfg = request.cfg
    config_source = request.config_source
    store_path = request.store_path
    rec = request.rec
    raw = request.raw
    selected_seq = request.selected_seq

    ctx = load_emit_context(
        rec,
        store_path,
        read_only=False,
        cfg=cfg,
        open_services=open_services,
        selected_seq=selected_seq,
        config_label=config_path or config_source,
    )
    services = ctx.services
    try:
        recommendations = services.recommendations if services is not None else None
        refuse_unfinished_or_unreadable_run(services.runs if services is not None else None, rec)
        refuse_stale_record(recommendations, rec, ctx.approved)
        refuse_place_mismatch(recommendations, rec, ctx.approved)
        force_guidance_allowed = is_force_guidance_allowed(recommendations, rec, ctx.keep or [])
        reset_line = schema_reset_line(
            schema_reset_columns_from_history(recommendations, rec.adapter, rec.table)
        )
        if reset_line is not None:
            stderr_status(reset_line)
        acknowledgement: UnevaluatedAcknowledgement | None = None
        if acknowledge_unevaluated is not None:
            acknowledgement = UnevaluatedAcknowledgement(
                guard=acknowledge_unevaluated,
                reason=reason or "",
                actor=resolve_actor(actor),
                run_id=ctx.emit_rec.run_id,
                adapter=ctx.emit_rec.adapter,
                table=ctx.emit_rec.table,
            )
            if not acknowledgement_covers(ctx.emit_rec, acknowledgement):
                stderr_status(
                    "Note: --acknowledge-unevaluated lineage had no effect: "
                    "lineage was not unevaluated for this record"
                )
        (
            refusal,
            output,
            kept_on_request_for_snippet,
            whole_record,
            planned_columns,
        ) = _render_emit_output(
            ctx,
            raw=raw,
            store_path=store_path,
            acknowledgement=acknowledgement,
            force_guidance_allowed=force_guidance_allowed,
            output_format=output_format,
            dialect=dialect,
            include_emitted=include_emitted,
        )
        # Per-column DDL refusals still print the good statements and
        # record them, but the emit as a whole fails: the refused
        # columns need a human decision.
        refused_cols: list[str] = []
        if output_format == "ddl":
            _table_refused, refused_cols = ddl_refused_items(
                ctx.emit_rec,
                ctx.approved,
                already_emitted=ctx.emitted_info,
                include_emitted=include_emitted,
            )
        if services is not None and refusal is None:
            _publish_emit(
                ctx,
                services=services,
                output=output,
                kept_on_request_for_snippet=kept_on_request_for_snippet,
                refused_cols=refused_cols,
                acknowledgement=acknowledgement,
                actor=actor,
                output_format=output_format,
                dialect=dialect,
                store_path=store_path,
                config_path=config_path,
                include_emitted=include_emitted,
                raw=raw,
                planned_columns=planned_columns,
            )
        else:
            # A refusal with nothing emitted prints its
            # explanation to stderr, with stdout empty: it is a
            # refusal, not report output. Per-column refusals in
            # the recorded branch above split the same way: only
            # their lines go to stderr, beside the DROPs.
            _print_emit_output(
                output_format=output_format,
                output=output,
                kept_on_request_for_snippet=kept_on_request_for_snippet,
                kept_on_request=ctx.kept_on_request,
                to_stderr=whole_record,
            )
    except DecisionTargetReadError as exc:
        # A listing failure in the post-load reads (stale/place/
        # force-guidance/schema-reset): one escaped line naming
        # the table and the failure, exit 1, nothing recorded.
        # The finally below closes the services exactly once.
        _exit_emit_refusal(store_read_refusal(table=exc.table, exc=exc.wrapped))
    except StoreBusyError:
        # Busy keeps the group mapping (the busy line).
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
        if services is not None:
            services.close()

    if refusal is not None or refused_cols:
        # A refusal still prints its explanation above, but automation must
        # see failure: exit 0 would let a blocked emission pass a gate.
        sys.exit(1)


@click.command(name="emit", context_settings=HELP_CONTEXT_SETTINGS)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["ddl", "cleanup-list"]),
    required=True,
    help="Output format: ddl or cleanup-list",
)
@click.option(
    "--dialect",
    default=None,
    help="SQL dialect for DDL quoting (e.g., duckdb, presto, mysql, bigquery, snowflake). Inferred from record.adapter if not set.",
)
@table_filter_option(
    help="Table to emit for; required when the store holds more than one table (default: latest record for the only table)"
)
@run_id_option("Run to emit for; must be the latest run for the table (default: latest run)")
@store_option(
    help="SQLite store: gates PRUNE columns on approval and adds approved REVIEW columns; resolved by flag, DATAPRUNE_STORE, or store.path in the config, and emit refuses with no store"
)
@config_option
@click.option(
    "--include-emitted",
    is_flag=True,
    default=False,
    help="Reprint instructions for already-EMITTED columns (requires a resolved store; records no new EMIT events)",
)
@click.option(
    "--acknowledge-unevaluated",
    "acknowledge_unevaluated",
    type=click.Choice(["lineage"]),
    default=None,
    help="Acknowledge one unevaluated guard and emit anyway (only 'lineage'); requires a non-empty --reason",
)
@click.option(
    "--reason",
    "-r",
    "reason",
    default=None,
    callback=validate_stored_text,
    help="Reason for --acknowledge-unevaluated; recorded in the store and printed (sanitized) in the emitted output",
)
@actor_option
@pass_command_context
def emit(
    command_ctx: CommandContext,
    output_format: str,
    dialect: str | None,
    store_path: str | None,
    config_path: str | None,
    table: str | None,
    run_id: str | None,
    include_emitted: bool,
    acknowledge_unevaluated: str | None,
    reason: str | None,
    actor: str | None,
):
    # The blank-looking line in the docstring below is Click's no-rewrap marker (a backspace).
    """Emit removal instructions for approved columns, from a stored scan.

    DataPrune never deletes — it emits instructions a human executes.
    Emitting records EMIT to EMITTED per column: EMITTED means removal instructions were
    produced, not that anything was deleted. Already-EMITTED columns print
    only with --include-emitted, and never record twice.

    
    Safety gates:
    - halted run → emits nothing but clear explanation
    - not_evaluated non-empty → emits explanation naming guards, not removal
    - not_applicable guards → emit with a visible WARNING naming them
    - empty funnel → ambiguous, refuses
    - approval → unapproved columns withheld
    - live keep-alive hold in the store → kept-on-request columns withheld, even if approved
    - --acknowledge-unevaluated lineage --reason <why> waives only the lineage
      gate (any other unevaluated guard still blocks) and records the
      acknowledgement in the store
    """
    return emit_removal_instructions(
        output_format=output_format,
        dialect=dialect,
        store_path=store_path,
        config_path=config_path,
        table=table,
        run_id=run_id,
        include_emitted=include_emitted,
        acknowledge_unevaluated=acknowledge_unevaluated,
        reason=reason,
        open_services=command_ctx.open_services,
        actor=actor,
    )

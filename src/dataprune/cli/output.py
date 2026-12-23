# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared CLI output helpers: the one Console, literal text, exit and summary helpers."""

from __future__ import annotations

import difflib
import os
import sys
from collections.abc import Collection, Iterable
from typing import IO, Any, NoReturn, cast

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX
    fcntl = None  # type: ignore[assignment]

import click
from rich.console import Console
from rich.segment import Segment
from rich.text import Text

from dataprune._output_guard import (
    GuardInstall as GuardInstall,
)
from dataprune._output_guard import (
    _best_effort_write,
    _ClosedStreamSink,
    _escape_chunk,
    _guard_inner,
    _installed_guard,
    _recorded_guard,
    _write_inner_tolerant,
    raw_writes,
)
from dataprune._output_guard import (
    _GuardedStream as _GuardedStream,
)
from dataprune._output_guard import (
    _silence_broken_stream as _silence_broken_stream,
)
from dataprune._output_guard import (
    best_effort_stdout as best_effort_stdout,
)
from dataprune._output_guard import (
    exact as exact,
)
from dataprune._output_guard import (
    install_output_guard as install_output_guard,
)
from dataprune._output_guard import (
    reset_stdout_cut as reset_stdout_cut,
)
from dataprune._output_guard import (
    stderr_cut_error as stderr_cut_error,
)
from dataprune._output_guard import (
    stdout_cut_error as stdout_cut_error,
)
from dataprune.adapters._contract import AdapterContractError
from dataprune.core.file_output import write_through_descriptor
from dataprune.core.text import escape_comment_text
from dataprune.services.errors import DecisionTargetReadError


def _escape_segment_text(text: str) -> str:
    """Guard escape for one complete string: line breaks stay structural."""
    escaped, _pending = _escape_chunk(text, final=True)
    return escaped


def _flush_guard_first() -> None:
    """Flush the installed guard's pending tail before a Rich write.

    Rich writes bypass the guard straight to its inner stream, so
    a pending tail (a trailing carriage return or flag prefix from
    an earlier guarded write) would otherwise land after the Rich
    output. Flushing first keeps the byte order. A guard hidden
    under a wrapper still flushes, through its recorded install.
    """
    guard = _installed_guard() or _recorded_guard("stdout")
    if guard is not None:
        guard.flush()


class _InnerStream:
    """Rich's file: the stream under the guard, resolved per write.

    Rich's own SGR passes through here untouched; segment text is
    sanitized by the console before it reaches this stream. Each
    write opens a validated window with its own text, so a wrapper
    forwarding that text back to the guard passes it to the
    original stream unescaped, and nothing else.
    """

    def write(self, text: str) -> int:
        def _write() -> int:
            _flush_guard_first()
            with raw_writes(text):
                inner = _guard_inner()
                if inner is None:
                    return len(text)
                _write_inner_tolerant(inner, text)
                return len(text)

        return _best_effort_write(_write, len(text), stream="stdout")

    def writelines(self, lines: Iterable[str]) -> None:
        pieces = list(lines)

        def _write() -> None:
            _flush_guard_first()
            with raw_writes("".join(pieces)):
                inner = _guard_inner()
                if inner is None:
                    return
                for line in pieces:
                    _write_inner_tolerant(inner, line)

        _best_effort_write(_write, None, stream="stdout")

    def flush(self) -> None:
        def _flush() -> None:
            # A flush carries no validated payload: anything a
            # wrapper forwards while flushing is escaped as usual.
            _flush_guard_first()
            inner = _guard_inner()
            if inner is None:
                return
            inner.flush()

        _best_effort_write(_flush, None, stream="stdout")

    def isatty(self) -> bool:
        try:
            return bool(_guard_inner().isatty())
        except (AttributeError, OSError, ValueError):
            return False

    def fileno(self):
        return _guard_inner().fileno()

    @property
    def encoding(self) -> str:
        return getattr(_guard_inner(), "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(_guard_inner(), "errors", None) or "backslashreplace"

    @property
    def buffer(self):
        return getattr(_guard_inner(), "buffer", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(_guard_inner(), name)


def stdout_is_usable() -> bool:
    """Whether stdout can carry output: False when fd 1 was closed or read-only.

    A stream with no real fd (a test runner, the closed-stream
    sink's callers) keeps the existence answer; only a real fd
    opened read-only is newly unusable.
    """
    inner = _guard_inner()
    if inner is None or isinstance(inner, _ClosedStreamSink):
        return False
    if fcntl is None:
        return True
    try:
        flags = fcntl.fcntl(inner.fileno(), fcntl.F_GETFL)
    except (AttributeError, OSError, ValueError):
        return True
    return flags & os.O_ACCMODE != os.O_RDONLY


def silence_broken_stdout(*, force: bool = False) -> None:
    """Point stdout at devnull so the shutdown flush cannot fail again.

    Only for a real broken pipe or a full device: without this,
    Python's shutdown flush fails a second time ("Exception
    ignored") and the exit code becomes 120 instead of 1.
    Best-effort and, without ``force``, pipe-only: captured or
    redirected stdout is left alone. ``force`` also silences a
    real redirected stdout (a full disk or /dev/full), where the
    failing write is on a regular file, not a pipe.
    """
    _silence_broken_stream(sys.stdout, force=force)


def silence_broken_stderr() -> None:
    """Point stderr at devnull so the shutdown flush cannot fail again.

    The stderr twin of `silence_broken_stdout`, for any fd type:
    when stderr shares the broken pipe (`2>&1`), or is a socket
    or a full device, the error line itself hits the failure,
    and without this the shutdown flush turns exit 1 into exit
    120. Call only after a stderr write has failed.
    """
    _silence_broken_stream(sys.stderr, force=True)


def write_to_descriptor(fd: int, data: bytes) -> None:
    """Write validated bytes through an already-open descriptor.

    Flushes the standard streams first so their buffered output
    lands before the bytes, then writes through the shared
    descriptor writer: nothing is opened, truncated or replaced.
    The caller passes validated bytes needing no guard escape:
    runs export JSONL comes from ``json.dumps`` with the default
    ``ensure_ascii``, so it is pure ASCII.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    write_through_descriptor(fd, data)


def exit_after_output_failure(message: str, *, code: int = 1) -> NoReturn:
    """Print a failure line to stderr and exit with ``code``.

    When the failing output is stdout, the line still goes to
    stderr whenever stderr works. When stderr itself is the
    broken stream, printing it fails too: silence stderr so
    the shutdown flush cannot turn the exit into 120.
    """
    try:
        stderr_status(message)
        sys.stderr.flush()
    except (OSError, ValueError):
        silence_broken_stderr()
    sys.exit(code)


class _SanitizingConsole(Console):
    """The one console: segment text sanitized, link styles dropped."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Rich freezes COLUMNS/LINES into _width/_height at
        # construction, but this console is built at import time,
        # before the stream it writes to exists. Clear the snapshot
        # only for a dimension the caller did not set explicitly,
        # so width, wrapping and terminal detection are measured
        # from the current target on every render, deferring to
        # Rich's own COLUMNS handling as before. An explicit width
        # or height is kept as given. A width frozen at import
        # (e.g. COLUMNS=80 in CI) otherwise crops panels whose
        # text only the current stream's width can wrap. Width and
        # height are keyword-only in Rich, so kwargs is the whole
        # explicit-size story.
        # If the installed Rich no longer stores the snapshot in
        # _width/_height, skip the clear for that dimension
        # instead of raising: this console is built at import
        # time, so raising would crash every CLI invocation on a
        # future Rich for behaviour that matters only in-process.
        # The width then stays frozen, and the tests are the
        # tripwire that fails loudly in CI.
        if kwargs.get("width") is None and hasattr(self, "_width"):
            self._width = None
        if kwargs.get("height") is None and hasattr(self, "_height"):
            self._height = None

    def render(self, renderable, options=None):
        for segment in super().render(renderable, options):
            if segment.control:
                yield segment
                continue
            style = segment.style
            if style is not None and getattr(style, "link", None):
                style = style.clear_meta_and_links()
            text = _escape_segment_text(segment.text)
            if text == segment.text and style is segment.style:
                yield segment
            else:
                yield Segment(text, style, segment.control)


console = _SanitizingConsole(
    emoji=False, markup=False, highlight=False, file=cast("IO[str]", _InnerStream())
)

# Rejection warnings this CLI invocation already printed: the
# unknown-adapter error then points at the warning instead of repeating
# the reason, so one invocation never prints it twice. Cleared in the
# group callback, so a later invocation (same process, e.g. tests)
# prints the reason again through whichever channel fires first.
PRINTED_REJECTION_WARNINGS: set[str] = set()


def rejection_suffix(name: str, rejected_entry_points: dict[str, str]) -> str:
    """Explain an unknown adapter when its entry point was rejected."""
    reason = rejected_entry_points.get(name)
    if not reason:
        return ""
    shown_name = escape_comment_text(name)
    if name in PRINTED_REJECTION_WARNINGS:
        return (
            f" An entry point named '{shown_name}' was rejected at "
            "registration (see the warning above)."
        )
    shown_reason = escape_comment_text(reason)
    return f" An entry point named '{shown_name}' was rejected at registration: {shown_reason}"


def literal_text(value: object, style: str = "") -> Text:
    """User data as literal console text: controls neutralized, else verbatim."""
    return Text(escape_comment_text(str(value)), style=style)


def print_adapter_warnings(caught) -> None:
    """Print captured adapter warnings as ``Warning:`` lines, escaped."""
    for entry in caught:
        shown = escape_comment_text(str(entry.message))
        console.print(Text(f"Warning: {shown}", style="yellow"))


def exit_adapter_instantiation_error(adapter_name: str, exc: Exception) -> NoReturn:
    """Clean exit 1 for an adapter that fails to construct: one line each, no traceback.

    Multi-line errors (for example the missing-value message) print one
    line each, indented, so no literal newline escape reaches the output.
    Each line is escaped on its own, so control characters stay escaped.
    The lines go to stderr: stdout is report output.
    """
    lines = str(exc).split("\n")
    stderr_status(
        "Failed to instantiate adapter "
        f"'{escape_comment_text(adapter_name)}': "
        f"{escape_comment_text(lines[0])}"
    )
    for line in lines[1:]:
        stderr_status(f"  {escape_comment_text(line)}")
    sys.exit(1)


def exit_contract_error(exc: AdapterContractError) -> NoReturn:
    """Clean exit 1 for a malformed hook result: one line, no traceback.

    Malformed hooks fail closed everywhere, never as a traceback: the
    contract error carries the user-facing message. The line goes to
    stderr: stdout is report output.
    """
    stderr_status(escape_comment_text(str(exc)))
    sys.exit(1)


def exit_decision_read_error(exc: DecisionTargetReadError) -> NoReturn:
    """Clean exit 1 for a failed decision-target listing: one line, no traceback.

    The error names the table and the listing error's type and
    message. The line goes to stderr: stdout is report output.
    Storage errors never reach here: they are mapped separately.
    """
    stderr_status(escape_comment_text(str(exc)))
    sys.exit(1)


def closest_name(name: str, candidates: Collection[str], *, cutoff: float = 0.6) -> str | None:
    """Closest candidate to ``name`` by spelling, or None when nothing is close."""
    matches = difflib.get_close_matches(name, sorted(candidates), n=1, cutoff=cutoff)
    return matches[0] if matches else None


def exit_no_evidence_card(column: str, table: str) -> NoReturn:
    """Single-card view for a column with no card: name it, exit 1."""
    stderr_status(
        "No evidence card for column "
        f"'{escape_comment_text(column)}' "
        f"in table '{escape_comment_text(table)}'."
    )
    sys.exit(1)


def stderr_status(message: str) -> None:
    """Plain-text status line on stderr: no markup, no wrapping."""
    click.echo(escape_comment_text(message), err=True, color=True)


def exit_usage(message: str) -> NoReturn:
    """Exit 2 with the message on stderr: the command line or config must change.

    Usage and config refusals — unknown flags, options, adapters or
    config keys, bad value formats, missing required input, and
    inputs that cannot be resolved — share this one path, so the
    exit code never depends on where the refusal was raised. A
    multi-line message prints one physical line per line, as
    ``exit_refusal`` does.
    """
    for line in message.split("\n"):
        stderr_status(line)
    sys.exit(2)


def exit_message(
    message: str, *, stderr: bool = True, style: str = "bold red", code: int = 1
) -> NoReturn:
    """Exit with one message line on stderr, or stdout when asked.

    Errors go to stderr by default: stdout is report output, and a
    piped consumer must never read an error as data. The message is
    escaped, so user data prints literally either way; escaping is
    idempotent, so a pre-escaped message prints the same.
    Control characters in the message print literally: use
    ``exit_refusal`` for multi-line refusal messages, whose
    newlines are structural line separators.

    Args:
        message: Line to print.
        stderr: Send the line to stderr (the default) instead of stdout.
        style: Rich style for the stdout line.
        code: Exit code: 1 for data, environment and state failures.
            Usage and config failures exit 2 through ``exit_usage``,
            which is the only caller that should pass 2.
    """
    if stderr:
        stderr_status(message)
    else:
        console.print(Text(escape_comment_text(message), style=style))
    sys.exit(code)


def exit_refusal(message: str) -> NoReturn:
    r"""Exit 1 with a multi-line refusal on stderr, one physical line per line.

    The message's newlines are structural separators (the refusal
    builder already escaped user-data newlines to literal ``\n``),
    so each line prints verbatim and unwrapped: refusal commands
    stay copy-pasteable instead of being hard-wrapped mid-command.
    """
    for line in message.split("\n"):
        stderr_status(line)
    sys.exit(1)


def _data_source_failure_line(failure: Any) -> str:
    """One per-check+table summary line for a grouped failure."""
    line = (
        f"  {failure.check} on table '{failure.table}': "
        f"{failure.column_count} column(s) not evaluated — {failure.cause}"
    )
    if (failure.cause_count or 0) > 1:
        line += f" ({failure.cause_count} distinct causes)"
    if failure.columns:
        line += f" (e.g. {', '.join(failure.columns)})"
    return line


def summarize_data_source_failures(
    results: list[Any], *, already_grouped: bool = False
) -> list[str]:
    """Stderr summary lines for data-source failures across scan results.

    Pure (no I/O): the scan prints each line with ``stderr_status``
    (which escapes user data). Grouped by (check, table): which
    checks, on which tables, how many columns, the cause (first one,
    with a distinct-cause count), and a bounded column sample — plus
    how to retry. Empty when no check failed. One line per check+table,
    never one per column: a table-wide outage is one line.

    ``already_grouped`` is for run records, which store grouped
    failures (regrouping would count only the sample, and the
    distinct-column total is unrecoverable, so no aggregate header).
    """
    from dataprune.core.models import DataSourceFailure, group_data_source_failures

    failures: list[DataSourceFailure] = []
    for result in results:
        failures.extend(
            DataSourceFailure.from_metadata(getattr(result, "data_source_failures", []))
        )
    grouped = failures if already_grouped else group_data_source_failures(failures)
    if not grouped:
        return []
    if already_grouped:
        lines: list[str] = []
    else:
        # Distinct affected columns across all checks (a column failed by
        # two checks counts once). Computed on the ungrouped input, where
        # every failure column is present.
        total_columns = len({(f.table, c) for f in failures for c in f.columns})
        lines = [
            f"Data-source failures: {len(grouped)} check(s) could not run, "
            f"{total_columns} column(s) affected."
        ]
    for failure in sorted(grouped, key=lambda f: (f.check, f.table)):
        lines.append(_data_source_failure_line(failure))
    lines.append(
        "Affected columns were kept / not evaluated. "
        "Re-run the scan once the data source is available."
    )
    return lines

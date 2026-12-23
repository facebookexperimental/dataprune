# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One CLI error boundary: escaped errors map to clean exits here.

A command lets an expected failure escape when it has nothing to add:
this module prints the mapped line and returns the exit code. Anything
it does not map returns None, and the caller re-raises, so unmapped
errors keep propagating to the unexpected-error report (or to the
in-process caller, which sees the raw exception).
"""

from __future__ import annotations

import os
import sys
import traceback
from collections.abc import Callable

from dataprune.adapters._contract import AdapterContractError
from dataprune.cli.output import silence_broken_stderr, stderr_status
from dataprune.cli.store import BUSY_MESSAGE, BUSY_READ_MESSAGE, RECORDED_MESSAGE
from dataprune.core.recommendations import SurrogateActorError
from dataprune.core.text import escape_comment_text
from dataprune.services.errors import DecisionRecordedUnconfirmedError, RunRecordTooNewError
from dataprune.storage.contracts import StoreBusyError, StoreReadOnlyError

#: Subcommands that never record: a busy store fails their read, so
#: they print the read wording, never "nothing was recorded".
READ_ONLY_SUBCOMMANDS = frozenset({"history", "checklist", "evidence"})


def _render_surrogate_actor(exc: SurrogateActorError, subcommand: str | None) -> int:
    stderr_status(str(exc))
    return 1


def _render_record_too_new(exc: RunRecordTooNewError, subcommand: str | None) -> int:
    stderr_status(str(exc))
    return 1


def _render_recorded_unconfirmed(
    exc: DecisionRecordedUnconfirmedError, subcommand: str | None
) -> int:
    stderr_status(RECORDED_MESSAGE)
    return 1


def _render_busy(exc: StoreBusyError, subcommand: str | None) -> int:
    read_only = subcommand in READ_ONLY_SUBCOMMANDS
    stderr_status(BUSY_READ_MESSAGE if read_only else BUSY_MESSAGE)
    return 1


def _render_read_only(exc: StoreReadOnlyError, subcommand: str | None) -> int:
    # Only a definitive read-only error earns the read-only line:
    # a non-definitive failure must not claim the store is
    # read-only, so it gets the generic store-read line.
    if exc.definitive:
        stderr_status("Store is read-only — make the store file and its directory writable")
    else:
        stderr_status(f"Store could not be read: {exc}")
    return 1


def _render_contract(exc: AdapterContractError, subcommand: str | None) -> int:
    # A malformed hook result fails closed as its one contract
    # line wherever it escapes a command, never through the
    # unexpected-error path; DATAPRUNE_DEBUG adds the traceback.
    stderr_status(escape_comment_text(str(exc)))
    print_debug_traceback(exc)
    return 1


#: The escaped-error table, in match order: each entry maps one error
#: type to the render that prints its line and returns its exit code.
_ESCAPED_ERRORS: tuple[tuple[type[BaseException], Callable[..., int]], ...] = (
    (SurrogateActorError, _render_surrogate_actor),
    (RunRecordTooNewError, _render_record_too_new),
    (DecisionRecordedUnconfirmedError, _render_recorded_unconfirmed),
    (StoreBusyError, _render_busy),
    (StoreReadOnlyError, _render_read_only),
    (AdapterContractError, _render_contract),
)


def map_escaped_error(exc: BaseException, *, subcommand: str | None) -> int | None:
    """Print the mapped line for an error a command let escape.

    Returns the exit code, or None when ``exc`` is not a mapped type
    and the caller must re-raise it. ``subcommand`` is the invoked
    top-level subcommand, which picks the busy wording.
    """
    for error_type, render in _ESCAPED_ERRORS:
        if isinstance(exc, error_type):
            return render(exc, subcommand)
    return None


def _unexpected_error_line(exc: BaseException) -> str:
    """One-line ``Error:`` summary for an unmapped exception."""
    try:
        message = str(exc)
    except Exception:
        message = ""
    if message:
        return f"Error: {type(exc).__name__}: {message}"
    return f"Error: {type(exc).__name__}"


def report_unexpected_error(exc: BaseException) -> int:
    """Print the one-line error for ``exc``, plus its traceback in debug mode.

    Never raises for an ordinary failure: an exception whose
    ``__str__`` raises and a broken stderr both still end at the
    caller's exit 1. Each write flushes, so a buffered failure
    surfaces here instead of at shutdown, and a failed write
    silences stderr so the shutdown flush cannot turn exit 1
    into exit 120. A Ctrl-C during the print is a
    ``BaseException`` and propagates, so the entry point's 130
    path still runs.
    """
    try:
        stderr_status(_unexpected_error_line(exc))
        sys.stderr.flush()
    except Exception:
        silence_broken_stderr()
    print_debug_traceback(exc)
    return 1


def print_debug_traceback(exc: BaseException) -> None:
    """Print ``exc``'s traceback on stderr when ``DATAPRUNE_DEBUG`` is set.

    A failed write silences stderr instead of raising, so the
    caller's exit code stands.
    """
    if os.environ.get("DATAPRUNE_DEBUG", "").strip().lower() in ("1", "true", "yes", "on"):
        try:
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
            sys.stderr.flush()
        except Exception:
            silence_broken_stderr()

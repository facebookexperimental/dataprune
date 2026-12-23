# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""State the outcome of a command in a test: code, stream, and message.

Checking only that some text appeared, or that a traceback did not,
passes when a command stops early for another reason. These helpers
check the outcome itself, and show the exit code and both streams
when it differs. Each one takes a Click test result, a
:class:`SubprocessResult`, a :class:`SubprocessPtyResult`, or a
captured :class:`subprocess.CompletedProcess`, so a test reads the
same however the command ran.

Use ``assert_ok`` when the command succeeds::

    assert_ok(cli_runner.invoke(cli, ["scan", "--config", str(cfg)]))

Use ``assert_refused`` when it refuses or fails cleanly. The message
is the specific reason this test is about, never a shared prefix: a
prefix also matches a refusal for another reason::

    result = cli_runner.invoke(cli, ["emit", "--format", "ddl"])
    assert_refused(result, message="Halted run: circuit breaker tripped")

Use ``assert_usage_error`` when the command line or the config must
change. That outcome is exit code 2; pass the message when the test
is about which input was rejected::

    result = cli_runner.invoke(cli, ["emit", "--format", "nope"])
    assert_usage_error(result, message="Invalid value for '--format'")

Refusals and usage errors print to stderr, since stdout is report
output, so a message is checked there. A result whose streams were
merged (Click 8.1 without separate capture, or a pseudo-terminal)
checks the merged text instead. Every helper also rejects an
unhandled exception and a printed traceback: a crash is not a clean
outcome with the right code. ``SystemExit`` is how Click reports an
exit, so it is not an unhandled exception.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import NamedTuple

from click.testing import Result

__all__ = [
    "CommandResult",
    "SubprocessPtyResult",
    "SubprocessResult",
    "assert_ok",
    "assert_refused",
    "assert_usage_error",
]

_STREAM_LIMIT = 4000
_TRACEBACK_HEADER = "Traceback (most recent call last)"


class SubprocessResult(NamedTuple):
    """One subprocess command: its exit code and captured streams.

    A named tuple, so ``code, out, err = result`` keeps working and
    ``result.code`` names the same values.

    Args:
        code: Exit code of the child.
        out: Captured stdout.
        err: Captured stderr.
    """

    code: int
    out: str
    err: str


class SubprocessPtyResult(NamedTuple):
    """One subprocess command on a pseudo-terminal.

    A terminal merges stdout and stderr, so there is one stream and
    no way to tell which side printed a line.

    Args:
        code: Exit code of the child.
        out: Captured terminal output, both streams merged.
    """

    code: int
    out: str


CommandResult = (
    Result
    | SubprocessResult
    | SubprocessPtyResult
    | subprocess.CompletedProcess[str]
    | subprocess.CompletedProcess[bytes]
)


@dataclass(frozen=True)
class _Outcome:
    code: int
    stdout: str
    stderr: str | None
    exception: BaseException | None = None


def _text(stream: str | bytes | None) -> str:
    """One captured subprocess stream as text."""
    if stream is None:
        raise TypeError("outcome helpers need captured stdout and stderr")
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="surrogateescape")
    return stream


def _outcome(result: CommandResult) -> _Outcome:
    """Normalize any accepted result to code, streams, and exception."""
    if isinstance(result, Result):
        try:
            stderr: str | None = result.stderr
        except ValueError:
            # Click 8.1 with mixed streams: stderr is in stdout.
            stderr = None
        return _Outcome(result.exit_code, result.stdout, stderr, result.exception)
    if isinstance(result, SubprocessResult):
        return _Outcome(result.code, result.out, result.err)
    if isinstance(result, SubprocessPtyResult):
        return _Outcome(result.code, result.out, None)
    if isinstance(result, subprocess.CompletedProcess):
        return _Outcome(result.returncode, _text(result.stdout), _text(result.stderr))
    raise TypeError(
        "outcome helpers take a Click result, SubprocessResult, "
        f"SubprocessPtyResult, or CompletedProcess, got {type(result).__name__}"
    )


def _shown(stream: str | None) -> str:
    """One stream for a failure message, bounded like the strict runner."""
    if stream is None:
        return "<not captured separately>"
    if len(stream) > _STREAM_LIMIT:
        return stream[:_STREAM_LIMIT] + "\n<stream truncated>"
    return stream


def _fail(outcome: _Outcome, problem: str) -> AssertionError:
    """A failure naming the problem, the exit code, and both streams."""
    return AssertionError(
        f"{problem}\n"
        f"exit_code={outcome.code}\n"
        f"stdout:\n{_shown(outcome.stdout)}\n"
        f"stderr:\n{_shown(outcome.stderr)}"
    )


def _check(result: CommandResult, *, code: int, message: str | None) -> None:
    """Check one exact outcome; the helpers name the code and the message."""
    if message is not None and not message:
        raise ValueError("message must not be empty: name the specific reason")
    outcome = _outcome(result)
    exception = outcome.exception
    if exception is not None and not isinstance(exception, SystemExit):
        raise _fail(
            outcome, f"the command raised an unhandled {type(exception).__name__}: {exception}"
        ) from exception
    if outcome.code != code:
        raise _fail(outcome, f"expected exit code {code}, got {outcome.code}")
    streams = outcome.stdout if outcome.stderr is None else outcome.stdout + outcome.stderr
    if _TRACEBACK_HEADER in streams:
        raise _fail(outcome, "the command printed a traceback")
    if message is not None:
        # Merged streams hold the refusal in stdout; separate ones put
        # it on stderr, and report output must never carry it instead.
        stream = outcome.stdout if outcome.stderr is None else outcome.stderr
        if message not in stream:
            where = "the merged output" if outcome.stderr is None else "stderr"
            raise _fail(outcome, f"{message!r} is not in {where}")


def assert_ok(result: CommandResult) -> None:
    """Assert that the command succeeded.

    Args:
        result: Click, subprocess, pseudo-terminal, or completed-process
            result to check.

    Raises:
        AssertionError: The exit code is not 0, the command raised an
            unhandled exception, or it printed a traceback. The failure
            shows the exit code and both streams.
        TypeError: The result is none of the accepted types, or a
            completed process did not capture its streams.
    """
    _check(result, code=0, message=None)


def assert_refused(result: CommandResult, *, code: int = 1, message: str) -> None:
    """Assert that the command refused cleanly, for the stated reason.

    Args:
        result: Click, subprocess, pseudo-terminal, or completed-process
            result to check.
        code: Exact non-zero exit code the refusal uses; 1 unless the
            command documents another.
        message: Specific refusal text, checked on stderr (or on the
            merged output when the streams were not captured apart).
            Name the reason, never a prefix shared with other refusals.

    Raises:
        AssertionError: The exit code differs, the message is absent
            from stderr, the command raised an unhandled exception, or
            it printed a traceback. The failure shows the exit code
            and both streams.
        TypeError: The result is none of the accepted types, or a
            completed process did not capture its streams.
        ValueError: ``code`` is 0, or ``message`` is empty.
    """
    if code == 0:
        raise ValueError("assert_refused needs a non-zero exit code; use assert_ok for success")
    _check(result, code=code, message=message)


def assert_usage_error(result: CommandResult, *, message: str | None = None) -> None:
    """Assert that the command line or the config must change.

    Args:
        result: Click, subprocess, pseudo-terminal, or completed-process
            result to check.
        message: Specific text naming the rejected input, checked on
            stderr (or on the merged output when the streams were not
            captured apart). None checks no message.

    Raises:
        AssertionError: The exit code is not 2, a given message is
            absent from stderr, the command raised an unhandled
            exception, or it printed a traceback. The failure shows
            the exit code and both streams.
        TypeError: The result is none of the accepted types, or a
            completed process did not capture its streams.
        ValueError: ``message`` is empty.
    """
    _check(result, code=2, message=message)

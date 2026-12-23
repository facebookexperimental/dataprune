# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A CliRunner that fails the test when the command crashes.

Click's ``CliRunner.invoke`` catches an unhandled exception, stores
it in ``result.exception``, and reports exit code 1. A test that
checks only output text or a non-zero exit then passes on a crash,
because a crash and a clean refusal look alike from the outside.

``StrictCliRunner`` keeps Click's behavior for handled outcomes and
removes the hiding place for crashes: an ``invoke`` whose result
carries an exception other than ``SystemExit`` fails at the call,
with the swallowed traceback in the failure message. Click turns
handled errors (``ClickException``, ``UsageError``, ``Abort``, an
interrupt, and a command's own ``SystemExit``) into a ``SystemExit``
result, so refusals and usage errors keep passing exactly as
before.

A test that expects the command itself to raise says so explicitly::

    result = runner.invoke(cli, args, expect_exception=RuntimeError)

The expected form still fails when a different exception escapes or
when nothing raises, so the expectation cannot pass vacuously.
``catch_exceptions=False`` keeps Click's meaning and lets the
exception propagate to a surrounding ``pytest.raises``.

The constructor is Click's, unchanged: a bare ``StrictCliRunner()``
captures stdout and stderr exactly as a bare ``CliRunner()`` did on
the installed Click version. Use the ``cli_runner`` fixture when a
test reads ``.stdout`` or ``.stderr``; the fixture separates the
streams on Click 8.1 as well.
"""

from __future__ import annotations

import traceback
from typing import Any

from click.testing import CliRunner

_STREAM_LIMIT = 4000


def _stream_text(result: Any, name: str) -> str:
    """One captured stream as text, or a note when it is not separate."""
    try:
        text = getattr(result, name)
    except ValueError:
        # Click 8.1 with mixed streams: .stderr is not captured alone.
        return "<not captured separately>"
    if len(text) > _STREAM_LIMIT:
        return text[:_STREAM_LIMIT] + "\n<stream truncated>"
    return text


def _expected_names(expect_exception: Any) -> str:
    """Readable names for an expected exception type or tuple of types."""
    if isinstance(expect_exception, tuple):
        return " or ".join(item.__name__ for item in expect_exception)
    return expect_exception.__name__


def _check_expected(expect_exception: Any) -> None:
    """Reject an expectation that names no exception class."""
    candidates = expect_exception if isinstance(expect_exception, tuple) else (expect_exception,)
    if not candidates or not all(
        isinstance(item, type) and issubclass(item, BaseException) for item in candidates
    ):
        raise TypeError(
            "expect_exception must be an exception class or a tuple of "
            f"exception classes, got {expect_exception!r}"
        )


class StrictCliRunner(CliRunner):
    """CliRunner whose ``invoke`` fails on an unhandled exception.

    Every Click constructor and ``invoke`` argument keeps its Click
    meaning. The one addition is the ``expect_exception`` keyword
    on ``invoke``, for tests whose subject is the raise itself.
    """

    def invoke(self, *args: Any, expect_exception: Any = None, **kwargs: Any):
        """Run a command and fail if it raises unexpectedly.

        Args:
            *args: Positional arguments for ``CliRunner.invoke``
                (the command, its arguments, and any further Click
                positional parameters).
            expect_exception: An exception class, or a tuple of
                exception classes, that the test expects the
                command to raise. The invocation fails when a
                different exception escapes or when nothing raises.
            **kwargs: Keyword arguments for ``CliRunner.invoke``
                (``input``, ``env``, ``catch_exceptions``,
                ``color``, and command parameters).

        Returns:
            The Click test result, when the command exited through
            Click's handling or raised an expected exception.

        Raises:
            AssertionError: The command raised an exception that is
                not a ``SystemExit`` and not an expected exception,
                or an expected exception did not occur.
            TypeError: ``expect_exception`` names no exception class.
        """
        if expect_exception is not None:
            _check_expected(expect_exception)
        result = super().invoke(*args, **kwargs)
        exception = result.exception
        if expect_exception is not None:
            if exception is not None and isinstance(exception, expect_exception):
                return result
            raise AssertionError(
                f"expected the command to raise {_expected_names(expect_exception)}, "
                f"but it exited with code {result.exit_code} and exception "
                f"{exception!r}\n"
                f"stdout:\n{_stream_text(result, 'stdout')}\n"
                f"stderr:\n{_stream_text(result, 'stderr')}"
            ) from exception
        if exception is None or isinstance(exception, SystemExit):
            return result
        swallowed = "".join(
            traceback.format_exception(type(exception), exception, exception.__traceback__)
        )
        raise AssertionError(
            f"the command raised an unhandled "
            f"{type(exception).__name__}: {exception}\n"
            f"exit_code={result.exit_code}\n"
            f"{swallowed}"
            f"stdout:\n{_stream_text(result, 'stdout')}\n"
            f"stderr:\n{_stream_text(result, 'stderr')}\n"
            f"Pass expect_exception={type(exception).__name__} only when "
            "this test expects the command to raise."
        ) from exception

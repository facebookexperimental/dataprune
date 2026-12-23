# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The strict runner fails a test whose command crashes.

Click stores an unhandled exception in ``result.exception`` and
reports exit code 1, so output-only assertions pass on a crash.
These tests pin the replacement behavior: handled outcomes return
their result, an unhandled exception fails at the ``invoke`` call
with its traceback shown, and an expected raise must be stated.
"""

from __future__ import annotations

import click
import pytest
from strict_cli_runner import StrictCliRunner


@click.command()
def _ok() -> None:
    click.echo("done")


@click.command()
def _exit_three() -> None:
    raise SystemExit(3)


@click.command()
def _handled() -> None:
    raise click.ClickException("refused cleanly")


@click.command()
def _usage() -> None:
    raise click.UsageError("bad usage")


@click.command()
def _crash() -> None:
    raise RuntimeError("kaboom")


def test_clean_exit_returns_the_result() -> None:
    result = StrictCliRunner().invoke(_ok, [])
    assert result.exit_code == 0
    assert result.exception is None
    assert "done" in result.output


def test_system_exit_is_not_a_crash() -> None:
    result = StrictCliRunner().invoke(_exit_three, [])
    assert result.exit_code == 3
    assert isinstance(result.exception, SystemExit)


def test_handled_click_errors_are_not_crashes() -> None:
    refused = StrictCliRunner().invoke(_handled, [])
    assert refused.exit_code == 1
    assert isinstance(refused.exception, SystemExit)

    usage = StrictCliRunner().invoke(_usage, [])
    assert usage.exit_code == 2
    assert isinstance(usage.exception, SystemExit)


def test_unhandled_exception_fails_with_its_traceback() -> None:
    with pytest.raises(AssertionError) as raised:
        StrictCliRunner().invoke(_crash, [])
    message = str(raised.value)
    assert "RuntimeError: kaboom" in message
    assert "Traceback (most recent call last)" in message
    assert "raise RuntimeError" in message
    assert "exit_code=1" in message


def test_expect_exception_accepts_the_expected_raise() -> None:
    result = StrictCliRunner().invoke(_crash, [], expect_exception=RuntimeError)
    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "kaboom"


def test_expect_exception_tuple_accepts_a_listed_raise() -> None:
    result = StrictCliRunner().invoke(_crash, [], expect_exception=(ValueError, RuntimeError))
    assert isinstance(result.exception, RuntimeError)


def test_expect_exception_rejects_a_different_raise() -> None:
    with pytest.raises(AssertionError, match="expected the command to raise ValueError"):
        StrictCliRunner().invoke(_crash, [], expect_exception=ValueError)


def test_expect_exception_rejects_a_clean_exit() -> None:
    with pytest.raises(AssertionError, match="expected the command to raise RuntimeError"):
        StrictCliRunner().invoke(_ok, [], expect_exception=RuntimeError)


def test_expect_exception_rejects_a_system_exit() -> None:
    with pytest.raises(AssertionError, match="expected the command to raise RuntimeError"):
        StrictCliRunner().invoke(_exit_three, [], expect_exception=RuntimeError)


def test_expect_exception_must_name_an_exception_class() -> None:
    with pytest.raises(TypeError, match="expect_exception must be an exception class"):
        StrictCliRunner().invoke(_crash, [], expect_exception=42)


def test_catch_exceptions_false_still_propagates() -> None:
    with pytest.raises(RuntimeError, match="kaboom"):
        StrictCliRunner().invoke(_crash, [], catch_exceptions=False)


def test_fixture_returns_a_strict_runner_with_separate_streams(cli_runner) -> None:
    assert isinstance(cli_runner, StrictCliRunner)
    result = cli_runner.invoke(_handled, [])
    assert result.exit_code == 1
    assert "refused cleanly" in result.stderr
    assert result.stdout == ""


def test_fixture_fails_on_a_crash(cli_runner) -> None:
    with pytest.raises(AssertionError, match="RuntimeError: kaboom"):
        cli_runner.invoke(_crash, [])

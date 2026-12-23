# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Outcome helpers check the exact code, the stream, and the message.

A refusal that exits with another code, prints its message as report
output, or refuses for another reason must not pass. The same helpers
take in-process and subprocess results, so a test states its outcome
once, however the command ran.
"""

from __future__ import annotations

import inspect
import subprocess
from pathlib import Path

import click
import pytest
from helpers import make_run_record, seed_run
from outcomes import (
    SubprocessPtyResult,
    SubprocessResult,
    assert_ok,
    assert_refused,
    assert_usage_error,
)
from output_safety_harness import run_subprocess, run_subprocess_pty
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

_TRACEBACK = "Traceback (most recent call last):"


@click.command()
def _ok() -> None:
    click.echo("report")
    click.echo("note", err=True)


@click.command()
def _exit_zero() -> None:
    raise SystemExit(0)


@click.command()
def _refused() -> None:
    click.echo("partial report")
    click.echo("the store is busy", err=True)
    raise SystemExit(1)


@click.command()
def _refused_with_code_three() -> None:
    click.echo("a notification failed", err=True)
    raise SystemExit(3)


@click.command()
def _refusal_on_stdout() -> None:
    click.echo("the store is busy")
    raise SystemExit(1)


@click.command()
def _usage() -> None:
    raise click.UsageError("the limit is too large")


@click.command()
def _crash() -> None:
    click.echo("before the crash")
    click.echo("a warning", err=True)
    raise RuntimeError("kaboom")


@click.command()
@click.argument("code", type=int)
def _printed_traceback(code: int) -> None:
    click.echo("the store is busy", err=True)
    click.echo(_TRACEBACK, err=True)
    raise SystemExit(code)


def _failure(call) -> str:
    with pytest.raises(AssertionError) as raised:
        call()
    return str(raised.value)


def test_assert_ok_accepts_a_clean_result(cli_runner) -> None:
    assert_ok(cli_runner.invoke(_ok, []))
    # SystemExit is how Click reports an exit, not an unhandled error.
    assert_ok(cli_runner.invoke(_exit_zero, []))


def test_assert_ok_rejects_a_refusal_and_shows_both_streams(cli_runner) -> None:
    result = cli_runner.invoke(_refused, [])
    message = _failure(lambda: assert_ok(result))
    assert "expected exit code 0, got 1" in message
    assert "stdout:\npartial report\n" in message
    assert "stderr:\nthe store is busy\n" in message


def test_assert_refused_checks_the_specific_message_on_stderr(cli_runner) -> None:
    result = cli_runner.invoke(_refused, [])
    assert_refused(result, message="the store is busy")
    _failure(lambda: assert_refused(result, message="the store is missing"))


def test_assert_refused_checks_the_exact_code(cli_runner) -> None:
    result = cli_runner.invoke(_refused_with_code_three, [])
    assert_refused(result, code=3, message="a notification failed")
    message = _failure(lambda: assert_refused(result, message="a notification failed"))
    assert "expected exit code 1, got 3" in message
    assert "stderr:\na notification failed\n" in message


def test_assert_refused_rejects_the_message_as_report_output(cli_runner) -> None:
    result = cli_runner.invoke(_refusal_on_stdout, [])
    message = _failure(lambda: assert_refused(result, message="the store is busy"))
    assert "is not in stderr" in message
    assert "stdout:\nthe store is busy\n" in message


def test_assert_usage_error_is_code_two_with_an_optional_message(cli_runner) -> None:
    result = cli_runner.invoke(_usage, [])
    assert_usage_error(result)
    assert_usage_error(result, message="the limit is too large")
    _failure(lambda: assert_usage_error(result, message="another problem"))
    refused = cli_runner.invoke(_refused, [])
    message = _failure(lambda: assert_usage_error(refused))
    assert "expected exit code 2, got 1" in message


def test_every_helper_rejects_an_unhandled_exception(cli_runner) -> None:
    result = cli_runner.invoke(_crash, [], expect_exception=RuntimeError)
    for message in (
        _failure(lambda: assert_ok(result)),
        _failure(lambda: assert_refused(result, message="a warning")),
        _failure(lambda: assert_usage_error(result)),
    ):
        assert "unhandled RuntimeError: kaboom" in message
        assert "exit_code=1" in message
        assert "stdout:\nbefore the crash\n" in message
        assert "stderr:\na warning\n" in message


def test_every_helper_rejects_a_printed_traceback(cli_runner) -> None:
    ok = cli_runner.invoke(_printed_traceback, ["0"])
    refused = cli_runner.invoke(_printed_traceback, ["1"])
    usage = cli_runner.invoke(_printed_traceback, ["2"])
    assert "printed a traceback" in _failure(lambda: assert_ok(ok))
    assert "printed a traceback" in _failure(
        lambda: assert_refused(refused, message="the store is busy")
    )
    assert "printed a traceback" in _failure(
        lambda: assert_usage_error(usage, message="the store is busy")
    )


def test_a_message_must_say_something(cli_runner) -> None:
    result = cli_runner.invoke(_refused, [])
    with pytest.raises(ValueError, match="message must not be empty"):
        assert_refused(result, message="")
    with pytest.raises(ValueError, match="message must not be empty"):
        assert_usage_error(result, message="")


def test_a_refusal_needs_a_non_zero_code(cli_runner) -> None:
    result = cli_runner.invoke(_ok, [])
    with pytest.raises(ValueError, match="non-zero exit code; use assert_ok"):
        assert_refused(result, code=0, message="note")


def test_mixed_click_streams_still_check_the_message() -> None:
    if "mix_stderr" not in inspect.signature(StrictCliRunner.__init__).parameters:
        pytest.skip("this Click version always captures the streams separately")
    result = StrictCliRunner(mix_stderr=True).invoke(_refused, [])
    assert_refused(result, message="the store is busy")
    message = _failure(lambda: assert_refused(result, message="another reason"))
    assert "stderr:\n<not captured separately>" in message


def test_subprocess_result_unpacks_and_takes_every_helper() -> None:
    result = SubprocessResult(code=1, out="partial report\n", err="the store is busy\n")
    code, out, err = result
    assert (code, out, err) == (1, "partial report\n", "the store is busy\n")
    assert_refused(result, message="the store is busy")
    assert_ok(SubprocessResult(0, "report\n", ""))
    assert_usage_error(SubprocessResult(2, "", "bad limit\n"), message="bad limit")
    message = _failure(lambda: assert_ok(result))
    assert "stdout:\npartial report\n" in message
    assert "stderr:\nthe store is busy\n" in message


def test_pty_result_keeps_its_merged_stream() -> None:
    result = SubprocessPtyResult(code=1, out="the store is busy\n")
    assert tuple(result) == (1, "the store is busy\n")
    assert_refused(result, message="the store is busy")
    assert "not captured separately" in _failure(lambda: assert_ok(result))


def test_completed_process_results_take_the_helpers() -> None:
    text = subprocess.CompletedProcess([], 1, stdout="", stderr="the store is busy\n")
    assert_refused(text, message="the store is busy")
    raw = subprocess.CompletedProcess([], 0, stdout=b"report\n", stderr=b"")
    assert_ok(raw)
    uncaptured = subprocess.CompletedProcess([], 0)
    with pytest.raises(TypeError, match="captured stdout and stderr"):
        assert_ok(uncaptured)


def test_run_subprocess_returns_the_named_result(tmp_path: Path) -> None:
    result = run_subprocess(["--help"], tmp_path)
    assert isinstance(result, SubprocessResult)
    code, out, err = result
    assert (code, out, err) == (result.code, result.out, result.err)
    assert_ok(result)


def test_run_subprocess_pty_returns_the_named_result(tmp_path: Path) -> None:
    result = run_subprocess_pty(["--help"], tmp_path)
    assert isinstance(result, SubprocessPtyResult)
    code, out = result
    assert (code, out) == (result.code, result.out)
    assert_ok(result)


def test_a_real_refusal_and_usage_error(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    seed_run(
        store,
        make_run_record(["a"], halted=True, halt_reason="circuit breaker tripped"),
    )
    refused = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert_refused(refused, message="Halted run: circuit breaker tripped")
    assert refused.stdout == ""

    usage = cli_runner.invoke(
        cli, ["runs", "list", "-n", "99999999999999999999", "--store", str(store)]
    )
    assert_usage_error(usage, message="--limit must be at most")

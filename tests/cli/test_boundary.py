# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The CLI error boundary module: one table maps every escaped error.

``map_escaped_error`` prints the mapped line and returns the exit
code, or returns None for an unmapped error. ``report_unexpected_error``
prints the one ``Error:`` line for the rest, with the traceback only
under ``DATAPRUNE_DEBUG``.
"""

from __future__ import annotations

import sqlite3
import sys

import click
import pytest

from dataprune.adapters._contract import AdapterContractError
from dataprune.cli.boundary import map_escaped_error, report_unexpected_error
from dataprune.cli.store import BUSY_MESSAGE, BUSY_READ_MESSAGE, RECORDED_MESSAGE
from dataprune.core.recommendations import SurrogateActorError
from dataprune.services.errors import DecisionRecordedUnconfirmedError, RunRecordTooNewError
from dataprune.storage.contracts import StoreBusyError, StoreReadOnlyError, StoreUnavailableError


def _raised(exc: BaseException) -> BaseException:
    """The exception with a traceback, as a genuinely escaped error has."""
    try:
        raise exc
    except BaseException as caught:
        return caught


def test_surrogate_actor_prints_its_line(capsys) -> None:
    exc = SurrogateActorError("actor 'bad\ud800name' holds a lone surrogate")
    assert map_escaped_error(exc, subcommand="approve") == 1
    captured = capsys.readouterr()
    assert captured.err == "actor 'bad\\ud800name' holds a lone surrogate\n"
    assert captured.out == ""


def test_too_new_run_record_prints_its_line(capsys) -> None:
    exc = RunRecordTooNewError("run1", "t", 2)
    assert map_escaped_error(exc, subcommand="history") == 1
    captured = capsys.readouterr()
    assert captured.err == str(exc) + "\n"
    assert captured.out == ""


def test_recorded_unconfirmed_prints_the_recorded_line(capsys) -> None:
    assert map_escaped_error(DecisionRecordedUnconfirmedError(), subcommand="approve") == 1
    captured = capsys.readouterr()
    assert captured.err == RECORDED_MESSAGE + "\n"
    assert captured.out == ""


@pytest.mark.parametrize("subcommand", ["approve", "emit", "hold", "runs", None])
def test_busy_write_command_prints_the_busy_line(capsys, subcommand: str | None) -> None:
    exc = StoreBusyError(sqlite3.OperationalError("database is locked"))
    assert map_escaped_error(exc, subcommand=subcommand) == 1
    captured = capsys.readouterr()
    assert captured.err == BUSY_MESSAGE + "\n"
    assert captured.out == ""


@pytest.mark.parametrize("subcommand", ["history", "checklist", "evidence"])
def test_busy_read_command_prints_the_read_line(capsys, subcommand: str) -> None:
    exc = StoreBusyError(sqlite3.OperationalError("database is locked"))
    assert map_escaped_error(exc, subcommand=subcommand) == 1
    captured = capsys.readouterr()
    assert captured.err == BUSY_READ_MESSAGE + "\n"
    assert captured.out == ""


def test_definitive_read_only_prints_the_read_only_line(capsys) -> None:
    exc = StoreReadOnlyError(sqlite3.OperationalError("readonly"), definitive=True)
    assert map_escaped_error(exc, subcommand="approve") == 1
    captured = capsys.readouterr()
    assert captured.err == "Store is read-only — make the store file and its directory writable\n"
    assert captured.out == ""


def test_non_definitive_read_only_prints_the_generic_line(capsys) -> None:
    exc = StoreReadOnlyError(
        sqlite3.OperationalError("unable to open database file"), definitive=False
    )
    assert map_escaped_error(exc, subcommand="approve") == 1
    captured = capsys.readouterr()
    assert captured.err == f"Store could not be read: {exc}\n"
    assert captured.out == ""


def test_contract_error_prints_its_line_without_a_traceback(capsys, monkeypatch) -> None:
    monkeypatch.delenv("DATAPRUNE_DEBUG", raising=False)
    exc = AdapterContractError("Adapter 'x': hook 'y' must be a tuple")
    assert map_escaped_error(exc, subcommand="scan") == 1
    captured = capsys.readouterr()
    assert captured.err == str(exc) + "\n"
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_contract_error_adds_a_traceback_in_debug_mode(capsys, monkeypatch) -> None:
    monkeypatch.setenv("DATAPRUNE_DEBUG", "1")
    exc = _raised(AdapterContractError("Adapter 'x': hook 'y' must be a tuple"))
    assert map_escaped_error(exc, subcommand="scan") == 1
    err = capsys.readouterr().err
    assert err.startswith(str(exc) + "\n")
    assert "Traceback (most recent call last)" in err


def test_unmapped_error_returns_none_with_no_output(capsys) -> None:
    assert map_escaped_error(ValueError("boom"), subcommand="approve") is None
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_unmapped_parent_of_a_mapped_error_returns_none(capsys) -> None:
    # Busy is an unavailable subtype, but a plain unavailable store
    # is not mapped: only the table's own entries match.
    exc = StoreUnavailableError(sqlite3.OperationalError("no such table"))
    assert map_escaped_error(exc, subcommand="approve") is None
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


def test_exit_and_interrupt_pass_through_unmapped(capsys) -> None:
    assert map_escaped_error(click.exceptions.Exit(1), subcommand="approve") is None
    assert map_escaped_error(KeyboardInterrupt(), subcommand="approve") is None
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == ""


class _RaisingStrError(RuntimeError):
    """Error whose message cannot be read."""

    def __str__(self) -> str:
        raise ValueError("message unavailable")


def test_unexpected_error_exits_1_with_one_line(capsys) -> None:
    assert report_unexpected_error(RuntimeError("boom")) == 1
    captured = capsys.readouterr()
    assert captured.err == "Error: RuntimeError: boom\n"
    assert captured.out == ""


def test_unexpected_error_with_empty_message_names_the_type(capsys) -> None:
    assert report_unexpected_error(RuntimeError()) == 1
    assert capsys.readouterr().err == "Error: RuntimeError\n"


def test_error_whose_str_raises_still_exits_1(capsys) -> None:
    assert report_unexpected_error(_RaisingStrError("hidden")) == 1
    assert capsys.readouterr().err == "Error: _RaisingStrError\n"


def test_multiline_message_stays_one_physical_line(capsys) -> None:
    assert report_unexpected_error(RuntimeError("first\nsecond")) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "first" in err and "second" in err


@pytest.mark.parametrize("value", ["1", "true", "YES", "on", " On "])
def test_debug_env_adds_the_traceback(monkeypatch, capsys, value: str) -> None:
    monkeypatch.setenv("DATAPRUNE_DEBUG", value)
    assert report_unexpected_error(_raised(RuntimeError("boom"))) == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: RuntimeError: boom\n")
    assert "Traceback (most recent call last)" in err
    assert "RuntimeError: boom" in err


@pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
def test_non_debug_env_values_hide_the_traceback(monkeypatch, capsys, value: str) -> None:
    monkeypatch.setenv("DATAPRUNE_DEBUG", value)
    assert report_unexpected_error(RuntimeError("boom")) == 1
    assert "Traceback" not in capsys.readouterr().err


class _BrokenStderr:
    """Stderr whose writes fail the way a broken pipe does."""

    def write(self, text: str) -> int:
        raise OSError("broken pipe")

    def flush(self) -> None:
        raise OSError("broken pipe")


def test_broken_stderr_still_exits_1(monkeypatch) -> None:
    monkeypatch.setattr(sys, "stderr", _BrokenStderr())
    monkeypatch.setenv("DATAPRUNE_DEBUG", "1")
    assert report_unexpected_error(RuntimeError("boom")) == 1


class _InterruptingStderr:
    """Stderr that delivers Ctrl-C while the error line is written."""

    def write(self, text: str) -> int:
        raise KeyboardInterrupt

    def flush(self) -> None:
        raise KeyboardInterrupt


def test_ctrl_c_during_the_handler_still_interrupts(monkeypatch) -> None:
    monkeypatch.setattr(sys, "stderr", _InterruptingStderr())
    with pytest.raises(KeyboardInterrupt):
        report_unexpected_error(RuntimeError("boom"))

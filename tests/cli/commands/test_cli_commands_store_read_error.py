# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The shared read-error mapping exits with each error kind's line."""

from __future__ import annotations

import pytest

from dataprune.cli.store import BUSY_MESSAGE, BUSY_READ_MESSAGE, exit_store_read_error
from dataprune.core.runs import StoredRunError
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreTooNewError,
    StoreUnavailableError,
    StoreUnreadableError,
)


def _exited_with(
    exc: BaseException, *, read_only: bool = False, stderr: bool | None = None
) -> None:
    kwargs: dict[str, object] = {"read_only": read_only}
    if stderr is not None:
        kwargs["stderr"] = stderr
    with pytest.raises(SystemExit) as excinfo:
        exit_store_read_error("store.db", exc, **kwargs)  # type: ignore[arg-type]
    assert excinfo.value.code == 1


def test_busy_exits_with_busy_message(capsys: pytest.CaptureFixture[str]) -> None:
    _exited_with(StoreBusyError("database is locked"))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert BUSY_MESSAGE in captured.err
    assert BUSY_READ_MESSAGE not in captured.err


def test_busy_read_only_exits_with_read_wording(capsys: pytest.CaptureFixture[str]) -> None:
    _exited_with(StoreBusyError("database is locked"), read_only=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert BUSY_READ_MESSAGE in captured.err


def test_read_only_exits_with_read_only_line(capsys: pytest.CaptureFixture[str]) -> None:
    _exited_with(StoreReadOnlyError("read-only", definitive=True))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "store is read-only" in captured.err
    _exited_with(StoreReadOnlyError("read-only", definitive=True), stderr=False)
    assert "store is read-only" in capsys.readouterr().out


@pytest.mark.parametrize(
    "exc",
    [
        StoreUnreadableError("corrupt"),
        StoreTooNewError("written by a newer build"),
        StoredRunError("stored run record is corrupt"),
    ],
)
def test_unreadable_errors_exit_with_could_not_be_read(
    exc: BaseException, capsys: pytest.CaptureFixture[str]
) -> None:
    _exited_with(exc)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "could not be read" in captured.err


def test_stderr_channel_leaves_stdout_empty(capsys: pytest.CaptureFixture[str]) -> None:
    _exited_with(StoreUnreadableError("corrupt"), stderr=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "could not be read" in captured.err


def test_stderr_busy_uses_read_wording(capsys: pytest.CaptureFixture[str]) -> None:
    _exited_with(StoreBusyError("database is locked"), read_only=True, stderr=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert BUSY_READ_MESSAGE in captured.err


def test_other_errors_propagate() -> None:
    with pytest.raises(StoreUnavailableError):
        exit_store_read_error("store.db", StoreUnavailableError("disk I/O error"))
    with pytest.raises(ValueError):
        exit_store_read_error("store.db", ValueError("boom"))

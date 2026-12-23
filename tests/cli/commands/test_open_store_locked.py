# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Opening a locked store prints the busy line and exits 1."""

from __future__ import annotations

import sqlite3

import pytest

from dataprune.cli.store import open_services_or_exit
from dataprune.storage.contracts import StoreBusyError


def _locked_services_factory(
    path: object,
    *,
    read_only: bool = False,
    busy_timeout_seconds: float | None = None,
    resolver=None,
) -> None:
    raise StoreBusyError(sqlite3.OperationalError("database is locked"))


def test_open_services_locked_factory_keeps_could_not_be_opened(capsys: pytest.CaptureFixture):
    """A store busy at open keeps the "could not be opened" prefix."""
    with pytest.raises(SystemExit) as exc:
        open_services_or_exit("some.db", open_services=_locked_services_factory)
    assert exc.value.code == 1
    out = capsys.readouterr().err
    assert "Store at some.db could not be opened:" in out
    assert "store is busy" in out

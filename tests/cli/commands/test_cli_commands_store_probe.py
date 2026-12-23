# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The shared store probe exits with the same lines the commands printed inline."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataprune.cli import store as store_module
from dataprune.cli.store import require_store_present


def test_missing_store_exits_with_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        require_store_present(str(tmp_path / "missing.db"))
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Store not found" in captured.err
    assert "run `dataprune scan --store PATH` first" in captured.err


def test_missing_store_with_suffix_names_the_fix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        require_store_present(
            str(tmp_path / "missing.db"),
            not_found_suffix="no runs have been recorded to it",
        )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no runs have been recorded to it" in captured.err


def test_probe_error_exits_with_could_not_be_opened(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        store_module, "probe_path", lambda path: (False, OSError("permission denied"))
    )
    with pytest.raises(SystemExit) as excinfo:
        require_store_present("locked/store.db")
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "could not be opened: permission denied" in captured.err


def test_probe_failure_to_stderr_leaves_stdout_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        require_store_present(str(tmp_path / "missing.db"), stderr=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Store not found" in captured.err


def test_no_suffix_reports_bare_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        require_store_present(str(tmp_path / "missing.db"), not_found_suffix=None)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == f"Store not found: {tmp_path / 'missing.db'}"


def test_not_found_channel_can_differ_from_probe_channel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        require_store_present(
            str(tmp_path / "missing.db"),
            stderr=True,
            not_found_suffix="no runs have been recorded to it",
            not_found_stderr=False,
        )
    captured = capsys.readouterr()
    assert "no runs have been recorded to it" in captured.out
    assert captured.err == ""

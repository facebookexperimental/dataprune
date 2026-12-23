# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A corrupt stored scan record refuses in plain words, naming the scan as the fix."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run

from dataprune.cli.app import cli


def _corrupt_store(tmp_path: Path) -> Path:
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(prunable=["col_a"], table="orders"))
    connection = sqlite3.connect(store)
    connection.execute("UPDATE scan_runs SET record_gzip = X'00ff'")
    connection.commit()
    connection.close()
    return store


def _malformed_record_store(tmp_path: Path, payload: dict) -> Path:
    """A store whose record blob is valid gzip over a malformed record dict."""
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(prunable=["col_a"], table="orders"))
    blob = gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)
    connection = sqlite3.connect(store)
    connection.execute("UPDATE scan_runs SET record_gzip = ?", (blob,))
    connection.commit()
    connection.close()
    return store


def _malformed_payload(**overrides) -> dict:
    payload = make_run_record(prunable=["col_a"], table="orders").to_dict()
    payload.update(overrides)
    return payload


@pytest.mark.parametrize("args", [["emit", "--format", "ddl"], ["checklist"]])
def test_corrupt_stored_record_names_scan_and_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, args: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    store = _corrupt_store(tmp_path)
    result = cli_runner.invoke(cli, [*args, "--store", str(store)])
    assert result.exit_code == 1, result.stdout
    assert "The stored scan record in" in result.stderr
    assert "could not be loaded" in result.stderr
    assert "Re-run the scan." in result.stderr
    assert "RunRecord" not in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize("args", [["emit", "--format", "ddl"], ["checklist"]])
@pytest.mark.parametrize(
    "payload",
    [
        _malformed_payload(bogus_key=1),
        _malformed_payload(funnel={"discovered": "bad"}),
        _malformed_payload(record_version="1"),
    ],
    ids=["unknown-key", "bad-funnel-value", "bad-version"],
)
def test_malformed_record_dict_refuses_as_corrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner,
    args: list[str],
    payload: dict,
) -> None:
    """A well-formed blob holding a malformed record refuses as corrupt storage."""
    monkeypatch.chdir(tmp_path)
    store = _malformed_record_store(tmp_path, payload)
    result = cli_runner.invoke(cli, [*args, "--store", str(store)])
    assert result.exit_code == 1, result.stdout
    assert "stored run record is corrupt" in result.stderr
    assert "could not be loaded" in result.stderr
    assert result.stdout == ""

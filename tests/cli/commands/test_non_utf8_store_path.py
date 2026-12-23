# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Read commands work when the store path holds non-UTF-8 bytes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dataprune.cli.app import cli


def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "config.yml"
    example = Path(__file__).resolve().parent.parent.parent.parent / "dataprune.yml.example"
    cfg.write_bytes(example.read_bytes())
    return cfg


def test_read_commands_work_with_non_utf8_store_path(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Scan, then history, runs list, checklist and removal-report all succeed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    store = os.fsdecode(b"st\xffore.db")
    probe = tmp_path / store
    try:
        probe.write_bytes(b"")
        probe.unlink()
    except (OSError, UnicodeError):
        pytest.skip("platform does not allow non-UTF-8 file names")
    cfg = _config(tmp_path)
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--config",
            str(cfg),
            "--no-notify",
            "--store",
            store,
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    assert probe.exists()
    for args in (
        ["history", "--table", "synthetic_wide_table", "--store", store],
        ["runs", "list", "--store", store],
        ["checklist", "--store", store],
        ["removal-report", "--json", "--store", store],
    ):
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 0, (args, result.output)

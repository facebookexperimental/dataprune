# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt table-resolution errors must print cleanly: no traceback, exit 1."""

from __future__ import annotations

from helpers import fixture_path
from strict_cli_runner import StrictCliRunner

import dataprune.cli.commands.scan as scan_mod
from dataprune.cli.app import cli

FIXTURE = fixture_path("dbt_manifest.json")


def _scan(table: str):
    runner = StrictCliRunner()
    return runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            table,
            "--adapter-option",
            f"manifest={str(FIXTURE)}",
            "--no-notify",
        ],
    )


def test_ambiguous_table_prints_clean_message_without_traceback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = _scan("orders")
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "ambiguous" in flat
    assert "model.jaffle_shop.orders" in flat
    assert "source.jaffle_shop.raw.orders" in flat
    assert "Traceback" not in flat
    assert "DbtNodeNotFoundError" not in flat


def test_unknown_table_prints_clean_message_without_traceback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = _scan("no_such_table")
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "not a model" in flat
    assert "Traceback" not in flat
    assert "DbtNodeNotFoundError" not in flat


def test_unexpected_error_keeps_traceback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def failing_run(self, table, clock=None):
        raise RuntimeError("unexpected boom")

    monkeypatch.setattr(scan_mod.DataPrunePipeline, "run", failing_run)
    result = _scan("model.jaffle_shop.orders")
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "Traceback" in flat
    assert "unexpected boom" in flat

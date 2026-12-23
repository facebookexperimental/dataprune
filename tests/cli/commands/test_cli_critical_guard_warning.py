# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan must warn when the critical guard protects nothing."""

from __future__ import annotations

import yaml
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def test_scan_warns_when_critical_guard_protects_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli, ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"]
    )
    assert result.exit_code == 0, result.output
    assert "critical guard protects nothing" in result.output


def test_scan_silent_when_critical_guard_protects_a_column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with open("dataprune.yml", "w") as f:
        yaml.safe_dump(
            {
                "adapter": {"type": "duckdb"},
                "circuit_breaker": {"max_prune_fraction": 0.5},
                "critical_guard": {"protected_columns": ["order_id"]},
            },
            f,
        )
    result = StrictCliRunner().invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 0, result.output
    assert "critical guard protects nothing" not in result.output

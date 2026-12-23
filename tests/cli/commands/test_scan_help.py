# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan --store help must describe the full inventory."""

from __future__ import annotations

from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def test_scan_store_help_describes_full_inventory():
    result = StrictCliRunner().invoke(cli, ["scan", "--help"])
    assert result.exit_code == 0, result.output
    assert "Propose prunable columns" not in result.output
    assert "full column inventory" in result.output

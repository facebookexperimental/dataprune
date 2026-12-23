# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A guard-setting adapter option warns exactly once per command.

`--adapter-option usage_guard.window_days=7` is parsed once and
passed through, so the guard-setting warning prints once on `scan`
and once on `evidence --fresh` — never twice for one parse.
"""

from __future__ import annotations

from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def test_guard_setting_warning_prints_once_on_scan(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--adapter-option",
            "usage_guard.window_days=7",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output.count("looks like a guard setting") == 1


def test_unknown_adapter_errors_before_bad_option(tmp_path, monkeypatch) -> None:
    """Adapter lookup precedes option parsing: an unknown adapter
    errors as unknown, not as a bad option."""
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "bogus",
            "--no-notify",
            "--adapter-option",
            "bad",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "Unknown adapter" in result.output
    assert "Bad --adapter-option" not in result.output


def test_unknown_adapter_errors_before_guard_option_warning(tmp_path, monkeypatch) -> None:
    """An unknown adapter errors before any guard-setting warning:
    the options are parsed only after the lookup succeeds."""
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "bogus",
            "--no-notify",
            "--adapter-option",
            "usage_guard.window_days=7",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "Unknown adapter" in result.output
    assert "looks like a guard setting" not in result.output


def test_guard_setting_warning_prints_once_on_evidence_fresh(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--fresh",
            "--max-prune-fraction",
            "1.0",
            "--adapter-option",
            "usage_guard.window_days=7",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output.count("looks like a guard setting") == 1

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The documented quickstart must produce a funnel, not a halt.

The trap: the repo working tree has dataprune.yml.example
sitting in it (0.50 threshold, auto-loaded by the CLI), so every check from a
checkout passes while every check from an install halts against the 0.20
production default. These tests run inside an empty tmp_path — no
dataprune.yml, no dataprune.yml.example — which is the pip-install condition,
through the real DuckDB adapter rather than a mocked pipeline.
"""

from __future__ import annotations

import pytest
import yaml
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _scan_no_config(args: list[str], tmp_path, monkeypatch):
    runner = StrictCliRunner()
    monkeypatch.chdir(tmp_path)
    return runner.invoke(cli, ["scan", "--adapter", "duckdb", "--no-notify", *args])


def test_bare_zero_config_scan_halts(tmp_path, monkeypatch):
    """Premise: without the override the demo trips 0.2.

    If this ever goes green, the fixture changed and the quickstart flag may
    be unnecessary — but the flag tests below still pin the override path.
    """
    r = _scan_no_config([], tmp_path, monkeypatch)
    assert r.exit_code == 4, r.output
    assert "halted=True" in r.output, r.output


def test_halt_header_prints_blank_line_before_it(tmp_path, monkeypatch, cli_runner) -> None:
    """The halt section starts with a real blank line, never a literal backslash-n."""
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["scan", "--adapter", "duckdb", "--no-notify"])
    assert result.exit_code == 4, result.stdout
    assert "\nScan halted due to circuit breaker\n" in result.stderr
    assert "\\nScan halted" not in result.stderr
    assert "Traceback" not in result.stdout + result.stderr


def test_max_prune_fraction_flag_unhalts_demo(tmp_path, monkeypatch):
    """The README quickstart command, verbatim, produces a funnel."""
    r = _scan_no_config(["--max-prune-fraction", "0.5"], tmp_path, monkeypatch)
    assert r.exit_code == 0, r.output
    assert "halted=False" in r.output, r.output
    assert "prunable=0" not in r.output, r.output


def test_flag_beats_config_file(tmp_path, monkeypatch):
    """CLI override wins over circuit_breaker.max_prune_fraction in YAML."""
    runner = StrictCliRunner()
    monkeypatch.chdir(tmp_path)
    with open("dataprune.yml", "w") as f:
        yaml.safe_dump(
            {
                "adapter": {"type": "duckdb"},
                "circuit_breaker": {"enabled": True, "max_prune_fraction": 0.0},
            },
            f,
        )
    halted = runner.invoke(cli, ["scan", "--no-notify"])
    assert halted.exit_code == 4, halted.output
    assert "halted=True" in halted.output, halted.output

    loosened = runner.invoke(
        cli,
        ["scan", "--no-notify", "--max-prune-fraction", "0.5"],
    )
    assert loosened.exit_code == 0, loosened.output
    assert "halted=False" in loosened.output, loosened.output


def test_flag_rejects_out_of_range(tmp_path, monkeypatch):
    r = _scan_no_config(["--max-prune-fraction", "1.5"], tmp_path, monkeypatch)
    assert r.exit_code != 0, r.output


def test_auto_loaded_default_config_prints_notice(tmp_path, monkeypatch):
    """./dataprune.yml auto-load is named in the scan header, so guard
    settings never change silently."""
    import json

    monkeypatch.chdir(tmp_path)
    with open("dataprune.yml", "w") as f:
        yaml.safe_dump({"adapter": {"type": "dbt"}, "table": "orders"}, f)
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"a": {"name": "a"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select a from t",
            },
        },
        "child_map": {},
    }
    with open("manifest.json", "w") as f:
        json.dump(manifest, f)
    r = StrictCliRunner().invoke(
        cli, ["scan", "--adapter-option", "manifest=manifest.json", "--no-notify"]
    )
    assert r.exit_code == 0, r.output
    assert "Config: dataprune.yml (auto-loaded from working directory)" in r.output


@pytest.mark.parametrize("value", ["nan", "-nan", "NaN"])
def test_scan_refuses_a_nan_threshold_and_records_nothing(value, tmp_path, monkeypatch, cli_runner):
    """A nan threshold never trips the breaker, so the flag refuses it."""
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            f"--max-prune-fraction={value}",
            "--store",
            "scan.db",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "--max-prune-fraction" in result.stderr
    assert not (tmp_path / "scan.db").exists()


@pytest.mark.parametrize("value", ["nan", "-nan", "NaN"])
def test_evidence_refuses_a_nan_threshold_and_records_nothing(
    value, tmp_path, monkeypatch, cli_runner
):
    """Evidence takes the threshold through the same validation as scan."""
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--adapter",
            "duckdb",
            f"--max-prune-fraction={value}",
            "--store",
            "scan.db",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "--max-prune-fraction" in result.stderr
    assert not (tmp_path / "scan.db").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["scan", "--adapter", "duckdb", "--no-notify"],
        ["evidence", "--table", "synthetic_wide_table", "--adapter", "duckdb"],
    ],
)
def test_infinite_threshold_is_refused(args, tmp_path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, [*args, "--max-prune-fraction=inf", "--store", "scan.db"])
    assert result.exit_code == 2, result.output
    assert "--max-prune-fraction" in result.stderr
    assert not (tmp_path / "scan.db").exists()


def test_yaml_nan_threshold_is_refused(tmp_path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ncircuit_breaker:\n  max_prune_fraction: .nan\n"
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--store", "scan.db"])
    assert result.exit_code == 2, result.output
    assert "max_prune_fraction" in result.stderr
    assert not (tmp_path / "scan.db").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["scan", "--adapter", "duckdb", "--max-cards", "nan"],
        ["scan", "--adapter", "duckdb", "--max-cards", "inf"],
        ["runs", "list", "--limit", "nan"],
        ["runs", "list", "--limit", "inf"],
    ],
)
def test_integer_options_refuse_non_finite_values(args, tmp_path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, args)
    assert result.exit_code == 2, result.output

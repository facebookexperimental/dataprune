# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Only config version 1 loads; anything else exits 2 with a clean line."""

from __future__ import annotations

from pathlib import Path

import yaml

from dataprune.cli.app import cli
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline

TABLE = "t1"


def _write_config(path: Path, version: int) -> str:
    path.write_text(
        yaml.safe_dump(
            {
                "version": version,
                "adapter": {"type": "duckdb"},
                "tables": [{"name": TABLE}],
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def _patch_pipeline_run(monkeypatch) -> None:
    def _run(self, table, clock=None):
        return PipelineResult(
            table=table,
            total_columns=1,
            funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
            evidence_cards=[
                EvidenceCard(
                    column=ColumnMetadata(
                        name="a",
                        table=table,
                        query_count=0,
                        created_date="2020-01-01",
                        data_type="VARCHAR",
                    ),
                    verdict=Verdict.PRUNE,
                    checks=[],
                )
            ],
            prunable=["a"],
            kept=[],
            needs_review=[],
            halted=False,
        )

    monkeypatch.setattr(DataPrunePipeline, "run", _run)


def test_scan_config_version_2_refuses_with_upgrade_line(tmp_path: Path, cli_runner) -> None:
    config = _write_config(tmp_path / "dataprune.yml", 2)
    result = cli_runner.invoke(cli, ["scan", "--config", config, "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "newer DataPrune" in result.stderr, result.output
    assert "upgrade DataPrune" in result.stderr, result.output
    assert "Traceback" not in result.stderr, result.output


def test_scan_config_version_0_refuses(tmp_path: Path, cli_runner) -> None:
    config = _write_config(tmp_path / "dataprune.yml", 0)
    result = cli_runner.invoke(cli, ["scan", "--config", config, "--no-notify"])
    assert result.exit_code == 2, result.output
    assert "is not supported" in result.stderr, result.output
    assert "Traceback" not in result.stderr, result.output


def test_scan_config_version_1_loads(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Version 1 still loads: the validator must not over-refuse."""
    _patch_pipeline_run(monkeypatch)
    config = _write_config(tmp_path / "dataprune.yml", 1)
    result = cli_runner.invoke(
        cli, ["scan", "--config", config, "--no-notify", "--store", str(tmp_path / "rec.db")]
    )
    assert result.exit_code == 0, result.output


def test_config_show_version_2_refuses(tmp_path: Path, cli_runner) -> None:
    config = _write_config(tmp_path / "dataprune.yml", 2)
    result = cli_runner.invoke(cli, ["config", "show", "--config", config])
    assert result.exit_code == 2, result.output
    assert "newer DataPrune" in result.stderr, result.output

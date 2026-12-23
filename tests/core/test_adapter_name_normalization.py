# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Adapter names normalize at the config boundary.

A mixed-case spelling on the ``--adapter`` flag or in
``adapter: {type: ...}`` must behave exactly like the lowercase name:
rejections survive rescans, and emit reads the record the scan wrote.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from helpers import TESTS_DIR
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.config import AdapterConfig, DataPruneConfig

ROOT = TESTS_DIR.parent
TABLE = "synthetic_wide_table"


def test_adapter_type_normalizes_on_load() -> None:
    """A mixed-case adapter type in a config mapping loads normalized."""
    cfg = DataPruneConfig.model_validate({"adapter": {"type": " DuckDB "}})
    assert cfg.adapter.type == "duckdb"


def test_adapter_type_normalizes_on_construction() -> None:
    """A mixed-case adapter type normalizes when the model is built."""
    assert AdapterConfig(type="DuckDB").type == "duckdb"


def test_adapter_type_normalizes_on_assignment() -> None:
    """Assigning a mixed-case adapter type stores the normalized name."""
    cfg = DataPruneConfig()
    cfg.adapter.type = " DuckDB "
    assert cfg.adapter.type == "duckdb"


def _invoke(args: list[str]):
    """Run a CLI command, failing the test on any non-zero exit."""
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == 0, f"{args}\n{result.output}\n{result.exception}"
    return result


def _scan(*, config: Path, store: Path, adapter: str | None = None) -> None:
    """Scan with the given config and store, optionally naming the adapter."""
    args = ["scan", "--config", str(config), "--store", str(store), "--no-notify"]
    if adapter is not None:
        args += ["--adapter", adapter]
    _invoke(args)


def _export_latest(*, config: Path, store: Path) -> dict:
    """Export the latest stored run record as a dict."""
    result = _invoke(["runs", "export", "--latest", "--config", str(config), "--store", str(store)])
    lines = [line for line in result.output.strip().splitlines() if line.strip().startswith("{")]
    return json.loads(lines[-1])


def _decide(action: str, *, column: str, store: Path) -> None:
    """Record one approve/reject decision for a column."""
    _invoke(
        [
            action,
            "--table",
            TABLE,
            "--column",
            column,
            "--reason",
            "normalization check",
            "--store",
            str(store),
        ]
    )


def test_mixed_case_adapter_flag_rescan_keeps_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mixed-case flag rescan keeps a rejection recorded under lowercase."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    config = tmp_path / "dataprune.yml.example"
    store = tmp_path / "s.db"

    _scan(config=config, store=store, adapter="duckdb")
    first = _export_latest(config=config, store=store)
    assert first["adapter"] == "duckdb"
    assert first["prunable"]
    rejected = first["prunable"][0]

    _decide("reject", column=rejected, store=store)

    _scan(config=config, store=store, adapter="DuckDB")
    second = _export_latest(config=config, store=store)
    assert second["adapter"] == "duckdb"
    assert rejected not in second["prunable"]


def test_mixed_case_adapter_in_config_behaves_like_lowercase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mixed-case adapter type in config behaves like the lowercase name."""
    monkeypatch.chdir(tmp_path)
    text = (ROOT / "dataprune.yml.example").read_text(encoding="utf-8")
    config = tmp_path / "cfg.yml"
    config.write_text(text.replace("type: duckdb", "type: DuckDB"), encoding="utf-8")
    store = tmp_path / "s.db"

    _scan(config=config, store=store)
    first = _export_latest(config=config, store=store)
    assert first["adapter"] == "duckdb"
    assert first["prunable"]
    rejected = first["prunable"][0]

    _decide("reject", column=rejected, store=store)

    _scan(config=config, store=store)
    second = _export_latest(config=config, store=store)
    assert second["adapter"] == "duckdb"
    assert rejected not in second["prunable"]


def test_mixed_case_adapter_scan_then_emit_prints_ddl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Emit prints DDL for a column approved after a mixed-case scan."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    config = tmp_path / "dataprune.yml.example"
    store = tmp_path / "s.db"

    _scan(config=config, store=store, adapter="DuckDB")
    record = _export_latest(config=config, store=store)
    assert record["adapter"] == "duckdb"
    assert record["prunable"]
    approved = record["prunable"][0]

    _decide("approve", column=approved, store=store)

    emitted = _invoke(["emit", "--format", "ddl", "--store", str(store)])
    assert f'DROP COLUMN "{approved}"' in emitted.output

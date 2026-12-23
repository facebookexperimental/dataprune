# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Following a printed rekey remedy literally ends the refusal, column still held.

Each refusal's backticked rekey line runs through ``bash -c``
against real temp files, as printed. Afterwards the original
command no longer refuses on an old spelling, and every
column is still held: store holds, rejections, and
the multi-item refusals that used to lose untagged
decisions.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState, live_keep_alive_hold

OLD = "model.demo.orders"
OTHER = "model.demo.customers"
COLUMN = "cold"


def _node(uid: str, name: str, alias: str) -> dict:
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": alias,
        "columns": {COLUMN: {"name": COLUMN}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {
                    OLD: _node(OLD, "orders", "orders"),
                    OTHER: _node(OTHER, "customers", "customers"),
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg, tmp_path / "store.db"


def _shim(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    shim = bin_dir / "dataprune"
    shim.write_text(f'#!/bin/sh\nexec {sys.executable!r} -m dataprune "$@"\n')
    shim.chmod(0o755)
    return bin_dir


def _bash_env(tmp_path: Path, bin_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    root = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = str(root / "src")
    return env


def _rekey_line(output: str) -> str:
    lines = re.findall(r"`([^`]*dataprune[^`]*)`", output)
    for line in lines:
        if "rekey" in line:
            return line
    raise AssertionError(f"no rekey line in output:\n{output}")


def _run_bash(line: str, tmp_path: Path, bin_dir: Path) -> str:
    """Run a remedy line through bash; return its stdout."""
    result = subprocess.run(
        ["bash", "-c", line],
        env=_bash_env(tmp_path, bin_dir),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (line, result.stdout, result.stderr)
    return result.stdout


def _seed_row(store: Path, table: str, *, action: str, fingerprint: str) -> None:
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", table, {COLUMN: "INT"}, schema_fingerprint=fingerprint, run_id="run1"
        )
        db.decide("dbt", table, COLUMN, actor="u", action=action, reason="legacy")


def _row(store: Path, table: str):
    with SqliteStore(store, read_only=True) as db:
        return db.get("dbt", table, COLUMN)


def test_bash_rekey_for_store_hold(tmp_path: Path, monkeypatch) -> None:
    """A printed rekey for a store hold, run through bash, leaves the column held."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    bin_dir = _shim(tmp_path)
    _seed_row(store, "orders", action="keep_alive", fingerprint="fp1")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    _run_bash(_rekey_line(refused.output), tmp_path, bin_dir)
    assert _row(store, OLD) is not None
    assert live_keep_alive_hold(_row(store, OLD)) is not None
    assert _row(store, "orders") is None


def test_bash_rekey_for_rejection(tmp_path: Path, monkeypatch) -> None:
    """A printed rekey for a rejection, run through bash, leaves the rejection standing."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    bin_dir = _shim(tmp_path)
    _seed_row(store, "orders", action="reject", fingerprint="fp1")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    _run_bash(_rekey_line(refused.output), tmp_path, bin_dir)
    assert _row(store, OLD) is not None
    assert _row(store, OLD).state == RecommendationState.REJECTED
    assert _row(store, "orders") is None


def test_bash_rekey_for_rejection_plus_approval(tmp_path: Path, monkeypatch) -> None:
    """A multi-item refusal (rejection + approval) loses neither after bash rekey."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    bin_dir = _shim(tmp_path)
    # Approval first (older generation), rejection second (operative).
    _seed_row(store, "orders", action="approve", fingerprint="fp1")
    _seed_row(store, "orders", action="reject", fingerprint="fp2")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    output = _run_bash(_rekey_line(refused.output), tmp_path, bin_dir)
    # The group moves judged on its latest generation (the
    # rejection); the older approval generation moves as it
    # is, since only the latest is read.
    assert "rejection" in output.lower()
    assert _row(store, OLD) is not None
    assert _row(store, OLD).state == RecommendationState.REJECTED
    assert _row(store, "orders") is None
    with SqliteStore(store, read_only=True) as db:
        generations = db.list(adapter="dbt", table=OLD)
    assert [row.state for row in generations if row.column == COLUMN] == [
        RecommendationState.APPROVED,
        RecommendationState.REJECTED,
    ]
    again = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert "old spelling" not in again.output.lower()


def test_bash_rekey_for_two_rejections(tmp_path: Path, monkeypatch) -> None:
    """A multi-item refusal (two rejections) loses neither after bash rekey."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    bin_dir = _shim(tmp_path)
    _seed_row(store, "orders", action="reject", fingerprint="fp1")
    _seed_row(store, "analytics.orders", action="reject", fingerprint="fp2")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    _run_bash(_rekey_line(refused.output), tmp_path, bin_dir)
    # One rejection moved; the other was subsumed and retired
    # in place, its history kept. The canonical key holds the
    # decision either way.
    assert _row(store, OLD) is not None
    assert _row(store, OLD).state == RecommendationState.REJECTED
    retired = [
        row for table in ("orders", "analytics.orders") if (row := _row(store, table)) is not None
    ]
    assert len(retired) == 1
    assert retired[0].state == RecommendationState.PROPOSED
    assert retired[0].events[-1].reason == f"rekey: subsumed by {OLD}.{COLUMN}"

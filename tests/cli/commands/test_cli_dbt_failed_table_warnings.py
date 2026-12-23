# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Schema warnings recorded before a failure must still print."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from strict_cli_runner import StrictCliRunner

import dataprune.cli.commands.scan as scan_mod
from dataprune.cli.app import cli
from dataprune.core.pipeline import DataPrunePipeline

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
WARNING = "catalog has 2 cols but manifest documents 4"


def _write_fixture(tmp_path: Path):
    manifest = {
        "metadata": {"dbt_schema_version": VERSION},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "package_name": "test",
                "database": "prod",
                "schema": "analytics",
                "alias": "orders",
                "columns": {c: {"name": c} for c in ["a", "b", "c", "d"]},
                "depends_on": {"nodes": []},
                "compiled_code": "select a,b,c,d from t",
                "config": {},
            },
            "model.test.summary": {
                "unique_id": "model.test.summary",
                "name": "summary",
                "resource_type": "model",
                "package_name": "test",
                "database": "prod",
                "schema": "analytics",
                "alias": "summary",
                "columns": {"a": {"name": "a"}},
                "depends_on": {"nodes": ["model.test.orders"]},
                "compiled_code": "select a from orders",
                "config": {},
            },
        },
        "child_map": {"model.test.orders": ["model.test.summary"]},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"a": {"type": "INT", "index": 1}, "b": {"type": "INT", "index": 2}},
                "stats": {},
            },
            "model.test.summary": {
                "columns": {"a": {"type": "INT", "index": 1}},
                "stats": {},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return manifest_path, catalog_path


def _fail_evidence_once(monkeypatch):
    original = DataPrunePipeline.build_evidence
    calls = []

    def boom(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("evidence boom")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(scan_mod.DataPrunePipeline, "build_evidence", boom)


def test_failed_table_still_prints_drift_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _fail_evidence_once(monkeypatch)
    manifest_path, catalog_path = _write_fixture(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "evidence boom" in flat
    assert flat.count(WARNING) == 1
    assert "Traceback" in flat


def test_failed_table_warning_survives_later_success(tmp_path, monkeypatch):
    """No-double-print guard: the failed table's warning must print once,
    not again when a later table succeeds."""
    monkeypatch.chdir(tmp_path)
    _fail_evidence_once(monkeypatch)
    manifest_path, catalog_path = _write_fixture(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {"adapter": {"type": "dbt"}, "tables": [{"name": "orders"}, {"name": "summary"}]}
        )
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(config_path),
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert flat.count(WARNING) == 1
    assert "Table: model.test.summary" in flat

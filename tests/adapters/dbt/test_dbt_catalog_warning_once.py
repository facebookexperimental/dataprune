# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The partial-catalog warning prints once per scan, with no raw warnings."""

from __future__ import annotations

import contextlib
import json
import warnings
from pathlib import Path

from strict_cli_runner import StrictCliRunner

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.cli.app import cli

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"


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
                "compiled_code": "select a, b, c, d from orders",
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


def test_adapter_emits_no_python_warning_for_partial_catalog(tmp_path, caplog):
    manifest_path, catalog_path = _write_fixture(tmp_path)
    adapter = DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter.get_all_columns("orders")
        adapter.get_column_usage("orders", 30)
        for col in ["a", "b", "c", "d"]:
            with contextlib.suppress(Exception):
                adapter.get_downstream_consumers("orders", col)
    assert [
        w
        for w in caught
        if w.filename.endswith("dbt_adapter.py") and "catalog has" in str(w.message)
    ] == []
    assert not [r for r in caplog.records if "dbt_adapter" in r.name]
    warnings_out = adapter.get_schema_warnings()
    assert len(warnings_out) == 1
    assert "catalog has 2 cols but manifest documents 4" in next(iter(warnings_out.values()))


def test_cli_partial_catalog_warning_prints_once(tmp_path, caplog, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest_path, catalog_path = _write_fixture(tmp_path)
    # Pytest captures warnings and logs by default, which would hide the raw
    # noise this test guards against; record both explicitly around the run.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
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
    assert result.exit_code == 0, result.output
    assert [
        w
        for w in caught
        if w.filename.endswith("dbt_adapter.py") and "catalog has" in str(w.message)
    ] == []
    assert not [r for r in caplog.records if "dbt_adapter" in r.name]
    flat = " ".join(result.output.replace("│", " ").split())
    assert flat.count("catalog has 2 cols but manifest documents 4") == 1
    assert "RuntimeWarning" not in flat
    assert "Traceback" not in flat

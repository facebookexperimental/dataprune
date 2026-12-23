# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression: dbt partial catalog warning must appear in CLI output after fix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def test_dbt_partial_catalog_warning_in_cli_output(tmp_path: Path, monkeypatch):
    """Styled warning must appear in CLI captured output after scan, not just via warnings.warn."""
    monkeypatch.chdir(tmp_path)
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {
                    "a": {"name": "a"},
                    "b": {"name": "b"},
                    "c": {"name": "c"},
                    "d": {"name": "d"},
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select a,b,c,d from t",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {
                    "a": {"type": "VARCHAR", "index": 1},
                    "b": {"type": "VARCHAR", "index": 2},
                },
                "stats": {},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))

    runner = StrictCliRunner()
    result = runner.invoke(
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
    # Must assert warning text appears in CLI captured output (styled yellow via rich)
    # Not just adapter internal state or unstructured warnings.warn on stderr.
    # Collapse whitespace: narrow terminals wrap the styled line.
    flat = " ".join(result.output.replace("│", " ").split())
    assert "catalog has 2 cols but manifest documents 4" in flat or "absent from catalog" in flat
    # Ensure it's the styled Warning: prefix
    assert "Warning:" in flat
    # Missing columns must be mentioned in the warning — specific list, not just
    # vacuous "c" in output (true for almost any run because 'c'/'d' appear in
    # common words). Parenthesised to assert intended condition.
    assert "['c', 'd']" in flat or ("'c'" in flat and "'d'" in flat)


def test_dbt_scan_shows_manifest_age_and_invocation_mismatch(tmp_path: Path, monkeypatch):
    """generated_at prints as one scan line; an invocation-id mismatch lands
    in console warnings, the markdown report, and the run record."""
    monkeypatch.chdir(tmp_path)
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "generated_at": "2026-10-20T12:00:00.000000Z",
            "invocation_id": "aaa",
        },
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
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json",
                    "invocation_id": "bbb",
                },
                "nodes": {
                    "model.test.orders": {
                        "columns": {"a": {"type": "VARCHAR", "index": 1}},
                        "stats": {},
                    },
                },
            },
        ),
    )
    report_path = tmp_path / "report.md"
    track_path = tmp_path / "runs.jsonl"
    store_path = tmp_path / "rec.db"

    runner = StrictCliRunner()
    result = runner.invoke(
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
            "--output",
            str(report_path),
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "dbt manifest generated_at: 2026-10-20T12:00:00.000000Z" in flat
    assert "days old" in flat
    assert "invocation ids differ" in flat
    assert "may be stale" in flat

    report = report_path.read_text()
    assert "invocation ids differ" in report
    assert "may be stale" in report

    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(track_path),
        ],
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads(track_path.read_text().strip().splitlines()[-1])
    assert "invocation ids differ" in record["warnings"]["dbt_artifacts"]


def test_dbt_no_catalog_notice_reaches_report_and_track(tmp_path: Path, monkeypatch):
    """Manifest-only scans warn everywhere that undocumented columns are skipped."""
    monkeypatch.chdir(tmp_path)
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
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    report_path = tmp_path / "report.md"
    track_path = tmp_path / "runs.jsonl"
    store_path = tmp_path / "rec.db"

    runner = StrictCliRunner()
    result = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--no-notify",
            "--output",
            str(report_path),
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "undocumented columns are not scanned" in flat
    assert "undocumented columns are not scanned" in report_path.read_text()
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(track_path),
        ],
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads(track_path.read_text().strip().splitlines()[-1])
    assert "undocumented columns are not scanned" in record["warnings"]["dbt_no_catalog"]


def test_dbt_empty_catalog_warning_reaches_report_and_track(tmp_path: Path, monkeypatch):
    """An empty catalog warns everywhere the missing-catalog warning does."""
    monkeypatch.chdir(tmp_path)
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
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"
                },
                "nodes": {},
                "sources": {},
            }
        )
    )
    report_path = tmp_path / "report.md"
    track_path = tmp_path / "runs.jsonl"
    store_path = tmp_path / "rec.db"

    runner = StrictCliRunner()
    result = runner.invoke(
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
            "--output",
            str(report_path),
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.replace("│", " ").split())
    assert "catalog.json is empty" in flat
    assert "catalog.json is empty" in report_path.read_text()
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(track_path),
        ],
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads(track_path.read_text().strip().splitlines()[-1])
    assert "catalog.json is empty" in record["warnings"]["dbt_empty_catalog"]


def test_lineage_provider_without_guard_warns_with_adapter_and_key(tmp_path: Path, monkeypatch):
    """Adapter implements lineage but the guard is off: name both, change neither."""
    monkeypatch.chdir(tmp_path)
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
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    config_path = tmp_path / "nolig.yml"
    config_path.write_text("lineage_guard:\n  enabled: false\n")

    runner = StrictCliRunner()
    disabled = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--config",
            str(config_path),
            "--no-notify",
        ],
    )
    assert disabled.exit_code == 0, disabled.output
    flat = " ".join(disabled.output.replace("│", " ").split())
    assert "adapter 'dbt' implements lineage" in flat
    assert "lineage_guard.enabled: true" in flat

    # Guard on (dbt default): no such warning.
    enabled = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--no-notify",
        ],
    )
    assert enabled.exit_code == 0, enabled.output
    assert "implements lineage" not in enabled.output


def test_dbt_describe_without_scan_has_empty_warnings(tmp_path: Path):
    """Before any column resolution, get_schema_warnings must be empty — proves old code always empty."""
    from dataprune.adapters.dbt_adapter import DbtAdapter

    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"a": {"name": "a"}, "b": {"name": "b"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select a,b from t",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    adapter = DbtAdapter(manifest_path=manifest_path)
    # Before any get_all_columns / get_column_usage, warnings empty
    assert adapter.get_schema_warnings() == {}
    assert adapter.describe()["schema_warnings"] == {}


@pytest.mark.parametrize("catalog_date", ["1900-01-01", "1970-01-01"])
def test_dbt_placeholder_catalog_date_warns_and_keeps_column(
    tmp_path: Path, monkeypatch, catalog_date
):
    """A placeholder catalog date reads as unknown age with a scan warning, not a table failure."""
    monkeypatch.chdir(tmp_path)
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
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"a": {"type": "VARCHAR", "index": 1}},
                "stats": {"last_modified": {"value": f"{catalog_date} 08:00UTC", "include": True}},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))

    runner = StrictCliRunner()
    result = runner.invoke(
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
    flat = " ".join(result.output.replace("│", " ").split())
    assert catalog_date in flat
    assert "unknown" in flat
    assert "Warning:" in flat
    assert "prunable=0" in flat

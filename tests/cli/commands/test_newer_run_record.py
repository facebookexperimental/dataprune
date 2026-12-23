# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Readers refuse a run record newer than their version with an upgrade line.

A newer record says "upgrade", never "corrupt", and records nothing.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.cli.app import cli
from dataprune.core.runs import RUN_RECORD_VERSION

_TABLE = "events_wide"
_RUN_ID = "run_newer"
_NEW_KEY = "new_key_from_0_2"

_SCAN_TABLE = "synthetic_wide_table"

_SCAN_CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
store:
  path: dataprune.db
"""

_SCAN_CONFIG_TWO_TABLES = """\
adapter: {type: duckdb}
tables: [{name: synthetic_wide_table}, {name: second_table}]
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
store:
  path: dataprune.db
"""

_EVIDENCE_CONFIG = """\
adapter: {type: duckdb}
table: events_wide
store:
  path: rec.db
"""


def _rewrite_newer_run(store_path: Path, *, unknown_key: bool = True) -> bytes:
    """Rewrite the store's run blob as a newer record; returns the blob."""
    conn = sqlite3.connect(store_path)
    try:
        (blob,) = conn.execute("SELECT record_gzip FROM scan_runs").fetchone()
        data = json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
        data["record_version"] = RUN_RECORD_VERSION + 1
        if unknown_key:
            data[_NEW_KEY] = True
        newer = gzip.compress(json.dumps(data, sort_keys=True).encode("utf-8"))
        conn.execute("UPDATE scan_runs SET record_gzip = ?", (newer,))
        conn.commit()
    finally:
        conn.close()
    return newer


def _seed_newer_run(store_path: Path, *, table: str = _TABLE, unknown_key: bool = True) -> bytes:
    """Seed one run, then rewrite its blob as a newer record; returns the blob."""
    seed_run(store_path, make_run_record(["ok_col"], table=table, run_id=_RUN_ID, discovered=3))
    return _rewrite_newer_run(store_path, unknown_key=unknown_key)


def _snapshot(store_path: Path):
    """Logical store contents: run blobs plus per-table row counts."""
    conn = sqlite3.connect(store_path)
    try:
        runs = conn.execute(
            "SELECT seq, run_id, record_gzip FROM scan_runs ORDER BY seq"
        ).fetchall()
        counts = {}
        for (table,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall():
            counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()
    return runs, counts


def _assert_upgrade_refusal(result, store_path: Path, before) -> None:
    assert result.exit_code == 1, result.output
    combined = f"{result.stdout}\n{result.stderr}"
    upgrade_lines = [
        line
        for line in combined.splitlines()
        if "written by a newer DataPrune" in line and "upgrade" in line
    ]
    assert len(upgrade_lines) == 1, combined
    # The upgrade line itself says "not corrupt"; anything else
    # calling the data corrupt fails.
    rest = combined.replace("not corrupt", "")
    assert "corrupt" not in rest, combined
    assert "unknown key" not in combined, combined
    assert "Traceback" not in combined, combined
    assert _snapshot(store_path) == before


def _propose(store_path: Path, table: str = _TABLE) -> None:
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", table, "ok_col", schema_fingerprint="fp", run_id=_RUN_ID)
    finally:
        store.close()


def test_emit_ddl_refuses_newer_run(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_upgrade_refusal(result, store_path, before)


def test_emit_ddl_refuses_newer_run_without_new_keys(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path, unknown_key=False)
    before = _snapshot(store_path)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_upgrade_refusal(result, store_path, before)


def test_emit_cleanup_list_refuses_newer_run(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(
        cli, ["emit", "--format", "cleanup-list", "--store", str(store_path)]
    )
    _assert_upgrade_refusal(result, store_path, before)


def test_checklist_refuses_newer_run(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    _assert_upgrade_refusal(result, store_path, before)


def test_approve_refuses_newer_run(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path)
    _propose(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            _TABLE,
            "--column",
            "ok_col",
            "--reason",
            "ok",
            "--store",
            str(store_path),
        ],
    )
    _assert_upgrade_refusal(result, store_path, before)


def test_evidence_refuses_newer_run(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(_EVIDENCE_CONFIG, encoding="utf-8")
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(cli, ["evidence", "--table", _TABLE])
    _assert_upgrade_refusal(result, store_path, before)


def test_runs_list_refuses_newer_run(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(cli, ["runs", "list", "--store", str(store_path)])
    _assert_upgrade_refusal(result, store_path, before)


def test_runs_export_refuses_newer_run(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_newer_run(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(cli, ["runs", "export", "--store", str(store_path)])
    _assert_upgrade_refusal(result, store_path, before)


def test_removal_report_refuses_newer_run(tmp_path: Path, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    seed_run(store_path, make_run_record(["ok_col"], table=_TABLE, run_id=_RUN_ID, discovered=3))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", _TABLE, "ok_col", schema_fingerprint="fp", run_id=_RUN_ID)
        store.decide("duckdb", _TABLE, "ok_col", actor="u", action="approve", reason="ok")
        store.record_emit_once("duckdb", _TABLE, "ok_col", actor="u", reason="ok", run_id=_RUN_ID)
    finally:
        store.close()
    _rewrite_newer_run(store_path)
    before = _snapshot(store_path)
    result = cli_runner.invoke(cli, ["removal-report", "--store", str(store_path)])
    _assert_upgrade_refusal(result, store_path, before)


def _spy_adapter_reads(monkeypatch, adapter_cls) -> list:
    """Record an adapter class's schema and usage reads; returns the call log."""
    calls: list = []
    schema = adapter_cls.get_all_columns
    usage = adapter_cls.get_column_usage

    def _schema_spy(self, table):
        calls.append(("schema", table))
        return schema(self, table)

    def _usage_spy(self, table, window_days):
        calls.append(("usage", table))
        return usage(self, table, window_days)

    monkeypatch.setattr(adapter_cls, "get_all_columns", _schema_spy)
    monkeypatch.setattr(adapter_cls, "get_column_usage", _usage_spy)
    return calls


def _assert_no_report_output(result) -> None:
    assert "Summary:" not in result.stdout, result.output
    assert "Funnel Report" not in result.stdout, result.output
    assert "Scan Results" not in result.stdout, result.output


def test_scan_refuses_newer_run(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(_SCAN_CONFIG, encoding="utf-8")
    store_path = tmp_path / "dataprune.db"
    _seed_newer_run(store_path, table=_SCAN_TABLE)
    before = _snapshot(store_path)
    calls = _spy_adapter_reads(monkeypatch, DuckDBAdapter)
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--output", "report.md"])
    _assert_upgrade_refusal(result, store_path, before)
    assert not (tmp_path / "report.md").exists()
    _assert_no_report_output(result)
    assert calls == []


def test_scan_refuses_newer_run_on_second_table(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A newer run on any listed table refuses before the first table runs."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(_SCAN_CONFIG_TWO_TABLES, encoding="utf-8")
    store_path = tmp_path / "dataprune.db"
    _seed_newer_run(store_path, table="second_table")
    before = _snapshot(store_path)
    calls = _spy_adapter_reads(monkeypatch, DuckDBAdapter)
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--output", "report.md"])
    _assert_upgrade_refusal(result, store_path, before)
    assert list(tmp_path.glob("*.md")) == []
    _assert_no_report_output(result)
    assert calls == []


def _corrupt_run_blob(store_path: Path) -> None:
    """Rewrite the store's run blob as garbage bytes."""
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("UPDATE scan_runs SET record_gzip = ?", (b"not-gzip-at-all",))
        conn.commit()
    finally:
        conn.close()


def test_scan_with_corrupt_run_warns_and_proceeds(
    tmp_path: Path, monkeypatch, cli_runner, caplog
) -> None:
    """A corrupt latest run warns and scans on; only a newer run refuses."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(_SCAN_CONFIG, encoding="utf-8")
    store_path = tmp_path / "dataprune.db"
    seed_run(
        store_path,
        make_run_record(["ok_col"], table=_SCAN_TABLE, run_id=_RUN_ID, discovered=3),
    )
    _corrupt_run_blob(store_path)
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 0, result.output
    assert "Failed to read the last run" in caplog.text
    assert "Summary:" in result.stdout, result.output


def _write_dbt_shorthand_files(tmp_path: Path) -> None:
    """Manifest, catalog, and a `table: orders` config for one dbt model."""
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
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {
                    name: {"type": "VARCHAR", "index": index}
                    for index, name in enumerate("abcd", start=1)
                },
                "stats": {},
            },
        },
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: dbt, manifest: "
        f"{tmp_path / 'manifest.json'}, catalog: {tmp_path / 'catalog.json'}"
        "}\ntable: orders\nstore:\n  path: dataprune.db\n",
        encoding="utf-8",
    )


def test_scan_dbt_shorthand_refuses_newer_run_early(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A newer run under the canonical name refuses before any dbt read."""
    monkeypatch.chdir(tmp_path)
    _write_dbt_shorthand_files(tmp_path)
    store_path = tmp_path / "dataprune.db"
    first = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert first.exit_code == 0, first.output
    _rewrite_newer_run(store_path)
    before = _snapshot(store_path)
    calls = _spy_adapter_reads(monkeypatch, DbtAdapter)
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--output", "report.md"])
    _assert_upgrade_refusal(result, store_path, before)
    assert not (tmp_path / "report.md").exists()
    _assert_no_report_output(result)
    assert calls == []


def test_scan_dbt_shorthand_with_current_run_scans(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The canonical lookup refuses nothing when the stored run is current."""
    monkeypatch.chdir(tmp_path)
    _write_dbt_shorthand_files(tmp_path)
    first = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert first.exit_code == 0, first.output
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--output", "report.md"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "report.md").exists()
    assert "Summary:" in result.stdout, result.output

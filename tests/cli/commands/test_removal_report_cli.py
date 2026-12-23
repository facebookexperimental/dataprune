# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""removal-report end to end: scan, approve, emit, rescan, report."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import duckdb
import yaml
from strict_cli_runner import StrictCliRunner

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


def _result(columns: list[str]) -> PipelineResult:
    return PipelineResult(
        table=TABLE,
        total_columns=len(columns),
        funnel=[
            FunnelStage(name="discovered", count=len(columns), columns=list(columns)),
            FunnelStage(name="final_prunable", count=len(columns), columns=list(columns)),
        ],
        evidence_cards=[
            EvidenceCard(
                column=ColumnMetadata(
                    name=c, table=TABLE, query_count=0, created_date="2020-01-01", data_type="INT"
                ),
                verdict=Verdict.PRUNE,
                checks=[],
            )
            for c in columns
        ],
        prunable=list(columns),
        kept=[],
        needs_review=[],
        halted=False,
    )


def _run(runner: StrictCliRunner, *args: str):
    return runner.invoke(cli, list(args))


def _scan(runner, tmp_path: Path, monkeypatch, store: Path, columns: list[str]) -> None:
    monkeypatch.setattr(DataPrunePipeline, "run", lambda self, table, clock=None: _result(columns))
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": TABLE}]}))
    result = _run(
        runner,
        "scan",
        "--config",
        str(cfg),
        "--store",
        str(store),
        "--no-notify",
        "--max-prune-fraction",
        "1.0",
    )
    assert result.exit_code == 0, result.stdout


def _decide(runner, store: Path, action: str, column: str) -> None:
    argv = {"hold-add": ["hold", "add"], "hold-remove": ["hold", "remove"]}.get(action, [action])
    result = _run(
        runner, *argv, "--table", TABLE, "--column", column, "--reason", "r", "--store", str(store)
    )
    assert result.exit_code == 0, result.stdout


def _report(runner, store: Path, *extra: str) -> dict:
    result = _run(runner, "removal-report", "--store", str(store), "--json", *extra)
    assert result.exit_code == 0, result.stderr
    return json.loads(result.stdout)


def _buckets(report: dict) -> dict[str, str]:
    return {row["column"]: row["bucket"] for row in report["rows"]}


def test_removal_lifecycle_end_to_end(cli_runner, tmp_path, monkeypatch):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "b", "c", "d", "e"])
    _decide(cli_runner, store, "approve", "a")
    _decide(cli_runner, store, "approve", "b")
    _decide(cli_runner, store, "reject", "d")
    _emit(cli_runner, store)
    _decide(cli_runner, store, "approve", "e")

    # Emitted, but no scan has looked since.
    assert _buckets(_report(cli_runner, store)) == {
        "a": "emitted_not_rescanned",
        "b": "emitted_not_rescanned",
        "c": "undecided",
        "d": "kept",
        "e": "approved",
    }

    # The owner drops column a; the next scan no longer finds it. Dropping a changes the table's
    # schema fingerprint, so every other column opens a fresh generation: b is still counted as
    # emitted (and still present), d stays rejected, and e's approval resets to undecided.
    _scan(cli_runner, tmp_path, monkeypatch, store, ["b", "c", "d", "e"])
    report = _report(cli_runner, store)
    assert _buckets(report) == {
        "a": "removed",
        "b": "emitted_present",
        "c": "undecided",
        "d": "kept",
        "e": "undecided",
    }
    assert report["counts"] == {
        "removed": 1,
        "emitted_present": 1,
        "emitted_not_rescanned": 0,
        "approved": 0,
        "undecided": 2,
        "held": 0,
        "kept": 1,
    }
    b_row = next(r for r in report["rows"] if r["column"] == "b")
    assert b_row["state"] == "proposed" and b_row["emitted_at"]

    text = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--table", TABLE])
    assert text.exit_code == 0, text.stdout
    assert "(1 of 2 emitted, 50%)" in text.stdout
    assert f"duckdb.{TABLE}.a removed since" in text.stdout
    assert f"duckdb.{TABLE}.b emitted, still present" in text.stdout


def _emit(runner, store: Path) -> None:
    result = _run(runner, "emit", "--format", "ddl", "--store", str(store))
    assert result.exit_code == 0, result.stdout


def test_columns_dropped_one_scan_apart_both_report_as_removed(cli_runner, tmp_path, monkeypatch):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "b", "z"])
    _decide(cli_runner, store, "approve", "a")
    _decide(cli_runner, store, "approve", "b")
    _emit(cli_runner, store)
    # Dropping a re-proposes b in a fresh generation; dropping b next must still count it.
    _scan(cli_runner, tmp_path, monkeypatch, store, ["b", "z"])
    _scan(cli_runner, tmp_path, monkeypatch, store, ["z"])
    assert _buckets(_report(cli_runner, store)) == {
        "a": "removed",
        "b": "removed",
        "z": "undecided",
    }


def test_an_emit_carries_through_successive_sibling_drops(cli_runner, tmp_path, monkeypatch):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "b", "c", "z"])
    for column in ("a", "b", "c"):
        _decide(cli_runner, store, "approve", column)
    _emit(cli_runner, store)
    _scan(cli_runner, tmp_path, monkeypatch, store, ["b", "c", "z"])
    _scan(cli_runner, tmp_path, monkeypatch, store, ["b", "z"])
    assert _buckets(_report(cli_runner, store)) == {
        "a": "removed",
        "b": "emitted_present",
        "c": "removed",
        "z": "undecided",
    }


def test_a_column_re_added_after_its_removal_is_undecided(cli_runner, tmp_path, monkeypatch):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "z"])
    _decide(cli_runner, store, "approve", "a")
    _emit(cli_runner, store)
    _scan(cli_runner, tmp_path, monkeypatch, store, ["z"])
    assert _buckets(_report(cli_runner, store))["a"] == "removed"
    # No decision carries to a re-added column, the old emit least of all.
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "z"])
    assert _buckets(_report(cli_runner, store))["a"] == "undecided"


def test_a_reopened_emit_does_not_return_after_a_schema_change(cli_runner, tmp_path, monkeypatch):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "b", "z"])
    _decide(cli_runner, store, "approve", "a")
    _decide(cli_runner, store, "approve", "b")
    _emit(cli_runner, store)
    _decide(cli_runner, store, "reopen", "b")
    _scan(cli_runner, tmp_path, monkeypatch, store, ["b", "z"])
    assert _buckets(_report(cli_runner, store))["b"] == "undecided"


def test_an_unreadable_run_record_no_row_references_does_not_fail_the_report(
    cli_runner, tmp_path, monkeypatch
):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "b", "z"])
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "b", "z"])
    _decide(cli_runner, store, "approve", "a")
    _decide(cli_runner, store, "approve", "b")
    _emit(cli_runner, store)
    _scan(cli_runner, tmp_path, monkeypatch, store, ["b", "z"])
    # The carried-emit check reads the refresh ledger, never the old run records themselves.
    with closing(sqlite3.connect(store)) as conn:
        conn.execute(
            "UPDATE scan_runs SET record_gzip = ? WHERE seq = (SELECT MIN(seq) FROM scan_runs)",
            (b"not gzip",),
        )
        conn.commit()
    assert _buckets(_report(cli_runner, store)) == {
        "a": "removed",
        "b": "emitted_present",
        "z": "undecided",
    }


def test_json_output_keeps_stdout_pure(cli_runner, tmp_path, monkeypatch):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a"])
    result = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--json"])
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["counts"]["undecided"] == 1
    assert "Store:" in result.stderr


def test_missing_store_exits_2(cli_runner, tmp_path):
    result = cli_runner.invoke(cli, ["removal-report", "--store", str(tmp_path / "nope.db")])
    assert result.exit_code == 2
    assert "Store not found" in result.stderr


def test_since_after_until_is_a_usage_error(cli_runner, tmp_path):
    result = cli_runner.invoke(
        cli,
        [
            "removal-report",
            "--store",
            str(tmp_path / "x.db"),
            "--since",
            "2026-11-10",
            "--until",
            "2026-11-01",
        ],
    )
    assert result.exit_code == 2
    assert "--since must not be after --until" in result.stderr


def test_table_with_lone_surrogate_is_a_usage_error(cli_runner, tmp_path):
    result = cli_runner.invoke(
        cli, ["removal-report", "--store", str(tmp_path / "x.db"), "--table", "t\udcff"]
    )
    assert result.exit_code == 2
    assert "--table must not contain a lone surrogate" in result.stderr


def test_filters_by_table(cli_runner, tmp_path, monkeypatch):
    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a"])
    assert _report(cli_runner, store, "--table", "other") == {
        "counts": {
            b: 0
            for b in (
                "removed",
                "emitted_present",
                "emitted_not_rescanned",
                "approved",
                "undecided",
                "held",
                "kept",
            )
        },
        "rows": [],
    }


# A real dbt project: the scan reads manifest.json and catalog.json, the emitted DDL runs
# against DuckDB, and the catalog is regenerated from the table, as `dbt docs generate` does.
DBT_MODEL = "model.shop.orders"
DBT_COLUMNS = ["order_id", "status", "legacy_flag", "old_promo_code", "fax_number"]


def _orders_columns(tmp_path: Path) -> list[str]:
    """The orders table's columns in shop.db, in table order."""
    with duckdb.connect(str(tmp_path / "shop.db")) as con:
        rows = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'orders' ORDER BY ordinal_position"
        ).fetchall()
    return [row[0] for row in rows]


def _dbt_generate(tmp_path: Path) -> None:
    """Write the dbt artifacts for orders, with catalog columns read from shop.db."""
    columns = _orders_columns(tmp_path)
    node = {
        "unique_id": DBT_MODEL,
        "name": "orders",
        "resource_type": "model",
        "database": "shop",
        "schema": "main",
        "alias": "orders",
        "relation_name": '"shop"."main"."orders"',
        "columns": {c: {"name": c} for c in DBT_COLUMNS},
        "depends_on": {"nodes": []},
        "compiled_code": "select * from raw_orders",
    }
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {DBT_MODEL: node},
        "child_map": {DBT_MODEL: []},
    }
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            DBT_MODEL: {
                "columns": {c: {"type": "VARCHAR", "index": i} for i, c in enumerate(columns)},
                "stats": {"last_modified": {"value": "2020-01-01 08:00UTC", "include": True}},
            }
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))


def _dbt_project(tmp_path: Path) -> tuple[Path, Path]:
    """Create shop.db with the orders table, its dbt artifacts, and a config; return both."""
    with duckdb.connect(str(tmp_path / "shop.db")) as con:
        con.execute(f"CREATE TABLE orders ({', '.join(c + ' VARCHAR' for c in DBT_COLUMNS)})")
    _dbt_generate(tmp_path)
    config = tmp_path / "dataprune.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "dbt", "manifest": str(tmp_path / "manifest.json")},
                "tables": [{"name": "orders"}],
                "critical_guard": {"protected_patterns": [".*_id$"]},
            }
        )
    )
    return config, tmp_path / "rec.db"


def _dbt_scan(runner: StrictCliRunner, config: Path, store: Path) -> None:
    result = _run(runner, "scan", "--config", str(config), "--store", str(store), "--no-notify")
    assert result.exit_code == 0, result.stdout + result.stderr


def _dbt_decide_and_emit(runner: StrictCliRunner, store: Path) -> str:
    """Approve two review columns, reject one, and return the emitted DDL."""
    for action, column in (
        ("approve", "legacy_flag"),
        ("approve", "old_promo_code"),
        ("reject", "fax_number"),
    ):
        args = ("--table", DBT_MODEL, "--column", column, "--reason", "r", "--store", str(store))
        result = _run(runner, action, *args)
        assert result.exit_code == 0, result.stdout + result.stderr
    emitted = _run(runner, "emit", "--format", "ddl", "--store", str(store))
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    return emitted.stdout


def test_dbt_columns_dropped_with_the_emitted_ddl_report_as_removed(cli_runner, tmp_path):
    config, store = _dbt_project(tmp_path)
    _dbt_scan(cli_runner, config, store)
    ddl = _dbt_decide_and_emit(cli_runner, store)

    assert _buckets(_report(cli_runner, store)) == {
        "legacy_flag": "emitted_not_rescanned",
        "old_promo_code": "emitted_not_rescanned",
        "fax_number": "kept",
        "status": "undecided",
    }, "order_id is kept by the scan, so it is not a removal recommendation"
    before = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--table", DBT_MODEL])
    assert f"dbt.{DBT_MODEL}.legacy_flag emitted, not rescanned since 20" in before.stdout

    with duckdb.connect(str(tmp_path / "shop.db")) as con:
        con.execute(ddl)
    assert _orders_columns(tmp_path) == ["order_id", "status", "fax_number"], (
        "the emitted DDL drops the approved columns"
    )
    _dbt_generate(tmp_path)
    _dbt_scan(cli_runner, config, store)

    report = _report(cli_runner, store, "--table", DBT_MODEL)
    assert _buckets(report) == {
        "legacy_flag": "removed",
        "old_promo_code": "removed",
        "fax_number": "kept",
        "status": "undecided",
    }
    assert report["counts"] == {
        "removed": 2,
        "emitted_present": 0,
        "emitted_not_rescanned": 0,
        "approved": 0,
        "undecided": 1,
        "held": 0,
        "kept": 1,
    }
    text = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--table", DBT_MODEL])
    assert text.exit_code == 0, text.stdout + text.stderr
    assert "(2 of 2 emitted, 100%)" in text.stdout
    assert f"dbt.{DBT_MODEL}.legacy_flag removed since" in text.stdout


def test_dbt_columns_emitted_but_not_dropped_report_as_still_present(cli_runner, tmp_path):
    config, store = _dbt_project(tmp_path)
    _dbt_scan(cli_runner, config, store)
    _dbt_decide_and_emit(cli_runner, store)

    # The owner has not run the DDL yet: the regenerated catalog still lists every column.
    _dbt_generate(tmp_path)
    _dbt_scan(cli_runner, config, store)

    report = _report(cli_runner, store, "--table", DBT_MODEL)
    assert _buckets(report)["legacy_flag"] == "emitted_present"
    assert _buckets(report)["old_promo_code"] == "emitted_present"
    assert report["counts"]["removed"] == 0
    text = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--table", DBT_MODEL])
    assert "(0 of 2 emitted, 0%)" in text.stdout
    assert f"dbt.{DBT_MODEL}.legacy_flag emitted, still present since" in text.stdout


def test_held_text_line(cli_runner, tmp_path, monkeypatch):
    """Held appears in JSON and text counts."""
    from outcomes import assert_ok

    store = tmp_path / "rec.db"
    _scan(cli_runner, tmp_path, monkeypatch, store, ["a", "b"])
    _decide(cli_runner, store, "hold-add", "a")
    assert _report(cli_runner, store)["counts"]["held"] == 1
    result = cli_runner.invoke(cli, ["removal-report", "--store", str(store)])
    assert_ok(result)
    assert any(line.strip().startswith("held") for line in result.stdout.splitlines())

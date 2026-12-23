# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt DDL emit renders the warehouse dialect with the warehouse's exact names."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from helpers import deny_notify

from dataprune.cli.app import cli

TABLE = "model.demo.orders"
MANIFEST_VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CATALOG_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"


def _write_manifest(
    path: Path,
    *,
    adapter_type: str | None = "duckdb",
    database: str = "prod",
    schema: str = "analytics",
    alias: str = "orders",
    relation_name: str | None = None,
    columns: dict[str, Any] | None = None,
) -> Path:
    metadata: dict[str, Any] = {"dbt_schema_version": MANIFEST_VERSION}
    if adapter_type is not None:
        metadata["adapter_type"] = adapter_type
    node: dict[str, Any] = {
        "unique_id": TABLE,
        "name": "orders",
        "resource_type": "model",
        "package_name": "demo",
        "database": database,
        "schema": schema,
        "alias": alias,
        "columns": columns
        if columns is not None
        else {"cold": {"name": "cold"}, "hot": {"name": "hot"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold, 2 as hot",
        "config": {"materialized": "table"},
    }
    if relation_name is not None:
        node["relation_name"] = relation_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "nodes": {TABLE: node},
                "child_map": {},
            }
        )
    )
    return path


def _write_catalog(
    path: Path,
    *,
    database: str | None = "PROD",
    schema: str = "ANALYTICS",
    name: str = "ORDERS",
    columns: dict[str, Any] | None = None,
) -> Path:
    metadata: dict[str, Any] = {
        "type": "BASE TABLE",
        "schema": schema,
        "name": name,
        "owner": "demo",
    }
    if database is not None:
        metadata["database"] = database
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": CATALOG_VERSION},
                "nodes": {
                    TABLE: {
                        "metadata": metadata,
                        "columns": columns
                        if columns is not None
                        else {"NOTE": {"type": "TEXT", "index": 1}},
                        "stats": {},
                    }
                },
                "sources": {},
            }
        )
    )
    return path


def _invoke(runner, monkeypatch, cwd: Path, args: list[str]):
    monkeypatch.chdir(cwd)
    result = runner.invoke(cli, args)
    return SimpleNamespace(
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr,
        output=result.stdout + result.stderr,
        exception=result.exception,
    )


def _scan_and_approve(tmp_path: Path, monkeypatch, runner, proj: Path, *, column: str = "cold"):
    store = tmp_path / "rec.db"
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    deny_notify(monkeypatch)
    common = ["--store", str(store)]
    scanned = _invoke(
        runner,
        monkeypatch,
        proj,
        ["scan", "--adapter", "dbt", "--table", TABLE, *common, "--no-notify"],
    )
    assert scanned.exit_code == 0, scanned.output
    approved = _invoke(
        runner,
        monkeypatch,
        proj,
        ["approve", "--table", TABLE, "--column", column, "--reason", "ok", *common],
    )
    assert approved.exit_code == 0, approved.output
    return store


def _emit(runner, monkeypatch, proj: Path, store: Path, *extra: str):
    return _invoke(
        runner,
        monkeypatch,
        proj,
        [
            "emit",
            "--format",
            "ddl",
            *extra,
            "--table",
            TABLE,
            "--store",
            str(store),
        ],
    )


def test_snowflake_catalog_renders_uppercase_exact_names(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type="snowflake",
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(proj / "target" / "catalog.json")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "PROD"."ANALYTICS"."ORDERS" DROP COLUMN "NOTE";' in emitted.output


def test_bigquery_without_catalog_uses_backticks(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="bigquery")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert "ALTER TABLE `prod`.`analytics`.`orders` DROP COLUMN `cold`;" in emitted.output


def test_databricks_without_catalog_uses_backticks(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="databricks")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert "ALTER TABLE `prod`.`analytics`.`orders` DROP COLUMN `cold`;" in emitted.output


def test_snowflake_without_catalog_refuses(tmp_path: Path, monkeypatch, cli_runner):
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction, RecommendationState

    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="snowflake")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    monkeypatch.chdir(proj)
    result = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            TABLE,
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 1, result.stderr
    assert "catalog.json" in result.stderr
    assert "ALTER TABLE" not in result.stdout.upper()
    assert "ALTER TABLE" not in result.stderr.upper()
    db = SqliteStore(store, read_only=True)
    try:
        rec = db.get("dbt", TABLE, "cold")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert [e for e in rec.events if e.action == DecisionAction.EMIT] == []
    finally:
        db.close()


def test_postgres_without_catalog_refuses(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="postgres")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "catalog.json" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_missing_adapter_type_refuses_and_explicit_dialect_emits(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type=None,
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(proj / "target" / "catalog.json")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    refused = _emit(cli_runner, monkeypatch, proj, store)
    assert refused.exit_code == 1, refused.output
    assert "metadata.adapter_type" in refused.output
    assert "--dialect" in refused.output
    emitted = _emit(cli_runner, monkeypatch, proj, store, "--dialect", "snowflake")
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "PROD"."ANALYTICS"."ORDERS" DROP COLUMN "NOTE";' in emitted.output


def test_unmapped_adapter_type_refuses_naming_the_type(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="mydb")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "mydb" in emitted.output
    assert "--dialect" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def _assert_no_emit_recorded(store: Path, column: str) -> None:
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction, RecommendationState

    db = SqliteStore(store, read_only=True)
    try:
        rec = db.get("dbt", TABLE, column)
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert [e for e in rec.events if e.action == DecisionAction.EMIT] == []
    finally:
        db.close()


def _write_note_project(proj: Path, adapter_type: str | None) -> None:
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type=adapter_type,
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(proj / "target" / "catalog.json")


def test_snowflake_explicit_duckdb_without_catalog_refuses(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="snowflake")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store, "--dialect", "duckdb")
    assert emitted.exit_code == 1, emitted.output
    assert "Snowflake folds unquoted names to upper case" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "cold")


def test_snowflake_explicit_bigquery_without_catalog_refuses(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="snowflake")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store, "--dialect", "bigquery")
    assert emitted.exit_code == 1, emitted.output
    assert "Snowflake folds unquoted names to upper case" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "cold")


def test_unmapped_warehouse_explicit_duckdb_without_catalog_refuses(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="oracle")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store, "--dialect", "duckdb")
    assert emitted.exit_code == 1, emitted.output
    assert "which has no known DDL dialect or naming rule" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "cold")


def test_snowflake_exact_relation_explicit_duckdb_emits(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_note_project(proj, "snowflake")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store, "--dialect", "duckdb")
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "PROD"."ANALYTICS"."ORDERS" DROP COLUMN "NOTE";' in emitted.output


def test_unmapped_warehouse_exact_relation_explicit_duckdb_emits(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_note_project(proj, "oracle")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store, "--dialect", "duckdb")
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "PROD"."ANALYTICS"."ORDERS" DROP COLUMN "NOTE";' in emitted.output


def test_no_catalog_refusal_states_the_reason_and_remedy(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="snowflake")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "Snowflake folds unquoted names to upper case" in emitted.output
    assert "and the run was scanned without catalog.json" in emitted.output
    assert "Run `dbt docs generate` and scan with catalog.json, then emit again." in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "cold")


def test_mismatched_catalog_refusal_states_the_remedy(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type="snowflake",
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(proj / "target" / "catalog.json", schema="OTHER")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert (
        "and the catalog.json the run was scanned with has no entry for the table that "
        "matches the manifest's database, schema and name "
        "(it may come from another build or target)" in emitted.output
    )
    assert (
        "Regenerate catalog.json with `dbt docs generate` for the target the scan used, "
        "re-scan, then emit again." in emitted.output
    )
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "NOTE")


def test_record_from_before_this_version_refuses(tmp_path: Path, monkeypatch, cli_runner):
    from helpers import make_run_record, seed_run
    from store_harness import SqliteStore

    proj = tmp_path / "proj"
    manifest = _write_manifest(proj / "target" / "manifest.json")
    store = tmp_path / "rec.db"
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    deny_notify(monkeypatch)
    record = make_run_record(
        ["cold"],
        table=TABLE,
        adapter="dbt",
        run_id="run1",
        relation_name="prod.analytics.orders",
    )
    data = record.to_dict()
    data["adapter_data"] = {"manifest": str(manifest)}
    seed_run(store, data)
    db = SqliteStore(store)
    try:
        db.propose(
            "dbt",
            TABLE,
            "cold",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
            relation_name="prod.analytics.orders",
        )
        db.decide("dbt", TABLE, "cold", actor="u", action="approve", reason="ok")
    finally:
        db.close()
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "recorded by an earlier version" in emitted.output
    assert "Re-scan the table with this version, then emit again." in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "cold")


def test_clickhouse_without_catalog_refuses(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(proj / "target" / "manifest.json", adapter_type="clickhouse")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj)
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "ClickHouse matches names case-sensitively" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "cold")


def test_clickhouse_exact_relation_emits_in_clickhouse(tmp_path: Path, monkeypatch, cli_runner):
    proj = tmp_path / "proj"
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type="clickhouse",
        database="PROD",
        schema="ANALYTICS",
        alias="ORDERS",
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(proj / "target" / "catalog.json")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "PROD"."ANALYTICS"."ORDERS" DROP COLUMN "NOTE";' in emitted.output


def _assert_emit_recorded(store: Path, column: str) -> None:
    from store_harness import SqliteStore

    from dataprune.core.recommendations import DecisionAction

    db = SqliteStore(store, read_only=True)
    try:
        rec = db.get("dbt", TABLE, column)
        assert rec is not None
        assert [e for e in rec.events if e.action == DecisionAction.EMIT] != []
    finally:
        db.close()


def test_clickhouse_without_database_emits_two_part_exact_names(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type="clickhouse",
        database="",
        schema="ANALYTICS",
        relation_name="`ANALYTICS`.`orders`",
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(
        proj / "target" / "catalog.json",
        database=None,
        schema="ANALYTICS",
        name="orders",
    )
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "ANALYTICS"."orders" DROP COLUMN "NOTE";' in emitted.output
    _assert_emit_recorded(store, "NOTE")


def test_clickhouse_catalog_with_a_database_refuses_as_mismatched(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type="clickhouse",
        database="",
        relation_name="`analytics`.`orders`",
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(
        proj / "target" / "catalog.json",
        database="PROD",
        schema="ANALYTICS",
        name="orders",
    )
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert (
        "and the catalog.json the run was scanned with has no entry for the table that "
        "matches the manifest's database, schema and name "
        "(it may come from another build or target)" in emitted.output
    )
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "NOTE")


@pytest.mark.parametrize(
    (
        "manifest_db",
        "manifest_schema",
        "manifest_alias",
        "catalog_db",
        "catalog_schema",
        "catalog_name",
        "relation_name",
    ),
    [
        ("prod", "analytics", "orders", "PROD", "ANALYTICS", "ORDERS", None),
        ("prod", "ANALYTICS", "ORDERS", "PROD", "ANALYTICS", "ORDERS", None),
        ("PROD", "analytics", "ORDERS", "PROD", "ANALYTICS", "ORDERS", None),
        ("PROD", "ANALYTICS", "orders", "PROD", "ANALYTICS", "ORDERS", None),
        ("", "analytics", "orders", None, "ANALYTICS", "orders", "`analytics`.`orders`"),
    ],
    ids=[
        "all-parts-differ",
        "database-differs",
        "schema-differs",
        "name-differs",
        "two-part-schema-differs",
    ],
)
def test_clickhouse_case_variant_catalog_refuses_as_mismatched(
    tmp_path: Path,
    monkeypatch,
    cli_runner,
    manifest_db,
    manifest_schema,
    manifest_alias,
    catalog_db,
    catalog_schema,
    catalog_name,
    relation_name,
):
    proj = tmp_path / "proj"
    _write_manifest(
        proj / "target" / "manifest.json",
        adapter_type="clickhouse",
        database=manifest_db,
        schema=manifest_schema,
        alias=manifest_alias,
        relation_name=relation_name,
        columns={"NOTE": {"name": "NOTE"}},
    )
    _write_catalog(
        proj / "target" / "catalog.json",
        database=catalog_db,
        schema=catalog_schema,
        name=catalog_name,
    )
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 1, emitted.output
    assert "ClickHouse matches names case-sensitively" in emitted.output
    assert (
        "and the catalog.json the run was scanned with has no entry for the table that "
        "matches the manifest's database, schema and name "
        "(it may come from another build or target)" in emitted.output
    )
    assert "ALTER TABLE" not in emitted.output.upper()
    _assert_no_emit_recorded(store, "NOTE")


def test_bigquery_case_variant_catalog_uses_the_manifest_relation(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_note_project(proj, "bigquery")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert "ALTER TABLE `prod`.`analytics`.`orders` DROP COLUMN `NOTE`;" in emitted.output
    assert "PROD" not in emitted.output
    assert "ANALYTICS" not in emitted.output
    assert "ORDERS" not in emitted.output


def test_duckdb_case_variant_catalog_keeps_the_catalog_spelling(
    tmp_path: Path, monkeypatch, cli_runner
):
    proj = tmp_path / "proj"
    _write_note_project(proj, "duckdb")
    store = _scan_and_approve(tmp_path, monkeypatch, cli_runner, proj, column="NOTE")
    emitted = _emit(cli_runner, monkeypatch, proj, store)
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "PROD"."ANALYTICS"."ORDERS" DROP COLUMN "NOTE";' in emitted.output

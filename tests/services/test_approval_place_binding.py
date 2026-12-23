# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approvals bind to the table's physical place: relation plus source digest.

A scan observing a different place starts a new generation, exactly as
a schema change does: approvals reset, holds and rejections carry.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import snowflake_semantic_fake
from databricks_canned import fixture_rows, inventory_handler, make_adapter
from fakes_storage import FakeDecisionRepo
from helpers import TESTS_DIR, deny_notify, fixture_path
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.databricks.statements import RECENCY_SQL
from dataprune.adapters.options import (
    AdapterOptionsError,
    OptionSpec,
    source_identity_digest,
    validate_option_specs,
)
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.services.recommendations import RecommendationService

ADAPTER = "snow"
TABLE = "t"
FP = "fp"
COLUMNS = {"a": "INT", "b": "INT"}
DEV = "dev.analytics.orders"
PROD = "prod.analytics.orders"
DIGEST_ONE = "sha256:" + "a" * 64
DIGEST_TWO = "sha256:" + "b" * 64


def _service(repo: FakeDecisionRepo | None = None) -> RecommendationService:
    return RecommendationService(repo or FakeDecisionRepo())


def _observe(
    service: RecommendationService,
    columns: dict[str, str],
    run_id: str,
    *,
    fingerprint: str = FP,
    relation: str | None = None,
    digest: str | None = None,
):
    return service.record_observation(
        ADAPTER,
        TABLE,
        columns,
        schema_fingerprint=fingerprint,
        run_id=run_id,
        relation_name=relation,
        source_digest=digest,
    )


def _decide(service: RecommendationService, column: str, action: str, **kwargs) -> None:
    service.record_decision(ADAPTER, TABLE, column, actor="u", action=action, reason="ok", **kwargs)


def test_source_digest_covers_only_identifying_options() -> None:
    specs = (
        OptionSpec(key="account", source_identity=True),
        OptionSpec(key="user"),
        OptionSpec(key="role"),
    )
    first = source_identity_digest(specs, {"account": "acct", "user": "u1", "role": "r1"})
    same_source = source_identity_digest(specs, {"account": "acct", "user": "u2"})
    other_source = source_identity_digest(specs, {"account": "other"})
    assert first is not None and first.startswith("sha256:")
    assert first == same_source
    assert first != other_source
    assert "acct" not in first


def test_source_digest_none_without_identifying_specs() -> None:
    specs = (OptionSpec(key="manifest"), OptionSpec(key="catalog"))
    assert source_identity_digest(specs, {"manifest": "m.json"}) is None


def test_source_digest_secret_cannot_identify_source() -> None:
    with pytest.raises(AdapterOptionsError, match="must not identify the source"):
        validate_option_specs(
            (
                OptionSpec(
                    key="token",
                    secret=True,
                    flag=False,
                    config=False,
                    show_value=False,
                    source_identity=True,
                ),
            )
        )


def test_source_identity_lowercase_needs_source_identity() -> None:
    with pytest.raises(AdapterOptionsError):
        validate_option_specs((OptionSpec(key="account", source_identity_lowercase=True),))


def test_source_identity_digest_lowercases_account_and_hostname() -> None:
    upper_account = source_identity_digest(SnowflakeAdapter.option_specs, {"account": "ACCT"})
    lower_account = source_identity_digest(SnowflakeAdapter.option_specs, {"account": "acct"})
    assert upper_account is not None and upper_account == lower_account
    upper_host = source_identity_digest(
        DatabricksAdapter.option_specs,
        {"server_hostname": "EXAMPLE.CLOUD.DATABRICKS.COM", "http_path": "/sql/1.0/warehouses/abc"},
    )
    lower_host = source_identity_digest(
        DatabricksAdapter.option_specs,
        {"server_hostname": "example.cloud.databricks.com", "http_path": "/sql/1.0/warehouses/abc"},
    )
    assert upper_host is not None and upper_host == lower_host
    changed_path = source_identity_digest(
        DatabricksAdapter.option_specs,
        {"server_hostname": "example.cloud.databricks.com", "http_path": "/SQL/1.0/WAREHOUSES/ABC"},
    )
    assert changed_path is not None and changed_path != lower_host


def test_account_case_change_alone_keeps_approval() -> None:
    service = _service()
    upper = source_identity_digest(SnowflakeAdapter.option_specs, {"account": "ACCT"})
    lower = source_identity_digest(SnowflakeAdapter.option_specs, {"account": "acct"})
    assert upper is not None and upper == lower
    _observe(service, COLUMNS, "run1", relation=DEV, digest=upper)
    _decide(service, "a", "approve")
    rescan = _observe(service, COLUMNS, "run2", relation=DEV, digest=lower)
    by_col = {r.column: r for r in rescan}
    assert by_col["a"].generation == 0
    assert by_col["a"].state == RecommendationState.APPROVED


def test_source_digest_declared_but_unset_is_stable() -> None:
    specs = (OptionSpec(key="account", source_identity=True),)
    assert source_identity_digest(specs, {}) == source_identity_digest(specs, {})


def test_same_place_rescan_keeps_approval() -> None:
    service = _service()
    _observe(service, COLUMNS, "run1", relation=DEV, digest=DIGEST_ONE)
    _decide(service, "a", "approve")
    rescan = _observe(service, COLUMNS, "run2", relation=DEV, digest=DIGEST_ONE)
    by_col = {r.column: r for r in rescan}
    assert by_col["a"].generation == 0
    assert by_col["a"].state == RecommendationState.APPROVED
    assert (rescan.new_count, rescan.unchanged_count) == (0, 2)
    assert by_col["a"].relation_name == DEV
    assert by_col["a"].source_digest == DIGEST_ONE


def test_relation_change_resets_approval() -> None:
    service = _service()
    _observe(service, COLUMNS, "run1", relation=DEV, digest=DIGEST_ONE)
    _decide(service, "a", "approve")
    moved = _observe(service, COLUMNS, "run2", relation=PROD, digest=DIGEST_ONE)
    by_col = {r.column: r for r in moved}
    assert by_col["a"].generation == 1
    assert by_col["a"].state == RecommendationState.PROPOSED
    assert all(e.action != DecisionAction.APPROVE for e in by_col["a"].events)
    assert by_col["a"].relation_name == PROD


def test_source_change_with_same_relation_resets_approval() -> None:
    service = _service()
    _observe(service, COLUMNS, "run1", relation=DEV, digest=DIGEST_ONE)
    _decide(service, "a", "approve")
    moved = _observe(service, COLUMNS, "run2", relation=DEV, digest=DIGEST_TWO)
    by_col = {r.column: r for r in moved}
    assert by_col["a"].generation == 1
    assert by_col["a"].state == RecommendationState.PROPOSED
    assert by_col["a"].source_digest == DIGEST_TWO


def test_unknown_stored_place_plus_known_scan_starts_new_generation() -> None:
    service = _service()
    _observe(service, COLUMNS, "run1")
    _decide(service, "a", "approve")
    moved = _observe(service, COLUMNS, "run2", relation=DEV, digest=DIGEST_ONE)
    by_col = {r.column: r for r in moved}
    assert by_col["a"].generation == 1
    assert by_col["a"].state == RecommendationState.PROPOSED


def test_place_less_rescan_touches() -> None:
    service = _service()
    _observe(service, COLUMNS, "run1")
    _decide(service, "a", "approve")
    rescan = _observe(service, COLUMNS, "run2")
    by_col = {r.column: r for r in rescan}
    assert by_col["a"].generation == 0
    assert by_col["a"].state == RecommendationState.APPROVED


def test_hold_carries_across_place_change() -> None:
    service = _service()
    _observe(service, COLUMNS, "run1", relation=DEV, digest=DIGEST_ONE)
    _decide(service, "a", "keep_alive", expires_at="2099-01-01")
    _decide(service, "b", "approve")
    moved = _observe(service, COLUMNS, "run2", relation=PROD, digest=DIGEST_ONE)
    by_col = {r.column: r for r in moved}
    assert by_col["a"].generation == 1
    assert by_col["a"].state == RecommendationState.REJECTED
    assert any(
        e.action == DecisionAction.KEEP_ALIVE and "carried from gen 0" in (e.reason or "")
        for e in by_col["a"].events
    )
    assert by_col["b"].state == RecommendationState.PROPOSED


def test_store_without_place_columns_refuses_damaged(tmp_path: Path) -> None:
    """A store that lost its place columns is damaged and refused, never healed."""
    import sqlite3

    from dataprune.storage.sqlite_backend import NotAStoreError

    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose(ADAPTER, TABLE, "a", schema_fingerprint=FP, run_id="run1", verdict="prune")
        store.decide(ADAPTER, TABLE, "a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("ALTER TABLE recommendations DROP COLUMN relation_name")
        conn.execute("ALTER TABLE recommendations DROP COLUMN source_digest")
        conn.commit()
    finally:
        conn.close()
    before = store_path.read_bytes()
    with pytest.raises(NotAStoreError, match="column recommendations.relation_name"):
        SqliteStore(store_path, read_only=True)
    with pytest.raises(NotAStoreError, match="column recommendations.source_digest"):
        SqliteStore(store_path)
    assert store_path.read_bytes() == before


DBT_TABLE = "model.jaffle_shop.orders"
DBT_CONFIG = TESTS_DIR.parent / "examples" / "dbt.yml"


def _write_manifest(tmp_path: Path, *, database: str) -> Path:
    manifest = json.loads(fixture_path("dbt_manifest.json").read_text())
    for node in manifest["nodes"].values():
        node["database"] = database
    for source in manifest.get("sources", {}).values():
        source["database"] = database
    path = tmp_path / f"manifest-{database}.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(tmp_path: Path, manifest: Path, store: Path):
    return StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(DBT_CONFIG),
            "--table",
            DBT_TABLE,
            "--adapter-option",
            f"manifest={manifest}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )


def _seeded_place_mismatch_store(
    tmp_path: Path,
    *,
    record_place: tuple[str | None, str | None],
    approved_place: tuple[str | None, str | None],
) -> Path:
    from helpers import make_run_record, seed_run

    from dataprune.core.recommendations import schema_fingerprint_for_table

    store_path = tmp_path / "rec.db"
    record = make_run_record(
        ["c"],
        table="t",
        adapter="duckdb",
        run_id="run1",
        relation_name=record_place[0],
        source_digest=record_place[1],
    )
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb",
            "t",
            "c",
            schema_fingerprint=schema_fingerprint_for_table({"c": None}),
            run_id="run1",
            verdict="prune",
            relation_name=approved_place[0],
            source_digest=approved_place[1],
        )
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def test_emit_refuses_approval_for_different_relation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _seeded_place_mismatch_store(
        tmp_path, record_place=(PROD, DIGEST_ONE), approved_place=(DEV, DIGEST_ONE)
    )
    emitted = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert emitted.exit_code != 0
    assert "different physical relation" in emitted.output
    assert "dev.analytics.orders" not in emitted.output
    assert "prod.analytics.orders" not in emitted.output
    assert "DROP COLUMN" not in emitted.output
    db = SqliteStore(store_path)
    try:
        rec = db.get("duckdb", "t", "c")
        assert rec is not None and rec.state == RecommendationState.APPROVED
    finally:
        db.close()


def test_emit_refuses_approval_for_different_source(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _seeded_place_mismatch_store(
        tmp_path, record_place=(PROD, DIGEST_ONE), approved_place=(PROD, DIGEST_TWO)
    )
    emitted = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert emitted.exit_code != 0
    assert "different warehouse source" in emitted.output
    assert DIGEST_ONE not in emitted.output
    assert DIGEST_TWO not in emitted.output
    assert "DROP COLUMN" not in emitted.output


def test_same_place_rescan_keeps_approval_and_emit_output() -> None:
    from helpers import make_run_record

    from dataprune.core.emit import emit_ddl

    service = _service()
    _observe(service, {"a": "INT"}, "run1", relation=DEV, digest=DIGEST_ONE)
    _decide(service, "a", "approve")
    rec = make_run_record(
        ["a"],
        table="t",
        adapter="duckdb",
        run_id="run1",
        relation_name=DEV,
        source_digest=DIGEST_ONE,
    )
    first = emit_ddl(rec, rec.to_dict(), approved_columns=["a"])
    assert 'DROP COLUMN "a"' in first
    _observe(service, {"a": "INT"}, "run2", relation=DEV, digest=DIGEST_ONE)
    assert service.get(ADAPTER, TABLE, "a").state == RecommendationState.APPROVED
    assert emit_ddl(rec, rec.to_dict(), approved_columns=["a"]) == first


def _digest_of(values: dict[str, str]) -> str:
    """Digest of one identifying mapping, in the stored canonical form."""
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    )


class _CliSnowflake(SnowflakeAdapter):
    """Snowflake adapter wired to the semantic fake, for CLI-level tests."""

    @classmethod
    def driver_available(cls) -> bool:
        return True

    def _connect(self):
        return self._session.connect(lambda: snowflake_semantic_fake.connect(), lambda conn: None)


_SF_TABLE = "dataprune_demo.demo.wide_events"
_SF_FQN = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS"
_SF_SCENARIO = {
    "tables": {
        "DATAPRUNE_DEMO\x1fDEMO\x1fWIDE_EVENTS": {
            "type": "BASE TABLE",
            "columns": [["A", "TEXT"], ["B", "NUMBER"]],
            "created_days_ago": 400,
        }
    },
    "access_history": [
        {
            "days_ago": 5.0,
            "query_id": "q1",
            "base": [
                {
                    "objectDomain": "TABLE",
                    "objectId": 7,
                    "objectName": _SF_FQN,
                    "columns": [],
                }
            ],
        }
    ],
    "dependencies": [],
    "views": {"DATAPRUNE_DEMO": []},
}


def _sf_scan(tmp_path: Path, monkeypatch, *, account: str, store: Path) -> None:
    monkeypatch.setitem(ADAPTER_REGISTRY, "clisf", _CliSnowflake)
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", account)
    monkeypatch.setenv("SNOWFLAKE_USER", "user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "pass")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "DATAPRUNE_DEMO")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "DEMO")
    scenario_path = tmp_path / "sf-scenario.json"
    scenario_path.write_text(json.dumps(_SF_SCENARIO), encoding="utf-8")
    monkeypatch.setenv("FAKE_SF_SCENARIO", str(scenario_path))
    monkeypatch.delenv("FAKE_SF_SHOW_STRICT", raising=False)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        "adapter:\n  type: clisf\ntables:\n  - name: dataprune_demo.demo.wide_events\n",
        encoding="utf-8",
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config_path),
            "--max-prune-fraction",
            "1.0",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output


def _approve_cli(*, table: str, column: str, store: Path, adapter: str, config: Path) -> None:
    result = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            table,
            "--column",
            column,
            "--reason",
            "ok",
            "--force",
            "--store",
            str(store),
            "--adapter",
            adapter,
            "--config",
            str(config),
        ],
    )
    assert result.exit_code == 0, result.output


def _latest_record(store: Path):
    track = store.with_suffix(".jsonl")
    exported = StrictCliRunner().invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.output
    from dataprune.core.runs import RunRecord

    return RunRecord.from_dict(json.loads(track.read_text().splitlines()[-1]))


def test_cli_snowflake_account_change_resets_approval(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "place_tester")
    deny_notify(monkeypatch)
    store = tmp_path / "rec.db"
    _sf_scan(tmp_path, monkeypatch, account="acct", store=store)
    assert _latest_record(store).source_digest == _digest_of({"account": "acct"})
    _approve_cli(
        table=_SF_TABLE,
        column="A",
        store=store,
        adapter="clisf",
        config=tmp_path / "dataprune.yml",
    )
    db = SqliteStore(store)
    try:
        rec = db.get("clisf", _latest_record(store).table, "A")
        assert rec is not None and rec.state == RecommendationState.APPROVED
    finally:
        db.close()
    _sf_scan(tmp_path, monkeypatch, account="other", store=store)
    assert _latest_record(store).source_digest == _digest_of({"account": "other"})
    db = SqliteStore(store)
    try:
        rec = db.get("clisf", _latest_record(store).table, "A")
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        assert rec.generation == 1
    finally:
        db.close()


_DBX_TABLE = "main.demo.wide_events"
_DBX_HOST = "example.cloud.databricks.com"


def _dbx_scan(tmp_path: Path, monkeypatch, *, http_path: str, store: Path) -> None:
    def _on_sql(sql, _params):
        if sql == RECENCY_SQL:
            return fixture_rows("recency-demo.json")
        return None

    def _from_options(options, table_name=""):
        adapter, _connection = make_adapter(inventory_handler(on_sql=_on_sql))
        return adapter

    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", DatabricksAdapter)
    monkeypatch.setattr(DatabricksAdapter, "from_options", _from_options)
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", _DBX_HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", http_path)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        "adapter:\n  type: databricks\ntables:\n  - name: main.demo.wide_events\n",
        encoding="utf-8",
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config_path),
            "--max-prune-fraction",
            "1.0",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output


def test_cli_databricks_http_path_change_resets_approval(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "place_tester")
    deny_notify(monkeypatch)
    store = tmp_path / "rec.db"
    _dbx_scan(tmp_path, monkeypatch, http_path="/sql/1.0/warehouses/abc123", store=store)
    assert _latest_record(store).source_digest == _digest_of(
        {"http_path": "/sql/1.0/warehouses/abc123", "server_hostname": _DBX_HOST}
    )
    _approve_cli(
        table=_DBX_TABLE,
        column="user_id",
        store=store,
        adapter="databricks",
        config=tmp_path / "dataprune.yml",
    )
    db = SqliteStore(store)
    try:
        rec = db.get("databricks", _latest_record(store).table, "user_id")
        assert rec is not None and rec.state == RecommendationState.APPROVED
    finally:
        db.close()
    _dbx_scan(tmp_path, monkeypatch, http_path="/sql/1.0/warehouses/def456", store=store)
    assert _latest_record(store).source_digest == _digest_of(
        {"http_path": "/sql/1.0/warehouses/def456", "server_hostname": _DBX_HOST}
    )
    db = SqliteStore(store)
    try:
        rec = db.get("databricks", _latest_record(store).table, "user_id")
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        assert rec.generation == 1
    finally:
        db.close()


def test_checklist_refuses_approval_for_different_place(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _seeded_place_mismatch_store(
        tmp_path, record_place=(PROD, DIGEST_ONE), approved_place=(DEV, DIGEST_ONE)
    )
    shown = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert shown.exit_code != 0
    assert "different physical relation" in shown.output
    assert "**Approved columns:**" not in shown.output


def test_checklist_renders_matching_place_approval(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _seeded_place_mismatch_store(
        tmp_path, record_place=(PROD, DIGEST_ONE), approved_place=(PROD, DIGEST_ONE)
    )
    shown = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert shown.exit_code == 0, shown.output
    assert "Approved columns" in shown.output


def test_dbt_dev_to_prod_resets_approval_and_emits_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "place_tester")
    deny_notify(monkeypatch)
    store = tmp_path / "rec.db"
    scanned = _scan(tmp_path, _write_manifest(tmp_path, database="dev"), store)
    assert scanned.exit_code == 0, f"dev scan failed: {scanned.output}\n{scanned.exception}"
    approved = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            DBT_TABLE,
            "--column",
            "status",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    db = SqliteStore(store)
    try:
        rec = db.get("dbt", DBT_TABLE, "status")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert rec.generation == 0
        assert rec.relation_name == "dev.analytics.orders"
    finally:
        db.close()
    rescanned = _scan(tmp_path, _write_manifest(tmp_path, database="prod"), store)
    assert rescanned.exit_code == 0, f"prod scan failed: {rescanned.output}\n{rescanned.exception}"
    assert "physical place changed" in rescanned.output
    db = SqliteStore(store)
    try:
        rec = db.get("dbt", DBT_TABLE, "status")
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        assert rec.generation == 1
        assert rec.relation_name == "prod.analytics.orders"
    finally:
        db.close()
    emitted = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert emitted.exit_code != 0, emitted.output
    assert 'DROP COLUMN "status"' not in emitted.output

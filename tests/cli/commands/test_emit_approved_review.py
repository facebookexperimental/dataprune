# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approved REVIEW columns emit, with the dbt warehouse relation in DDL."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from helpers import deny_notify, fixture_path, make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import Known, Unknown
from dataprune.cli.app import cli
from dataprune.core.emit import emit_ddl, emit_markdown, refusal_explanation
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.core.runs import RunRecord

TABLE = "model.test.orders"
COLUMNS = {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT"}

CONFIG = """\
adapter: {type: dbt}
table: model.test.orders
keep_alive_guard:
  enabled: true
cleanup_list_guard:
  enabled: true
  columns: []
usage_guard:
  max_queries: 2
  window_days: 30
recency_guard:
  min_age_days: 90
lineage_guard:
  enabled: true
critical_guard:
  protected_columns: []
  protected_patterns: []
pii_guard:
  enabled: true
circuit_breaker:
  enabled: true
  max_prune_fraction: 1.0
notification:
  type: stdout
"""


def _write_manifest(tmp_path: Path, *, relation_name: str | None = None) -> Path:
    node: dict = {
        "unique_id": TABLE,
        "name": "orders",
        "resource_type": "model",
        "database": "prod",
        "schema": "analytics",
        "alias": "orders",
        "columns": {name: {"name": name, "data_type": dtype} for name, dtype in COLUMNS.items()},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1",
    }
    if relation_name is not None:
        node["relation_name"] = relation_name
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {TABLE: node},
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(CONFIG)
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "rec.db"

    deny_notify(monkeypatch)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--adapter-option",
            f"manifest={str(_write_manifest(tmp_path))}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    return track, store


def _clean_record(**kwargs) -> RunRecord:
    kwargs.setdefault("run_id", "run_review")
    kwargs.setdefault("table", TABLE)
    kwargs.setdefault("adapter", "dbt")
    kwargs.setdefault("funnel", {"discovered": 3, "final_prunable": 0, "final_needs_review": 2})
    return make_run_record(**kwargs)


def test_scan_record_carries_needs_review_and_relation(tmp_path: Path, monkeypatch):
    track, _ = _scan(tmp_path, monkeypatch)
    rec = RunRecord.from_dict(json.loads(track.read_text().splitlines()[-1]))
    assert sorted(rec.needs_review) == ["amount", "customer_id", "status"]
    assert rec.relation_name == "prod.analytics.orders"


def test_emit_ddl_emits_approved_review_column_with_relation(tmp_path: Path, monkeypatch):
    _, store = _scan(tmp_path, monkeypatch)
    runner = StrictCliRunner()
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "status",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    rejected = runner.invoke(
        cli,
        [
            "reject",
            "--table",
            TABLE,
            "--column",
            "amount",
            "--reason",
            "used",
            "--store",
            str(store),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    # The scan already stored the run; emit reads it from the store.
    emitted = runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "prod"."analytics"."orders" DROP COLUMN "status"' in emitted.output
    assert 'DROP COLUMN "amount"' not in emitted.output
    assert '"model"."test"."orders"' not in emitted.output
    # amount was explicitly rejected, so it reads as rejected, not pending.
    assert "Rejected (until" in emitted.output
    assert "amount" in emitted.output
    db = SqliteStore(store)
    try:
        assert db.get("dbt", TABLE, "status").state == RecommendationState.EMITTED
        assert db.get("dbt", TABLE, "amount").state == RecommendationState.REJECTED
    finally:
        db.close()


def test_emit_ddl_refuses_for_ephemeral_model(tmp_path: Path, monkeypatch):
    """An approved column of an ephemeral model refuses DDL: no relation exists."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(CONFIG)
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            TABLE: {
                "unique_id": TABLE,
                "name": "orders",
                "resource_type": "model",
                "database": "prod",
                "schema": "analytics",
                "alias": "orders",
                "columns": {
                    name: {"name": name, "data_type": dtype} for name, dtype in COLUMNS.items()
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
                "config": {"materialized": "ephemeral"},
            }
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    store = tmp_path / "rec.db"
    deny_notify(monkeypatch)
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    track = tmp_path / "runs.jsonl"
    exported = runner.invoke(
        cli,
        ["runs", "export", "--latest", "--store", str(store), "--output", str(track)],
    )
    assert exported.exit_code == 0, exported.output
    rec = RunRecord.from_dict(json.loads(track.read_text().splitlines()[-1]))
    assert "status" in rec.needs_review
    assert rec.relation_name is None
    assert "dbt_no_relation" in rec.warnings
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "status",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    emitted = runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert emitted.exit_code != 0
    assert "ephemeral" in emitted.output.lower()
    assert "no warehouse relation" in emitted.output.lower()
    assert "DROP COLUMN" not in emitted.output.upper()
    assert "ALTER TABLE" not in emitted.output.upper()


def test_table_to_ephemeral_switch_opens_new_generation(tmp_path: Path, monkeypatch):
    """Switching a model to ephemeral saves the step and resets approvals."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(CONFIG)
    store = tmp_path / "rec.db"
    deny_notify(monkeypatch)
    runner = StrictCliRunner()

    def write_manifest(materialized: str) -> Path:
        node = {
            "unique_id": TABLE,
            "name": "orders",
            "resource_type": "model",
            "database": "prod",
            "schema": "analytics",
            "alias": "orders",
            "columns": {
                name: {"name": name, "data_type": dtype} for name, dtype in COLUMNS.items()
            },
            "depends_on": {"nodes": []},
            "compiled_code": "select 1",
            "config": {"materialized": materialized},
        }
        path = tmp_path / "manifest.json"
        path.write_text(
            json.dumps(
                {
                    "metadata": {
                        "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                    },
                    "nodes": {TABLE: node},
                    "child_map": {},
                }
            )
        )
        return path

    def scan(materialized: str):
        return runner.invoke(
            cli,
            [
                "scan",
                "--config",
                str(cfg),
                "--adapter-option",
                f"manifest={write_manifest(materialized)}",
                "--no-notify",
                "--store",
                str(store),
            ],
        )

    first = scan("table")
    assert first.exit_code == 0, first.output
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "status",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    switched = scan("ephemeral")
    assert switched.exit_code == 0, switched.output
    assert "not refreshed" not in switched.output.lower()
    db = SqliteStore(store)
    try:
        rec = db.get("dbt", TABLE, "status")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
    finally:
        db.close()
    emitted = runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert emitted.exit_code != 0
    assert "no warehouse relation" in emitted.output.lower()
    assert "scan again" not in emitted.output.lower()
    checklist = runner.invoke(cli, ["checklist", "--table", TABLE, "--store", str(store)])
    assert "recommendations skipped" not in checklist.output.lower()


def _switch_manifest(tmp_path: Path, materialized: str) -> Path:
    node = {
        "unique_id": TABLE,
        "name": "orders",
        "resource_type": "model",
        "database": "prod",
        "schema": "analytics",
        "alias": "orders",
        "columns": {name: {"name": name, "data_type": dtype} for name, dtype in COLUMNS.items()},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1",
        "config": {"materialized": materialized},
    }
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {TABLE: node},
                "child_map": {},
            }
        )
    )
    return path


def test_malformed_relation_absent_hook_is_not_consulted_without_stored_place(
    tmp_path: Path, monkeypatch
):
    """A first ephemeral scan saves even when the relation-absent hook is malformed."""
    from dataprune.adapters.dbt_adapter import DbtAdapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    monkeypatch.setattr(DbtAdapter, "relation_absent", classmethod(lambda cls, record: "yes"))
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(CONFIG)
    store = tmp_path / "rec.db"
    deny_notify(monkeypatch)
    scanned = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--adapter-option",
            f"manifest={_switch_manifest(tmp_path, 'ephemeral')}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    assert "not refreshed" not in scanned.output.lower()
    db = SqliteStore(store)
    try:
        rec = db.get("dbt", TABLE, "status")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
    finally:
        db.close()


def test_malformed_relation_absent_hook_refuses_cleanly_with_stored_place(
    tmp_path: Path, monkeypatch
):
    """With a stored place, a malformed relation-absent hook fails the step cleanly."""
    from dataprune.adapters.dbt_adapter import DbtAdapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(CONFIG)
    store = tmp_path / "rec.db"
    deny_notify(monkeypatch)
    runner = StrictCliRunner()
    first = runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--adapter-option",
            f"manifest={_switch_manifest(tmp_path, 'table')}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert first.exit_code == 0, first.output
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "status",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    monkeypatch.setattr(DbtAdapter, "relation_absent", classmethod(lambda cls, record: "yes"))
    switched = runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--adapter-option",
            f"manifest={_switch_manifest(tmp_path, 'ephemeral')}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert switched.exit_code != 0, switched.output
    assert "relation_absent" in switched.output
    assert "Traceback" not in switched.output


def test_emit_ddl_refuses_dbt_without_relation(tmp_path: Path):
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    rec = _clean_record(prunable=["status"], relation_name=None)
    # Seed first: seeding re-proposes, so the approval must come after.
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    try:
        store.propose(
            "dbt", TABLE, "status", schema_fingerprint="fp", run_id="run_review", verdict="prune"
        )
        store.decide("dbt", TABLE, "status", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert emitted.exit_code != 0
    assert "relation" in emitted.output.lower()
    assert "DROP COLUMN" not in emitted.output.upper()
    assert '"model"."test"."orders"' not in emitted.output
    db = SqliteStore(store_path)
    try:
        rec = db.get("dbt", TABLE, "status")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert [e.action for e in rec.events] == [DecisionAction.PROPOSE, DecisionAction.APPROVE]
    finally:
        db.close()


def test_unapproved_review_column_listed_withheld(tmp_path: Path):
    rec = _clean_record(
        needs_review=["status", "amount"],
        relation_name="prod.analytics.orders",
        adapter_data={"manifest": str(_write_manifest(tmp_path)), "adapter_type": "duckdb"},
    )
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["status"])
    assert 'DROP COLUMN "status"' in ddl
    # amount needs review: it reads as needs review, never as prunable/pending.
    assert "Withheld, needs review" in ddl
    assert "amount" in ddl
    blocked = emit_ddl(rec, rec.to_dict(), approved_columns=[])
    assert "DROP COLUMN" not in blocked.upper()
    assert "amount" in blocked and "status" in blocked
    md = emit_markdown(rec, rec.to_dict(), approved_columns=["status"])
    assert "- [ ] `status`" in md
    assert "`amount`" in md


def test_relation_name_preferred_over_database_schema_alias():
    fixture = fixture_path("dbt_manifest.json")
    adapter = DbtAdapter(manifest_path=fixture, table_name="model.jaffle_shop.orders")
    assert adapter.get_relation_name("model.jaffle_shop.orders") == Known("prod.analytics.orders")
    assert adapter.get_relation_name("model.jaffle_shop.stg_orders") == Known(
        "prod.analytics.stg_orders"
    )


def test_relation_name_unavailable_when_nothing_to_compose(tmp_path: Path):
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    adapter = DbtAdapter(manifest_path=path, table_name="model.test.orders")
    assert isinstance(adapter.get_relation_name("model.test.orders"), Unknown)


def test_keep_verdict_column_withheld_after_review_approval(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        schema = {"a": "INT"}
        fingerprint = "fp"
        store.record_observation(
            "duckdb",
            "t",
            schema,
            schema_fingerprint=fingerprint,
            run_id="run1",
            verdicts={"a": "review"},
        )
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            schema,
            schema_fingerprint=fingerprint,
            run_id="run2",
            verdicts={"a": "keep"},
        )
        approved = store.approved_columns("duckdb", "t")
    finally:
        store.close()
    assert approved == []
    rec = RunRecord(
        run_id="run_review",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="t",
        adapter="duckdb",
        funnel={"discovered": 1, "final_needs_review": 1},
        prunable=[],
        needs_review=["a"],
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=approved)
    assert "DROP COLUMN" not in ddl.upper()
    # "a" needs review: it reads as needs review, never as prunable/pending.
    assert "need review and are pending approval: a." in ddl


def test_run_record_round_trips_needs_review_and_relation():
    rec = _clean_record(needs_review=["status"], relation_name="prod.analytics.orders")
    assert RunRecord.from_dict(rec.to_dict()) == rec
    old = {k: v for k, v in rec.to_dict().items() if k not in ("needs_review", "relation_name")}
    loaded = RunRecord.from_dict(old)
    assert loaded.needs_review == []
    assert loaded.relation_name is None


EPH_TABLE = "model.demo.eph"
EPH_COLUMNS = {"cold": "VARCHAR", "hot": "VARCHAR"}
EPH_RELATION = "prod.analytics.eph"


def _write_eph_manifest(path: Path, *, materialized: str) -> Path:
    node = {
        "unique_id": EPH_TABLE,
        "name": "eph",
        "resource_type": "model",
        "package_name": "demo",
        "database": "prod",
        "schema": "analytics",
        "alias": "eph",
        "columns": {
            name: {"name": name, "data_type": dtype} for name, dtype in EPH_COLUMNS.items()
        },
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold, 2 as hot",
        "config": {"materialized": materialized},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {EPH_TABLE: node},
                "child_map": {},
            }
        )
    )
    return path


def _scan_eph_table_and_approve(tmp_path: Path, monkeypatch) -> tuple[Path, Path, Path]:
    """Scan model.demo.eph as a table in projA and approve cold.

    Returns (proj_a, manifest_path, store). The record carries
    the warehouse relation and no never-built marker, like a run
    recorded before that marker existed.
    """
    proj_a = tmp_path / "projA"
    manifest_path = _write_eph_manifest(proj_a / "target" / "manifest.json", materialized="table")
    store = tmp_path / "rec.db"
    monkeypatch.chdir(proj_a)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    deny_notify(monkeypatch)
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            EPH_TABLE,
            "--adapter-option",
            f"manifest={manifest_path}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            EPH_TABLE,
            "--column",
            "cold",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    return proj_a, manifest_path, store


def _unmarked_record() -> RunRecord:
    return make_run_record(
        ["cold"],
        table=EPH_TABLE,
        adapter="dbt",
        run_id="run_unmarked",
        relation_name=EPH_RELATION,
    )


def _emit_eph_ddl(store: Path, cfg: Path | None = None):
    args = ["emit", "--format", "ddl"]
    if cfg is not None:
        args += ["--config", str(cfg)]
    args += ["--table", EPH_TABLE, "--store", str(store)]
    return StrictCliRunner().invoke(cli, args)


def _dbt_config(tmp_path: Path, manifest: Path) -> Path:
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    return cfg


def test_emit_ddl_refuses_unmarked_record_via_configured_manifest(tmp_path: Path, monkeypatch):
    """From another directory, DDL checks the manifest the config names.

    The record carries a relation and no never-built marker; the
    manifest now says ephemeral. Emit refuses instead of altering a
    table dbt never built.
    """
    _proj_a, manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    _write_eph_manifest(manifest_path, materialized="ephemeral")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest_path}\n")
    monkeypatch.chdir(elsewhere)
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(cfg),
            "--table",
            EPH_TABLE,
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 1, emitted.output
    assert "no warehouse relation" in emitted.output.lower()
    assert "ALTER TABLE" not in emitted.output.upper()
    assert "DROP COLUMN" not in emitted.output.upper()


def test_ddl_refusal_explanation_consults_refusal_context(tmp_path: Path, monkeypatch):
    """With the manifest in context, the explanation refuses the unmarked record."""
    monkeypatch.chdir(tmp_path)
    manifest_path = _write_eph_manifest(
        tmp_path / "projA" / "target" / "manifest.json", materialized="ephemeral"
    )
    rec = _unmarked_record()
    raw = rec.to_dict()
    refused = refusal_explanation(
        rec,
        raw,
        approved_columns=rec.prunable,
        fmt="ddl",
        refusal_context={"manifest": str(manifest_path)},
    )
    assert refused is not None
    assert "no warehouse relation" in refused.lower()
    without = refusal_explanation(rec, raw, approved_columns=rec.prunable, fmt="ddl")
    assert without is not None
    assert "no manifest is available" in without


def test_emit_ddl_consults_refusal_context(tmp_path: Path, monkeypatch):
    """With the manifest in context, DDL refuses the unmarked record."""
    monkeypatch.chdir(tmp_path)
    manifest_path = _write_eph_manifest(
        tmp_path / "projA" / "target" / "manifest.json", materialized="ephemeral"
    )
    rec = _unmarked_record()
    raw = rec.to_dict()
    refused = emit_ddl(
        rec, raw, approved_columns=rec.prunable, refusal_context={"manifest": str(manifest_path)}
    )
    assert "no warehouse relation" in refused.lower()
    assert "ALTER TABLE" not in refused.upper()
    without = emit_ddl(rec, raw, approved_columns=rec.prunable)
    assert "no manifest is available" in without
    assert "ALTER TABLE" not in without.upper()


def test_emit_ddl_built_model_with_configured_manifest_still_emits(tmp_path: Path, monkeypatch):
    """A built model emitted elsewhere with the configured manifest prints its line."""
    _proj_a, manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest_path}\n")
    monkeypatch.chdir(elsewhere)
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(cfg),
            "--table",
            EPH_TABLE,
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "prod"."analytics"."eph" DROP COLUMN "cold";' in emitted.output.splitlines()


def test_emit_ddl_marked_ephemeral_record_refuses_from_elsewhere(tmp_path: Path, monkeypatch):
    """A record with the never-built marker refuses, manifest or none, as before."""
    proj_a = tmp_path / "projA"
    manifest_path = _write_eph_manifest(
        proj_a / "target" / "manifest.json", materialized="ephemeral"
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(proj_a)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "review_tester")
    deny_notify(monkeypatch)
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            EPH_TABLE,
            "--adapter-option",
            f"manifest={manifest_path}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            EPH_TABLE,
            "--column",
            "cold",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest_path}\n")
    monkeypatch.chdir(elsewhere)
    emitted = runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(cfg),
            "--table",
            EPH_TABLE,
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 1, emitted.output
    assert "ephemeral models and analyses have no warehouse relation" in emitted.output.lower()
    assert "ALTER TABLE" not in emitted.output.upper()
    assert "DROP COLUMN" not in emitted.output.upper()


def test_emit_ddl_recorded_table_manifest_emits_from_elsewhere(tmp_path: Path, monkeypatch):
    """Scan with the manifest named, emit elsewhere: the recorded path confirms it."""
    _proj_a, _manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            EPH_TABLE,
            "--store",
            str(store),
        ],
    )
    assert emitted.exit_code == 0, emitted.output
    assert 'ALTER TABLE "prod"."analytics"."eph" DROP COLUMN "cold";' in emitted.output.splitlines()


def test_emit_ddl_record_without_a_recorded_manifest_refuses(tmp_path: Path, monkeypatch):
    """An older record, with no manifest anywhere, refuses instead of altering."""
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    data = _unmarked_record().to_dict()
    data.pop("adapter_data", None)
    seed_run(store_path, data)
    store = SqliteStore(store_path)
    try:
        store.propose(
            "dbt",
            EPH_TABLE,
            "cold",
            schema_fingerprint="fp",
            run_id="run_unmarked",
            verdict="prune",
            relation_name=EPH_RELATION,
        )
        store.decide("dbt", EPH_TABLE, "cold", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    emitted = StrictCliRunner().invoke(
        cli, ["emit", "--format", "ddl", "--table", EPH_TABLE, "--store", str(store_path)]
    )
    assert emitted.exit_code == 1, emitted.output
    assert "no manifest is available to confirm dbt builds it" in emitted.output
    assert "Re-scan the table with this version from the project directory" in emitted.output
    assert "adapter.manifest" in emitted.output
    assert "--adapter-option" not in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()
    assert "DROP COLUMN" not in emitted.output.upper()


def test_emit_ddl_recorded_ephemeral_manifest_refuses_from_elsewhere(tmp_path: Path, monkeypatch):
    """A model switched to ephemeral is caught through the recorded manifest."""
    _proj_a, manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    _write_eph_manifest(manifest_path, materialized="ephemeral")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    emitted = _emit_eph_ddl(store)
    assert emitted.exit_code == 1, emitted.output
    assert "ephemeral models and analyses have no warehouse relation" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_emit_ddl_switched_to_ephemeral_refuses_inside_the_project(tmp_path: Path, monkeypatch):
    """The regenerated manifest refuses from inside the project too."""
    _proj_a, manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    _write_eph_manifest(manifest_path, materialized="ephemeral")
    emitted = _emit_eph_ddl(store)
    assert emitted.exit_code == 1, emitted.output
    assert "ephemeral models and analyses have no warehouse relation" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_emit_ddl_configured_table_does_not_override_recorded_ephemeral(
    tmp_path: Path, monkeypatch
):
    """Every available manifest must confirm, configured and recorded alike."""
    _proj_a, manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    _write_eph_manifest(manifest_path, materialized="ephemeral")
    configured = _write_eph_manifest(
        tmp_path / "configured" / "target" / "manifest.json", materialized="table"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    emitted = _emit_eph_ddl(store, _dbt_config(tmp_path, configured))
    assert emitted.exit_code == 1, emitted.output
    assert "ephemeral models and analyses have no warehouse relation" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_emit_ddl_configured_ephemeral_manifest_wins_over_recorded(tmp_path: Path, monkeypatch):
    """A configured ephemeral manifest refuses beside a recorded table one."""
    _proj_a, _manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    configured = _write_eph_manifest(
        tmp_path / "configured" / "target" / "manifest.json", materialized="ephemeral"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    emitted = _emit_eph_ddl(store, _dbt_config(tmp_path, configured))
    assert emitted.exit_code == 1, emitted.output
    assert "ephemeral models and analyses have no warehouse relation" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_emit_ddl_deleted_recorded_manifest_refuses(tmp_path: Path, monkeypatch):
    """A deleted recorded manifest refuses, naming the path that is gone."""
    _proj_a, manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    manifest_path.unlink()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    emitted = _emit_eph_ddl(store)
    assert emitted.exit_code == 1, emitted.output
    assert f"the manifest the scan used, {manifest_path}, is gone" in emitted.output
    assert "emit from the dbt project directory" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def test_emit_ddl_model_missing_from_recorded_manifest_refuses(tmp_path: Path, monkeypatch):
    """A model the recorded manifest no longer holds may have been renamed."""
    _proj_a, manifest_path, store = _scan_eph_table_and_approve(tmp_path, monkeypatch)
    data = json.loads(manifest_path.read_text())
    data["nodes"] = {"model.demo.renamed": data["nodes"][EPH_TABLE]}
    manifest_path.write_text(json.dumps(data))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    emitted = _emit_eph_ddl(store)
    assert emitted.exit_code == 1, emitted.output
    assert EPH_TABLE in emitted.output
    assert f"not in the recorded manifest at {manifest_path}" in emitted.output
    assert "may have been renamed or removed" in emitted.output
    assert "Re-scan the table under its current name" in emitted.output
    assert "adapter.manifest" in emitted.output
    assert "ALTER TABLE" not in emitted.output.upper()


def _scan_project(project: Path) -> tuple[Path, Path, str]:
    """Scan a synthetic table in ``project``; return (track, store, column)."""
    config = project / "dataprune.yml"
    config.write_text(
        textwrap.dedent(
            """\
            adapter: {type: duckdb}
            table: orders
            lineage_guard: {enabled: true}
            cleanup_list_guard: {enabled: true}
            circuit_breaker:
              max_prune_fraction: 0.99
            notification:
              type: stdout
            """
        )
    )
    track = project / "exported.jsonl"
    store = project / "recs.db"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config),
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--config",
            str(config),
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads(track.read_text().strip().splitlines()[-1])
    column = record["prunable"][0]
    return track, store, column


def test_emit_from_another_directory_works(tmp_path: Path, monkeypatch):
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(project)
    track, store, column = _scan_project(project)
    result = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            "orders",
            "--column",
            column,
            "--reason",
            "unused per scan",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    monkeypatch.chdir(elsewhere)
    emitted = StrictCliRunner().invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert emitted.exit_code == 0, emitted.output
    assert f'DROP COLUMN "{column}"' in emitted.output

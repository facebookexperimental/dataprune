# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Final funnel stages follow human decisions, and emit validates --dialect up front.

A rejected column routed to review must not appear in
``final_needs_review``; that stage must sit after
``human_decision_rejected`` and list the full final needs-review set,
matching the Summary and the Needs Review table. A bogus ``--dialect``
must fail at command start even when nothing new renders, and
matching is case-insensitive.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import _future_expiry, make_run_record
from store_harness import SqliteStore

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig
from dataprune.core.emit import emit_ddl
from dataprune.core.emit.ddl import validate_dialect
from dataprune.core.pipeline import DataPrunePipeline

VERSION_URL = "https://schemas.getdbt.com/dbt/manifest/v12.json"
OLD_TS = "2020-01-01 08:00UTC"


def _dbt_adapter(tmp_path: Path) -> DbtAdapter:
    uid = "model.test.orders"
    manifest = {
        "metadata": {"dbt_schema_version": VERSION_URL},
        "nodes": {
            uid: {
                "unique_id": uid,
                "name": "orders",
                "resource_type": "model",
                "columns": {
                    "old_col": {"name": "old_col"},
                    "customer_email": {"name": "customer_email"},
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select old_col, customer_email from upstream",
            }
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
                "nodes": {
                    uid: {
                        "columns": {
                            "old_col": {"type": "VARCHAR", "index": 0},
                            "customer_email": {"type": "VARCHAR", "index": 1},
                        },
                        "stats": {"last_modified": {"value": OLD_TS, "include": True}},
                    }
                },
            }
        )
    )
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path, table_name="orders")


def test_final_needs_review_follows_human_decision(tmp_path):
    """Rejected review-routed column leaves final_needs_review; stage order is final."""
    adapter = _dbt_adapter(tmp_path)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "dbt",
            "orders",
            {"old_col": "VARCHAR", "customer_email": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run1",
        )
        store.decide(
            "dbt",
            "orders",
            "old_col",
            actor="u",
            action="reject",
            reason="backfill",
            expires_at=_future_expiry(),
        )
    finally:
        store.close()
    store = SqliteStore(store_path)
    try:
        config = DataPruneConfig(table="orders", adapter={"type": "dbt"})
        config.lineage_guard.enabled = True
        config.circuit_breaker.enabled = False
        pipeline = DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            lineage_provider=adapter,
            config=config,
            recommendation_store=store,
        )
        result = pipeline.run("orders")
    finally:
        store.close()
    names = [stage.name for stage in result.funnel]
    assert names.index("human_decision_rejected") < names.index("final_needs_review")
    assert names.index("final_needs_review") < names.index("final_prunable")
    stages = {stage.name: stage for stage in result.funnel}
    assert stages["human_decision_rejected"].columns == ["old_col"]
    assert stages["final_needs_review"].columns == ["customer_email"]
    assert stages["final_needs_review"].count == len(result.needs_review) == 1
    assert result.needs_review == ["customer_email"]
    assert result.summary()["review_count"] == 1


def test_validate_dialect_case_insensitive_and_suggests():
    """DuckDB matches duckdb; oracle9 keeps the 'did you mean oracle?' hint."""
    assert validate_dialect("DuckDB") == "duckdb"
    assert validate_dialect("MYSQL") == "mysql"
    with pytest.raises(ValueError, match="Did you mean oracle"):
        validate_dialect("oracle9")
    with pytest.raises(ValueError, match="Unknown dialect 'bogus'"):
        validate_dialect("bogus")


def test_emit_ddl_validates_dialect_when_nothing_renders(tmp_path):
    """A bogus dialect fails even for a clean record with nothing to emit."""
    rec = make_run_record([], table="t", funnel={"discovered": 0, "final_prunable": 0})
    with pytest.raises(ValueError, match="Unknown dialect 'bogus'"):
        emit_ddl(rec, rec.to_dict(), dialect="bogus", approved_columns=[])


def _emit_args(tmp_path: Path, store_path: Path, dialect: str) -> list[str]:
    from helpers import seed_run

    rec = make_run_record([], table="t", funnel={"discovered": 0, "final_prunable": 0})
    seed_run(store_path, rec)
    return [
        "emit",
        "--format",
        "ddl",
        "--dialect",
        dialect,
        "--store",
        str(store_path),
    ]


def test_cli_emit_validates_dialect_at_command_start(tmp_path, monkeypatch, cli_runner):
    """CLI emit rejects a bogus dialect before anything renders, exit 2."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    SqliteStore(store_path).close()
    out = cli_runner.invoke(cli, _emit_args(tmp_path, store_path, "bogus"))
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "Unknown dialect 'bogus'" in out.stderr
    out = cli_runner.invoke(cli, _emit_args(tmp_path, store_path, "oracle9"))
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "Did you mean oracle" in out.stderr


def test_cli_emit_accepts_case_insensitive_dialect(tmp_path, monkeypatch, cli_runner):
    """--dialect DuckDB emits DDL like duckdb."""
    from helpers import seed_run

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the approval must come after.
    seed_run(store_path, make_run_record(["col_a"], table="t", run_id="run1"))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "col_a", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--dialect",
            "DuckDB",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert 'DROP COLUMN "col_a"' in out.stdout

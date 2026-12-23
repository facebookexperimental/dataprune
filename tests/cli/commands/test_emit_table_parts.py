# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Table names have at most three dotted parts; deeper names refuse, not truncate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import Known
from dataprune.cli.app import cli
from dataprune.core.emit import emit_cleanup_list, emit_ddl, refusal_explanation
from dataprune.core.emit.ddl import _make_table_exp, _split_table_parts
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.core.runs import RunRecord

TABLE = "a.b.c.d"


def _clean_record(**kwargs) -> RunRecord:
    kwargs.setdefault("run_id", "run_parts")
    kwargs.setdefault("table", TABLE)
    kwargs.setdefault("funnel", {"discovered": 1, "final_prunable": 1})
    kwargs.setdefault("prunable", ["col1"])
    return make_run_record(**kwargs)


def test_make_table_exp_refuses_more_than_three_parts():
    try:
        _make_table_exp(TABLE)
    except ValueError as exc:
        assert TABLE in str(exc)
    else:
        raise AssertionError("expected ValueError for a.b.c.d")


def test_emit_refuses_more_than_three_parts_in_ddl_and_cleanup_list():
    rec = _clean_record()
    raw = rec.to_dict()
    ddl = emit_ddl(rec, raw, approved_columns=["col1"])
    assert "DROP COLUMN" not in ddl.upper()
    assert TABLE in ddl
    assert '"b"."c"."d"' not in ddl
    snippet = emit_cleanup_list(rec, raw, approved_columns=["col1"])
    assert '"col1"' not in snippet
    assert TABLE in snippet
    assert refusal_explanation(rec, raw, approved_columns=["col1"], fmt="ddl") is not None
    assert refusal_explanation(rec, raw, approved_columns=["col1"], fmt="cleanup-list") is not None


def test_quoted_part_containing_a_dot_counts_as_one_part():
    rec = _clean_record(table='"a.b".c.d')
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col1"])
    assert 'ALTER TABLE "a.b"."c"."d" DROP COLUMN "col1"' in ddl


def test_cli_emit_refuses_deep_table_and_records_nothing(tmp_path: Path):
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the approval must come after.
    seed_run(store_path, _clean_record())
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", TABLE, "col1", schema_fingerprint="fp", run_id="run1", verdict="prune"
        )
        store.decide("duckdb", TABLE, "col1", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    for fmt in ("ddl", "cleanup-list"):
        emitted = StrictCliRunner().invoke(
            cli,
            [
                "emit",
                "--format",
                fmt,
                "--store",
                str(store_path),
            ],
        )
        assert emitted.exit_code != 0
        assert TABLE in emitted.output
        assert "DROP COLUMN" not in emitted.output.upper()
    db = SqliteStore(store_path)
    try:
        rec = db.get("duckdb", TABLE, "col1")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert [e.action for e in rec.events] == [DecisionAction.PROPOSE, DecisionAction.APPROVE]
    finally:
        db.close()


def test_relation_prefers_fields_over_splitting_relation_name(tmp_path: Path):
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "database": "my.db",
                "schema": "analytics",
                "alias": "orders",
                "relation_name": '"other"."schema"."orders"',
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
    assert adapter.get_relation_name("model.test.orders") == Known('"my.db".analytics.orders')
    rec = _clean_record(
        table="model.test.orders",
        adapter="dbt",
        relation_name=adapter.get_relation_name("model.test.orders").value,
        adapter_data={"manifest": str(path), "adapter_type": "duckdb"},
    )
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col1"])
    assert 'ALTER TABLE "my.db"."analytics"."orders" DROP COLUMN "col1"' in ddl


def _quote_part(part: str) -> str:
    if "." in part or '"' in part:
        return '"' + part.replace('"', '""') + '"'
    return part


@pytest.mark.parametrize("raw", ['a""b', 'a"b'])
@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("dialect", ["duckdb", "databricks", "snowflake"])
def test_consecutive_quotes_in_any_part_round_trip(raw: str, position: int, dialect: str):
    parts = ["db", "sch", "tbl"]
    parts[position] = raw
    relation = ".".join(_quote_part(part) for part in parts)
    assert _split_table_parts(relation) == parts
    rec = _clean_record(table="t", relation_name=relation)
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col1"], dialect=dialect)
    if dialect == "databricks":
        assert f"`{raw}`" in ddl
    else:
        assert '"' + raw.replace('"', '""') + '"' in ddl
    if raw == 'a""b':
        wrong = '`a"b`' if dialect == "databricks" else '"a""b"'
        assert wrong not in ddl


def test_dbt_alias_with_doubled_quotes_emits_exact_table(tmp_path: Path):
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "database": "db",
                "schema": "sch",
                "alias": 'a""b',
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
    assert adapter.get_relation_name("model.test.orders") == Known('db.sch."a""""b"')
    rec = _clean_record(
        table="model.test.orders",
        adapter="dbt",
        relation_name=adapter.get_relation_name("model.test.orders").value,
        adapter_data={"manifest": str(path), "adapter_type": "duckdb"},
    )
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col1"])
    assert 'ALTER TABLE "db"."sch"."a""""b" DROP COLUMN "col1"' in ddl


def test_relation_name_fallback_keeps_quoted_dotted_part(tmp_path: Path):
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "relation_name": '"my.db"."analytics"."orders"',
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
    relation = adapter.get_relation_name("model.test.orders")
    assert relation == Known('"my.db"."analytics"."orders"')
    rec = _clean_record(
        table="model.test.orders",
        adapter="dbt",
        relation_name=relation.value,
        adapter_data={"manifest": str(path), "adapter_type": "duckdb"},
    )
    ddl = emit_ddl(rec, rec.to_dict(), approved_columns=["col1"])
    assert 'ALTER TABLE "my.db"."analytics"."orders" DROP COLUMN "col1"' in ddl

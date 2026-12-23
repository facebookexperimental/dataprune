# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The store rekey planner: hooked row moves plus the unhooked rules.

Hooked adapters plan the row move, with and without a scope and with
an explicit mapping. Unhooked adapters (no canonical hook) plan by
name-part relation: a variant moves, a suffix lists as unowned,
anything else is skipped, and an explicit mapping needs recorded rows
and differing ends.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.core.rekey import plan_store_rekey
from dataprune.core.table_identity import adapter_places_spellings, name_part_relation

COLUMN = "cold"
OLD = "model.demo.orders"
OTHER = "model.demo.customers"


def _manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    OLD: {
                        "unique_id": OLD,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1",
                    },
                    OTHER: {
                        "unique_id": OTHER,
                        "name": "customers",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "customers",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1",
                    },
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    return manifest


def _seed(store: Path, adapter: str, table: str, action: str = "keep_alive") -> None:
    with SqliteStore(store) as db:
        db.propose(adapter, table, COLUMN, schema_fingerprint="fp", run_id="run1")
        db.decide(
            adapter,
            table,
            COLUMN,
            actor="u",
            action=action,
            reason="legacy",
            expires_at="2099-01-01",
        )


def _rows(store: Path, adapter: str):
    with SqliteStore(store, read_only=True) as db:
        return list(db.list(adapter=adapter))


def test_hooked_plans_row_move_with_and_without_scope(tmp_path: Path) -> None:
    """dbt plans the row move, with and without a scope."""
    manifest = _manifest(tmp_path)
    options = {"manifest": str(manifest)}
    store = tmp_path / "store.db"
    _seed(store, "dbt", "orders")
    rows = _rows(store, "dbt")
    for table in (None, OLD):
        items = plan_store_rekey("dbt", rows, options, table=table)
        assert [(item.table, item.target, item.status) for item in items] == [
            ("orders", "model.demo.orders", "move")
        ]


def test_hooked_explicit_plans_row_move(tmp_path: Path) -> None:
    """dbt explicit mappings plan the row move."""
    manifest = _manifest(tmp_path)
    options = {"manifest": str(manifest)}
    store = tmp_path / "store.db"
    _seed(store, "dbt", "orders")
    rows = _rows(store, "dbt")
    items = plan_store_rekey(
        "dbt", rows, options, explicit=("orders", OLD), recorded_tables=("orders",)
    )
    assert [(item.table, item.target, item.status) for item in items] == [
        ("orders", "model.demo.orders", "move")
    ]


def test_scoped_plan_skips_off_scope_targets(tmp_path: Path) -> None:
    """A --table scope plans only rows targeting it."""
    manifest = _manifest(tmp_path)
    options = {"manifest": str(manifest)}
    store = tmp_path / "store.db"
    _seed(store, "dbt", "orders")
    _seed(store, "dbt", "customers")
    rows = _rows(store, "dbt")
    items = plan_store_rekey("dbt", rows, options, table=OLD)
    assert [(item.table, item.target, item.status) for item in items] == [
        ("orders", "model.demo.orders", "move")
    ]


def test_hooked_explicit_refusal_matches_validate(tmp_path: Path) -> None:
    """dbt explicit validation raises today's texts."""
    from dataprune.core.keep_alive.holds import _validate_explicit_mapping

    manifest = _manifest(tmp_path)
    options = {"manifest": str(manifest)}
    store = tmp_path / "store.db"
    _seed(store, "dbt", "orders")
    rows = _rows(store, "dbt")
    for explicit in [("orders", "orders"), (OLD, OLD), ("orders", "missing")]:
        with pytest.raises(ValueError) as planned:
            plan_store_rekey("dbt", rows, options, explicit=explicit)
        with pytest.raises(ValueError) as today:
            _validate_explicit_mapping("dbt", explicit, options)
        assert str(planned.value) == str(today.value)


def test_unhooked_variant_moves(tmp_path: Path) -> None:
    """A case variant of --table plans as a move to it."""
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "ORDERS")
    items = plan_store_rekey("duckdb", _rows(store, "duckdb"), {}, table="orders")
    assert [(item.table, item.target, item.status) for item in items] == [
        ("ORDERS", "orders", "move")
    ]


def test_unhooked_suffix_lists_unowned(tmp_path: Path) -> None:
    """A qualified spelling plans as unowned, with the target and no candidates."""
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "main.orders")
    items = plan_store_rekey("duckdb", _rows(store, "duckdb"), {}, table="orders")
    assert [(item.table, item.target, item.status) for item in items] == [
        ("main.orders", "orders", "unowned")
    ]


def test_unhooked_other_skipped(tmp_path: Path) -> None:
    """A different qualifier plans nothing."""
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "a.t")
    _seed(store, "duckdb", "b.t")
    assert plan_store_rekey("duckdb", _rows(store, "duckdb"), {}, table="b.t") == []


def test_unhooked_no_scope_plans_nothing(tmp_path: Path) -> None:
    """Neither --table nor --from plans nothing."""
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "ORDERS")
    assert plan_store_rekey("duckdb", _rows(store, "duckdb"), {}) == []


def test_unhooked_explicit_moves_recorded_source(tmp_path: Path) -> None:
    """An explicit mapping moves its recorded source's groups."""
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "main.orders")
    _seed(store, "duckdb", "ORDERS")
    items = plan_store_rekey(
        "duckdb",
        _rows(store, "duckdb"),
        {},
        explicit=("main.orders", "orders"),
        recorded_tables=("main.orders", "ORDERS"),
    )
    assert [(item.table, item.target, item.status) for item in items] == [
        ("main.orders", "orders", "move")
    ]


def test_unhooked_explicit_needs_recorded_source(tmp_path: Path) -> None:
    """An explicit mapping from an unrecorded spelling refuses, one line."""
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "orders")
    with pytest.raises(ValueError, match="no rows"):
        plan_store_rekey(
            "duckdb",
            _rows(store, "duckdb"),
            {},
            explicit=("missing", "orders"),
            recorded_tables=("orders",),
        )


def test_unhooked_explicit_needs_differing_ends(tmp_path: Path) -> None:
    """--from X --to X refuses, one line."""
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "orders")
    with pytest.raises(ValueError) as excinfo:
        plan_store_rekey(
            "duckdb",
            _rows(store, "duckdb"),
            {},
            explicit=("orders", "orders"),
            recorded_tables=("orders",),
        )
    assert "to itself" in str(excinfo.value)
    assert "\n" not in str(excinfo.value)


def test_name_part_relation() -> None:
    """Exact, variant, suffix (either direction) and other, quote-aware."""
    assert name_part_relation("t", "t") == "exact"
    assert name_part_relation("T", "t") == "variant"
    assert name_part_relation('"T"', "t") == "variant"
    assert name_part_relation("main.t", "t") == "suffix"
    assert name_part_relation("t", "main.t") == "suffix"
    assert name_part_relation("a.t", "b.t") == "other"
    assert name_part_relation("t2", "t") == "other"


def test_adapter_places_spellings() -> None:
    """Hooked adapters place spellings; unhooked ones do not."""
    assert adapter_places_spellings("dbt") is True
    assert adapter_places_spellings("snowflake") is True
    assert adapter_places_spellings("duckdb") is False

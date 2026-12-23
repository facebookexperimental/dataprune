# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Stale detection and spelling normalization units.

An unreadable manifest in the stale check propagates,
never reads as "not stale". A quoted identifier containing
a dot stays one part when normalized.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.cli.app import cli
from dataprune.core.keep_alive.holds import (
    build_recorded_relations,
    find_stale_decision_rows,
    is_old_spelling,
    old_spelling_refusal_message,
    stale_table_for_adapter,
    unquoted_spelling,
)


def test_unreadable_manifest_in_stale_check_propagates(tmp_path: Path) -> None:
    """A corrupt manifest raises, never reads as not stale."""
    corrupt = tmp_path / "manifest.json"
    corrupt.write_text("{not json", encoding="utf-8")
    options = {"manifest": str(corrupt)}
    with pytest.raises(AdapterContractError):
        stale_table_for_adapter("dbt", "model.demo.orders", options)


def test_quoted_part_containing_dot_stays_one_part() -> None:
    """A quoted dotted identifier normalizes with its dot kept."""
    assert unquoted_spelling('"my.table".cold') == "my.table.cold"
    assert unquoted_spelling("[my.table].cold") == "my.table.cold"
    assert unquoted_spelling("`my.table`.cold") == "my.table.cold"


def test_quoted_canonical_spelling_is_old() -> None:
    """A quoted form of the canonical key is an old spelling, never canonical."""
    spellings = {"my.table", "other"}
    assert is_old_spelling('"my.table"', "my.table", spellings) is True
    assert is_old_spelling("my.table", "my.table", spellings) is False


def test_stale_key_from_unknown_package_is_stale(tmp_path: Path) -> None:
    """A node ID from a package the manifest lacks is still stale (project rename)."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    "model.demo.orders": {
                        "unique_id": "model.demo.orders",
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    is_stale, replacement, _candidates = stale_table_for_adapter(
        "dbt", "model.oldpkg.orders", {"manifest": str(manifest)}
    )
    assert is_stale is True
    assert replacement is None


def _renamed_manifest(path: Path) -> Path:
    def node(uid: str, name: str, alias: str) -> dict:
        return {
            "unique_id": uid,
            "name": name,
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": alias,
            "columns": {"cold": {"name": "cold"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold",
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    "model.demo.fct_orders": node("model.demo.fct_orders", "fct_orders", "orders"),
                    "model.demo.customers": node("model.demo.customers", "customers", "customers"),
                },
                "child_map": {},
            }
        )
    )
    return path


def test_rekey_dry_run_does_not_move_foreign_package_hold(tmp_path: Path, monkeypatch) -> None:
    """A foreign package's hold is listed for explicit mapping, never auto-moved."""
    proj = tmp_path / "proj"
    manifest = _renamed_manifest(proj / "target" / "manifest.json")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    store = tmp_path / "rec.db"
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt",
            "analysis.sales.orders",
            {"email": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run1",
        )
        db.decide(
            "dbt", "analysis.sales.orders", "email", actor="u", action="keep_alive", reason="hold"
        )
    monkeypatch.chdir(proj)
    result = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--dry-run",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "(moved)" not in result.output
    assert (
        "Not moved: 1 table this run cannot place; "
        "it can be mapped with --from/--to (shown above)." in result.output
    )
    assert "analysis.sales.orders" in result.output


def _cwd_manifest(path: Path, nodes: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": nodes,
                "child_map": {},
            }
        )
    )
    return path


def _cwd_node(uid: str, alias: str) -> dict:
    return {
        "unique_id": uid,
        "name": uid.rsplit(".", 1)[-1],
        "resource_type": "model",
        "package_name": uid.split(".")[1],
        "schema": "analytics",
        "database": "prod",
        "alias": alias,
        "columns": {"cold": {"name": "cold"}, "hot": {"name": "hot"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold, 2 as hot",
    }


def _scan_approve_fct(proj: Path, store: Path) -> None:
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.demo.fct_orders",
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            "model.demo.fct_orders",
            "--column",
            "cold",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.output


def test_emit_from_other_project_names_default_manifest(tmp_path: Path, monkeypatch) -> None:
    """Emit and checklist from another project name the manifest they used."""
    proj_a = tmp_path / "projA"
    _cwd_manifest(
        proj_a / "target" / "manifest.json",
        {"model.demo.fct_orders": _cwd_node("model.demo.fct_orders", "orders")},
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(proj_a)
    _scan_approve_fct(proj_a, store)
    proj_b = tmp_path / "projB"
    _cwd_manifest(
        proj_b / "target" / "manifest.json",
        {"model.other.orders": _cwd_node("model.other.orders", "orders")},
    )
    monkeypatch.chdir(proj_b)
    runner = StrictCliRunner()
    for args in (
        ["emit", "--format", "ddl", "--table", "model.demo.fct_orders"],
        ["checklist", "--table", "model.demo.fct_orders"],
    ):
        result = runner.invoke(cli, [*args, "--store", str(store)])
        assert result.exit_code != 0, (args, result.output)
        assert "target/manifest.json" in result.output, (args, result.output)
        assert "working directory" in result.output, (args, result.output)
        assert "adapter.manifest" in result.output, (args, result.output)
        assert "DROP COLUMN" not in result.output.upper()


def test_emit_with_unreadable_default_manifest_names_regeneration(
    tmp_path: Path, monkeypatch
) -> None:
    """An unreadable default manifest is blamed, not the stored record."""
    proj = tmp_path / "proj"
    _cwd_manifest(
        proj / "target" / "manifest.json",
        {"model.demo.fct_orders": _cwd_node("model.demo.fct_orders", "orders")},
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(proj)
    _scan_approve_fct(proj, store)
    (proj / "target" / "manifest.json").write_text('{"nodes": {')
    runner = StrictCliRunner()
    for args in (
        ["emit", "--format", "ddl", "--table", "model.demo.fct_orders"],
        ["checklist", "--table", "model.demo.fct_orders"],
    ):
        result = runner.invoke(cli, [*args, "--store", str(store)])
        assert result.exit_code != 0, (args, result.output)
        assert "could not be loaded" not in result.output, (args, result.output)
        assert "Re-run the scan" not in result.output, (args, result.output)
        assert "target/manifest.json" in result.output, (args, result.output)
        assert "dbt docs generate" in result.output, (args, result.output)
        assert "Traceback" not in result.output


def test_emit_with_explicit_manifest_keeps_stale_run_message(tmp_path: Path, monkeypatch) -> None:
    """With an explicit manifest, the stale-run refusal keeps its wording."""
    proj = tmp_path / "proj"
    _cwd_manifest(
        proj / "target" / "manifest.json",
        {"model.demo.fct_orders": _cwd_node("model.demo.fct_orders", "orders")},
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(proj)
    _scan_approve_fct(proj, store)
    _cwd_manifest(
        proj / "target" / "manifest.json",
        {"model.demo.customers": _cwd_node("model.demo.customers", "customers")},
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {proj / 'target' / 'manifest.json'}\n")
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "model.demo.fct_orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert result.exit_code != 0, result.output
    assert "The model no longer exists; this run cannot be used." in result.output
    assert "working directory" not in result.output


def test_offline_source_note_not_consulted_on_successful_emit(tmp_path: Path, monkeypatch) -> None:
    """A successful emit never calls the offline source note hook."""
    proj = tmp_path / "proj"
    _cwd_manifest(
        proj / "target" / "manifest.json",
        {"model.demo.fct_orders": _cwd_node("model.demo.fct_orders", "orders")},
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(proj)
    _scan_approve_fct(proj, store)

    def exploding_note(cls, options):
        raise RuntimeError("note hook must not run on success")

    monkeypatch.setattr(DbtAdapter, "offline_source_note", classmethod(exploding_note))
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "model.demo.fct_orders",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "DROP COLUMN" in result.output.upper()


def test_stale_decision_rows_use_loaded_adapter_without_manifest_option(tmp_path: Path) -> None:
    """Loaded nodes flag a live hold on a stale ID with no manifest in options."""
    adapter = DbtAdapter(manifest_path=_renamed_manifest(tmp_path / "manifest.json"))
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose(
            "dbt",
            "model.demo.orders",
            "cold",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
        store.decide(
            "dbt", "model.demo.orders", "cold", actor="u", action="keep_alive", reason="hold"
        )
        rec = store.get("dbt", "model.demo.orders", "cold")
    finally:
        store.close()
    assert rec is not None
    found = find_stale_decision_rows([rec], adapter="dbt", options={}, adapter_instance=adapter)
    assert len(found) == 1
    assert found[0].stale is True
    assert found[0].kind == "hold"
    assert found[0].replacement == "model.demo.fct_orders"


def _row(relation: str | None, created_at: str | None = None):
    from types import SimpleNamespace

    return SimpleNamespace(relation_name=relation, created_at=created_at)


def _stale_rows(store_path, table: str, column: str, relation: str | None):
    """Live-hold rows under a stale spelling, with a recorded relation."""
    store = SqliteStore(store_path)
    try:
        store.propose(
            "dbt",
            table,
            column,
            schema_fingerprint="fp",
            run_id="run1",
            relation_name=relation,
            verdict="prune",
        )
        store.decide("dbt", table, column, actor="u", action="keep_alive", reason="hold")
        return [store.get("dbt", table, column)]
    finally:
        store.close()


def test_recorded_relations_relate_shared_normalized_relation() -> None:
    """One shared relation, quoted or cased either way, relates the stale table."""
    relations = build_recorded_relations(
        {"model.demo.fct_orders": [_row('"Prod"."Analytics"."Orders"')]},
        "model.demo.orders_v2",
        extra_relations=("prod.analytics.orders",),
    )
    assert relations.related("model.demo.fct_orders") is True
    assert relations.related("model.demo.other") is False


def test_recorded_relations_ignore_unknown() -> None:
    """None and blank relations never relate."""
    relations = build_recorded_relations(
        {"model.demo.fct_orders": [_row(None), _row("   ")]},
        "model.demo.orders_v2",
        extra_relations=(None, ""),
    )
    assert relations.related("model.demo.fct_orders") is False


def test_recorded_relations_read_table_rows_without_extras() -> None:
    """The read table's own rows relate it, with no extra relations."""
    relations = build_recorded_relations(
        {
            "model.demo.fct_orders": [_row("prod.analytics.orders")],
            "model.demo.orders_v2": [_row("prod.analytics.orders")],
        },
        "model.demo.orders_v2",
    )
    assert relations.related("model.demo.fct_orders") is True


def _rename_options(tmp_path: Path) -> dict[str, str]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    "model.demo.orders_v2": {
                        "unique_id": "model.demo.orders_v2",
                        "name": "orders_v2",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    return {"manifest": str(manifest)}


def test_stale_tag_relevant_only_by_recorded_relation(tmp_path: Path) -> None:
    """A rename no old rule sees is relevant through the recorded relation."""
    options = _rename_options(tmp_path)
    rows = _stale_rows(tmp_path / "rec.db", "model.demo.fct_orders", "cold", None)
    assert (
        find_stale_decision_rows(rows, adapter="dbt", options=options, table="model.demo.orders_v2")
        == []
    )
    relations = build_recorded_relations(
        {"model.demo.fct_orders": [_row("prod.analytics.orders")]},
        "model.demo.orders_v2",
        extra_relations=("prod.analytics.orders",),
    )
    found = find_stale_decision_rows(
        rows,
        adapter="dbt",
        options=options,
        table="model.demo.orders_v2",
        relations=relations,
    )
    assert len(found) == 1
    assert found[0].related_by_relation is True


def test_stale_tag_relevant_by_old_rule_has_no_relation_flag(tmp_path: Path) -> None:
    """A replacement match stays an old-rule item when relations are passed."""
    options = _rename_options(tmp_path)
    rows = _stale_rows(tmp_path / "rec.db", "model.demo.orders", "cold", "prod.analytics.orders")
    relations = build_recorded_relations(
        {"model.demo.orders": [_row("prod.analytics.orders")]},
        "model.demo.orders_v2",
        extra_relations=("prod.analytics.orders",),
    )
    found = find_stale_decision_rows(
        rows,
        adapter="dbt",
        options=options,
        table="model.demo.orders_v2",
        relations=relations,
    )
    assert len(found) == 1
    assert found[0].related_by_relation is False


def test_relation_only_refusal_prints_explicit_remedy(tmp_path: Path) -> None:
    """A relation-only item refuses with its explicit mapping, no scoped lines."""
    options = _rename_options(tmp_path)
    relations = build_recorded_relations(
        {"model.demo.fct_orders": [_row("prod.analytics.orders", "2026-01-01T00:00:00Z")]},
        "model.demo.orders_v2",
        extra_relations=("prod.analytics.orders",),
        source_time="2026-01-02T00:00:00Z",
    )
    rows = _stale_rows(
        tmp_path / "rec.db", "model.demo.fct_orders", "cold", "prod.analytics.orders"
    )
    found = find_stale_decision_rows(
        rows,
        adapter="dbt",
        options=options,
        table="model.demo.orders_v2",
        relations=relations,
    )
    assert len(found) == 1
    message = old_spelling_refusal_message(
        "dbt",
        "model.demo.orders_v2",
        found,
        store_path="rec.db",
        relations=relations,
    )
    assert "model.demo.fct_orders.cold" in message
    assert (
        "model.demo.fct_orders shares recorded relation prod.analytics.orders "
        "with model.demo.orders_v2; the table-scoped rekey does not find it." in message
    )
    assert "21.model.demo.fct_orders" not in message
    fallback = old_spelling_refusal_message(
        "dbt", "model.demo.orders_v2", found, store_path="rec.db"
    )
    assert (
        "model.demo.fct_orders relates to model.demo.orders_v2 through a shared "
        "recorded relation; the table-scoped rekey does not find it." in fallback
    )
    assert "--from model.demo.fct_orders --to model.demo.orders_v2" in message
    assert "--dry-run" in message
    assert "Move it with" not in message
    assert "Move it with" not in fallback
    assert (
        "Confirm model.demo.orders_v2 is the current name in your project's "
        "manifest, then run the same command without --dry-run." in message
    )
    assert "Fix with:" not in message


def test_refusal_without_relation_items_ignores_relations(tmp_path: Path) -> None:
    """Relations change nothing when no item is relation-only."""
    options = _rename_options(tmp_path)
    relations = build_recorded_relations(
        {"model.demo.fct_orders": [_row("prod.analytics.orders")]},
        "model.demo.orders_v2",
        extra_relations=("prod.analytics.orders",),
    )
    rows = _stale_rows(tmp_path / "rec.db", "model.demo.orders", "cold", "prod.analytics.orders")
    found = find_stale_decision_rows(rows, adapter="dbt", options=options)
    assert len(found) == 1
    assert found[0].related_by_relation is False
    plain = old_spelling_refusal_message("dbt", "model.demo.orders_v2", found)
    assert (
        old_spelling_refusal_message("dbt", "model.demo.orders_v2", found, relations=relations)
        == plain
    )
    assert "Fix with:" in plain

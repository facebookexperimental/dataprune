# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A child whose only SQL is raw Jinja is unresolved, not a non-consumer.

Macros such as a star expansion resolve to column names that never
appear in raw code, so token-matching raw Jinja can report \"no
consumers\" for a column the child actually reads. In strict mode
that raises LineageUnavailableError (\"needs compiled SQL — run
dbt compile\"); in non-strict mode the child counts as a consumer.
Plain raw SQL without Jinja is still token-matched, and compiled SQL
still counts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import Unknown

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
STAR_RAW = (
    "select {{ dbt_utils.star(from=ref('orders'), except=['note']) }} from {{ ref('orders') }}"
)


def _node(
    uid, name, cols, *, compiled="", raw="", resource_type="model", config=None, depends_on=None
):
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": resource_type,
        "package_name": "p",
        "database": "prod",
        "schema": "analytics",
        "alias": name,
        "columns": {c: {"name": c} for c in cols},
        "depends_on": {
            "nodes": depends_on
            if depends_on is not None
            else ["model.p.orders"]
            if uid != "model.p.orders"
            else []
        },
        "compiled_code": compiled,
        "raw_code": raw,
        "config": config or {},
        "tags": [],
        "meta": {},
    }


def _adapter(tmp_path: Path, child: dict, *, with_catalog: bool = False, strict: bool = True):
    parent = _node(
        "model.p.orders",
        "orders",
        ["id", "amount", "note"],
        compiled="select id, amount, note from t",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {"model.p.orders": parent, child["unique_id"]: child},
                "child_map": {"model.p.orders": [child["unique_id"]]},
            }
        )
    )
    if not with_catalog:
        return DbtAdapter(manifest_path=manifest_path, strict_lineage=strict)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"
                },
                "nodes": {
                    "model.p.orders": {
                        "columns": {c: {"type": "INT"} for c in ("id", "amount", "note")},
                        "stats": {},
                    },
                    child["unique_id"]: {
                        "columns": {c: {"type": "INT"} for c in ("id", "amount")},
                        "stats": {},
                    },
                },
                "sources": {},
            }
        )
    )
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path, strict_lineage=strict)


def _star_child():
    return _node("model.p.summary", "summary", ["id", "amount"], raw=STAR_RAW)


def test_raw_jinja_only_child_is_unresolved_strict(tmp_path: Path):
    adapter = _adapter(tmp_path, _star_child())
    result = adapter.get_downstream_consumers("orders", "amount")
    assert isinstance(result, Unknown)
    assert "needs compiled SQL" in result.reason
    assert "dbt compile" in result.reason


def test_raw_jinja_only_child_is_unresolved_with_catalog(tmp_path: Path):
    adapter = _adapter(tmp_path, _star_child(), with_catalog=True)
    result = adapter.get_downstream_consumers("orders", "amount")
    assert isinstance(result, Unknown)
    assert "needs compiled SQL" in result.reason


def test_raw_jinja_only_child_counts_as_consumer_when_not_strict(tmp_path: Path):
    adapter = _adapter(tmp_path, _star_child(), strict=False)
    with pytest.warns(UserWarning):
        assert adapter.get_downstream_consumers("orders", "amount").value == ["model.p.summary"]


def test_compiled_sql_child_still_resolves(tmp_path: Path):
    child = _node(
        "model.p.summary",
        "summary",
        ["id", "amount"],
        compiled="select id, amount from orders",
        raw="select id, amount from orders",
    )
    adapter = _adapter(tmp_path, child)
    assert adapter.get_downstream_consumers("orders", "amount").value == ["model.p.summary"]
    assert adapter.get_downstream_consumers("orders", "note").value == []


def test_plain_raw_sql_child_still_token_matched(tmp_path: Path):
    child = _node(
        "model.p.summary",
        "summary",
        ["id", "amount"],
        raw="select id, amount from orders",
    )
    adapter = _adapter(tmp_path, child)
    assert adapter.get_downstream_consumers("orders", "amount").value == ["model.p.summary"]


def test_scan_warns_when_manifest_has_no_compiled_sql(tmp_path: Path, monkeypatch):
    """A parse-only manifest warns at scan level instead of silently
    turning REVIEW into KEEP for every column."""
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    parent = _node(
        "model.p.orders",
        "orders",
        ["id", "amount", "note"],
        compiled="select id, amount, note from t",
    )
    child = _star_child()
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {"model.p.orders": parent, child["unique_id"]: child},
                "child_map": {"model.p.orders": [child["unique_id"]]},
            }
        )
    )
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "rec.db"
    out = StrictCliRunner().invoke(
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
            "--store",
            str(store),
        ],
    )
    # Lineage is undeterminable without compiled SQL: a by-design gap
    # (LineageUndeterminableError), kept but not a data-source failure,
    # so the scan exits 0. The warning still names the gap.
    assert out.exit_code == 0, out.output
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
    record = json.loads(track.read_text().splitlines()[-1])
    warning = record["warnings"]["dbt_no_compiled_sql"]
    assert "1 child model(s)" in warning
    assert "lineage unresolved, columns kept" in warning
    assert "dbt compile" in warning


def test_scan_does_not_warn_when_compiled_sql_present(tmp_path: Path, monkeypatch):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    parent = _node(
        "model.p.orders",
        "orders",
        ["id", "amount", "note"],
        compiled="select id, amount, note from t",
    )
    child = _node(
        "model.p.summary",
        "summary",
        ["id", "amount"],
        compiled="select id, amount from orders",
        raw="select id, amount from orders",
    )
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {"model.p.orders": parent, child["unique_id"]: child},
                "child_map": {"model.p.orders": [child["unique_id"]]},
            }
        )
    )
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "rec.db"
    out = StrictCliRunner().invoke(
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
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 0, out.output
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
    record = json.loads(track.read_text().splitlines()[-1])
    assert "dbt_no_compiled_sql" not in record["warnings"]


def test_scan_does_not_warn_for_unrelated_raw_jinja_child(tmp_path: Path, monkeypatch):
    """A raw-Jinja child of a model that is not scanned warns nothing on orders."""
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    orders = _node(
        "model.p.orders",
        "orders",
        ["id", "amount", "note"],
        compiled="select id, amount, note from t",
    )
    summary = _node(
        "model.p.summary",
        "summary",
        ["id", "amount"],
        compiled="select id, amount from orders",
        raw="select id, amount from orders",
    )
    archive = _node(
        "model.p.archive", "archive", ["id"], compiled="select id from t", depends_on=[]
    )
    stale = _node(
        "model.p.stale",
        "stale",
        ["id"],
        raw="select {{ dbt_utils.star(from=ref('archive')) }} from {{ ref('archive') }}",
        depends_on=["model.p.archive"],
    )
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {
                    "model.p.orders": orders,
                    "model.p.summary": summary,
                    "model.p.archive": archive,
                    "model.p.stale": stale,
                },
                "child_map": {
                    "model.p.orders": ["model.p.summary"],
                    "model.p.archive": ["model.p.stale"],
                },
            }
        )
    )
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "rec.db"
    out = StrictCliRunner().invoke(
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
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 0, out.output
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
    record = json.loads(track.read_text().splitlines()[-1])
    assert "dbt_no_compiled_sql" not in record["warnings"]


def test_multi_table_scan_scopes_raw_jinja_warning_per_table(tmp_path: Path, monkeypatch):
    """Each table's warning counts only its own raw-Jinja children."""
    import yaml
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.chdir(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    orders = _node(
        "model.p.orders",
        "orders",
        ["id", "amount", "note"],
        compiled="select id, amount, note from t",
    )
    summary = _star_child()
    customers = _node(
        "model.p.customers",
        "customers",
        ["id", "email"],
        compiled="select id, email from t",
        depends_on=[],
    )
    report_a = _node(
        "model.p.report_a",
        "report_a",
        ["id"],
        raw="select {{ dbt_utils.star(from=ref('customers')) }} from {{ ref('customers') }}",
        depends_on=["model.p.customers"],
    )
    report_b = _node(
        "model.p.report_b",
        "report_b",
        ["id"],
        raw="select {{ ref('customers') }} from {{ ref('customers') }}",
        depends_on=["model.p.customers"],
    )
    archive = _node(
        "model.p.archive", "archive", ["id"], compiled="select id from t", depends_on=[]
    )
    stale = _node(
        "model.p.stale",
        "stale",
        ["id"],
        raw="select {{ dbt_utils.star(from=ref('archive')) }} from {{ ref('archive') }}",
        depends_on=["model.p.archive"],
    )
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION},
                "nodes": {
                    "model.p.orders": orders,
                    "model.p.summary": summary,
                    "model.p.customers": customers,
                    "model.p.report_a": report_a,
                    "model.p.report_b": report_b,
                    "model.p.archive": archive,
                    "model.p.stale": stale,
                },
                "child_map": {
                    "model.p.orders": ["model.p.summary"],
                    "model.p.customers": ["model.p.report_a", "model.p.report_b"],
                    "model.p.archive": ["model.p.stale"],
                },
            }
        )
    )
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        yaml.safe_dump(
            {"adapter": {"type": "dbt"}, "tables": [{"name": "orders"}, {"name": "customers"}]}
        )
    )
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "rec.db"
    out = StrictCliRunner().invoke(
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
    # Lineage is undeterminable without compiled SQL: a by-design gap,
    # kept but not a data-source failure, so the scan exits 0.
    assert out.exit_code == 0, out.output
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    records = {
        json.loads(line)["table"]: json.loads(line) for line in track.read_text().splitlines()
    }
    assert "1 child model(s)" in records["model.p.orders"]["warnings"]["dbt_no_compiled_sql"]
    assert "2 child model(s)" in records["model.p.customers"]["warnings"]["dbt_no_compiled_sql"]

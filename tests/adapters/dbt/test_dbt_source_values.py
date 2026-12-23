# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt source values map back to the encodings core has always read."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from dataprune.adapters import dbt_adapter as dbt_module
from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import NOT_REPORTED, Known, ProvenAge, Unknown
from dataprune.core.adapter_values import usage_rows
from dataprune.core.models import ColumnMetadata
from dataprune.core.recommendations import schema_fingerprint_for_table

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CATALOG_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"
ORDERS = "model.demo.orders"


def _node(
    uid: str,
    columns: list[str],
    *,
    compiled: str = "",
    deps: tuple[str, ...] = (),
    materialized: str = "table",
    resource_type: str = "model",
) -> dict[str, Any]:
    name = uid.rsplit(".", 1)[-1]
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": resource_type,
        "package_name": uid.split(".")[1],
        "database": "prod",
        "schema": "analytics",
        "alias": name,
        "columns": {column: {"name": column} for column in columns},
        "depends_on": {"nodes": list(deps)},
        "compiled_code": compiled or "select " + ", ".join(columns),
        "config": {"materialized": materialized},
    }


def _adapter(
    tmp_path: Path,
    nodes: dict[str, Any],
    *,
    child_map: dict[str, list[str]] | None = None,
    catalog_nodes: dict[str, Any] | None = None,
) -> DbtAdapter:
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": VERSION, "project_name": "demo"},
                "nodes": nodes,
                "child_map": child_map or {},
            }
        )
    )
    catalog = None
    if catalog_nodes is not None:
        catalog = tmp_path / "catalog.json"
        catalog.write_text(
            json.dumps(
                {
                    "metadata": {"dbt_schema_version": CATALOG_VERSION},
                    "nodes": catalog_nodes,
                    "sources": {},
                }
            )
        )
    return DbtAdapter(manifest_path=manifest, catalog_path=catalog)


def _catalog(columns: dict[str, str | None], *, last_modified: str | None = None) -> dict[str, Any]:
    stats = {"last_modified": {"value": last_modified, "include": True}} if last_modified else {}
    return {
        "columns": {
            name: ({"type": kind, "index": index} if kind else {"index": index})
            for index, (name, kind) in enumerate(columns.items(), 1)
        },
        "stats": stats,
    }


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 14, 3, 0, tzinfo=UTC).astimezone(tz)


def test_usage_rows_map_to_the_legacy_encoding_and_fingerprint(tmp_path, monkeypatch):
    """Unknown usage, typed and untyped columns, and proven age map exactly."""
    adapter = _adapter(
        tmp_path,
        {ORDERS: _node(ORDERS, ["amount", "note"])},
        catalog_nodes={
            ORDERS: _catalog({"amount": "DECIMAL", "note": None}, last_modified="2024-06-01")
        },
    )
    monkeypatch.setattr(dbt_module, "datetime", _FrozenDatetime)
    reports = adapter.get_column_usage(ORDERS, 30)
    columns = adapter.get_all_columns(ORDERS)
    proven = Known(ProvenAge(ge_days=924, as_of=date(2024, 6, 1)))
    assert [row.query_count for row in reports] == [
        Unknown("dbt artifacts record no query usage")
    ] * 2
    assert all(row.created_on is NOT_REPORTED for row in reports)
    assert all(row.data_type is NOT_REPORTED for row in reports)
    assert columns[0].data_type == Known("DECIMAL")
    assert isinstance(columns[1].data_type, Unknown)
    assert [row.proven_age for row in reports] == [proven, proven]

    legacy = [
        ColumnMetadata(
            name=name,
            table=ORDERS,
            query_count=None,
            created_date="",
            data_type=kind,
            proven_age_ge_days=924,
            proven_checkpoint_as_of="2024-06-01",
        )
        for name, kind in (("amount", None), ("note", None))
    ]
    mapped = usage_rows(reports, "dbt")
    assert mapped == legacy
    assert schema_fingerprint_for_table({row.name: row.data_type for row in mapped}) == (
        schema_fingerprint_for_table({row.name: row.data_type for row in legacy})
    )


def _pipeline(adapter, lineage=None):
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    config = DataPruneConfig(table=ORDERS, adapter={"type": "dbt"})
    config.lineage_guard.enabled = True
    config.circuit_breaker.enabled = False
    return DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter if lineage is None else lineage,
        config=config,
    ).run(ORDERS)


def test_lineage_unknown_keeps_without_a_data_source_failure(tmp_path):
    """By-design dbt gaps are Unknown; reachable ones keep with no failure."""
    child = "model.demo.summary"
    old = {"last_modified": "2020-01-01"}
    cases = [
        (
            _adapter(
                tmp_path / "strict",
                {ORDERS: _node(ORDERS, ["amount"])},
                child_map={ORDERS: [child]},
                catalog_nodes={ORDERS: _catalog({"amount": "DECIMAL"}, **old)},
            ),
            "amount",
            "undeterminable",
            True,
        ),
        (
            _adapter(
                tmp_path / "star",
                {
                    ORDERS: _node(ORDERS, ["amount", "note"]),
                    child: _node(
                        child,
                        ["amount"],
                        compiled="select * except (note) from prod.analytics.orders",
                        deps=(ORDERS,),
                    ),
                },
                child_map={ORDERS: [child]},
                catalog_nodes={
                    ORDERS: _catalog({"amount": "DECIMAL", "note": "VARCHAR"}, **old),
                    child: _catalog({"amount": "DECIMAL"}),
                },
            ),
            "amount",
            "exclusion list",
            True,
        ),
        (
            _adapter(
                tmp_path / "catalog",
                {ORDERS: _node(ORDERS, ["amount"])},
                catalog_nodes={child: _catalog({"amount": "DECIMAL"})},
            ),
            "amount",
            "no entry in catalog.json",
            False,
        ),
        (
            _adapter(
                tmp_path / "column",
                {ORDERS: _node(ORDERS, ["amount"])},
                catalog_nodes={ORDERS: _catalog({"amount": "DECIMAL"})},
            ),
            "missing",
            "is not a column",
            False,
        ),
    ]
    for adapter, column, text, reachable in cases:
        typed = adapter.get_downstream_consumers(ORDERS, column)
        assert isinstance(typed, Unknown)
        assert text in typed.reason
        if not reachable:
            continue
        result = _pipeline(adapter)
        assert column in result.kept
        assert result.data_source_failures == []
        card = next(c for c in result.evidence_cards if c.column.name == column)
        check = next(c for c in card.checks if c.guard == "lineage")
        assert check.reason == f"lineage unavailable — not prunable ({typed.reason})"


def test_lineage_failed_keeps_with_a_data_source_failure_and_exit_one(tmp_path):
    """An unresolvable lineage table is Failed, never Unknown."""
    from dataprune.adapters.protocols import Failed
    from dataprune.services.scan import ScanOutcome, scan_exit_code

    adapter = _adapter(
        tmp_path / "own",
        {ORDERS: _node(ORDERS, ["amount"])},
        catalog_nodes={ORDERS: _catalog({"amount": "DECIMAL"}, last_modified="2020-01-01")},
    )
    other = _adapter(tmp_path / "other", {"model.demo.other": _node("model.demo.other", ["x"])})
    assert isinstance(other.get_downstream_consumers(ORDERS, "amount"), Failed)
    result = _pipeline(adapter, other)
    assert result.kept == ["amount"]
    (failure,) = result.data_source_failures
    assert failure.check == "lineage"
    assert failure.cause.startswith("lineage unavailable (cannot determine lineage")
    assert scan_exit_code(ScanOutcome(results=[result])) == 1


def test_non_blocking_unknown_is_todays_provider_error(tmp_path):
    """Extras keep today's provider-error text, exactly as a raise did."""
    adapter = _adapter(
        tmp_path / "own",
        {ORDERS: _node(ORDERS, ["amount"])},
        catalog_nodes={ORDERS: _catalog({"amount": "DECIMAL"}, last_modified="2020-01-01")},
    )
    other = _adapter(
        tmp_path / "other",
        {ORDERS: _node(ORDERS, ["x"])},
        catalog_nodes={ORDERS: _catalog({"x": "DECIMAL"})},
    )
    typed = other.get_non_blocking_consumers(ORDERS, "amount")
    assert isinstance(typed, Unknown)

    class _Extras:
        def get_downstream_consumers(self, table, column):
            return Known([])

        def get_non_blocking_consumers(self, table, column):
            return other.get_non_blocking_consumers(table, column)

    result = _pipeline(adapter, _Extras())
    assert [failure.cause for failure in result.data_source_failures] == [
        f"get_non_blocking_consumers failed: {typed.reason}"
    ]


def test_relation_unknown_ephemeral_scan_and_emit_refusal(tmp_path, monkeypatch, cli_runner):
    """Ephemeral Unknown records no relation and the never-built marker."""
    from helpers import deny_notify

    from dataprune.cli.app import cli
    from dataprune.core.runs import RunRecord

    adapter = _adapter(tmp_path, {ORDERS: _node(ORDERS, ["amount"], materialized="ephemeral")})
    assert adapter.get_relation_name(ORDERS) == Unknown(
        "ephemeral models and analyses have no warehouse relation"
    )
    store = tmp_path / "rec.db"
    deny_notify(monkeypatch)
    monkeypatch.chdir(tmp_path)
    common = ["--store", str(store)]
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            ORDERS,
            "--adapter-option",
            f"manifest={tmp_path / 'manifest.json'}",
            "--no-notify",
            *common,
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    track = tmp_path / "runs.jsonl"
    exported = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--store", str(store), "--output", str(track)]
    )
    assert exported.exit_code == 0, exported.stdout + exported.stderr
    record = RunRecord.from_dict(json.loads(track.read_text().splitlines()[-1]))
    assert record.relation_name is None
    assert "dbt_no_relation" in record.warnings
    approved = cli_runner.invoke(
        cli, ["approve", "--table", ORDERS, "--column", "amount", "--reason", "ok", *common]
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr
    emitted = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--table", ORDERS, *common])
    assert emitted.exit_code == 1
    assert "ephemeral models and analyses have no warehouse relation" in (
        emitted.stdout + emitted.stderr
    )
    assert "DROP COLUMN" not in emitted.stdout


def test_relation_known_is_todays_quoted_triple(tmp_path):
    """A dotted database stays one quoted relation part."""
    node = _node(ORDERS, ["amount"])
    node["database"] = "my.db"
    adapter = _adapter(tmp_path, {ORDERS: node})
    assert adapter.get_relation_name(ORDERS) == Known('"my.db".analytics.orders')

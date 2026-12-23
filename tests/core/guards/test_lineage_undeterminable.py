# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""By-design lineage gaps are undeterminable, not data-source failures.

A provider that raises ``LineageUndeterminableError`` says the
configured artifacts cannot determine the answer and no call failed:
dbt artifacts without compiled SQL / with an unbuilt child, a
read log that truncates or does not cover the table, Databricks'
not-supported-yet lineage. The lineage guard keeps the column exactly
as for an unavailable backend, but records no data-source failure, so
the scan still exits 0. Plain ``LineageUnavailableError`` — a backend
that errored or timed out — stays a failure.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from guard_contexts import make_guard_context
from helpers import TESTS_DIR

from dataprune.adapters._contract import LineageUnavailableError, LineageUndeterminableError
from dataprune.cli.app import cli
from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
from dataprune.core.models import ColumnMetadata

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
CAT_VERSION = "https://schemas.getdbt.com/dbt/catalog/v1.json"


def _col(name: str) -> ColumnMetadata:
    return ColumnMetadata(name=name, table="t", query_count=0, created_date="2020-01-01")


# ---------------------------------------------------------------------------
# Guard level
# ---------------------------------------------------------------------------


def test_undeterminable_keeps_column_without_a_failure() -> None:
    class _Gap:
        def get_downstream_consumers(self, table: str, column: str) -> list[str]:
            raise LineageUndeterminableError("manifest has no compiled SQL")

    result = LineageGuard().run(
        [_col("a")],
        LineageGuardConfig(enabled=True),
        context=make_guard_context(lineage_provider=_Gap()),
    )
    assert [c.name for c in result.failed] == ["a"]
    assert result.metadata.get("provider_errors", {}) == {}
    assert result.metadata.get("data_source_failures", []) == []
    assert result.metadata["unavailable"] == ["a"]


def test_plain_unavailable_still_records_a_failure() -> None:
    class _Down:
        def get_downstream_consumers(self, table: str, column: str) -> list[str]:
            raise LineageUnavailableError("lineage backend returned 503")

    result = LineageGuard().run(
        [_col("a")],
        LineageGuardConfig(enabled=True),
        context=make_guard_context(lineage_provider=_Down()),
    )
    assert [c.name for c in result.failed] == ["a"]
    assert len(result.metadata.get("data_source_failures", [])) == 1


# ---------------------------------------------------------------------------
# dbt postures (CLI)
# ---------------------------------------------------------------------------


def _node(uid, name, cols, *, compiled="", raw="", deps=()):
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": "shop",
        "database": "prod",
        "schema": "analytics",
        "alias": name,
        "columns": {c: {"name": c} for c in cols},
        "depends_on": {"nodes": list(deps)},
        "compiled_code": compiled,
        "raw_code": raw,
        "config": {},
        "tags": [],
        "meta": {},
    }


def _project(tmp_path: Path, *, compiled: bool, catalog: str) -> tuple[Path, Path | None]:
    stg_cols = ["order_id", "customer_id", "amount", "legacy_flag", "status"]
    ord_cols = ["order_id", "customer_id", "amount", "status"]
    sum_cols = ["customer_id", "total_amount"]
    compiled_sql = "select order_id, customer_id, amount, legacy_flag, status from raw.orders"
    stg = _node(
        "model.shop.stg_orders",
        "stg_orders",
        stg_cols,
        compiled=compiled_sql if compiled else "",
        raw="select order_id, customer_id, amount, legacy_flag, status from {{ source('raw', 'orders') }}",
    )
    orders = _node(
        "model.shop.orders",
        "orders",
        ord_cols,
        compiled="select order_id, customer_id, amount, status from prod.analytics.stg_orders"
        if compiled
        else "",
        raw="select order_id, customer_id, amount, status from {{ ref('stg_orders') }}",
        deps=["model.shop.stg_orders"],
    )
    summ = _node(
        "model.shop.customer_summary",
        "customer_summary",
        sum_cols,
        compiled="select customer_id, sum(amount) as total_amount from prod.analytics.orders group by 1"
        if compiled
        else "",
        raw="select customer_id, sum(amount) as total_amount from {{ ref('orders') }} group by 1",
        deps=["model.shop.orders"],
    )
    manifest = {
        "metadata": {"dbt_schema_version": VERSION},
        "nodes": {n["unique_id"]: n for n in (stg, orders, summ)},
        "child_map": {
            "model.shop.stg_orders": ["model.shop.orders"],
            "model.shop.orders": ["model.shop.customer_summary"],
            "model.shop.customer_summary": [],
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    if catalog == "none":
        return manifest_path, None

    def cat(node, cols):
        return {
            "metadata": {
                "type": "table",
                "schema": "analytics",
                "name": node["name"],
                "database": "prod",
            },
            "columns": {
                c: {"name": c, "type": "VARCHAR", "index": i + 1} for i, c in enumerate(cols)
            },
            "unique_id": node["unique_id"],
            "stats": {},
        }

    nodes = {stg["unique_id"]: cat(stg, stg_cols), orders["unique_id"]: cat(orders, ord_cols)}
    if catalog == "full":
        nodes[summ["unique_id"]] = cat(summ, sum_cols)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps({"metadata": {"dbt_schema_version": CAT_VERSION}, "nodes": nodes, "sources": {}})
    )
    return manifest_path, catalog_path


@pytest.mark.parametrize(
    "compiled,catalog,table",
    [
        (True, "full", "stg_orders"),  # compiled + full catalog
        (False, "full", "stg_orders"),  # parse-only manifest + catalog
        (True, "partial", "orders"),  # compiled + catalog missing an unbuilt child
        (True, "none", "stg_orders"),  # compiled, no catalog
        (False, "none", "stg_orders"),  # parse-only, no catalog
    ],
)
def test_dbt_artifact_gaps_exit_0(tmp_path, monkeypatch, cli_runner, compiled, catalog, table):
    """Every dbt artifact-gap posture exits 0: the gaps are undeterminable, not failures."""
    monkeypatch.setenv("DATAPRUNE_ACTOR", "gap_tester")
    monkeypatch.chdir(tmp_path)
    tree = TESTS_DIR.parent
    manifest_path, catalog_path = _project(tmp_path, compiled=compiled, catalog=catalog)
    args = [
        "scan",
        "--adapter",
        "dbt",
        "--config",
        str(tree / "examples" / "dbt.yml"),
        "--table",
        table,
        "--adapter-option",
        f"manifest={str(manifest_path)}",
        "--no-notify",
        "--store",
        "rec.db",
    ]
    if catalog_path is not None:
        args += ["--adapter-option", f"catalog={str(catalog_path)}"]
    out = cli_runner.invoke(cli, args)
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "Data-source failures" not in out.stderr
    exported = cli_runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            "rec.db",
            "--output",
            "runs.jsonl",
        ],
    )
    assert exported.exit_code == 0, exported.output
    record = json.loads((tmp_path / "runs.jsonl").read_text().splitlines()[-1])
    assert record["data_source_failures"] == []


# ---------------------------------------------------------------------------
# Default source (column_dependencies walk): one rule for both sources
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Databricks
# ---------------------------------------------------------------------------


def test_databricks_column_not_in_table_is_undeterminable() -> None:
    from dataprune.adapters.databricks.lineage import LineageMixin
    from dataprune.adapters.protocols import Unknown

    class _Stub(LineageMixin):
        def get_all_columns(self, table):
            from dataprune.adapters.protocols import SchemaColumn

            return [SchemaColumn(name="a")]

    result = _Stub().get_downstream_consumers("t", "missing")
    assert isinstance(result, Unknown)
    assert re.search("not in table", result.reason)


def test_databricks_api_error_stays_a_failure() -> None:
    from dataprune.adapters.databricks.connection import DatabricksAdapterError
    from dataprune.adapters.databricks.lineage import LineageMixin
    from dataprune.adapters.protocols import Failed

    class _Stub(LineageMixin):
        def get_all_columns(self, table):
            raise DatabricksAdapterError("api 503")

    result = _Stub().get_downstream_consumers("t", "a")
    assert isinstance(result, Failed)
    assert re.search("api 503", result.error)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Non-strict dbt lineage fails closed on unresolved children.

With ``strict_lineage=False``, ``_classify_consumers`` dropped downstream
nodes it could not resolve (e.g. a child named in ``child_map`` but
absent from the manifest) with no signal, so a column an unknown node
might read looked unconsumed. Non-strict mode must treat unresolved
children as consumers (the column is kept), with a warning.

The CLI never sets ``strict_lineage=False``; these are library-level
tests.

FAILS on unfixed code, PASSES after the fix.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import Unknown
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline

VERSION = "https://schemas.getdbt.com/dbt/manifest/v12.json"
MISSING_CHILD = "model.test.downstream"


def _adapter(tmp_path: Path, *, strict_lineage: bool) -> DbtAdapter:
    manifest = {
        "metadata": {"dbt_schema_version": VERSION},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "package_name": "test",
                "database": "prod",
                "schema": "analytics",
                "alias": "orders",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1 as amount",
                "config": {},
                "tags": [],
                "meta": {},
            },
        },
        "child_map": {"model.test.orders": [MISSING_CHILD]},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"amount": {"type": "DECIMAL", "index": 1}},
                "stats": {"last_modified": {"value": "2020-01-01", "include": True}},
            },
        },
        "sources": {},
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return DbtAdapter(
        manifest_path=manifest_path, catalog_path=catalog_path, strict_lineage=strict_lineage
    )


def test_nonstrict_treats_unresolved_child_as_consumer(tmp_path):
    adapter = _adapter(tmp_path, strict_lineage=False)
    with pytest.warns(UserWarning, match="treated as consumer") as record:
        consumers = adapter.get_downstream_consumers("orders", "amount").value
    assert consumers == [MISSING_CHILD]
    assert len(record) == 1
    message = str(record[0].message)
    assert MISSING_CHILD in message
    assert "referenced by child_map" in message
    assert "{sample}" not in message


def test_strict_unresolved_child_is_unknown(tmp_path):
    adapter = _adapter(tmp_path, strict_lineage=True)
    assert isinstance(adapter.get_downstream_consumers("orders", "amount"), Unknown)


def test_nonstrict_keeps_column_in_lineage_guard(tmp_path):
    adapter = _adapter(tmp_path, strict_lineage=False)
    config = DataPruneConfig(table="orders", adapter={"type": "dbt"})
    config.lineage_guard.enabled = True
    config.circuit_breaker.enabled = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            lineage_provider=adapter,
            config=config,
        ).run("orders")
    assert result.kept == ["amount"]
    card = next(c for c in result.evidence_cards if c.column.name == "amount")
    check = next(c for c in card.checks if c.guard == "lineage")
    assert MISSING_CHILD in check.reason

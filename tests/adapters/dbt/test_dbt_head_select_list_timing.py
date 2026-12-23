# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Head words in large select lists classify in linear time.

Each test classifies one shape at sizes N and 16N and asserts the
growth ratio stays below 64: linear growth grows sixteenfold,
while a backward scan from every head grows 256-fold. Each size
takes the minimum of three fresh-adapter runs, so a transient
stall cannot inflate a measurement. The adapter, sizing and
best-of-3 harness are verbatim from the FROM-first timing tests.
"""

from __future__ import annotations

import json
import time

from dataprune.adapters.dbt_adapter import DbtAdapter

PARENT = "model.test.orders"
CHILD = "model.test.child"
PARENT_COLUMNS = ("order_id", "status", "amount")
RELATION = "prod.analytics.orders"


def _adapter(case_dir, sql: str) -> DbtAdapter:
    case_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            PARENT: {
                "unique_id": PARENT,
                "name": "orders",
                "alias": "orders",
                "resource_type": "model",
                "schema": "analytics",
                "database": "prod",
                "columns": {name: {"name": name} for name in PARENT_COLUMNS},
                "depends_on": {"nodes": []},
                "compiled_code": "select order_id, status, amount from raw_orders",
                "raw_code": "select order_id, status, amount from raw_orders",
            },
            CHILD: {
                "unique_id": CHILD,
                "name": "child",
                "alias": "child",
                "resource_type": "model",
                "schema": "analytics",
                "database": "prod",
                "columns": {},
                "depends_on": {"nodes": [PARENT]},
                "compiled_code": sql,
                "raw_code": sql,
            },
        },
        "child_map": {PARENT: [CHILD]},
    }
    (case_dir / "manifest.json").write_text(json.dumps(manifest))
    return DbtAdapter(manifest_path=case_dir / "manifest.json")


def _min_seconds(tmp_path, tag: str, sql: str) -> float:
    """Minimum of three fresh-adapter classifications of one size.

    Each repeat builds a new adapter: decisions are memoized per
    instance, so re-calling on one adapter would not re-run the
    classification. Only the call is timed.
    """
    best = float("inf")
    for rep in range(3):
        adapter = _adapter(tmp_path / f"{tag}r{rep}", sql)
        started = time.perf_counter()
        assert adapter.get_downstream_consumers(PARENT, "status").value == []
        best = min(best, time.perf_counter() - started)
    return best


def _assert_linear_wide(tmp_path, sql_for, small: int, large: int) -> None:
    tiny = _min_seconds(tmp_path, "small", sql_for(small))
    big = _min_seconds(tmp_path, "large", sql_for(large))
    assert big / tiny < 64, (tiny, big)


def test_many_union_arms_with_select_list_heads_classify_in_linear_time(tmp_path):
    """Heads in many union arms cannot hang classification."""

    def sql_for(arms: int) -> str:
        return " union all ".join([f"select a, b, show from {RELATION}"] * arms)

    _assert_linear_wide(tmp_path, sql_for, 100, 1600)


def test_deeply_nested_select_list_heads_classify_in_linear_time(tmp_path):
    """Heads in deeply nested select lists cannot hang classification."""

    def sql_for(depth: int) -> str:
        return "select show from (" * depth + RELATION + ")" * depth

    _assert_linear_wide(tmp_path, sql_for, 100, 1600)

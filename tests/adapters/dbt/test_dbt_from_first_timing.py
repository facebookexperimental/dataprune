# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Deeply nested SQL classifies in linear time.

Each test classifies one shape at sizes N and 16N and asserts the
larger costs under 64x the CPU of the smaller: linear growth costs
about 16x, while per-opening and per-star scans cost about 256x
(one test uses 32N under 128x). Each measurement is CPU time with
the cyclic collector paused, so waiting for a core and the
collector's heap-sized passes cannot inflate it. The small size
takes the best of five fresh-adapter runs; the large size passes
on its first run under the threshold and otherwise gets three
tries.
"""

from __future__ import annotations

import gc
import itertools
import json
import time

import pytest

from dataprune.adapters.dbt_adapter import DbtAdapter

PARENT = "model.test.orders"
CHILD = "model.test.child"
PARENT_COLUMNS = ("order_id", "status", "amount")
RELATION = "prod.analytics.orders"
OTHER = "prod.analytics.other"


def _cpu_seconds(run) -> float:
    """CPU seconds one call of ``run`` takes, with the cyclic collector paused.

    CPU time leaves out time spent waiting for a core, which shared
    runners hand out unevenly. Pausing the collector keeps its full
    passes, which grow with the live heap, out of the measurement.
    """
    gc.collect()
    gc.disable()
    try:
        started = time.process_time()
        run()
        return time.process_time() - started
    finally:
        gc.enable()


def _assert_linear(make_run, small: int, *, factor: int = 16, limit: int = 64) -> None:
    """Fail unless ``factor`` times the input costs under ``limit`` times the CPU.

    ``make_run(size)`` builds a fresh adapter for that size, untimed,
    and returns a callable that classifies and checks the result.
    Linear work grows about ``factor``-fold and quadratic work about
    ``factor ** 2``-fold; ``limit`` sits at least three times from
    both. The small size takes the best of five runs. The large size
    passes on its first run under the threshold, fails at once on a
    run three times over it, and otherwise gets three tries.
    """
    small_time = min(_cpu_seconds(make_run(small)) for _ in range(5))
    threshold = limit * small_time
    large_times: list[float] = []
    for _ in range(3):
        elapsed = _cpu_seconds(make_run(factor * small))
        if elapsed < threshold:
            return
        large_times.append(elapsed)
        if elapsed > 3 * threshold:
            break
    pytest.fail(
        f"{factor}x the input took {min(large_times) / small_time:.1f}x the CPU "
        f"(limit {limit}): small {small_time:.4f}s, large {large_times}"
    )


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


def _make_run(tmp_path, sql_for, tag: str):
    """Wrap ``sql_for`` so ``_assert_linear`` gets a fresh adapter per run."""
    count = itertools.count()

    def make_run(size: int):
        adapter = _adapter(tmp_path / f"{tag}{next(count)}", sql_for(size))

        def run() -> None:
            assert adapter.get_downstream_consumers(PARENT, "status").value == []

        return run

    return make_run


def test_nested_select_from_classifies_in_linear_time(tmp_path):
    """Closes stacked before FROM-first blocks cannot hang classification."""
    make_run = _make_run(
        tmp_path,
        lambda depth: (
            "select "
            + "(select " * depth
            + "1"
            + ") from prod.analytics.other" * depth
            + f" , cid from {RELATION}"
        ),
        "select-from",
    )
    _assert_linear(make_run, 400)


def test_nested_from_first_classifies_in_linear_time(tmp_path):
    """Nested FROM-first blocks cannot hang classification."""
    make_run = _make_run(
        tmp_path,
        lambda depth: (
            "from "
            + "(from " * depth
            + OTHER
            + ")" * depth
            + f" join {RELATION} using (id) select cid"
        ),
        "from-first",
    )
    _assert_linear(make_run, 900)


def test_many_openings_by_many_parent_runs_classifies_in_linear_time(tmp_path):
    """Many FROM-first openings over many parent runs classify in linear time."""
    arm = "from " + "(from " * 7 + "o" + ")" * 7 + " select 1"
    select = "select cid from " + " join ".join(["orders"] * 10)
    make_run = _make_run(
        tmp_path,
        lambda depth: (
            " union all ".join([arm] * depth) + " union all " + " union all ".join([select] * depth)
        ),
        "many",
    )
    _assert_linear(make_run, 36, factor=32, limit=128)


def test_nested_paren_star_classifies_in_linear_time(tmp_path):
    """Stars after deeply nested closes cannot hang classification."""
    make_run = _make_run(
        tmp_path,
        lambda depth: "select " + "(" * depth + "cid" + ") * 1" * depth + f" from {RELATION}",
        "paren-star",
    )
    _assert_linear(make_run, 1000)


def test_nested_coalesce_star_classifies_in_linear_time(tmp_path):
    """Stars after nested calls cannot hang classification."""
    make_run = _make_run(
        tmp_path,
        lambda depth: (
            "select " + "coalesce(" * depth + "cid" + ", 1) * 2" * depth + f" from {RELATION}"
        ),
        "coalesce-star",
    )
    _assert_linear(make_run, 700)


def test_rebound_alias_stars_classify_in_linear_time(tmp_path):
    """Many qualified stars over one rebound alias classify in linear time."""
    make_run = _make_run(
        tmp_path,
        lambda depth: (
            "select " + "a.*, " * depth + "1 from " + " join ".join(["other_table a"] * depth)
        ),
        "rebound",
    )
    _assert_linear(make_run, 300)

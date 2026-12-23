# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DuckDB adapter with schema shapes: param overrides, num_columns sentinel, and usage patterns."""

from __future__ import annotations

import pytest

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.schema_shapes import SCHEMA_PRESETS, create_adapter_for_shape


def test_duckdb_adapter_schema_shape_param_overrides():
    """Direct DuckDBAdapter(schema_shape=...) should work and respect overrides. Explicit num_columns wins."""
    adapter = DuckDBAdapter(table_name="t", seed=7, schema_shape="tiny")
    assert len(adapter.get_all_columns("t")) == SCHEMA_PRESETS["tiny"].num_columns

    adapter2 = DuckDBAdapter(table_name="t", seed=7, schema_shape="tiny", downstream_rate=0.0)
    assert all(
        len(adapter2.get_downstream_consumers("t", c.name).value) == 0
        for c in adapter2.get_all_columns("t")
    )

    adapter3 = DuckDBAdapter(table_name="t", seed=7, schema_shape="tiny", keep_alive_rate=0.0)
    assert all(not adapter3.is_keep_alive("t", c.name).value for c in adapter3.get_all_columns("t"))


def test_num_columns_none_sentinel():
    """num_columns=None logic: shape present → shape.num_columns, else 500, explicit wins."""
    # No shape, no num_columns → 500 default
    a_default = DuckDBAdapter(table_name="t", seed=1)
    assert len(a_default.get_all_columns("t")) == 500

    # Shape present, num_columns None → use shape's num_columns for both string and config object
    a_tiny_str = DuckDBAdapter(table_name="t", seed=1, schema_shape="tiny")  # tiny=20
    assert len(a_tiny_str.get_all_columns("t")) == 20

    cfg_wide_dead = SCHEMA_PRESETS["wide_dead"]  # 2000
    a_wide_dead_cfg = DuckDBAdapter(table_name="t", seed=1, schema_shape=cfg_wide_dead)
    assert len(a_wide_dead_cfg.get_all_columns("t")) == 2000

    # Explicit wins even when shape present
    a_explicit = DuckDBAdapter(table_name="t", seed=1, num_columns=50, schema_shape="wide_dead")
    assert len(a_explicit.get_all_columns("t")) == 50

    a_explicit_cfg = DuckDBAdapter(
        table_name="t",
        seed=1,
        num_columns=30,
        schema_shape=cfg_wide_dead,
    )
    assert len(a_explicit_cfg.get_all_columns("t")) == 30

    # Also test via factory (which passes cfg.num_columns explicitly, so should still work)
    a_factory_tiny = create_adapter_for_shape("tiny", seed=1)
    assert len(a_factory_tiny.get_all_columns("t")) == 20


def test_zero_usage_all_query_count_zero():
    """zero_usage / broken_ingestion: 100% unused — simulates broken ingestion."""
    for shape_name in ["zero_usage", "broken_ingestion"]:
        adapter = create_adapter_for_shape(shape_name, seed=42)
        meta = adapter.get_metadata_map()
        assert len(meta) == 500
        # All query_count == 0
        for m in meta.values():
            assert m.query_count == 0, (
                f"{shape_name} should have all query_count 0, got {m.query_count} for {m.name}"
            )
        # No downstream, no keep-alive (rate 0)
        cols = adapter.get_all_columns("t")
        assert all(len(adapter.get_downstream_consumers("t", c.name).value) == 0 for c in cols)
        # keep_alive should be 0 unless injected (rate 0)
        assert all(not adapter.is_keep_alive("t", c.name).value for c in cols)


def test_narrow_live_high_usage():
    """narrow_live: 30 cols, 80% high usage."""
    adapter = create_adapter_for_shape("narrow_live", seed=42)
    cols = adapter.get_all_columns("t")
    assert len(cols) == 30
    meta = adapter.get_metadata_map()
    high = sum(1 for m in meta.values() if m.query_count > 10)
    # 80% high usage → expect at least 70% high for determinism with seed 42
    assert high / len(cols) >= 0.7, (
        f"narrow_live should have >70% high usage, got {high}/{len(cols)}"
    )


def test_wide_dead_mostly_unused():
    """wide_dead: 2000 cols, 75% unused."""
    adapter = create_adapter_for_shape("wide_dead", seed=42)
    cols = adapter.get_all_columns("t")
    assert len(cols) == 2000
    meta = adapter.get_metadata_map()
    unused = sum(1 for m in meta.values() if m.query_count == 0)
    assert unused / len(cols) >= 0.6, f"wide_dead should have >60% unused, got {unused}/{len(cols)}"


@pytest.mark.parametrize("num_columns", [0, -1, True, 1.5, "20"])
def test_duckdb_adapter_refuses_a_num_columns_that_is_not_a_positive_integer(num_columns):
    with pytest.raises(ValueError, match="num_columns must be a positive integer"):
        DuckDBAdapter(table_name="t", num_columns=num_columns)


def test_duckdb_adapter_refuses_an_invalid_count_before_creating_the_database(tmp_path):
    db_path = tmp_path / "demo.db"
    with pytest.raises(ValueError, match="num_columns must be a positive integer"):
        DuckDBAdapter(table_name="t", num_columns=0, db_path=str(db_path))
    assert not db_path.exists()


@pytest.mark.parametrize("field", ["downstream_rate", "keep_alive_rate"])
@pytest.mark.parametrize("rate", [-0.1, 1.5, float("nan"), float("inf"), True, "0.5"])
def test_duckdb_adapter_refuses_a_rate_outside_the_unit_range(field, rate):
    with pytest.raises(ValueError, match=f"{field} must be a finite number between 0 and 1"):
        DuckDBAdapter(table_name="t", **{field: rate})


def test_duckdb_adapter_defaults_and_range_boundaries_construct():
    assert DuckDBAdapter(table_name="t").num_columns == 500
    adapter = DuckDBAdapter(table_name="t", num_columns=1, downstream_rate=0, keep_alive_rate=1)
    assert adapter.num_columns == 1

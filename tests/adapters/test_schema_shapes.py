# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Schema-shape presets: names, structure, the factory, and determinism."""

from __future__ import annotations

import pytest
from duckdb_helpers import duckdb_schema_shape_name

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.schema_shapes import (
    SCHEMA_PRESETS,
    SchemaShapeConfig,
    create_adapter_for_shape,
    generate_all_demo_shapes,
    get_preset,
    list_presets,
)


def test_schema_presets_exist():
    presets = list_presets()
    assert "small" in presets
    assert "medium" in presets
    assert "large" in presets
    assert "pii_heavy" in presets
    assert "lineage_heavy" in presets
    assert "balanced" in presets
    # New required presets
    assert "zero_usage" in presets
    assert "broken_ingestion" in presets
    assert "narrow_live" in presets
    assert "wide_dead" in presets
    # At least 8 distinct shapes required (we have 14 shapes + 1 alias)
    assert len(presets) >= 11


def test_schema_preset_structure():
    for _name, cfg in SCHEMA_PRESETS.items():
        assert isinstance(cfg, SchemaShapeConfig)
        assert cfg.num_columns > 0
        assert 0.0 <= cfg.downstream_rate <= 1.0
        assert 0.0 <= cfg.keep_alive_rate <= 1.0
        assert abs(sum(cfg.usage_distribution) - 1.0) < 1e-6
        assert abs(sum(cfg.age_distribution) - 1.0) < 1e-6


def test_get_preset_case_insensitive():
    assert get_preset("SMALL").name == "small"
    assert get_preset("Medium").name == "medium"
    assert get_preset("ZERO_USAGE").name == "zero_usage"
    assert get_preset("Wide_Dead").name == "wide_dead"
    with pytest.raises(ValueError, match="Unknown schema shape"):
        get_preset("nonexistent_shape_xyz")


def test_create_adapter_for_shape_small():
    adapter = create_adapter_for_shape("small", seed=42)
    cols = adapter.get_all_columns("synthetic_wide_table")
    assert len(cols) == SCHEMA_PRESETS["small"].num_columns
    assert duckdb_schema_shape_name(adapter) == "small"


def test_create_adapter_for_shape_with_config_object():
    cfg = SchemaShapeConfig(name="custom", num_columns=30, downstream_rate=0.5)
    adapter = create_adapter_for_shape(cfg, seed=10, table_name="custom_table")
    cols = adapter.get_all_columns("custom_table")
    assert len(cols) == 30
    assert duckdb_schema_shape_name(adapter) == "custom"


def test_create_adapter_for_shape_deterministic():
    a1 = create_adapter_for_shape("balanced", seed=123)
    a2 = create_adapter_for_shape("balanced", seed=123)
    assert a1.get_determinism_fingerprint() == a2.get_determinism_fingerprint()
    assert a1.get_all_columns("t") == a2.get_all_columns("t")


def test_generate_all_demo_shapes():
    shapes = generate_all_demo_shapes(seed=42)
    assert len(shapes) >= 11
    for name, adapter in shapes.items():
        assert isinstance(adapter, DuckDBAdapter)
        assert len(adapter.get_all_columns(f"synthetic_wide_table_{name}")) > 0
    # Must include required 4
    for req in ["wide_dead", "narrow_live", "lineage_heavy", "zero_usage"]:
        assert req in shapes


def test_schema_shapes_vary_downstream_and_keep_alive():
    """Different shapes should produce different downstream/keep-alive densities."""
    lineage_heavy = create_adapter_for_shape("lineage_heavy", seed=42)
    keep_alive_heavy = create_adapter_for_shape("keep_alive_heavy", seed=42)

    def count_downstream(adapter):
        return sum(
            1
            for c in adapter.get_all_columns("t")
            if adapter.get_downstream_consumers("t", c.name).value
        )

    def count_keep_alive(adapter):
        return sum(
            1 for c in adapter.get_all_columns("t") if adapter.is_keep_alive("t", c.name).value
        )

    medium = create_adapter_for_shape("medium", seed=42)
    assert count_downstream(lineage_heavy) > count_downstream(medium)
    assert count_keep_alive(keep_alive_heavy) > count_keep_alive(medium)


def test_schema_shapes_script_lists_and_inspects_presets() -> None:
    """The scripts/ inspector lists presets and shows one shape's fingerprint."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "schema_shapes.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), env.get("PYTHONPATH", "")])

    listed = subprocess.run(
        [sys.executable, str(script), "--list"],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        check=False,
    )
    assert listed.returncode == 0, listed.stderr
    assert "Available schema shapes:" in listed.stdout
    for name in list_presets():
        assert name in listed.stdout

    shown = subprocess.run(
        [sys.executable, str(script), "--shape", "small"],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        check=False,
    )
    assert shown.returncode == 0, shown.stderr
    assert "Shape: small" in shown.stdout
    adapter = create_adapter_for_shape("small", seed=42)
    assert f"fingerprint(seed=42): {adapter.get_determinism_fingerprint()}" in shown.stdout

    unknown = subprocess.run(
        [sys.executable, str(script), "--shape", "no_such_shape"],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        check=False,
    )
    assert unknown.returncode == 1
    assert unknown.stderr.strip() != ""


@pytest.mark.parametrize("num_columns", [0, -1, True, 1.5, "20"])
def test_schema_shape_refuses_a_num_columns_that_is_not_a_positive_integer(num_columns):
    with pytest.raises(ValueError, match="num_columns must be a positive integer"):
        SchemaShapeConfig(name="custom", num_columns=num_columns)


@pytest.mark.parametrize("field", ["downstream_rate", "keep_alive_rate"])
@pytest.mark.parametrize("rate", [-0.1, 1.5, float("nan"), float("inf"), True, "0.5"])
def test_schema_shape_refuses_a_rate_outside_the_unit_range(field, rate):
    with pytest.raises(ValueError, match=f"{field} must be a finite number between 0 and 1"):
        SchemaShapeConfig(name="custom", **{field: rate})


@pytest.mark.parametrize(
    ("field", "distribution"),
    [
        ("usage_distribution", (-0.1, 0.4, 0.3, 0.4)),
        ("usage_distribution", (1.5, 0.0, 0.0, 0.0)),
        ("usage_distribution", (float("nan"), 0.4, 0.3, 0.3)),
        ("usage_distribution", (float("inf"), 0.0, 0.0, 0.0)),
        ("age_distribution", (-0.1, 0.6, 0.5)),
        ("age_distribution", (1.5, 0.0, 0.0)),
        ("age_distribution", (float("nan"), 0.5, 0.5)),
        ("age_distribution", (float("inf"), 0.0, 0.0)),
    ],
)
def test_schema_shape_refuses_a_distribution_entry_outside_the_unit_range(field, distribution):
    with pytest.raises(ValueError, match=f"{field} entry must be a finite number between 0 and 1"):
        SchemaShapeConfig(name="custom", **{field: distribution})


def test_schema_shape_defaults_and_range_boundaries_construct():
    assert SchemaShapeConfig(name="custom").num_columns == 500
    shape = SchemaShapeConfig(
        name="custom",
        num_columns=1,
        usage_distribution=(1, 0, 0, 0),
        age_distribution=(0, 0, 1),
        downstream_rate=0,
        keep_alive_rate=1,
    )
    assert shape.num_columns == 1
    with pytest.raises(ValueError, match="usage_distribution must sum to 1.0"):
        SchemaShapeConfig(name="custom", usage_distribution=(0.1, 0.1, 0.1, 0.1))

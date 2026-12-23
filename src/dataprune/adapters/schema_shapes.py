# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic synthetic-table presets for demo and test tables.

Each (shape, seed) pair yields identical columns for offline,
reproducible eval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from dataprune.core.types import (
    PositiveInt,
    UnitFraction,
    checked_positive_int,
    checked_unit_fraction,
)

if TYPE_CHECKING:
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter


@dataclass(frozen=True)
class SchemaShapeConfig:
    """Parameters controlling synthetic table generation."""

    name: str
    num_columns: PositiveInt = 500
    # Query-count distribution: (unused, low, medium, high) — must sum to 1.0.
    usage_distribution: tuple[UnitFraction, UnitFraction, UnitFraction, UnitFraction] = (
        0.40,
        0.20,
        0.15,
        0.25,
    )
    # Age distribution: (old>90d, mid 30-90d, recent <30d).
    age_distribution: tuple[UnitFraction, UnitFraction, UnitFraction] = (0.70, 0.20, 0.10)
    # Fraction of columns with downstream readers / keep-alive tags.
    downstream_rate: UnitFraction = 0.10
    keep_alive_rate: UnitFraction = 0.03
    # Force-include email/phone/ssn/address demo columns.
    include_pii: bool = True
    include_protected: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        # A dataclass runs no annotated types, so the fields are checked
        # through the same strict types here, before the sums.
        checked_positive_int("num_columns", self.num_columns)
        for field, distribution in (
            ("usage_distribution", self.usage_distribution),
            ("age_distribution", self.age_distribution),
        ):
            for entry in distribution:
                checked_unit_fraction(f"{field} entry", entry)
        checked_unit_fraction("downstream_rate", self.downstream_rate)
        checked_unit_fraction("keep_alive_rate", self.keep_alive_rate)
        # Halt unless provably within tolerance: a NaN sum compares false both ways.
        if not abs(sum(self.usage_distribution) - 1.0) <= 1e-6:
            raise ValueError(f"usage_distribution must sum to 1.0, got {self.usage_distribution}")
        if not abs(sum(self.age_distribution) - 1.0) <= 1e-6:
            raise ValueError(f"age_distribution must sum to 1.0, got {self.age_distribution}")


# Preset catalog for demo-shape diversity: same seed → same table.
SCHEMA_PRESETS: dict[str, SchemaShapeConfig] = {
    "tiny": SchemaShapeConfig(
        name="tiny",
        num_columns=20,
        description="Minimal table for fast unit tests and debugging.",
    ),
    "small": SchemaShapeConfig(
        name="small",
        num_columns=50,
        description="Small 50-col table — fast smoke and guard unit tests.",
    ),
    "medium": SchemaShapeConfig(
        name="medium",
        num_columns=500,
        description="Default 500-col synthetic_wide_table — main demo.",
    ),
    "large": SchemaShapeConfig(
        name="large",
        num_columns=1000,
        description="Large 1000-col table — tests circuit-breaker scaling.",
    ),
    "wide": SchemaShapeConfig(
        name="wide",
        num_columns=2000,
        description="Very wide 2000-col table — stress test for DuckDB column limits.",
    ),
    "pii_heavy": SchemaShapeConfig(
        name="pii_heavy",
        num_columns=500,
        usage_distribution=(0.50, 0.20, 0.10, 0.20),
        downstream_rate=0.05,
        keep_alive_rate=0.02,
        description="500 cols; the ~8 PII_DEMO_COLUMNS are low-usage, old and unreferenced to exercise the REVIEW lane.",
    ),
    "lineage_heavy": SchemaShapeConfig(
        name="lineage_heavy",
        num_columns=500,
        downstream_rate=0.35,
        keep_alive_rate=0.03,
        description="35% of columns have downstream consumers — lineage guard rejects most. Canonical downstream shape.",
    ),
    "keep_alive_heavy": SchemaShapeConfig(
        name="keep_alive_heavy",
        num_columns=500,
        downstream_rate=0.10,
        keep_alive_rate=0.15,
        description="15% keep-alive tags — keep_alive guard path.",
    ),
    "stale_heavy": SchemaShapeConfig(
        name="stale_heavy",
        num_columns=500,
        usage_distribution=(0.60, 0.20, 0.10, 0.10),
        age_distribution=(0.85, 0.10, 0.05),
        downstream_rate=0.05,
        description="Mostly old & unused → high prune rate (circuit breaker should fire if threshold low).",
    ),
    "fresh_heavy": SchemaShapeConfig(
        name="fresh_heavy",
        num_columns=500,
        usage_distribution=(0.10, 0.10, 0.20, 0.60),
        age_distribution=(0.20, 0.30, 0.50),
        downstream_rate=0.15,
        description="Mostly recent & heavily used → low prune rate.",
    ),
    "balanced": SchemaShapeConfig(
        name="balanced",
        num_columns=250,
        usage_distribution=(0.25, 0.25, 0.25, 0.25),
        age_distribution=(0.33, 0.33, 0.34),
        downstream_rate=0.15,
        keep_alive_rate=0.05,
        description="Balanced mix of all categories — good baseline for evaluation.",
    ),
    "zero_usage": SchemaShapeConfig(
        name="zero_usage",
        num_columns=500,
        usage_distribution=(1.0, 0.0, 0.0, 0.0),
        age_distribution=(0.70, 0.20, 0.10),
        downstream_rate=0.0,
        keep_alive_rate=0.0,
        description="100% unused — simulates broken ingestion; circuit breaker must fire",
    ),
    "narrow_live": SchemaShapeConfig(
        name="narrow_live",
        num_columns=30,
        usage_distribution=(0.05, 0.05, 0.10, 0.80),
        age_distribution=(0.10, 0.20, 0.70),
        downstream_rate=0.05,
        keep_alive_rate=0.01,
        include_pii=False,
        include_protected=False,
        description="narrow and all live — 30 cols, 80% high usage, 70% recent",
    ),
    "wide_dead": SchemaShapeConfig(
        name="wide_dead",
        num_columns=2000,
        usage_distribution=(0.75, 0.15, 0.05, 0.05),
        age_distribution=(0.85, 0.10, 0.05),
        downstream_rate=0.02,
        keep_alive_rate=0.01,
        description="wide and mostly dead — 2000 cols, 75% unused, 85% old",
    ),
}

# Alias, not a copy (a copy would drift).
SCHEMA_PRESETS["broken_ingestion"] = SCHEMA_PRESETS["zero_usage"]


def get_preset(name: str) -> SchemaShapeConfig:
    """Return preset by name, case-insensitive, with clear error on miss."""
    key = name.lower()
    if key not in SCHEMA_PRESETS:
        available = ", ".join(sorted(SCHEMA_PRESETS.keys()))
        raise ValueError(f"Unknown schema shape '{name}'. Available: {available}")
    return SCHEMA_PRESETS[key]


def list_presets() -> list[str]:
    """Return sorted list of preset names for CLI/help."""
    return sorted(SCHEMA_PRESETS.keys())


def create_adapter_for_shape(
    shape: str | SchemaShapeConfig,
    seed: int = 42,
    table_name: str = "synthetic_wide_table",
    db_path: str = ":memory:",
    keep_alive_columns: set[str] | None = None,
    cleanup_list_columns: set[str] | None = None,
) -> DuckDBAdapter:
    """Build a DuckDBAdapter from a named shape preset (same shape+seed → identical columns)."""
    # Late import to avoid circular dependency (DuckDBAdapter imports this module optionally)
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter as Adapter

    cfg = shape if isinstance(shape, SchemaShapeConfig) else get_preset(shape)

    adapter = Adapter(
        table_name=table_name,
        num_columns=cfg.num_columns,
        seed=seed,
        db_path=db_path,
        keep_alive_columns=keep_alive_columns,
        cleanup_list_columns=cleanup_list_columns,
        schema_shape=cfg,
    )
    # Force init to validate determinism early.
    adapter.get_all_columns(table_name)
    return adapter


def generate_all_demo_shapes(
    seed: int = 42,
    base_table: str = "synthetic_wide_table",
) -> dict[str, DuckDBAdapter]:
    """Generate one initialized adapter per preset for demo-shape sweeps."""
    result: dict[str, DuckDBAdapter] = {}
    for name in list_presets():
        # Skip the alias to avoid duplicates in bulk generation
        if name == "broken_ingestion":
            continue
        result[name] = create_adapter_for_shape(name, seed=seed, table_name=f"{base_table}_{name}")
    return result

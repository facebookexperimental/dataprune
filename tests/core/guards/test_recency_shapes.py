# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recency guard over shaped data: fresh-heavy shapes are mostly recent, so the guard rejects most."""

from __future__ import annotations

from dataprune.adapters.schema_shapes import create_adapter_for_shape


def test_determinism_created_date_relative_to_today_and_recency_guard():
    """RecencyGuard rejects a meaningful fraction of fresh_heavy at seed 42.

    Created dates are relative to today: anchoring them to a fixed base
    date makes every column old, whatever the shape says. fresh_heavy
    has about 20% old columns, so RecencyGuard with min_age_days=90
    keeps about 20% and rejects about 80%.
    """
    from datetime import date

    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig

    adapter = create_adapter_for_shape("fresh_heavy", seed=42)
    from dataprune.core import adapter_values

    rows = adapter_values.usage_rows(adapter.get_column_usage(adapter.table_name, 30), "duckdb")
    meta_map = {row.name: row for row in rows}
    today = date.today()
    ages = [m.age_days(reference=today) for m in meta_map.values()]
    # The youngest column is recent, and only about 20% are >=90 days old.
    assert min(ages) < 90, f"fresh_heavy should have some recent cols, got min {min(ages)}"
    old_count = sum(1 for a in ages if a >= 90)
    total = len(ages)
    old_pct = old_count / total
    # fresh_heavy is 20% old, so expect < 30% old (allow some jitter from
    # columns forced old); a fixed base date would make it 100% old.
    assert old_pct < 0.3, (
        f"fresh_heavy should be <30% >=90d old, got {old_count}/{total}={old_pct:.2%}"
    )

    # Also test RecencyGuard directly
    guard = RecencyGuard()
    config = RecencyGuardConfig(min_age_days=90)
    result = guard.run(list(meta_map.values()), config, context=None)
    # passed = old enough, failed = too recent
    # For fresh_heavy, only ~20% should pass, ~80% fail
    assert len(result.passed) < total * 0.4
    assert len(result.failed) > total * 0.5

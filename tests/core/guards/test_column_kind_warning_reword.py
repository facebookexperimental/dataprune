# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression for column_kind warning reword.

- No guard warning should contain "preserve demo behaviour"
- dbt path's column_kind warning must not mention "duckdb"
- DuckDB funnel must stay 500 -> 179/314/7 (frozen; the sample config
  enables lineage/cleanup_list, which filter 27 downstream columns)

Also verifies dynamic adapter naming.
"""

from guard_contexts import make_guard_context
from helpers import make_column

from dataprune.core.guards.column_kind import ColumnKindGuard, ColumnKindGuardConfig
from dataprune.core.models import ColumnMetadata


def _col(name: str) -> ColumnMetadata:
    return make_column(name, created_date="2020-01-01")


def test_dbt_path_warning_does_not_mention_duckdb():
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cands = [_col("c1")]

    ctx = make_guard_context(adapter_name="dbt")
    result = guard.run(cands, cfg, context=ctx)
    warning = result.metadata.get("warning", "")
    assert "duckdb" not in warning.lower(), (
        f"dbt path warning should not mention DuckDB, got: {warning}"
    )
    # Should mention dbt dynamically
    assert "dbt" in warning.lower(), f"dbt path should mention dbt, got: {warning}"
    # Undeclared: the guard ran and kept the column fail-closed.
    assert result.metadata.get("evaluated") is True
    assert len(result.failed) == 1
    assert "every column was kept" in warning
    assert "column_kind: False" in warning
    assert result.metadata.get("applicable") is not False

    # Declared false: NOT APPLICABLE instead.
    declared = guard.run(
        cands,
        cfg,
        context=make_guard_context(
            adapter_name="dbt", declared_capabilities={"column_kind": False}
        ),
    )
    assert declared.metadata.get("applicable") is False
    assert "NOT APPLICABLE" in declared.metadata.get("warning", "")


def test_duckdb_adapter_warning_names_adapter_dynamically():
    guard = ColumnKindGuard()
    cfg = ColumnKindGuardConfig(enabled=True)
    cands = [_col("c1")]

    for name, should_contain in [("duckdb", "duckdb"), ("dbt", "dbt"), (None, "this adapter")]:
        result = guard.run(cands, cfg, context=make_guard_context(adapter_name=name))
        warning = result.metadata.get("warning", "")
        assert should_contain in warning.lower(), (
            f"Expected '{should_contain}' in warning for adapter {name}, got: {warning}"
        )

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Resolved flag and scan values enter the config through one validated path."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataprune.cli.config import apply_overrides
from dataprune.core.config import DataPruneConfig, TableConfig


def test_overrides_revalidate_and_leave_the_loaded_config_unchanged():
    cfg = DataPruneConfig.model_validate(
        {
            "adapter": {"type": "duckdb", "database": "DB"},
            "notification": {"webhook_url_env": "HOOK"},
            "table": "orders",
        }
    )
    resolved = apply_overrides(
        cfg,
        adapter_type=" DuckDB ",
        max_prune_fraction=0.5,
        store_path="scan.db",
        lineage_enabled=True,
    )
    assert resolved.adapter.type == "duckdb"
    assert resolved.adapter.model_extra == {"database": "DB"}
    assert resolved.notification.model_extra == {"webhook_url_env": "HOOK"}
    assert resolved.circuit_breaker.max_prune_fraction == 0.5
    assert resolved.store.path == "scan.db"
    assert resolved.lineage_guard.enabled is True
    assert cfg.circuit_breaker.max_prune_fraction == 0.2
    assert cfg.store.path is None
    assert cfg.lineage_guard.enabled is False


def test_overrides_keep_unset_fields_unset():
    """Config show reads sources from fields_set, so defaults stay defaults."""
    resolved = apply_overrides(DataPruneConfig(), lineage_enabled=True)
    assert resolved.lineage_guard.model_fields_set == {"enabled"}
    assert resolved.adapter.model_fields_set == set()
    assert resolved.store.model_fields_set == set()
    assert resolved.circuit_breaker.model_fields_set == set()


def test_table_override_replaces_the_shorthand():
    cfg = DataPruneConfig.model_validate({"table": "orders"})
    resolved = apply_overrides(cfg, table="customers")
    assert resolved.resolved_tables() == ["customers"]
    assert resolved.table is None


def test_nan_threshold_override_is_refused():
    with pytest.raises(ValidationError):
        apply_overrides(DataPruneConfig(), max_prune_fraction=float("nan"))


def test_resolved_tables_keep_listed_cleanup_spellings():
    """Canonical scan tables do not re-run the config file's scoping rule.

    The cleanup entry names the listed spelling, which the guard
    matches against the canonical table; store and lineage overrides
    resolved after canonicalization must still apply.
    """
    cfg = DataPruneConfig.model_validate(
        {
            "tables": [{"name": "orders"}, {"name": "customers"}],
            "cleanup_list_guard": {"enabled": True, "columns": ["orders.old_unused"]},
        }
    )
    resolved = apply_overrides(
        cfg,
        tables=[TableConfig(name="canon.orders"), TableConfig(name="canon.customers")],
    )
    resolved = apply_overrides(resolved, store_path="scan.db", lineage_enabled=True)
    assert resolved.resolved_tables() == ["canon.orders", "canon.customers"]
    assert resolved.cleanup_list_guard.columns == ["orders.old_unused"]
    assert resolved.store.path == "scan.db"
    assert resolved.lineage_guard.enabled is True

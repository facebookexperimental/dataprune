# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Config sections validate assignment, and the top level is frozen.

A value that reaches a loaded config after parsing meets the same
checks a YAML value meets, so no later write can put a section into a
state the config file could not have described. Top-level fields are
not reassignable at all: resolved values build a new config instead.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataprune.core.config import (
    AdapterConfig,
    DataPruneConfig,
    NotificationConfig,
    NotificationRoute,
    StoreConfig,
    TableConfig,
)
from dataprune.core.guards.circuit_breaker import CircuitBreakerConfig
from dataprune.core.guards.cleanup_list import CleanupListGuardConfig
from dataprune.core.guards.column_kind import ColumnKindGuardConfig
from dataprune.core.guards.critical import CriticalGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuardConfig
from dataprune.core.guards.pii import PIIGuardConfig
from dataprune.core.guards.recency import RecencyGuardConfig
from dataprune.core.guards.usage import UsageGuardConfig


def test_nan_threshold_assignment_is_refused_and_the_value_kept():
    config = CircuitBreakerConfig()
    with pytest.raises(ValidationError):
        config.max_prune_fraction = float("nan")
    assert config.max_prune_fraction == 0.2


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        (TableConfig(name="orders"), "name", 123),
        (NotificationRoute(owner_team="team-a", type="stdout"), "owner_team", "unknown"),
        (NotificationConfig(), "notify_on", "sometimes"),
        (StoreConfig(), "type", "postgres"),
        (StoreConfig(), "busy_timeout_seconds", float("nan")),
        (CircuitBreakerConfig(), "max_prune_fraction", float("inf")),
        (CleanupListGuardConfig(), "enabled", "true"),
        (ColumnKindGuardConfig(), "enabled", 1),
        (CriticalGuardConfig(), "protected_patterns", ["["]),
        (KeepAliveGuardConfig(), "enabled", "true"),
        (LineageGuardConfig(), "enabled", 1),
        (PIIGuardConfig(), "patterns", ["["]),
        (RecencyGuardConfig(), "min_age_days", -1),
        (UsageGuardConfig(), "window_days", 31),
    ],
)
def test_every_config_section_validates_assignment(section, field, value):
    with pytest.raises(ValidationError):
        setattr(section, field, value)


def test_adapter_block_still_validates_assignment():
    config = AdapterConfig.model_validate({"type": "duckdb", "database": "DB"})
    with pytest.raises(ValidationError):
        config.type = 123


def test_extra_settings_still_assign_on_extra_allow_sections():
    notification = NotificationConfig()
    notification.webhook_url_env = "HOOK"
    assert notification.model_extra == {"webhook_url_env": "HOOK"}


def test_valid_assignments_keep_their_validated_values():
    """The shapes the commands resolve to: names, paths, flags, thresholds."""
    cfg = DataPruneConfig(tables=[TableConfig(name="orders")])
    cfg.adapter.type = " DuckDB "
    cfg.circuit_breaker.max_prune_fraction = 0.5
    cfg.store.path = "scan.db"
    cfg.lineage_guard.enabled = True
    cfg.tables[0].name = "canon.orders"
    cfg.tables[0].owner_team = "team-orders"
    assert cfg.adapter.type == "duckdb"
    assert cfg.circuit_breaker.max_prune_fraction == 0.5
    assert cfg.store.path == "scan.db"
    assert cfg.lineage_guard.enabled is True
    assert cfg.tables[0].name == "canon.orders"
    assert cfg.tables[0].owner_team == "team-orders"


def test_top_level_circuit_breaker_dict_assignment_is_refused():
    cfg = DataPruneConfig()
    with pytest.raises(ValidationError):
        cfg.circuit_breaker = {"max_prune_fraction": "nan"}
    assert cfg.circuit_breaker.max_prune_fraction == 0.2


def test_top_level_unvalidated_section_assignment_is_refused():
    """A section built without validation cannot replace a validated one."""
    cfg = DataPruneConfig()
    unvalidated = CircuitBreakerConfig.model_construct(
        max_prune_fraction=float("nan"), enabled=True
    )
    with pytest.raises(ValidationError):
        cfg.circuit_breaker = unvalidated
    assert cfg.circuit_breaker.max_prune_fraction == 0.2


def test_top_level_usage_guard_dict_assignment_is_refused():
    cfg = DataPruneConfig()
    with pytest.raises(ValidationError):
        cfg.usage_guard = {"window_days": 31}
    assert cfg.usage_guard.window_days == 30


def test_top_level_fields_are_not_reassignable_or_deletable():
    """Even a valid value builds a new config; the loaded one stays as built."""
    cfg = DataPruneConfig(table="orders")
    with pytest.raises(ValidationError):
        cfg.circuit_breaker = CircuitBreakerConfig(max_prune_fraction=0.5)
    with pytest.raises(ValidationError):
        cfg.table = "customers"
    with pytest.raises(ValidationError):
        del cfg.table
    assert cfg.circuit_breaker.max_prune_fraction == 0.2
    assert cfg.table == "orders"

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Config scalars are strict: no bool/str coercion into numbers or bools.

A boolean threshold must never read as a number, and a string must
never read as a number or a boolean. An int stays valid for a float
field. Every error must name the offending field.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataprune.core.config import DataPruneConfig, StoreConfig
from dataprune.core.guards.circuit_breaker import CircuitBreakerConfig
from dataprune.core.guards.cleanup_list import CleanupListGuardConfig
from dataprune.core.guards.column_kind import ColumnKindGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuardConfig
from dataprune.core.guards.pii import PIIGuardConfig
from dataprune.core.guards.recency import RecencyGuardConfig
from dataprune.core.guards.usage import UsageGuardConfig
from dataprune.notifiers.builtins import GChatNotifierOptions


def _assert_rejects(model, field, value):
    with pytest.raises(ValidationError) as excinfo:
        model(**{field: value})
    assert field in str(excinfo.value)


@pytest.mark.parametrize("bad", [True, False, "1", 1.0])
def test_version_rejects_bool_str_float(bad):
    _assert_rejects(DataPruneConfig, "version", bad)


def test_version_accepts_int():
    assert DataPruneConfig(version=1).version == 1


@pytest.mark.parametrize("bad", [True, False, 1, 0, 1.0])
def test_notification_gchat_action_url_base_rejects_coercion(bad):
    _assert_rejects(GChatNotifierOptions, "gchat_action_url_base", bad)


def test_config_errors_hide_input_values():
    """A mistyped config value never echoes: the error names the field, not the value."""
    with pytest.raises(ValidationError) as caught:
        DataPruneConfig.model_validate({"recency_guard": {"min_age_days": "SECRET-VALUE"}})
    assert "SECRET-VALUE" not in str(caught.value)
    assert "min_age_days" in str(caught.value)


@pytest.mark.parametrize("bad", [True, False, 1, 0])
def test_store_path_rejects_bool_and_int(bad):
    _assert_rejects(StoreConfig, "path", bad)


@pytest.mark.parametrize("bad", [True, False, "0.5", "1", "0.2"])
def test_breaker_percentage_rejects_bool_and_str(bad):
    _assert_rejects(CircuitBreakerConfig, "max_prune_fraction", bad)


@pytest.mark.parametrize("good", [0, 1, 0.5, 1.0, 0.2])
def test_breaker_percentage_accepts_int_and_float(good):
    assert CircuitBreakerConfig(max_prune_fraction=good).max_prune_fraction == float(good)


@pytest.mark.parametrize(
    "model",
    [
        CircuitBreakerConfig,
        ColumnKindGuardConfig,
        CleanupListGuardConfig,
        KeepAliveGuardConfig,
        LineageGuardConfig,
        PIIGuardConfig,
    ],
)
@pytest.mark.parametrize("bad", ["true", "false", 1, 0, 1.0])
def test_guard_enabled_rejects_coercion(model, bad):
    _assert_rejects(model, "enabled", bad)


@pytest.mark.parametrize("bad", [True, False, "90", 90.0])
def test_recency_min_age_days_rejects_coercion(bad):
    _assert_rejects(RecencyGuardConfig, "min_age_days", bad)


@pytest.mark.parametrize("bad", [True, False, "2", 2.0])
def test_usage_max_queries_rejects_coercion(bad):
    _assert_rejects(UsageGuardConfig, "max_queries", bad)


@pytest.mark.parametrize("bad", [True, False, "30", 30.0])
def test_usage_window_days_rejects_coercion(bad):
    _assert_rejects(UsageGuardConfig, "window_days", bad)


def test_yaml_overflowing_int_for_float_field_is_a_validation_error(tmp_path):
    cfg = tmp_path / "bad.yml"
    cfg.write_text(f"circuit_breaker:\n  max_prune_fraction: {'9' * 400}\n")
    with pytest.raises(ValidationError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "max_prune_fraction" in str(excinfo.value)


def test_yaml_bool_threshold_rejected(tmp_path):
    cfg = tmp_path / "bad.yml"
    cfg.write_text("circuit_breaker:\n  max_prune_fraction: true\n")
    with pytest.raises(ValidationError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "max_prune_fraction" in str(excinfo.value)


def test_yaml_string_bool_rejected(tmp_path):
    cfg = tmp_path / "bad.yml"
    cfg.write_text("circuit_breaker:\n  enabled: 'true'\n")
    with pytest.raises(ValidationError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "enabled" in str(excinfo.value)


def test_yaml_string_number_rejected(tmp_path):
    cfg = tmp_path / "bad.yml"
    cfg.write_text("recency_guard:\n  min_age_days: '90'\n")
    with pytest.raises(ValidationError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "min_age_days" in str(excinfo.value)


def test_yaml_valid_numbers_still_load(tmp_path):
    cfg = tmp_path / "ok.yml"
    cfg.write_text(
        "circuit_breaker:\n  max_prune_fraction: 0\nrecency_guard:\n  min_age_days: 90\n"
    )
    loaded = DataPruneConfig.from_yaml(cfg)
    assert loaded.circuit_breaker.max_prune_fraction == 0.0
    assert loaded.recency_guard.min_age_days == 90

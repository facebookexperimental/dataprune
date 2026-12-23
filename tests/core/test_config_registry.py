# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the declared guard config sections."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataprune.core.config import GUARD_SECTION_NAMES, DataPruneConfig
from dataprune.core.guards.circuit_breaker import CircuitBreakerConfig
from dataprune.core.guards.cleanup_list import CleanupListGuardConfig
from dataprune.core.guards.column_kind import ColumnKindGuardConfig
from dataprune.core.guards.critical import CriticalGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuardConfig
from dataprune.core.guards.pii import PIIGuardConfig
from dataprune.core.guards.recency import RecencyGuardConfig
from dataprune.core.guards.usage import UsageGuardConfig

_EXPECTED_MODELS = {
    "circuit_breaker": CircuitBreakerConfig,
    "cleanup_list_guard": CleanupListGuardConfig,
    "column_kind_guard": ColumnKindGuardConfig,
    "critical_guard": CriticalGuardConfig,
    "keep_alive_guard": KeepAliveGuardConfig,
    "lineage_guard": LineageGuardConfig,
    "pii_guard": PIIGuardConfig,
    "recency_guard": RecencyGuardConfig,
    "usage_guard": UsageGuardConfig,
}


def test_all_nine_guard_sections_declared() -> None:
    """The nine guard sections are declared fields, in config order."""
    assert tuple(_EXPECTED_MODELS) == GUARD_SECTION_NAMES
    fields = DataPruneConfig.model_fields
    for key, model_cls in _EXPECTED_MODELS.items():
        assert key in fields
        assert fields[key].annotation is model_cls
        assert (fields[key].description or "").strip()


def test_cleanup_list_guard_declared_once():
    """The renamed guard is declared once, under its new key only."""
    assert DataPruneConfig.model_fields["cleanup_list_guard"].annotation is CleanupListGuardConfig
    assert (
        sum(
            1
            for field in DataPruneConfig.model_fields.values()
            if field.annotation is CleanupListGuardConfig
        )
        == 1
    )
    assert "cleanup_list_guard" in DataPruneConfig.model_fields


def test_unknown_guard_key_rejected_naming_key():
    """A config with an unknown guard key fails validation naming the key — no silent ignore."""

    typo_key = "usag_guard"  # typo of usage_guard
    with pytest.raises(ValidationError) as exc_info:
        DataPruneConfig.model_validate({typo_key: {"max_queries": 1}})

    err_str = str(exc_info.value)
    # Must name the offending key — any correct ValidationError rejection is acceptable
    # (extra="forbid", model_validator, or otherwise)
    assert typo_key in err_str

    # Also test another random unknown key
    with pytest.raises(ValidationError) as exc_info2:
        DataPruneConfig.model_validate({"definitely_not_a_guard": {"foo": "bar"}})
    assert "definitely_not_a_guard" in str(exc_info2.value)

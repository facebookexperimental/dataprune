# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Nested guard config typos are silently ignored.

``DataPruneConfig.model_validate({"usage_guard": {"max_querie": 999}})``
validated while ``max_queries`` stayed at its default 2: the top-level model
forbids extras but all nine guard models (and the four nested non-guard
models) used pydantic's ignore-default, so an operator believed they changed
a guard threshold and they did not.

FAILS on unfixed code (the typo validates), PASSES after the fix.

NotificationConfig is the deliberate exception: it keeps per-type
settings raw (plugin types are unknown at parse), and building the
notifier refuses the typo.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataprune.core.config import (
    GUARD_SECTION_NAMES,
    DataPruneConfig,
    NotificationConfig,
    StoreConfig,
    TableConfig,
)
from dataprune.notifiers.builtins import get_notifier


def test_nested_typo_is_loud_and_keeps_default_untouched():
    """max_querie must fail naming the key, not stay 2."""
    with pytest.raises(ValidationError, match="max_querie"):
        DataPruneConfig.model_validate({"usage_guard": {"max_querie": 999}})


@pytest.mark.parametrize("key", GUARD_SECTION_NAMES)
def test_every_guard_model_rejects_unknown_key(key: str):
    """All nine guard models — not just usage_guard."""
    model_cls = DataPruneConfig.model_fields[key].annotation
    with pytest.raises(ValidationError) as exc_info:
        model_cls.model_validate({"this_key_does_not_exist": 1})
    assert "this_key_does_not_exist" in str(exc_info.value)


@pytest.mark.parametrize(
    ("model_cls", "valid", "typo"),
    [
        (TableConfig, {"name": "t"}, "nmae"),
        (StoreConfig, {"path": "x"}, "paths"),
    ],
)
def test_every_nested_config_model_rejects_unknown_key(
    model_cls,
    valid: dict,
    typo: str,
):
    """Sibling sweep: TableConfig/StoreConfig are reachable from config
    loading and had the same hole — a typo anywhere in dataprune.yml
    must fail loudly. Each payload is otherwise valid, so only the
    extra key can raise."""
    with pytest.raises(ValidationError) as exc_info:
        model_cls.model_validate({**valid, typo: "x"})
    assert typo in str(exc_info.value)


def test_nested_typo_rejected_through_top_level_sections():
    """The typo must also be loud when nested under its real section."""
    with pytest.raises(ValidationError, match="nmae"):
        DataPruneConfig.model_validate({"tables": [{"name": "t", "nmae": "x"}]})


def test_notification_typo_rejected_when_built():
    """A notification typo fails when the notifier is built, not at parse."""
    config = NotificationConfig(type="stdout", slack_webhook_urls="x")
    with pytest.raises(ValueError, match="slack_webhook_urls"):
        get_notifier(config)
    full = DataPruneConfig.model_validate({"notification": {"slack_webhook_urls": "x"}})
    with pytest.raises(ValueError, match="slack_webhook_urls"):
        get_notifier(full.notification)


def test_documented_keys_still_validate():
    """Forbid must not reject anything the shipped configs actually use."""
    from pathlib import Path

    example = Path(__file__).resolve().parents[3] / "dataprune.yml.example"
    cfg = DataPruneConfig.from_yaml(example)
    assert cfg.usage_guard.max_queries == 2
    # Removed aliases are rejected as extras.
    with pytest.raises(ValidationError, match="allowlist"):
        DataPruneConfig.model_validate(
            {"critical_guard": {"allowlist": ["user_id"]}},
        )

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unknown config keys are rejected, never silently ignored."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataprune.core.config import DataPruneConfig


@pytest.mark.parametrize(
    "key",
    ["bogus_top_level", "examplewh"],
)
@pytest.mark.parametrize("value", [{"enabled": True}, None])
def test_unknown_config_key_is_rejected(key: str, value) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DataPruneConfig.model_validate({"adapter": {"type": "duckdb"}, "table": "t", key: value})


def test_unknown_config_key_from_yaml_is_rejected(tmp_path):
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter: {type: duckdb}\ntable: t\nbogus_top_level:\n  enabled: true\n  path: runs.jsonl\n"
    )
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DataPruneConfig.from_yaml(cfg)


def test_config_model_forbids_extras() -> None:
    assert DataPruneConfig.model_config.get("extra") == "forbid"


def test_unknown_nested_config_key_is_rejected() -> None:
    """An unknown nested key is a validation error, never a silent default."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DataPruneConfig.model_validate(
            {
                "adapter": {"type": "duckdb"},
                "table": "t",
                "circuit_breaker": {"bogus_option": 0.1},
            }
        )

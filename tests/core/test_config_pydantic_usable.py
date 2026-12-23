# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression: DataPruneConfig must be a usable Pydantic model."""

from __future__ import annotations

import pickle

from dataprune.core.config import DataPruneConfig


def test_isinstance_after_construction():
    cfg = DataPruneConfig()
    assert isinstance(cfg, DataPruneConfig)
    assert type(cfg) is DataPruneConfig


def test_json_schema_includes_guard_blocks():
    schema = DataPruneConfig.model_json_schema()
    props = set(schema.get("properties", {}).keys())
    # 6 core fields + 9 guard blocks = 15
    expected_core = {
        "version",
        "adapter",
        "tables",
        "table",
        "notification",
        "store",
    }
    expected_guards = {
        "usage_guard",
        "recency_guard",
        "lineage_guard",
        "critical_guard",
        "pii_guard",
        "keep_alive_guard",
        "cleanup_list_guard",
        "column_kind_guard",
        "circuit_breaker",
    }
    assert expected_core.issubset(props)
    assert expected_guards.issubset(props), f"missing guards: {expected_guards - props}"
    assert len(props) == 15


def test_json_roundtrip_via_model_validate_json():
    cfg = DataPruneConfig()
    dump = cfg.model_dump_json()
    cfg2 = DataPruneConfig.model_validate_json(dump)
    assert isinstance(cfg2, DataPruneConfig)
    assert cfg2.model_dump() == cfg.model_dump()


def test_pickle_roundtrip():
    cfg = DataPruneConfig()
    blob = pickle.dumps(cfg)
    cfg2 = pickle.loads(blob)
    assert isinstance(cfg2, DataPruneConfig)
    assert cfg2.model_dump() == cfg.model_dump()

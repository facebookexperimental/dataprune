# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Toy adapter proof: a minimal third-party adapter written only against the
documented contract, discovered via entry point, exercised through pipeline
and CLI scan."""

from __future__ import annotations

import yaml
from strict_cli_runner import StrictCliRunner
from toy_adapter import ToyAdapter

from dataprune.adapters import ADAPTER_API_VERSION, ADAPTER_REGISTRY
from dataprune.adapters import discovery as discovery_mod
from dataprune.cli import app as cli_mod
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig
from dataprune.core.keep_alive.providers import adapter_keep_alive_provider
from dataprune.core.pipeline import DataPrunePipeline


class _FakeEntryPoint:
    def __init__(self, name, cls):
        self.name = name
        self._cls = cls

    def load(self):
        return self._cls


def _toy_config() -> DataPruneConfig:
    config = DataPruneConfig(table="toy_table", adapter={"type": "toy"})
    config.circuit_breaker.max_prune_fraction = 1.0
    return config


def test_toy_adapter_discovered_via_entry_point(monkeypatch):
    monkeypatch.setattr(
        discovery_mod,
        "_metadata_entry_points",
        lambda **kwargs: [_FakeEntryPoint("toy", ToyAdapter)],
    )
    discovery_mod._SEEN_ENTRY_POINTS.clear()
    registry: dict[str, type] = {}
    discovery_mod.register_discovered_adapters(registry)
    assert registry["toy"] is ToyAdapter
    assert registry["toy"].adapter_api_version == ADAPTER_API_VERSION


def test_toy_adapter_pipeline_end_to_end():
    toy = ToyAdapter(table_name="toy_table")
    pipeline = DataPrunePipeline(
        usage_provider=toy,
        schema_provider=toy,
        lineage_provider=toy,
        owner_provider=toy,
        keep_alive_provider=adapter_keep_alive_provider(toy, "toy"),
        cleanup_list_provider=toy,
        config=_toy_config(),
    )
    result = pipeline.run("toy_table")
    assert result.prunable == ["old_unused"]
    assert {"hot_col", "mystery_col", "keep_col"} <= set(result.kept)
    teams = {card.column.name: card.owner_team for card in result.evidence_cards}
    assert teams["old_unused"] == "team-toy"
    assert next(s for s in result.funnel if s.name == "discovered").count == 4


def test_toy_adapter_cli_scan_with_adapter_option(tmp_path, monkeypatch):
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "toy", ToyAdapter)
    assert "toy" in ADAPTER_REGISTRY
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "toy"},
                "tables": [{"name": "toy_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(config_path),
            "--no-notify",
            "--adapter-option",
            "stale_after_days=30",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "toy_table" in result.output


def test_adapter_option_guard_key_warns_and_is_ignored(tmp_path, monkeypatch):
    from dataprune.cli.config import parse_adapter_options

    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "toy", ToyAdapter)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "toy"},
                "tables": [{"name": "toy_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(config_path),
            "--no-notify",
            "--adapter-option",
            "lineage_guard.enabled=false",
            "--adapter-option",
            "usage_guard.max_queries=0",
        ],
    )
    assert result.exit_code == 0, result.output
    flat = result.output.replace("\n", "")
    assert "lineage_guard.enabled, usage_guard.max_queries" in flat
    assert "belong in the config file" in flat

    # Unit level: guard keys are dropped, real options pass through.
    parsed = parse_adapter_options(
        ("lineage_guard.enabled=false", "stale_after_days=30"),
    )
    assert parsed == {"stale_after_days": "30"}

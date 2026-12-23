# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A plugin adapter with __slots__ and no __weakref__ scans and closes once.

Building the adapter registers an exit backstop for its close
hook. A slots instance cannot be weak-referenced, so the
backstop holds it strongly and the close still runs exactly
once across the scan-end close and the backstop drain.
"""

from __future__ import annotations

import weakref
from datetime import date
from pathlib import Path

import pytest
import yaml

from dataprune.adapters._accessors import drain_failed_closes
from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.protocols import (
    ColumnAge,
    ColumnReport,
    Known,
    RecencyCheckpoint,
    SchemaColumn,
    Unknown,
)
from dataprune.cli.app import cli


class _SlotsAdapter:
    """Scan-capable adapter whose instances reject weak references."""

    __slots__ = ("table_name",)

    close_calls = 0
    instances: list[_SlotsAdapter] = []

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name
        type(self).instances.append(self)

    @classmethod
    def from_options(cls, options, table_name: str = ""):
        return cls(table_name)

    def close(self) -> None:
        type(self).close_calls += 1

    def canonical_table(self, table):
        return table

    def get_all_columns(self, table):
        return [SchemaColumn("cold", Known("native")), SchemaColumn("hot", Known("native"))]

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport("cold", table, Known(0), Known(date(2020, 1, 1)), Known("VARCHAR")),
            ColumnReport("hot", table, Known(100), Known(date(2020, 1, 1)), Known("VARCHAR")),
        ]

    def get_recency_checkpoint_columns(self, table, min_age_days):
        return RecencyCheckpoint(
            columns=Known({"cold": Known(ColumnAge(True))}),
            checkpoint_as_of=Known(date(2020, 1, 1)),
            max_as_of=Known(date(2020, 6, 1)),
        )

    def get_relation_name(self, table):
        return Unknown("no relation recorded for the table")

    def get_downstream_consumers(self, table, column):
        return Known([])

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_schema_warnings(self):
        return {}


@pytest.fixture
def slots_adapter(monkeypatch):
    _SlotsAdapter.close_calls = 0
    _SlotsAdapter.instances = []
    monkeypatch.setitem(ADAPTER_REGISTRY, "slotsfake", _SlotsAdapter)
    yield


def test_scan_with_slots_adapter_closes_exactly_once(tmp_path: Path, cli_runner, slots_adapter):
    """Scan completes, and scan-end close plus backstop drain close once."""
    config = tmp_path / "dataprune.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "slotsfake"},
                "tables": [{"name": "t1"}],
                # One of two columns prunable: never halt this scan.
                "circuit_breaker": {"max_prune_fraction": 1.0},
            }
        )
    )
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(config),
            "--no-notify",
            "--store",
            str(tmp_path / "rec.db"),
        ],
    )
    assert result.exit_code == 0, result.stderr
    assert len(_SlotsAdapter.instances) == 1
    instance = _SlotsAdapter.instances[0]
    with pytest.raises(TypeError):
        weakref.ref(instance)
    assert _SlotsAdapter.close_calls == 1
    # The exit backstop drains through the same path: still once.
    drain_failed_closes(instance)
    assert _SlotsAdapter.close_calls == 1

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A scan of a table with a whitespace-only column name still notifies."""

from __future__ import annotations

from datetime import date

import yaml
from outcomes import assert_ok
from toy_adapter import ToyAdapter

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import (
    ColumnReport,
    Known,
    SchemaColumn,
    known_or_unknown,
)
from dataprune.cli.app import cli


class _BlankColumnAdapter(ToyAdapter):
    """Toy adapter whose table has one whitespace-only column name."""

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=" ", kind=Known("native"))]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=" ",
                table=table,
                query_count=known_or_unknown(0, "usage not reported for this column"),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("VARCHAR"),
            )
        ]


def test_scan_with_whitespace_only_column_name_sends(tmp_path, monkeypatch, cli_runner):
    """The notify contract allows the whitespace-only name: exit 0, no refusal."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "blanktoy", _BlankColumnAdapter)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "blanktoy"},
                "tables": [{"name": "toy_table"}],
                "circuit_breaker": {"max_prune_fraction": 1.0},
            }
        ),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--config", str(config_path)])
    assert_ok(result)
    assert "breaks the notifier contract" not in result.stderr

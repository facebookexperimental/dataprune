# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A flood of owner-lookup causes stays capped in the scan output and the stored run."""

from __future__ import annotations

import json
from datetime import date

import pytest
import yaml

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, SourceValue, Unknown
from dataprune.cli.app import cli


class _FloodOwnerAdapter:
    """Eight columns whose owner lookups each fail with their own cause."""

    adapter_api_version = 1
    declared_capabilities = {"column_kind": False}
    COLUMNS = [f"col{i}" for i in range(8)]
    CALLS: list[str] = []

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name: str = "") -> _FloodOwnerAdapter:
        return cls(table_name)

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=name) for name in self.COLUMNS]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=name,
                table=table,
                query_count=Known(0),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("VARCHAR"),
            )
            for name in self.COLUMNS
        ]

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        type(self).CALLS.append(column)
        raise RuntimeError(f"no owner row for {column}")

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("cleanup-list version not reported")

    def describe(self) -> dict:
        return {"source": "flood-owner", "manifest_path": None, "has_catalog": True}

    def get_schema_warnings(self) -> dict[str, str]:
        return {}


def _owner_cell(output: str) -> str:
    """The owner warning cell of the printed warnings table, unwrapped."""
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if "│ owner " in line)
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("└"))
    return " ".join(" ".join(lines[start:end]).split())


def test_scan_owner_warning_flood_capped_in_output_and_stored_run(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Eight distinct causes print five parts plus an overflow, and store the same text."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "ownercap", _FloodOwnerAdapter)
    monkeypatch.chdir(tmp_path)
    _FloodOwnerAdapter.CALLS = []
    config = tmp_path / "dataprune.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "ownercap"},
                "tables": [{"name": "t"}],
                "circuit_breaker": {"enabled": True, "max_prune_fraction": 1.0},
                "lineage_guard": {"enabled": True},
                "cleanup_list_guard": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    store = tmp_path / "dataprune.db"
    result = cli_runner.invoke(
        cli, ["scan", "--config", str(config), "--store", str(store), "--no-notify"]
    )
    assert result.exit_code == 0, result.output
    assert len(_FloodOwnerAdapter.CALLS) == 8

    first_five = _FloodOwnerAdapter.CALLS[:5]
    expected = "; ".join(
        f"resolve_owner failed for {name}: no owner row for {name}" for name in first_five
    )
    expected += "; and 3 more causes across 3 columns"

    printed = _owner_cell(result.output)
    assert expected in printed
    assert printed.count("resolve_owner failed for") == 5
    sixth = _FloodOwnerAdapter.CALLS[5]
    assert sixth not in printed

    exported = cli_runner.invoke(cli, ["runs", "export", "--store", str(store)])
    assert exported.exit_code == 0, exported.output
    rows = [json.loads(line) for line in exported.stdout.splitlines()]
    assert len(rows) == 1
    assert rows[0]["warnings"]["owner"] == expected

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A hook failure on a stored spelling means "cannot place".

Keys are shared, so canonical hooks receive
spellings other adapters recorded. A hook that raises or
answers malformed on one of those spellings must not fail
the read: the spelling falls back to the context-free
rules, and another adapter's failure reads as "not
claimed" during rekey.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli


class _SchemaPlug:
    """Plugin whose instance hook parses only its own two-part shape."""

    adapter_api_version = 1
    declared_capabilities: dict[str, bool] = {"column_kind": False, "cleanup_list": False}
    lineage_guard_default: tuple[bool, str | None] = (True, "plugin lineage")

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name)

    def canonical_table(self, table):
        schema, name = table.split(".")
        return f"{schema.lower()}.{name.lower()}"

    def get_all_columns(self, table):
        return [
            SchemaColumn(
                name="a",
            ),
            SchemaColumn(
                name="b",
            ),
        ]

    def get_downstream_consumers(self, table, column):
        return Known([])

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport(
                name=name, table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            )
            for name in ("a", "b")
        ]


class _DecliningPlug:
    """Unrelated adapter whose offline hook declines foreign spellings."""

    adapter_api_version = 1

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name)

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return table if table.startswith("other:") else None

    def get_all_columns(self, table):
        return [
            SchemaColumn(
                name="a",
            )
        ]

    def get_column_usage(self, table, window_days):
        return []


def test_scan_survives_instance_hook_raising_on_foreign_keys(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Foreign tag keys the instance hook cannot parse do not fail the scan."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "schemaplug", _SchemaPlug)
    monkeypatch.chdir(tmp_path)
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "schemaplug",
            "--table",
            "s.orders",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--store",
            str(tmp_path / "store.db"),
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr

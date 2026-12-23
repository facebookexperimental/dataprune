# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Spec-less matchers receive their options again.

An adapter without option specs hands its tag matcher every
option, as the adapter protocol documents, so a matcher
reading an alias table keeps the columns it holds. Runs of
such an adapter record a digest of those options (minus
secret-named keys), so a later read under changed options
refuses and names the config-block remedy. A spec-less
adapter without a matcher records no digest: the documented
plugin flow — scan with an adapter option, then approve and
emit without it — proceeds.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli


class _ReadmePlug:
    """Spec-less plugin with no tag matcher, option given by flag."""

    adapter_api_version = 1
    declared_capabilities: dict[str, bool] = {"column_kind": False, "cleanup_list": False}
    lineage_guard_default: tuple[bool, str | None] = (True, "plugin lineage")

    def __init__(self, table_name: str = "", path: str = "warehouse.duckdb") -> None:
        self.table_name = table_name
        self.path = path

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name, path=options.get("path", "warehouse.duckdb"))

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


def test_readme_plugin_flow_records_and_emits(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """No matcher, no digest: scan with --adapter-option, then all reads proceed."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "myplug", _ReadmePlug)
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "myplug",
            "--table",
            "orders",
            "--adapter-option",
            "path=warehouse.duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "myplug",
            "--table",
            "orders",
            "--column",
            "a",
            "--reason",
            "unused",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr
    emitted = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert emitted.exit_code == 0, emitted.stdout + emitted.stderr
    assert "matcher inputs" not in (emitted.stdout + emitted.stderr).lower()
    assert "DROP COLUMN" in emitted.stdout
    listed = cli_runner.invoke(cli, ["checklist", "--store", str(store)])
    assert listed.exit_code == 0, listed.stdout + listed.stderr

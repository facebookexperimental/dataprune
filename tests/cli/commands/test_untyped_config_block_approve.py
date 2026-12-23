# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approve applies an untyped config block for the store's adapter.

A config block without ``type:`` applies when ``--adapter``
is given. Approve without ``--adapter`` resolves the
adapter from the store, and that adapter is definite, so
the block applies there too: the matcher inputs the scan
recorded are the ones approve reads, and the decision
records instead of looping through a re-scan.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.options import OptionSpec
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli

TABLE = "analytics.orders"
ALIASES = "legacy_orders=analytics.orders"


def _matcher(options=None, for_removal=False):
    aliases = dict(
        pair.split("=", 1)
        for pair in ((options or {}).get("aliases") or "").split(",")
        if "=" in pair
    )

    def match(stored_table: str, stored_column: str, table: str, column: str) -> bool:
        resolved = aliases.get(stored_table, stored_table)
        return resolved == table and stored_column.lower() == column.lower()

    return match


class _SpeclessPlug:
    """Spec-less plugin whose matcher reads the aliases option."""

    adapter_api_version = 1
    declared_capabilities: dict[str, bool] = {"column_kind": False, "cleanup_list": False}
    lineage_guard_default: tuple[bool, str | None] = (True, "plugin lineage")

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name)

    def get_all_columns(self, table):
        return [
            SchemaColumn(
                name="cold",
            ),
            SchemaColumn(
                name="free",
            ),
        ]

    def get_downstream_consumers(self, table, column):
        return Known([])

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport(
                name=name, table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            )
            for name in ("cold", "free")
        ]

    @classmethod
    def keep_alive_tag_matcher(cls, options=None, for_removal=False):
        return _matcher(options, for_removal)


class _SpecPlug:
    """Plugin declaring the aliases option a matcher input."""

    adapter_api_version = 1
    declared_capabilities: dict[str, bool] = {"column_kind": False, "cleanup_list": False}
    lineage_guard_default: tuple[bool, str | None] = (True, "plugin lineage")
    option_specs = (OptionSpec(key="aliases", offline_key="aliases", matcher_input=True),)

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name)

    def get_all_columns(self, table):
        return [
            SchemaColumn(
                name="cold",
            ),
            SchemaColumn(
                name="free",
            ),
        ]

    def get_downstream_consumers(self, table, column):
        return Known([])

    def get_column_usage(self, table, window_days):
        return [
            ColumnReport(
                name=name, table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            )
            for name in ("cold", "free")
        ]

    @classmethod
    def keep_alive_tag_matcher(cls, options=None, for_removal=False):
        return _matcher(options, for_removal)


def _scan_and_approve(tmp_path: Path, cli_runner, adapter: str) -> None:
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  aliases: {ALIASES}\n", encoding="utf-8")
    store = tmp_path / "store.db"
    common = ["--config", str(cfg), "--store", str(store)]
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            adapter,
            "--table",
            TABLE,
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            *common,
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            "cold",
            "--reason",
            "finance hold",
            *common,
        ],
    )
    assert kept.exit_code == 0, kept.stdout + kept.stderr
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "free",
            "--reason",
            "unused",
            *common,
        ],
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr
    refused = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            "cold",
            "--reason",
            "unused",
            *common,
        ],
    )
    assert refused.exit_code == 1, refused.stdout + refused.stderr
    assert "live keep-alive hold" in refused.stderr


def test_specless_untyped_block_approve_records(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Spec-less: approve with only --config records the free column."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "untypedplug", _SpeclessPlug)
    monkeypatch.chdir(tmp_path)
    _scan_and_approve(tmp_path, cli_runner, "untypedplug")


def test_specd_untyped_block_approve_records(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Spec'd: the declared matcher input resolves from the untyped block."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "untypedspecplug", _SpecPlug)
    monkeypatch.chdir(tmp_path)
    _scan_and_approve(tmp_path, cli_runner, "untypedspecplug")

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`canonical_table` returning None fails closed, never falls back.

A hook that declines to canonicalize (returns None) must not silently
drop through to the class-level helper: the table stays as written and
fails downstream. Only an absent hook falls back to the helper.
"""

from __future__ import annotations

import yaml

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import SchemaColumn
from dataprune.cli.app import cli
from dataprune.cli.commands.scan import _dedupe_scan_tables
from dataprune.core.config import DataPruneConfig, TableConfig


class _NoneCanonical:
    """Adapter whose canonical hook declines every table."""

    def canonical_table(self, table: str) -> None:
        return None


class _NoCanonical:
    """Adapter with no canonical hook."""


def test_dedupe_keeps_table_when_canonical_returns_none(monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_CATALOG", "cat")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "sch")
    cfg = DataPruneConfig(
        tables=[TableConfig(name="MyTable")],
        adapter={"type": "databricks"},
    )
    cfg = _dedupe_scan_tables(cfg, _NoneCanonical(), "databricks", [TableConfig(name="MyTable")])
    assert [t.name for t in cfg.tables] == ["MyTable"]


def test_dedupe_falls_back_to_helper_when_hook_absent(monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_CATALOG", "cat")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "sch")
    cfg = DataPruneConfig(
        tables=[TableConfig(name="MyTable")],
        adapter={"type": "databricks"},
    )
    cfg = _dedupe_scan_tables(cfg, _NoCanonical(), "databricks", [TableConfig(name="MyTable")])
    assert [t.name for t in cfg.tables] == ["cat.sch.mytable"]


class _NoneCanonicalService:
    """Adapter whose canonical hook declines; `None` tables raise."""

    adapter_api_version = 1
    declared_capabilities = {"column_kind": False}

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    def canonical_table(self, table: str) -> None:
        return None

    def get_all_columns(self, table):
        if table is None:
            raise TypeError("table is None")
        return [SchemaColumn(name="A")]

    def get_column_usage(self, table, window_days):
        return []


class _EmptyCanonical:
    """Adapter whose canonical hook answers the empty string."""

    def canonical_table(self, table: str) -> str:
        return ""


def test_dedupe_keeps_both_tables_when_canonical_returns_empty(monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_CATALOG", "cat")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "sch")
    cfg = DataPruneConfig(
        tables=[TableConfig(name="T1"), TableConfig(name="T2")],
        adapter={"type": "databricks"},
    )
    cfg = _dedupe_scan_tables(
        cfg,
        _EmptyCanonical(),
        "databricks",
        [TableConfig(name="T1"), TableConfig(name="T2")],
    )
    assert [t.name for t in cfg.tables] == ["T1", "T2"]


class _EmptyCanonicalService:
    """Adapter whose canonical hook answers the empty string; both tables fail."""

    adapter_api_version = 1
    declared_capabilities = {"column_kind": False}

    def __init__(self, table_name: str = "") -> None:
        self.table_name = table_name

    def canonical_table(self, table: str) -> str:
        return ""

    def get_all_columns(self, table):
        return [SchemaColumn(name="A")]

    def get_column_usage(self, table, window_days):
        return []


def test_service_scan_fails_both_tables_when_canonical_returns_empty(
    tmp_path, monkeypatch, cli_runner
) -> None:
    monkeypatch.setitem(ADAPTER_REGISTRY, "emptycanon", _EmptyCanonicalService)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump(
            {"adapter": {"type": "emptycanon"}, "tables": [{"name": "T1"}, {"name": "T2"}]}
        ),
        encoding="utf-8",
    )
    store = tmp_path / "store.db"
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(config_path),
            "--store",
            str(store),
        ],
    )
    # Both tables fail cleanly instead of merging into one run under ''.
    assert result.exit_code == 1
    assert "dropping duplicate" not in result.stdout
    assert "Traceback" not in result.stdout
    from store_harness import SqliteStore

    with SqliteStore(store, read_only=True) as db:
        assert db.get("emptycanon", "", "A") is None


def test_service_scan_fails_table_when_canonical_returns_none(
    tmp_path, monkeypatch, cli_runner
) -> None:
    monkeypatch.setitem(ADAPTER_REGISTRY, "closing", _NoneCanonicalService)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        yaml.safe_dump({"adapter": {"type": "closing"}, "tables": [{"name": "T1"}]}),
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify", "--config", str(config_path)])
    # The table fails instead of being silently canonicalized by the helper,
    # cleanly: no traceback from the spelling set or the failure reporter.
    assert result.exit_code == 1
    assert "Traceback" not in result.stdout
    assert "declined" in result.stderr.lower()

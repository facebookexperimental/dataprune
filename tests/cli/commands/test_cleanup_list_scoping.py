# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list entry scoping: qualified entries match one table.

A `cleanup_list_guard.columns` entry is a bare column name or
`<table>.<column>`. In a config listing more than one table every
entry must name its table, so a bare name can never silently
exclude a column from every scanned table; single-table configs
keep bare names.
"""

from __future__ import annotations

import yaml
from guard_contexts import make_guard_context
from helpers import make_column
from store_harness import SqliteStore
from toy_adapter import ToyAdapter

from dataprune.cli import app as cli_mod
from dataprune.cli.app import cli
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig


def _write_config(tmp_path, tables, columns):
    path = tmp_path / "dataprune.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "toy"},
                "tables": [{"name": name} for name in tables],
                "cleanup_list_guard": {"enabled": True, "columns": columns},
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    return str(path)


def _refusal_line(entry, tables):
    return (
        f"cleanup_list_guard.columns entry '{entry}' must name its table "
        "when the config lists more than one table: "
        "write it as <table>.<column> with a table from tables: "
        f"({', '.join(tables)})"
    )


def test_bare_entry_in_multi_table_config_refused(tmp_path, cli_runner, monkeypatch):
    """A bare entry with two listed tables refuses scan and config show."""
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "toy", ToyAdapter)
    config_path = _write_config(tmp_path, ["orders", "customers"], ["old_unused"])
    expected = _refusal_line("old_unused", ["orders", "customers"])
    for args in (
        ["scan", "--config", config_path, "--no-notify"],
        ["config", "show", "--config", config_path],
    ):
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 2, result.output
        assert expected in result.stderr, result.output
        assert result.stderr.count("must name its table") == 1, result.output
        assert "Traceback" not in result.stdout
        assert "Traceback" not in result.stderr


def test_entry_naming_unlisted_table_refused(tmp_path, cli_runner, monkeypatch):
    """A typo'd table qualifier refuses instead of silently matching nothing."""
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "toy", ToyAdapter)
    config_path = _write_config(tmp_path, ["orders", "customers"], ["ordrs.old_unused"])
    expected = _refusal_line("ordrs.old_unused", ["orders", "customers"])
    result = cli_runner.invoke(cli, ["scan", "--config", config_path, "--no-notify"])
    assert result.exit_code == 2, result.output
    assert expected in result.stderr, result.output
    assert result.stderr.count("must name its table") == 1, result.output
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


def test_single_table_config_keeps_bare_names(tmp_path, cli_runner, monkeypatch):
    """A bare entry in a single-table config still schedules the column."""
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "toy", ToyAdapter)
    config_path = _write_config(tmp_path, ["orders"], ["old_unused"])
    result = cli_runner.invoke(cli, ["scan", "--config", config_path, "--no-notify"])
    assert result.exit_code == 0, result.output
    assert "scheduled=1" in result.stdout, result.output
    assert "old_unused" in result.stdout.split("Already Scheduled")[1], result.output


def test_qualified_entry_schedules_only_its_table(tmp_path, cli_runner, monkeypatch):
    """`orders.old_unused` schedules orders' column; customers' is proposed."""
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "toy", ToyAdapter)
    config_path = _write_config(tmp_path, ["orders", "customers"], ["orders.old_unused"])
    store_path = tmp_path / "rec.db"
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", config_path, "--no-notify", "--store", str(store_path)],
    )
    assert result.exit_code == 0, result.output
    orders_section = result.stdout.split("Table: orders")[1].split("Table: customers")[0]
    customers_section = result.stdout.split("Table: customers")[1]
    assert "scheduled=1" in orders_section, result.output
    assert "scheduled=0" in customers_section, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        assert store.get("toy", "customers", "old_unused") is not None
        assert store.get("toy", "orders", "old_unused") is None
    finally:
        store.close()


def test_table_flag_keeps_qualified_entry_applying(tmp_path, cli_runner, monkeypatch):
    """`scan --table orders` still applies the orders entry from a multi-table config."""
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "toy", ToyAdapter)
    config_path = _write_config(
        tmp_path,
        ["orders", "customers"],
        ["orders.old_unused", "customers.old_unused"],
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", config_path, "--no-notify", "--table", "orders"],
    )
    assert result.exit_code == 0, result.output
    assert "Table: customers" not in result.stdout, result.output
    assert "scheduled=1" in result.stdout, result.output
    assert "old_unused" in result.stdout.split("Already Scheduled")[1], result.output


class _CanonicalToyAdapter(ToyAdapter):
    """Toy adapter that canonicalizes `orders` to `canon.orders`."""

    def canonical_table(self, table: str) -> str:
        folded = table.strip().casefold()
        if folded.startswith("canon."):
            return folded
        return f"canon.{folded}"


def test_qualified_entry_with_configured_spelling_matches_canonical_table(
    tmp_path, cli_runner, monkeypatch
):
    """An entry written with the listed spelling matches the canonical table."""
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "canontoy", _CanonicalToyAdapter)
    path = tmp_path / "dataprune.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "canontoy"},
                "tables": [{"name": "Orders"}],
                "cleanup_list_guard": {"enabled": True, "columns": ["orders.old_unused"]},
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    result = cli_runner.invoke(cli, ["scan", "--config", str(path), "--no-notify"])
    assert result.exit_code == 0, result.output
    assert "canon.orders" in result.stdout, result.output
    assert "scheduled=1" in result.stdout, result.output
    assert "old_unused" in result.stdout.split("Already Scheduled")[1], result.output


def _guard_config(*columns: str) -> CleanupListGuardConfig:
    return CleanupListGuardConfig(enabled=True, columns=list(columns))


def test_manual_match_bare_name():
    """A bare entry matches its column on any table."""
    col = make_column("old_unused", table="orders", age_days=100)
    result = CleanupListGuard().run(
        [col], _guard_config("old_unused"), context=make_guard_context()
    )
    assert [c.name for c in result.failed] == ["old_unused"]
    assert "orders\x00old_unused" in result.metadata["already_cleaned_source"]


def test_manual_match_qualified_canonical_name():
    """A `table.column` entry matches its column on that table only."""
    mine = make_column("old_unused", table="orders", age_days=100)
    other = make_column("old_unused", table="customers", age_days=100)
    result = CleanupListGuard().run(
        [mine, other],
        _guard_config("orders.old_unused"),
        context=make_guard_context(),
    )
    assert [c.name for c in result.failed] == ["old_unused"]
    assert result.failed[0].table == "orders"
    assert "orders\x00old_unused" in result.metadata["already_cleaned_source"]
    assert "customers\x00old_unused" not in result.metadata["already_cleaned_source"]


def test_manual_match_configured_spelling():
    """An entry with a configured spelling matches the canonical table."""
    col = make_column("old_unused", table="canon.orders", age_days=100)
    result = CleanupListGuard().run(
        [col],
        _guard_config("orders.old_unused"),
        context=make_guard_context(table_spellings=frozenset({"orders"})),
    )
    assert [c.name for c in result.failed] == ["old_unused"]
    assert "canon.orders\x00old_unused" in result.metadata["already_cleaned_source"]


def test_manual_match_case_insensitive():
    """Qualified matching folds case on both the table and the column."""
    col = make_column("old_unused", table="orders", age_days=100)
    result = CleanupListGuard().run(
        [col], _guard_config("Orders.Old_Unused"), context=make_guard_context()
    )
    assert [c.name for c in result.failed] == ["old_unused"]


def test_manual_match_strips_whitespace():
    """Qualified matching strips a padded entry."""
    col = make_column("old_unused", table="orders", age_days=100)
    result = CleanupListGuard().run(
        [col], _guard_config("  orders.old_unused  "), context=make_guard_context()
    )
    assert [c.name for c in result.failed] == ["old_unused"]


class _CoveringList:
    """Cleanup-list provider covering only the configured tables."""

    def __init__(self, covered: set[str]) -> None:
        self._covered = covered

    def is_on_cleanup_list(self, table: str, column: str) -> bool:
        return False

    def get_cleanup_list_version(self, table: str, column: str) -> str | None:
        return None

    def covers_table(self, table: str) -> bool:
        return table in self._covered

    def coverage_warning(self, table: str) -> str | None:
        return None


def test_manual_match_qualified_on_uncovered_table():
    """A qualified entry blocks its column in the all-uncovered branch too."""
    col = make_column("old_unused", table="orders", age_days=100)
    result = CleanupListGuard().run(
        [col],
        _guard_config("orders.old_unused"),
        context=make_guard_context(cleanup_list_provider=_CoveringList(set())),
    )
    assert [c.name for c in result.failed] == ["old_unused"]
    assert result.metadata["applicable"] is False
    assert result.metadata.get("already_cleaned_source") == {}


def test_manual_match_qualified_on_partially_covered_tables():
    """A qualified entry matches on an uncovered table of a mixed run."""
    covered = make_column("old_unused", table="orders", age_days=100)
    uncovered = make_column("old_unused", table="customers", age_days=100)
    result = CleanupListGuard().run(
        [covered, uncovered],
        _guard_config("customers.old_unused"),
        context=make_guard_context(cleanup_list_provider=_CoveringList({"orders"})),
    )
    assert [c.name for c in result.failed] == ["old_unused"]
    assert result.failed[0].table == "customers"


def test_multi_table_canonical_scan_keeps_listed_cleanup_spellings(
    tmp_path, cli_runner, monkeypatch
):
    """Listed spellings schedule their canonical tables in a stored scan."""
    monkeypatch.setitem(cli_mod.ADAPTER_REGISTRY, "canontoy", _CanonicalToyAdapter)
    path = tmp_path / "dataprune.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "canontoy"},
                "tables": [{"name": "Orders"}, {"name": "Customers"}],
                "cleanup_list_guard": {
                    "enabled": True,
                    "columns": ["orders.old_unused"],
                },
                "circuit_breaker": {"max_prune_fraction": 1.0},
            },
        ),
    )
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", str(path), "--no-notify", "--store", str(tmp_path / "rec.db")],
    )
    assert result.exit_code == 0, result.output
    orders = result.stdout.split("Table: canon.orders")[1].split("Table: canon.customers")[0]
    customers = result.stdout.split("Table: canon.customers")[1]
    assert "scheduled=1" in orders, result.output
    assert "scheduled=0" in customers, result.output

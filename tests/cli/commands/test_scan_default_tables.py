# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan targets: none guessed, defaults only from the adapter hook.

A scan with no table named anywhere refuses unless the adapter
declares `default_tables`; the DuckDB demo declares its generated
table, so the demo keeps working with no --table.
"""

from __future__ import annotations

import pytest
from helpers import TESTS_DIR, deny_notify, fixture_path

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig, TableConfig


def test_resolved_tables_empty_without_table() -> None:
    assert DataPruneConfig().resolved_tables() == []
    assert DataPruneConfig(table="t").resolved_tables() == ["t"]
    config = DataPruneConfig(tables=[])
    assert config.resolved_tables() == []


def test_resolved_tables_prefers_tables_list() -> None:
    config = DataPruneConfig(table="t", tables=[TableConfig(name="a"), TableConfig(name="b")])
    assert config.resolved_tables() == ["a", "b"]


class _BadDefaultTables:
    adapter_api_version = 1
    default_tables = "synthetic_wide_table"


class _BlankDefaultTables:
    adapter_api_version = 1
    default_tables = ("",)


class _EmptyDefaultTables:
    adapter_api_version = 1
    default_tables = ()


def test_default_tables_hook_validation() -> None:
    assert DuckDBAdapter.default_tables == ("synthetic_wide_table",)
    validate_adapter_hooks("duckdb", DuckDBAdapter)
    validate_adapter_hooks("empty", _EmptyDefaultTables)
    with pytest.raises(AdapterContractError, match="default_tables"):
        validate_adapter_hooks("bad", _BadDefaultTables)
    with pytest.raises(AdapterContractError, match="default_tables"):
        validate_adapter_hooks("blank", _BlankDefaultTables)


def test_scan_duckdb_without_table_uses_default(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    result = cli_runner.invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "1.0"],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "synthetic_wide_table" in result.stdout


def test_scan_dbt_without_table_refuses(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--adapter-option",
            "manifest=tests/fixtures/dbt_manifest.json",
            "--no-notify",
        ],
    )
    assert result.exit_code == 2
    assert "name a table with --table or tables:" in result.stderr


def test_scan_explicit_table(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = TESTS_DIR.parent / "examples" / "dbt.yml"
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--config",
            str(cfg),
            "--table",
            "model.jaffle_shop.orders",
            "--adapter-option",
            f"manifest={fixture_path('dbt_manifest.json')}",
            "--no-notify",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr


def test_no_demo_default_leaks_into_other_adapters() -> None:
    for name in ADAPTER_REGISTRY:
        if name == "duckdb":
            continue
        cls = ADAPTER_REGISTRY[name]
        assert getattr(cls, "default_tables", None) in (None, ())


class _ConstructibleAdapter:
    """Minimal constructible adapter for the table-resolution tests."""

    adapter_api_version = 1
    option_specs = ()

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls()


def test_scan_usage_error_escapes_adapter_name(tmp_path, monkeypatch, cli_runner) -> None:
    key = "ev\x1b]0;pwned\x07il"
    monkeypatch.setitem(ADAPTER_REGISTRY, key, _ConstructibleAdapter)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["scan", "--adapter", key, "--no-notify"])
    assert result.exit_code == 2
    assert "\x1b" not in result.stderr
    assert "\x07" not in result.stderr
    assert "\\u001b" in result.stderr
    assert "\\u0007" in result.stderr


def test_scan_call_site_check_refuses_malformed_default_tables(
    tmp_path, monkeypatch, cli_runner
) -> None:
    class _BadDefaultTables(_ConstructibleAdapter):
        default_tables = ["t"]

    monkeypatch.setitem(ADAPTER_REGISTRY, "baddefault", _BadDefaultTables)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["scan", "--adapter", "baddefault", "--no-notify"])
    assert result.exit_code == 1
    assert "Failed to instantiate adapter" in result.stderr
    assert "default_tables" in result.stderr


def test_run_scan_refuses_no_tables() -> None:
    from dataprune.core.config import DataPruneConfig
    from dataprune.services.scan import ScanDependencies, ScanRequest, run_scan

    request = ScanRequest(
        column_filter=None,
        no_notify=True,
        output=None,
        read_only=True,
        show_notify_note=False,
        candidate_commit=None,
        card_budget=None,
        cfg=DataPruneConfig(),
        options={},
        adapter_name="duckdb",
        run_id=None,
        is_synthetic=True,
    )
    deps = ScanDependencies(
        pipeline=None,
        services=None,
        keep_alive_provider=None,
        adapter_instance=None,
        notify=lambda result, due: None,
    )
    with pytest.raises(ValueError, match="requires at least one table"):
        run_scan(request, deps, None)

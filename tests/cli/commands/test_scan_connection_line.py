# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan names its connection: one line after the title.

Covers the golden lines per adapter, the derived entries (Snowflake's
default authenticator, Databricks' inferred auth), the options the
active mode ignores, a scan printing the line with no secret anywhere,
adapters without the hook printing no line, a profile name holding
Rich markup printing literally, and a malformed report printing one
warning and no line.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import adapter_describe_connection
from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.databricks import DatabricksAdapter
from dataprune.adapters.options import (
    ConnectionProfile,
    ConnectionReport,
    ReportEntry,
    render_connection_line,
    resolve_options,
)
from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.cli.app import cli

SECRET = "s3cr3t-value"

SNOWFLAKE_PROFILE = {
    "account": "PROF_ACCT",
    "user": "prof_user",
    "password": SECRET,
    "authenticator": "externalbrowser",
    "role": "PROF_ROLE",
    "warehouse": "PROF_WH",
    "database": "PROF_DB",
    "schema": "PROF_SCH",
}


def _snowflake_reader(name: str) -> ConnectionProfile:
    if name != "prod":
        raise ValueError(f"No Snowflake connection profile {name!r}")
    return ConnectionProfile(name, "~/.snowflake/connections.toml", SNOWFLAKE_PROFILE)


@pytest.fixture
def _snowflake_env(monkeypatch):
    for var in (
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_USER",
        "SNOWFLAKE_PASSWORD",
        "SNOWFLAKE_AUTHENTICATOR",
        "SNOWFLAKE_WAREHOUSE",
        "SNOWFLAKE_ROLE",
        "SNOWFLAKE_DATABASE",
        "SNOWFLAKE_SCHEMA",
        "SNOWFLAKE_OAUTH_REDIRECT_URI",
        "SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT",
        "SNOWFLAKE_LOGIN_TIMEOUT",
        "SNOWFLAKE_NETWORK_TIMEOUT",
        "SNOWFLAKE_STATEMENT_TIMEOUT",
        "SNOWFLAKE_MAX_CONCURRENCY",
        "SNOWFLAKE_DEFAULT_CONNECTION_NAME",
        "SNOWFLAKE_CONNECTIONS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        SnowflakeAdapter,
        "read_connection_profile",
        classmethod(lambda cls, name: _snowflake_reader(name)),
    )
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    yield


@pytest.fixture
def _databricks_env(monkeypatch):
    for var in (
        "DATABRICKS_SERVER_HOSTNAME",
        "DATABRICKS_HTTP_PATH",
        "DATABRICKS_AUTH_TYPE",
        "DATABRICKS_TOKEN",
        "DATABRICKS_CLIENT_ID",
        "DATABRICKS_CLIENT_SECRET",
        "DATABRICKS_OAUTH_SCOPES",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
        "DATABRICKS_CONFIG_PROFILE",
        "DATABRICKS_CONFIG_FILE",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


def test_snowflake_golden_line(_snowflake_env, monkeypatch) -> None:
    monkeypatch.setenv("SNOWFLAKE_WAREHOUSE", "ENV_WH")
    resolved = resolve_options(
        SnowflakeAdapter.option_specs,
        adapter="Snowflake",
        flags={"schema": "FLAG_SCH"},
        config={"connection": "prod", "database": "CFG_DB"},
        environ={"SNOWFLAKE_WAREHOUSE": "ENV_WH"},
        read_profile=_snowflake_reader,
        config_label="dataprune.yml",
    )
    adapter = SnowflakeAdapter.from_options(resolved, table_name="t")
    line = render_connection_line(adapter.describe_connection())
    # Entries follow spec order (warehouse before role).
    assert line == (
        "Connection: Snowflake via profile prod (~/.snowflake/connections.toml, named by dataprune.yml)"
        " — account=profile user=profile authenticator=externalbrowser(profile)"
        " warehouse=SNOWFLAKE_WAREHOUSE role=profile database=dataprune.yml schema=--adapter-option"
    )
    assert SECRET not in line


def test_snowflake_default_authenticator(_snowflake_env) -> None:
    profile = {k: v for k, v in SNOWFLAKE_PROFILE.items() if k != "authenticator"}

    def reader(name: str) -> ConnectionProfile:
        return ConnectionProfile(name, "~/.snowflake/connections.toml", profile)

    resolved = resolve_options(
        SnowflakeAdapter.option_specs,
        adapter="Snowflake",
        flags={},
        config={"connection": "prod"},
        environ={},
        read_profile=reader,
        config_label="dataprune.yml",
    )
    adapter = SnowflakeAdapter.from_options(resolved, table_name="t")
    line = render_connection_line(adapter.describe_connection())
    assert "authenticator=password(default)" in line
    # Password mode uses the password: the entry names its origin, never the value.
    assert "password=" in line
    assert SECRET not in line


def test_snowflake_oauth_mode_keeps_oauth_options(_snowflake_env) -> None:
    profile = {
        **SNOWFLAKE_PROFILE,
        "authenticator": "oauth_authorization_code",
        "oauth_redirect_uri": "http://127.0.0.1:9999",
        "external_browser_timeout": "60",
    }

    def reader(name: str) -> ConnectionProfile:
        return ConnectionProfile(name, "~/.snowflake/connections.toml", profile)

    resolved = resolve_options(
        SnowflakeAdapter.option_specs,
        adapter="Snowflake",
        flags={},
        config={"connection": "prod"},
        environ={},
        read_profile=reader,
        config_label="dataprune.yml",
    )
    adapter = SnowflakeAdapter.from_options(resolved, table_name="t")
    line = render_connection_line(adapter.describe_connection())
    assert "oauth_redirect_uri=profile" in line
    assert "external_browser_timeout=profile" in line
    assert "password=" not in line


def test_databricks_golden_line(_databricks_env, monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", "example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", "/sql/1.0/warehouses/abc123")
    monkeypatch.setenv("DATABRICKS_TOKEN", SECRET)
    adapter = DatabricksAdapter.from_options({}, table_name="t")
    line = render_connection_line(adapter.describe_connection())
    assert line == (
        "Connection: Databricks, no profile — server_hostname=DATABRICKS_SERVER_HOSTNAME"
        " http_path=DATABRICKS_HTTP_PATH auth=pat(inferred) token=DATABRICKS_TOKEN"
    )
    assert SECRET not in line


def test_databricks_m2m_drops_token(_databricks_env, monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", "example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", "/sql/1.0/warehouses/abc123")
    monkeypatch.setenv("DATABRICKS_AUTH_TYPE", "oauth-m2m")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", SECRET)
    monkeypatch.setenv("DATABRICKS_TOKEN", "unused-token")
    adapter = DatabricksAdapter.from_options({}, table_name="t")
    line = render_connection_line(adapter.describe_connection())
    assert "auth=oauth-m2m(DATABRICKS_AUTH_TYPE)" in line
    assert "client_id=DATABRICKS_CLIENT_ID" in line
    assert "client_secret=DATABRICKS_CLIENT_SECRET" in line
    assert "token=" not in line
    assert SECRET not in line
    assert "unused-token" not in line


def test_no_resolved_options_means_no_report() -> None:
    assert SnowflakeAdapter(table_name="t").describe_connection() is None
    assert DatabricksAdapter(table_name="t").describe_connection() is None


def test_render_variants() -> None:
    report = ConnectionReport(display_name="Demo")
    assert render_connection_line(report) == "Connection: Demo, no profile"
    report = ConnectionReport(
        display_name="Demo",
        profile_name="prod",
        profile_location="~/.x",
        profile_named_by="EV",
        entries=(ReportEntry("warehouse", "profile"),),
    )
    assert render_connection_line(report) == (
        "Connection: Demo via profile prod (~/.x, named by EV) — warehouse=profile"
    )


def test_accessor_defaults_and_malformed() -> None:
    assert adapter_describe_connection(object()) is None

    class _Bad:
        def describe_connection(self):
            return "not a report"

    with pytest.raises(AdapterContractError, match="expected ConnectionReport"):
        adapter_describe_connection(_Bad())


def test_describe_connection_must_be_an_instance_method() -> None:
    class _BadHook:
        @classmethod
        def describe_connection(cls):
            return None

    with pytest.raises(AdapterContractError, match="must be a plain instance method"):
        validate_adapter_hooks("bad", _BadHook)


def test_cli_scan_prints_connection_line_and_no_secret(
    tmp_path: Path, monkeypatch, _snowflake_env, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: snowflake\n  connection: prod\ntable: DB.SCH.T\ncircuit_breaker:\n  max_prune_fraction: 1.0\n",
        encoding="utf-8",
    )

    def connect(**kwargs):
        raise RuntimeError("connection refused")

    driver = SimpleNamespace(connect=connect)
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert "Connection: Snowflake via profile prod" in result.stdout
    assert "account=profile" in result.stdout
    assert SECRET not in result.stdout
    assert SECRET not in result.stderr


def test_markup_profile_name_prints_literally(
    tmp_path: Path, monkeypatch, _snowflake_env, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: snowflake\n  connection: 'prod[bold]'\ntable: DB.SCH.T\ncircuit_breaker:\n  max_prune_fraction: 1.0\n",
        encoding="utf-8",
    )

    def reader(name: str) -> ConnectionProfile:
        return ConnectionProfile(name, "~/.snowflake/connections.toml", SNOWFLAKE_PROFILE)

    monkeypatch.setattr(
        SnowflakeAdapter, "read_connection_profile", classmethod(lambda cls, name: reader(name))
    )

    def connect(**kwargs):
        raise RuntimeError("connection refused")

    driver = SimpleNamespace(connect=connect)
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert "via profile prod[bold]" in result.stdout
    assert "\x1b" not in result.stdout


def test_no_line_without_hook(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: duckdb\ntable: synthetic_wide_table\ncircuit_breaker:\n  max_prune_fraction: 1.0\n",
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert result.exit_code == 0, result.stdout
    assert "Connection:" not in result.stdout


def test_none_report_prints_no_line_and_no_warning(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An adapter declining the report (None) prints no line and no warning."""

    class _NoReportAdapter:
        @classmethod
        def from_options(cls, options, table_name=""):
            return cls()

        def describe_connection(self):
            return None

    monkeypatch.setitem(ADAPTER_REGISTRY, "noreport", _NoReportAdapter)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: noreport\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert "Connection:" not in result.stdout
    assert "could not describe the connection" not in result.stdout


def test_accessor_none_result_is_not_an_error() -> None:
    class _Declines:
        def describe_connection(self):
            return None

    assert adapter_describe_connection(_Declines()) is None


def test_malformed_report_prints_one_warning(tmp_path: Path, monkeypatch, cli_runner) -> None:
    class _BadReportAdapter:
        @classmethod
        def from_options(cls, options, table_name=""):
            return cls()

        def describe_connection(self):
            return "not a report"

    monkeypatch.setitem(ADAPTER_REGISTRY, "badreport", _BadReportAdapter)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: badreport\ntable: t1\n", encoding="utf-8"
    )
    result = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert "Warning: could not describe the connection" in result.stderr
    assert "Connection:" not in result.stdout

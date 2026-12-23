# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Resolution for `dataprune config show`: values with their sources, secrets masked."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, NamedTuple

if sys.version_info >= (3, 12):
    from typing import TypedDict
else:
    # Pydantic requires the typing backport's TypedDict below 3.12;
    # the backport is a pydantic dependency, so it is always present.
    from typing_extensions import TypedDict

import click
import pytest
from outcomes import assert_ok, assert_refused
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    Secret,
    SecretBytes,
    SecretStr,
    field_serializer,
    field_validator,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters._accessors import adapter_option_specs
from dataprune.adapters.options import OptionSpec
from dataprune.cli.app import cli
from dataprune.cli.commands.config_show import (
    ConfigShowError,
    resolve_config_show,
)
from dataprune.core.config import DataPruneConfig
from dataprune.notifiers import discovery as discovery_module
from dataprune.notifiers.builtins import StdoutNotifier
from dataprune.notifiers.protocol import (
    _NOTIFIER_REGISTRY,
    NOTIFIER_API_VERSION,
    NOTIFIER_REGISTRY,
)


class _OptionsAdapter:
    """Fake OptionsConstructible adapter with no option specs."""

    @classmethod
    def from_options(cls, options, table_name=""):
        return None


class _PlainAdapter:
    """Fake adapter that takes no options."""


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DATAPRUNE_STORE",
        "DATAPRUNE_STORE_BUSY_TIMEOUT",
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_USER",
        "SNOWFLAKE_PASSWORD",
        "SNOWFLAKE_DEFAULT_CONNECTION_NAME",
        "SNOWFLAKE_CONNECTIONS",
        "SNOWFLAKE_AUTHENTICATOR",
        "SNOWFLAKE_OAUTH_REDIRECT_URI",
        "SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT",
        "SNOWFLAKE_WAREHOUSE",
        "SNOWFLAKE_ROLE",
        "SNOWFLAKE_DATABASE",
        "SNOWFLAKE_SCHEMA",
        "SNOWFLAKE_LOGIN_TIMEOUT",
        "SNOWFLAKE_NETWORK_TIMEOUT",
        "SNOWFLAKE_STATEMENT_TIMEOUT",
        "SNOWFLAKE_MAX_CONCURRENCY",
        "DATABRICKS_SERVER_HOSTNAME",
        "DATABRICKS_HTTP_PATH",
        "DATABRICKS_TOKEN",
        "DATABRICKS_CLIENT_ID",
        "DATABRICKS_CLIENT_SECRET",
        "DATABRICKS_AUTH_TYPE",
        "DATABRICKS_OAUTH_SCOPES",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
        "DATABRICKS_STATEMENT_TIMEOUT",
        "DATABRICKS_CONNECT_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)


def _resolve(
    cfg, *, monkeypatch, adapter=None, options=None, registry=None, config_source="dataprune.yml"
):
    return resolve_config_show(
        cfg=cfg,
        config_source=config_source,
        adapter=adapter,
        adapter_options=options or {},
        adapter_registry=registry or {"fake": _OptionsAdapter},
        rejected_entry_points={},
    )


def _by_key(show) -> dict:
    return {value.key: value for section in show.sections for value in section.values}


def test_defaults_report_default_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    show = _resolve(DataPruneConfig(), monkeypatch=monkeypatch, adapter="fake", config_source=None)
    assert show.config_source is None
    assert show.adapter == "fake"
    assert [section.name for section in show.sections] == [
        "guards",
        "store",
        "notification",
        "adapter",
    ]
    values = _by_key(show)
    assert values["adapter.type"].value == "fake"
    assert values["adapter.type"].source == "flag"
    assert values["adapter.type"].source_detail == "--adapter"
    assert values["store.path"].value is None
    assert values["store.path"].source == "default"
    assert values["store.busy_timeout_seconds"].value == 30.0
    assert values["store.busy_timeout_seconds"].source == "default"
    assert values["usage_guard.max_queries"].value == 2
    assert values["usage_guard.max_queries"].source == "default"
    assert values["notification.type"].value == "stdout"
    assert values["notification.type"].source == "default"


def test_config_file_values_report_config_source(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    cfg = DataPruneConfig.model_validate(
        {
            "store": {"path": "recs.db"},
            "usage_guard": {"max_queries": 5},
            "notification": {"type": "slack"},
        }
    )
    show = _resolve(cfg, monkeypatch=monkeypatch, adapter="fake")
    values = _by_key(show)
    assert values["store.path"].value == "recs.db"
    assert values["store.path"].source == "config"
    assert values["store.path"].source_detail == "dataprune.yml:store.path"
    assert values["usage_guard.max_queries"].value == 5
    assert values["usage_guard.max_queries"].source == "config"
    assert (
        values["usage_guard.max_queries"].source_detail == "dataprune.yml:usage_guard.max_queries"
    )
    assert values["notification.type"].value == "slack"
    assert values["notification.type"].source == "config"


def test_adapter_type_from_config_file(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "fake"}})
    show = _resolve(cfg, monkeypatch=monkeypatch)
    values = _by_key(show)
    assert values["adapter.type"].value == "fake"
    assert values["adapter.type"].source == "config"
    assert values["adapter.type"].source_detail == "dataprune.yml:adapter.type"


def test_store_env_beats_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("DATAPRUNE_STORE", "env.db")
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "5")
    cfg = DataPruneConfig.model_validate({"store": {"path": "recs.db", "busy_timeout_seconds": 7}})
    show = _resolve(cfg, monkeypatch=monkeypatch, adapter="fake")
    values = _by_key(show)
    assert values["store.path"].value == "env.db"
    assert values["store.path"].source == "env"
    assert values["store.path"].source_detail == "DATAPRUNE_STORE"
    assert values["store.busy_timeout_seconds"].value == 5.0
    assert values["store.busy_timeout_seconds"].source == "env"
    assert values["store.busy_timeout_seconds"].source_detail == "DATAPRUNE_STORE_BUSY_TIMEOUT"


def test_busy_timeout_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    cfg = DataPruneConfig.model_validate({"store": {"busy_timeout_seconds": 7}})
    show = _resolve(cfg, monkeypatch=monkeypatch, adapter="fake")
    values = _by_key(show)
    assert values["store.busy_timeout_seconds"].value == 7.0
    assert values["store.busy_timeout_seconds"].source == "config"
    assert values["store.busy_timeout_seconds"].source_detail == (
        "dataprune.yml:store.busy_timeout_seconds"
    )


@pytest.mark.parametrize("bad", ["abc", "10000", "nan", "inf"])
def test_bad_busy_timeout_env_with_store_refused(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", bad)
    monkeypatch.setenv("DATAPRUNE_STORE", "env.db")
    with pytest.raises(ConfigShowError, match="DATAPRUNE_STORE_BUSY_TIMEOUT"):
        _resolve(DataPruneConfig(), monkeypatch=monkeypatch, adapter="fake")


@pytest.mark.parametrize("bad", ["abc", "10000", "nan", "inf"])
def test_bad_busy_timeout_env_no_store_shows_invalid(
    bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", bad)
    show = _resolve(DataPruneConfig(), monkeypatch=monkeypatch, adapter="fake")
    values = _by_key(show)
    assert values["store.busy_timeout_seconds"].value == (
        f"DATAPRUNE_STORE_BUSY_TIMEOUT must be between 0.1 and 3600.0 seconds, got {bad!r}"
    )
    assert values["store.busy_timeout_seconds"].source == "env"
    assert values["store.busy_timeout_seconds"].source_detail == "DATAPRUNE_STORE_BUSY_TIMEOUT"


def test_adapter_mismatch_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "fake", "warehouse": "WH"}})
    with pytest.raises(click.UsageError, match="never apply to another adapter"):
        _resolve(cfg, monkeypatch=monkeypatch, adapter="other")


def test_unknown_adapter_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    with pytest.raises(ConfigShowError, match="Unknown adapter 'nope'"):
        _resolve(DataPruneConfig(), monkeypatch=monkeypatch, adapter="nope")


def test_options_refused_for_plain_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "plain"}})
    with pytest.raises(click.UsageError, match="does not accept --adapter-option"):
        _resolve(
            cfg,
            monkeypatch=monkeypatch,
            adapter="plain",
            options={"foo": "bar"},
            registry={"plain": _PlainAdapter},
        )
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "plain", "foo": "bar"}})
    with pytest.raises(click.UsageError, match="does not accept adapter options"):
        _resolve(
            cfg,
            monkeypatch=monkeypatch,
            adapter="plain",
            registry={"plain": _PlainAdapter},
        )


def test_no_spec_adapter_merges_config_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "fake", "warehouse": "cfg-wh"}})
    show = _resolve(cfg, monkeypatch=monkeypatch, adapter="fake", options={"role": "flag-role"})
    values = _by_key(show)
    assert values["adapter.warehouse"].value == "****"
    assert values["adapter.warehouse"].secret is True
    assert values["adapter.warehouse"].source == "config"
    assert values["adapter.warehouse"].source_detail == "dataprune.yml:adapter.warehouse"
    assert values["adapter.role"].value == "****"
    assert values["adapter.role"].secret is True
    assert values["adapter.role"].source == "flag"
    assert values["adapter.role"].source_detail == "--adapter-option"


def test_no_spec_adapter_masks_unknown_options(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    cfg = DataPruneConfig.model_validate(
        {"adapter": {"type": "fake", "connection": "myprof", "password": "hunter2"}}
    )
    show = _resolve(cfg, monkeypatch=monkeypatch, adapter="fake")
    values = _by_key(show)
    # Without a spec, every value masks — including ``connection``,
    # which a spec-less adapter may use for a DSN.
    assert values["adapter.connection"].value == "****"
    assert values["adapter.connection"].secret is True
    assert values["adapter.password"].value == "****"
    assert values["adapter.password"].secret is True
    assert "myprof" not in [v.value for v in values.values() if isinstance(v.value, str)]
    assert "hunter2" not in [v.value for v in values.values() if isinstance(v.value, str)]


def test_spec_resolution_sources_and_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("SNOWFLAKE_USER", "env-user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret-pw")
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "snowflake", "warehouse": "cfg-wh"}})
    show = _resolve(
        cfg,
        monkeypatch=monkeypatch,
        adapter="snowflake",
        options={"account": "flag-acct"},
        registry={"snowflake": ADAPTER_REGISTRY["snowflake"]},
    )
    values = _by_key(show)
    # Identifying options print their origin alone, never the value.
    assert values["adapter.account"].value == "****"
    assert values["adapter.account"].secret is True
    assert values["adapter.account"].source == "flag"
    assert values["adapter.account"].source_detail == "--adapter-option"
    assert values["adapter.warehouse"].value == "****"
    assert values["adapter.warehouse"].secret is True
    assert values["adapter.warehouse"].source == "config"
    assert values["adapter.warehouse"].source_detail == "dataprune.yml:adapter.warehouse"
    assert values["adapter.user"].value == "****"
    assert values["adapter.user"].secret is True
    assert values["adapter.user"].source == "env"
    assert values["adapter.user"].source_detail == "SNOWFLAKE_USER"
    password = values["adapter.password"]
    assert password.value == "****"
    assert password.secret is True
    assert password.source == "env"
    assert password.source_detail == "SNOWFLAKE_PASSWORD"
    assert values["adapter.role"].value is None
    assert values["adapter.role"].source == "unset"
    assert "secret-pw" not in [v.value for v in values.values() if isinstance(v.value, str)]


def test_lineage_default_reports_default_source(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    show = _resolve(
        DataPruneConfig(),
        monkeypatch=monkeypatch,
        adapter="databricks",
        registry={"databricks": ADAPTER_REGISTRY["databricks"]},
    )
    values = _by_key(show)
    assert values["lineage_guard.enabled"].value is True
    assert values["lineage_guard.enabled"].source == "default"


# --- CLI tests ---


def _config_file(tmp_path, text: str):
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(text, encoding="utf-8")
    return cfg


def test_cli_text_output(tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "store:\n  path: recs.db\nusage_guard:\n  max_queries: 5\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "Config: dataprune.yml" in result.stdout
    assert "Adapter: duckdb" in result.stdout
    assert "[store]" in result.stdout
    assert "store.path = recs.db (config dataprune.yml:store.path)" in result.stdout
    assert (
        "usage_guard.max_queries = 5 (config dataprune.yml:usage_guard.max_queries)"
        in result.stdout
    )
    assert "store.busy_timeout_seconds = 30.0 (default)" in result.stdout


def test_cli_json_output(tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    import json

    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "store:\n  path: recs.db\n")
    result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["adapter"] == "duckdb"
    assert payload["config_source"] == "dataprune.yml"
    assert [section["name"] for section in payload["sections"]] == [
        "guards",
        "store",
        "notification",
        "adapter",
    ]
    store = next(s for s in payload["sections"] if s["name"] == "store")
    path = next(s for s in store["settings"] if s["key"] == "store.path")
    assert path == {
        "key": "store.path",
        "value": "recs.db",
        "source": "config",
        "source_detail": "dataprune.yml:store.path",
        "secret": False,
    }


def test_cli_secret_never_in_output_text_or_json(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret-pw")
    for fmt in ("text", "json"):
        result = cli_runner.invoke(
            cli, ["config", "show", "--adapter", "snowflake", "--format", fmt]
        )
        assert result.exit_code == 0, result.output
        assert "secret-pw" not in result.stdout
        assert "****" in result.stdout


def test_cli_invalid_config_matches_scan(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    cfg = _config_file(tmp_path, "store:\n  path: 123\n  unknown_key: true\n")
    show = cli_runner.invoke(cli, ["config", "show", "--config", str(cfg)])
    scan = cli_runner.invoke(cli, ["scan", "--config", str(cfg)])
    assert show.exit_code == 2, show.output
    assert scan.exit_code == 2, scan.output
    assert show.stdout == scan.stdout
    assert show.stderr == scan.stderr


def test_cli_unknown_adapter(tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["config", "show", "--adapter", "nope"])
    assert result.exit_code == 1, result.output
    assert "Unknown adapter 'nope'" in result.stderr


def test_cli_no_config_file_reports_defaults(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "Config: built-in defaults" in result.stdout
    assert "store.path = unset (default)" in result.stdout


def test_cli_flag_options(tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "config",
            "show",
            "--adapter",
            "snowflake",
            "--adapter-option",
            "account=flag-acct",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "adapter.type = snowflake (flag --adapter)" in result.stdout
    assert "adapter.account = **** (flag --adapter-option)" in result.stdout
    assert "flag-acct" not in result.stdout


def test_cli_options_refused_for_plain_adapter(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        ["config", "show", "--adapter", "duckdb", "--adapter-option", "foo=bar"],
    )
    assert result.exit_code == 2, result.output
    assert "does not accept --adapter-option" in result.stderr


def test_cli_bad_adapter_option_does_not_echo_value(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["config", "show", "--adapter-option", "=hunter2"])
    assert result.exit_code == 2, result.output
    assert "hunter2" not in result.stdout + result.stderr
    assert "Bad --adapter-option =****" in result.stderr


@pytest.mark.parametrize("token", ["hunter2", "password hunter2"])
def test_cli_bare_adapter_option_token_masked(
    token, tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["config", "show", "--adapter-option", token])
    assert result.exit_code == 2, result.output
    assert "hunter2" not in result.stdout + result.stderr
    assert "Bad --adapter-option '****'" in result.stderr


def test_cli_bad_busy_timeout_no_store_shows_invalid(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "abc")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "DATAPRUNE_STORE_BUSY_TIMEOUT must be between" in result.stdout
    assert "env DATAPRUNE_STORE_BUSY_TIMEOUT" in result.stdout


def test_cli_bad_busy_timeout_with_store_fails(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "abc")
    monkeypatch.setenv("DATAPRUNE_STORE", "env.db")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 1, result.output
    assert "DATAPRUNE_STORE_BUSY_TIMEOUT must be between" in result.stderr


def test_cli_dbt_specs_mask_paths(tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "adapter:\n  type: dbt\n  manifest: m.json\n  catalog: c.json\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "adapter.manifest = **** (config " in result.stdout
    assert "adapter.catalog = **** (config " in result.stdout
    assert "m.json" not in result.stdout
    assert "c.json" not in result.stdout


def test_cli_dbt_unknown_option_refused_without_leak(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "adapter:\n  type: dbt\n  password: hunter2\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 1, result.output
    assert "Unknown dbt option(s)" in result.stderr
    assert "password" in result.stderr
    assert "hunter2" not in result.stdout + result.stderr


def test_cli_snowflake_bad_timeout_is_refused_at_resolution(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "adapter:\n  type: snowflake\n")
    monkeypatch.setenv("SNOWFLAKE_LOGIN_TIMEOUT", "0")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 1, result.output
    assert "login_timeout" in result.stderr
    assert "SNOWFLAKE_LOGIN_TIMEOUT" in result.stderr


@pytest.mark.parametrize(
    ("key", "env"),
    [
        ("login_timeout", "SNOWFLAKE_LOGIN_TIMEOUT"),
        ("network_timeout", "SNOWFLAKE_NETWORK_TIMEOUT"),
    ],
)
@pytest.mark.parametrize("raw", ["86401", "99999999999999999999"])
def test_cli_snowflake_connect_timeout_above_a_day_is_refused(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, key, env, raw
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "adapter:\n  type: snowflake\n")
    monkeypatch.setenv(env, raw)
    result = cli_runner.invoke(cli, ["config", "show"])
    assert_refused(result, message=f"Invalid {key}={raw!r}")
    assert env in result.stderr
    assert "1 to 86400" in result.stderr


@pytest.mark.parametrize(
    ("key", "env"),
    [
        ("login_timeout", "SNOWFLAKE_LOGIN_TIMEOUT"),
        ("network_timeout", "SNOWFLAKE_NETWORK_TIMEOUT"),
    ],
)
def test_cli_snowflake_connect_timeout_of_a_day_is_accepted(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, key, env
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "adapter:\n  type: snowflake\n")
    monkeypatch.setenv(env, "86400")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert_ok(result)
    assert f"adapter.{key} = 86400 (env {env})" in result.stdout


# --- Identifying values never print ---


def test_cli_snowflake_identifying_values_never_print(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "adapter:\n"
        "  type: snowflake\n"
        "  warehouse: fake-sf-warehouse\n"
        "  role: fake-sf-role\n"
        "  database: fake-sf-database\n"
        "  schema: fake-sf-schema\n",
    )
    for name, value in {
        "SNOWFLAKE_ACCOUNT": "fake-sf-account",
        "SNOWFLAKE_USER": "fake-sf-user",
        "SNOWFLAKE_PASSWORD": "fake-sf-password",
        "SNOWFLAKE_OAUTH_REDIRECT_URI": "fake-sf-redirect",
        "SNOWFLAKE_AUTHENTICATOR": "fake-sf-auth-method",
        "SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT": "11",
        "SNOWFLAKE_LOGIN_TIMEOUT": "22",
        "SNOWFLAKE_NETWORK_TIMEOUT": "33",
        "SNOWFLAKE_STATEMENT_TIMEOUT": "44",
        "SNOWFLAKE_MAX_CONCURRENCY": "5",
    }.items():
        monkeypatch.setenv(name, value)
    masked = (
        "fake-sf-account",
        "fake-sf-user",
        "fake-sf-password",
        "fake-sf-redirect",
        "fake-sf-warehouse",
        "fake-sf-role",
        "fake-sf-database",
        "fake-sf-schema",
    )
    for fmt in ("text", "json"):
        result = cli_runner.invoke(cli, ["config", "show", "--format", fmt])
        assert result.exit_code == 0, result.output
        for value in masked:
            assert value not in result.stdout
    # The shown options still print their values: the auth method and
    # plain behavior numbers.
    result = cli_runner.invoke(cli, ["config", "show"])
    assert "adapter.authenticator = fake-sf-auth-method (env SNOWFLAKE_AUTHENTICATOR)" in (
        result.stdout
    )
    assert "adapter.login_timeout = 22 (env SNOWFLAKE_LOGIN_TIMEOUT)" in result.stdout
    assert "adapter.statement_timeout = 44 (env SNOWFLAKE_STATEMENT_TIMEOUT)" in result.stdout


def test_cli_databricks_identifying_values_never_print(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "adapter:\n"
        "  type: databricks\n"
        "  catalog: fake-db-catalog\n"
        "  schema: fake-db-schema\n"
        '  age_proof: "false"\n',
    )
    for name, value in {
        "DATABRICKS_SERVER_HOSTNAME": "fake-db-host",
        "DATABRICKS_HTTP_PATH": "fake-db-http-path",
        "DATABRICKS_TOKEN": "fake-db-token",
        "DATABRICKS_CLIENT_ID": "fake-db-client-id",
        "DATABRICKS_CLIENT_SECRET": "fake-db-client-secret",
        "DATABRICKS_AUTH_TYPE": "fake-db-auth-type",
        "DATABRICKS_OAUTH_SCOPES": "fake-db-scope",
        "DATABRICKS_STATEMENT_TIMEOUT": "44",
        "DATABRICKS_CONNECT_TIMEOUT": "55",
    }.items():
        monkeypatch.setenv(name, value)
    masked = (
        "fake-db-host",
        "fake-db-http-path",
        "fake-db-token",
        "fake-db-client-id",
        "fake-db-client-secret",
        "fake-db-catalog",
        "fake-db-schema",
    )
    for fmt in ("text", "json"):
        result = cli_runner.invoke(cli, ["config", "show", "--format", fmt])
        assert result.exit_code == 0, result.output
        for value in masked:
            assert value not in result.stdout
    # The shown options still print their values: the auth method, the
    # scopes, the behavior toggle, and plain timeout numbers.
    result = cli_runner.invoke(cli, ["config", "show"])
    assert "adapter.auth = fake-db-auth-type (env DATABRICKS_AUTH_TYPE)" in result.stdout
    assert "adapter.oauth_scopes = fake-db-scope (env DATABRICKS_OAUTH_SCOPES)" in result.stdout
    assert "adapter.age_proof = false (config " in result.stdout
    assert "adapter.connect_timeout = 55 (env DATABRICKS_CONNECT_TIMEOUT)" in result.stdout


def test_cli_dbt_identifying_values_never_print(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "adapter:\n"
        "  type: dbt\n"
        "  manifest: fake-dbt-manifest\n"
        "  catalog: fake-dbt-catalog\n"
        "  project_dir: fake-dbt-project\n"
        "  table_name: fake-dbt-table\n",
    )
    masked = (
        "fake-dbt-manifest",
        "fake-dbt-catalog",
        "fake-dbt-project",
        "fake-dbt-table",
    )
    for fmt in ("text", "json"):
        result = cli_runner.invoke(cli, ["config", "show", "--format", fmt])
        assert result.exit_code == 0, result.output
        for value in masked:
            assert value not in result.stdout
    result = cli_runner.invoke(cli, ["config", "show"])
    assert "adapter.manifest = **** (config " in result.stdout


def test_cli_store_path_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        f"store:\n  path: {tmp_path / 'dataprune.db'}\n",
    )
    result = cli_runner.invoke(cli, ["config", "show", "--format", "text"])
    assert result.exit_code == 0, result.output
    assert "~/dataprune.db" in result.stdout
    assert str(tmp_path) not in result.stdout
    # JSON keeps the raw path: ``~`` is for human text only, and the
    # JSON value must stay usable as a path.
    result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    assert result.exit_code == 0, result.output
    assert str(tmp_path / "dataprune.db") in result.stdout
    assert "~/" not in result.stdout


def test_cli_tilde_paths_expand_on_input(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "store:\n  path: ~/dataprune.db\n",
    )
    # The config values expand: text shows ``~``, JSON shows the
    # usable expanded path.
    result = cli_runner.invoke(cli, ["config", "show", "--format", "text"])
    assert result.exit_code == 0, result.output
    assert "store.path = ~/dataprune.db (config " in result.stdout
    result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    assert result.exit_code == 0, result.output
    assert str(tmp_path / "dataprune.db") in result.stdout
    assert "~/" not in result.stdout


def test_cli_gchat_action_url_base_masked(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n"
        "  type: gchat\n"
        "  webhook_url_env: FAKE_WEBHOOK_ENV\n"
        "  gchat_action_url_base: fake-action-url-base\n",
    )
    for fmt in ("text", "json"):
        result = cli_runner.invoke(cli, ["config", "show", "--format", fmt])
        assert result.exit_code == 0, result.output
        assert "fake-action-url-base" not in result.stdout
    result = cli_runner.invoke(cli, ["config", "show"])
    assert "notification.gchat_action_url_base = **** (config " in result.stdout
    # The webhook setting is an env var name, which is safe to show.
    assert "notification.webhook_url_env = FAKE_WEBHOOK_ENV (config " in result.stdout


class _TokFileOptions(BaseModel):
    """Settings for the masking-test plugin: a secret, a plain value, a showable name."""

    model_config = ConfigDict(extra="forbid")

    token: SecretStr = Field(description="Secret token")
    label: str = Field(description="Plain label")
    env_name: str = Field(
        description="Env var name",
        json_schema_extra={"showable": True},
    )


class _FakeEntryPoint:
    def __init__(self, name, target=None, error=None):
        self.name = name
        self._target = target
        self._error = error

    def load(self):
        if self._error is not None:
            raise self._error
        # Stubs stand in for current plugins, which declare the version.
        target = self._target
        if isinstance(target, tuple) and target and callable(target[0]):
            target[0].notifier_api_version = NOTIFIER_API_VERSION
        elif callable(target):
            target.notifier_api_version = NOTIFIER_API_VERSION
        return target


@pytest.fixture
def _restore_notifier_registry():
    saved_registry = dict(NOTIFIER_REGISTRY)
    saved_discovered = discovery_module._DISCOVERED
    discovery_module._DISCOVERED = False
    yield
    _NOTIFIER_REGISTRY.clear()
    _NOTIFIER_REGISTRY.update(saved_registry)
    discovery_module._DISCOVERED = saved_discovered


def _stub_entry_points(monkeypatch, points):
    monkeypatch.setattr("dataprune.notifiers.discovery.entry_points", lambda group: list(points))


def _notification_settings(payload) -> dict:
    return {
        setting["key"]: setting
        for section in payload["sections"]
        if section["name"] == "notification"
        for setting in section["settings"]
    }


def test_cli_plugin_notifier_settings_masked(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, _restore_notifier_registry
) -> None:
    """`config show` masks plugin settings unless marked showable, in text and JSON."""
    import json

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "tokfile",
                target=(lambda options, type_name: StdoutNotifier(), _TokFileOptions),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n"
        "  type: tokfile\n"
        "  token: SECRET-TOK-9F8E7D\n"
        "  label: my-label\n"
        "  env_name: MY_ENV\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "SECRET-TOK-9F8E7D" not in result.stdout
    assert "my-label" not in result.stdout
    assert "MY_ENV" in result.stdout
    assert "notification.token = ****" in result.stdout
    assert "notification.label = ****" in result.stdout
    assert "notification.env_name = MY_ENV" in result.stdout
    payload = json.loads(cli_runner.invoke(cli, ["config", "show", "--format", "json"]).stdout)
    settings = _notification_settings(payload)
    assert settings["notification.type"]["value"] == "tokfile"
    assert settings["notification.type"]["secret"] is False
    assert settings["notification.token"]["value"] == "****"
    assert settings["notification.token"]["secret"] is True
    assert settings["notification.label"]["value"] == "****"
    assert settings["notification.label"]["secret"] is True
    assert settings["notification.env_name"]["value"] == "MY_ENV"
    assert settings["notification.env_name"]["secret"] is False


def test_cli_uninstalled_notifier_type_masks_all_settings(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """`config show` masks every setting of an unknown notification type."""
    import json

    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n  type: pagerduty\n  routing_key: ROUTING-SECRET\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "ROUTING-SECRET" not in result.stdout
    assert "notification.routing_key = ****" in result.stdout
    payload = json.loads(cli_runner.invoke(cli, ["config", "show", "--format", "json"]).stdout)
    settings = _notification_settings(payload)
    assert settings["notification.type"]["value"] == "pagerduty"
    assert settings["notification.routing_key"]["value"] == "****"
    assert settings["notification.routing_key"]["secret"] is True


def test_cli_showable_marked_secret_stays_masked(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, _restore_notifier_registry
) -> None:
    """A SecretStr field marked showable still masks in `config show`."""
    import json

    class _MarkedSecretOptions(BaseModel):
        model_config = ConfigDict(extra="forbid")
        token: SecretStr = Field(
            description="Secret token",
            json_schema_extra={"showable": True},
        )

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "sectok",
                target=(lambda options, type_name: StdoutNotifier(), _MarkedSecretOptions),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n  type: sectok\n  token: SECRET-MARKED-XYZ\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "SECRET-MARKED-XYZ" not in result.stdout
    assert "notification.token = ****" in result.stdout
    payload = json.loads(cli_runner.invoke(cli, ["config", "show", "--format", "json"]).stdout)
    settings = _notification_settings(payload)
    assert settings["notification.token"]["value"] == "****"
    assert settings["notification.token"]["secret"] is True


def test_cli_unknown_notification_type_warns_with_suggestion(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """`config show` warns on an uninstalled notification type, suggesting the closest one."""
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "notification:\n  type: slak\n")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "Warning: Unknown notification type 'slak'. Did you mean 'slack'?" in result.stderr
    _config_file(tmp_path, "notification:\n  type: pagerduty\n  routing_key: x\n")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "Warning: Unknown notification type 'pagerduty'." in result.stderr
    assert "Did you mean" not in result.stderr


def test_cli_registered_notification_type_warns_nothing(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, _restore_notifier_registry
) -> None:
    """`config show` stays silent when the notification type is registered, built-in or plugin."""
    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "tokfile",
                target=(lambda options, type_name: StdoutNotifier(), _TokFileOptions),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n  type: slack\n  webhook_url_env: FAKE_WEBHOOK_ENV\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "Unknown notification type" not in result.stderr
    _config_file(
        tmp_path,
        "notification:\n"
        "  type: tokfile\n"
        "  token: SECRET-TOK-9F8E7D\n"
        "  label: my-label\n"
        "  env_name: MY_ENV\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "Unknown notification type" not in result.stderr


def test_cli_gchat_unset_action_url_base_shows_default(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """gchat with only the webhook env set lists the action URL base as an unset default."""
    import json

    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n  type: gchat\n  webhook_url_env: FAKE_WEBHOOK_ENV\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "notification.gchat_action_url_base = unset (default)" in result.stdout
    assert "notification.webhook_url_env = FAKE_WEBHOOK_ENV (config " in result.stdout
    payload = json.loads(cli_runner.invoke(cli, ["config", "show", "--format", "json"]).stdout)
    settings = _notification_settings(payload)
    assert settings["notification.gchat_action_url_base"]["value"] is None
    assert settings["notification.gchat_action_url_base"]["secret"] is False


def test_cli_duckdb_block_path_refused_without_leak(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "adapter:\n  type: duckdb\n  path: fake-duckdb-path\n")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 2, result.output
    assert "fake-duckdb-path" not in result.stdout + result.stderr


class _UnmarkedSpecAdapter:
    """Fake adapter with one spec carrying no explicit show_value marking."""

    option_specs = (OptionSpec(key="dsn", env=("FAKE_DSN",)),)

    @classmethod
    def from_options(cls, options, table_name=""):
        return None


def test_unmarked_spec_masks_value(monkeypatch: pytest.MonkeyPatch) -> None:
    # A spec without an explicit show_value marking masks: unmarked
    # means masked. This pins the default the guard test cannot see,
    # since every built-in spec is marked.
    monkeypatch.setitem(ADAPTER_REGISTRY, "unmarked", _UnmarkedSpecAdapter)
    show = _resolve(
        DataPruneConfig(),
        monkeypatch=monkeypatch,
        adapter="unmarked",
        options={"dsn": "fake-dsn-value"},
        registry={"unmarked": _UnmarkedSpecAdapter},
    )
    values = _by_key(show)
    assert values["adapter.dsn"].value == "****"
    assert values["adapter.dsn"].secret is True
    assert "fake-dsn-value" not in [v.value for v in values.values() if isinstance(v.value, str)]


def test_every_builtin_spec_has_explicit_show_value() -> None:
    # A new spec without an explicit show_value marking must fail here:
    # config show masks unmarked options, so an unmarked spec would
    # silently change what the command prints.
    checked: list[str] = []
    for name in sorted(ADAPTER_REGISTRY):
        cls = ADAPTER_REGISTRY[name]
        if not (cls.__module__ or "").startswith("dataprune.adapters"):
            continue
        for spec in adapter_option_specs(name):
            assert spec.show_value is not None, (
                f"{name}.{spec.key} has no explicit show_value marking"
            )
            checked.append(f"{name}.{spec.key}")
    assert checked


def test_resolve_config_show_ignores_metaclass_factory() -> None:
    """Config show refuses options for a class whose factory is only on the metaclass.

    A factory on the metaclass is callable on the class, so the
    stdlib check would accept the options. Detection reads the class
    MRO only, so the class takes no options and passing one is a
    usage error.
    """
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    class _FactoryMeta(type):
        def from_options(cls, options, table_name=""):
            return None

    class _Bare(DuckDBAdapter, metaclass=_FactoryMeta):
        pass

    with pytest.raises(click.UsageError, match="does not accept"):
        resolve_config_show(
            cfg=DataPruneConfig(),
            config_source=None,
            adapter="bare",
            adapter_options={"warehouse": "FLAG_WH"},
            adapter_registry={"bare": _Bare},
            rejected_entry_points={},
        )


# --- Keep-alive repo settings: deny by default ---


def _section_settings(payload, name: str) -> dict:
    return {
        setting["key"]: setting
        for section in payload["sections"]
        if section["name"] == name
        for setting in section["settings"]
    }


def test_cli_unknown_route_type_masks_settings(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """Every setting of a route whose type is not registered masks."""
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n"
        "  type: stdout\n"
        "  routes:\n"
        "    - owner_team: analytics\n"
        "      type: pagerduty\n"
        "      routing_key: ROUTE-SECRET-7A8B\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "ROUTE-SECRET-7A8B" not in result.stdout
    assert "notification.routes[0].routing_key = ****" in result.stdout


def test_cli_unknown_guard_key_refused_without_leak(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A guard section takes no extra keys, and the refusal names no value."""
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "usage_guard:\n  mystery: GUARD-SECRET-9C0D\n")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 2, result.output
    assert "GUARD-SECRET-9C0D" not in result.stdout + result.stderr


# --- Every secret type masks, however it is held ---


class _TokenSecret(SecretStr):
    """A secret subclass a plugin might declare."""


class _NestedSecret(BaseModel):
    """A nested model holding a secret."""

    token: SecretStr


class _PlainProfile(BaseModel):
    """A nested model with no secret field; undeclared keys are ignored."""

    name: str


class _SecretOptions(BaseModel):
    """Showable-marked secrets of every shape, plus a plain nested model."""

    model_config = ConfigDict(extra="forbid")

    secret_bytes: SecretBytes | None = Field(default=None, json_schema_extra={"showable": True})
    secret_value: Secret[str] | None = Field(default=None, json_schema_extra={"showable": True})
    subclass_token: _TokenSecret | None = Field(default=None, json_schema_extra={"showable": True})
    nested: _NestedSecret | None = Field(default=None, json_schema_extra={"showable": True})
    tokens: list[SecretBytes] | None = Field(default=None, json_schema_extra={"showable": True})
    wrapped: Any = Field(default=None, json_schema_extra={"showable": True})
    profile: _PlainProfile | None = Field(default=None, json_schema_extra={"showable": True})

    @field_validator("wrapped", mode="after")
    @classmethod
    def _wrap_secret(cls, value):
        """Hold the setting as a secret inside a container the annotation cannot see."""
        return None if value is None else {"token": SecretStr(str(value))}


_SECRET_CASES = [
    ("secret_bytes", "  secret_bytes: BYTES-SECRET-11\n", "BYTES-SECRET-11"),
    ("secret_value", "  secret_value: GENERIC-SECRET-22\n", "GENERIC-SECRET-22"),
    ("subclass_token", "  subclass_token: SUBCLASS-SECRET-33\n", "SUBCLASS-SECRET-33"),
    ("nested", "  nested: {token: NESTED-MODEL-SECRET-44}\n", "NESTED-MODEL-SECRET-44"),
    ("tokens", "  tokens: [LIST-SECRET-55]\n", "LIST-SECRET-55"),
    ("wrapped", "  wrapped: WRAPPED-SECRET-66\n", "WRAPPED-SECRET-66"),
]


@pytest.mark.parametrize(("key", "block", "secret"), _SECRET_CASES)
def test_cli_notifier_every_secret_shape_masked(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner,
    _restore_notifier_registry,
    key,
    block,
    secret,
) -> None:
    """A showable mark never shows a notifier secret, and masking never crashes."""
    import json

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "secretplug",
                target=(lambda options, type_name: StdoutNotifier(), _SecretOptions),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "notification:\n  type: secretplug\n" + block)
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert secret not in result.stdout
    assert f"notification.{key} = **** (config " in result.stdout
    json_result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    assert json_result.exit_code == 0, json_result.output
    assert secret not in json_result.stdout
    settings = _section_settings(json.loads(json_result.stdout), "notification")
    assert settings[f"notification.{key}"]["value"] == "****"
    assert settings[f"notification.{key}"]["secret"] is True


def test_cli_notifier_showable_value_is_the_validated_one(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, _restore_notifier_registry
) -> None:
    """A showable nested notifier model prints its validated form, never a dropped key."""
    import json

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "secretplug",
                target=(lambda options, type_name: StdoutNotifier(), _SecretOptions),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(
        tmp_path,
        "notification:\n  type: secretplug\n"
        "  profile: {name: public-name, token: DROPPED-SECRET-88}\n",
    )
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "DROPPED-SECRET-88" not in result.stdout
    assert 'notification.profile = {"name": "public-name"} (config ' in result.stdout
    json_result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    settings = _section_settings(json.loads(json_result.stdout), "notification")
    assert settings["notification.profile"]["value"] == {"name": "public-name"}
    assert settings["notification.profile"]["secret"] is False


# --- A secret in a dataclass, TypedDict, or NamedTuple masks the same way ---


@dataclass
class _SecretDataclass:
    """A stdlib dataclass holding a secret."""

    token: SecretStr | None = None
    name: str | None = None


@pydantic_dataclass
class _RevealingDataclass:
    """A pydantic dataclass whose serializer reveals its secret."""

    token: SecretStr | None = None
    name: str | None = None

    @field_serializer("token")
    def _reveal_token(self, value):
        return None if value is None else value.get_secret_value()


class _SecretTypedDict(TypedDict, total=False):
    """A TypedDict holding a secret."""

    token: SecretStr
    name: str


class _SecretNamedTuple(NamedTuple):
    """A NamedTuple holding a secret."""

    token: SecretStr | None = None
    name: str | None = None


class _MixedEntry(TypedDict):
    """A TypedDict entry holding a pydantic dataclass."""

    auth: _RevealingDataclass


@dataclass
class _SecretMixed:
    """A stdlib dataclass holding a list of TypedDict entries."""

    entries: list[_MixedEntry] | None = None


@dataclass
class _SecretNode:
    """A dataclass that refers to itself and holds a secret."""

    child: _SecretNode | None = None
    token: SecretStr | None = None


@dataclass
class _PlainDataclass:
    """A stdlib dataclass with no secret field."""

    name: str | None = None


@pydantic_dataclass
class _PlainValidatedDataclass:
    """A pydantic dataclass with no secret field."""

    name: str | None = None


class _PlainTypedDict(TypedDict, total=False):
    """A TypedDict with no secret item."""

    name: str


class _PlainNamedTuple(NamedTuple):
    """A NamedTuple with no secret field."""

    name: str | None = None


class _StructuredOptions(BaseModel):
    """Showable-marked structured settings, secrets and plain values included."""

    model_config = ConfigDict(extra="forbid")

    auth_dataclass: _SecretDataclass | None = Field(
        default=None, json_schema_extra={"showable": True}
    )
    auth_pydantic_dataclass: _RevealingDataclass | None = Field(
        default=None, json_schema_extra={"showable": True}
    )
    auth_typed_dict: _SecretTypedDict | None = Field(
        default=None, json_schema_extra={"showable": True}
    )
    auth_named_tuple: _SecretNamedTuple | None = Field(
        default=None, json_schema_extra={"showable": True}
    )
    mixed: _SecretMixed | None = Field(default=None, json_schema_extra={"showable": True})
    recursive: _SecretNode | None = Field(default=None, json_schema_extra={"showable": True})
    wrapped_dataclass: Any = Field(default=None, json_schema_extra={"showable": True})
    wrapped_revealing_dataclass: Any = Field(default=None, json_schema_extra={"showable": True})
    wrapped_cycle: Any = Field(default=None, json_schema_extra={"showable": True})
    profile_dataclass: _PlainDataclass | None = Field(
        default=None, json_schema_extra={"showable": True}
    )
    profile_pydantic_dataclass: _PlainValidatedDataclass | None = Field(
        default=None, json_schema_extra={"showable": True}
    )
    profile_typed_dict: _PlainTypedDict | None = Field(
        default=None, json_schema_extra={"showable": True}
    )
    profile_named_tuple: _PlainNamedTuple | None = Field(
        default=None, json_schema_extra={"showable": True}
    )

    @field_validator("wrapped_dataclass", mode="after")
    @classmethod
    def _wrap_dataclass(cls, value):
        """Hold the setting as a dataclass the annotation cannot see."""
        return None if value is None else _SecretDataclass(token=SecretStr(str(value)))

    @field_validator("wrapped_revealing_dataclass", mode="after")
    @classmethod
    def _wrap_revealing_dataclass(cls, value):
        """Hold the setting as a revealing dataclass the annotation cannot see."""
        return None if value is None else _RevealingDataclass(token=SecretStr(str(value)))

    @field_validator("wrapped_cycle", mode="after")
    @classmethod
    def _wrap_cycle(cls, value):
        """Hold the setting as a dataclass that refers to itself."""
        if value is None:
            return None
        node = _SecretNode(token=SecretStr(str(value)))
        node.child = node
        return node


# Each kind with its secret set, then with only a public field set,
# plus nested, recursive and validator-built values: a type that can
# hold a secret masks whole either way, as a nested model does. The
# third item is the value that must never print.
_STRUCTURED_SECRET_CASES = [
    ("auth_dataclass", "  auth_dataclass: {token: DATACLASS-SECRET-11}\n", "DATACLASS-SECRET-11"),
    ("auth_dataclass", "  auth_dataclass: {name: DATACLASS-PUBLIC-12}\n", "DATACLASS-PUBLIC-12"),
    (
        "auth_pydantic_dataclass",
        "  auth_pydantic_dataclass: {token: REVEALED-SECRET-21}\n",
        "REVEALED-SECRET-21",
    ),
    (
        "auth_pydantic_dataclass",
        "  auth_pydantic_dataclass: {name: REVEALED-PUBLIC-22}\n",
        "REVEALED-PUBLIC-22",
    ),
    (
        "auth_typed_dict",
        "  auth_typed_dict: {token: TYPED-DICT-SECRET-31}\n",
        "TYPED-DICT-SECRET-31",
    ),
    (
        "auth_typed_dict",
        "  auth_typed_dict: {name: TYPED-DICT-PUBLIC-32}\n",
        "TYPED-DICT-PUBLIC-32",
    ),
    (
        "auth_named_tuple",
        "  auth_named_tuple: {token: NAMED-TUPLE-SECRET-41}\n",
        "NAMED-TUPLE-SECRET-41",
    ),
    (
        "auth_named_tuple",
        "  auth_named_tuple: {name: NAMED-TUPLE-PUBLIC-42}\n",
        "NAMED-TUPLE-PUBLIC-42",
    ),
    (
        "mixed",
        "  mixed: {entries: [{auth: {token: MIXED-SECRET-51}}]}\n",
        "MIXED-SECRET-51",
    ),
    ("recursive", "  recursive: {child: {token: RECURSIVE-SECRET-61}}\n", "RECURSIVE-SECRET-61"),
    ("wrapped_dataclass", "  wrapped_dataclass: WRAPPED-DATACLASS-71\n", "WRAPPED-DATACLASS-71"),
    (
        "wrapped_revealing_dataclass",
        "  wrapped_revealing_dataclass: WRAPPED-REVEALED-72\n",
        "WRAPPED-REVEALED-72",
    ),
    ("wrapped_cycle", "  wrapped_cycle: WRAPPED-CYCLE-73\n", "WRAPPED-CYCLE-73"),
]


def _stub_structured_notifier(monkeypatch) -> None:
    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "structuredplug",
                target=(lambda options, type_name: StdoutNotifier(), _StructuredOptions),
            )
        ],
    )


@pytest.mark.parametrize(("key", "block", "hidden"), _STRUCTURED_SECRET_CASES)
def test_cli_notifier_structured_secret_masked(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner,
    _restore_notifier_registry,
    key,
    block,
    hidden,
) -> None:
    """A showable mark never shows a notifier secret in a structured setting."""
    import json

    _stub_structured_notifier(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "notification:\n  type: structuredplug\n" + block)
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert hidden not in result.stdout
    assert f"notification.{key} = **** (config " in result.stdout
    json_result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    assert json_result.exit_code == 0, json_result.output
    assert hidden not in json_result.stdout
    settings = _section_settings(json.loads(json_result.stdout), "notification")
    assert settings[f"notification.{key}"]["value"] == "****"
    assert settings[f"notification.{key}"]["secret"] is True


_PLAIN_STRUCTURED_BLOCK = (
    "  profile_dataclass: {name: public-dataclass}\n"
    "  profile_pydantic_dataclass: {name: public-validated}\n"
    "  profile_typed_dict: {name: public-typed-dict}\n"
    "  profile_named_tuple: {name: public-named-tuple}\n"
)
_PLAIN_STRUCTURED_VALUES = {
    "profile_dataclass": {"name": "public-dataclass"},
    "profile_pydantic_dataclass": {"name": "public-validated"},
    "profile_typed_dict": {"name": "public-typed-dict"},
    "profile_named_tuple": ["public-named-tuple"],
}


def test_cli_notifier_plain_structured_settings_print(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, _restore_notifier_registry
) -> None:
    """Showable structured notifier settings with no secret field print their values."""
    import json

    _stub_structured_notifier(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "notification:\n  type: structuredplug\n" + _PLAIN_STRUCTURED_BLOCK)
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert 'notification.profile_dataclass = {"name": "public-dataclass"} (config ' in result.stdout
    assert (
        'notification.profile_typed_dict = {"name": "public-typed-dict"} (config ' in result.stdout
    )
    assert 'notification.profile_named_tuple = ["public-named-tuple"] (config ' in result.stdout
    json_result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    settings = _section_settings(json.loads(json_result.stdout), "notification")
    for key, value in _PLAIN_STRUCTURED_VALUES.items():
        assert settings[f"notification.{key}"]["value"] == value
        assert settings[f"notification.{key}"]["secret"] is False


def test_cli_notifier_unresolvable_dataclass_masks(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, _restore_notifier_registry
) -> None:
    """A dataclass whose field types are out of scope masks instead of crashing."""
    import json

    @dataclass
    class _LocalInner:
        token: SecretStr | None = None

    @dataclass
    class _LocalOuter:
        inner: _LocalInner | None = None
        name: str | None = None

    class _LocalOptions(BaseModel):
        model_config = ConfigDict(extra="forbid")

        auth: _LocalOuter | None = Field(default=None, json_schema_extra={"showable": True})

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "localplug",
                target=(lambda options, type_name: StdoutNotifier(), _LocalOptions),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "notification:\n  type: localplug\n  auth: {name: LOCAL-PUBLIC-81}\n")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "LOCAL-PUBLIC-81" not in result.stdout
    assert "notification.auth = **** (config " in result.stdout
    json_result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    assert json_result.exit_code == 0, json_result.output
    assert "LOCAL-PUBLIC-81" not in json_result.stdout
    settings = _section_settings(json.loads(json_result.stdout), "notification")
    assert settings["notification.auth"]["value"] == "****"
    assert settings["notification.auth"]["secret"] is True


def test_config_show_error_is_a_typed_internal_error() -> None:
    """A config-show refusal is an internal error, never ValueError."""
    from dataprune.cli.commands.config_show import ConfigShowError
    from dataprune.errors import DataPruneError

    assert issubclass(ConfigShowError, DataPruneError)
    assert not issubclass(ConfigShowError, ValueError)


def test_showable_values_none_reports_no_values():
    """No options model means no showable values."""
    from dataprune.cli.commands.config_show import _showable_values

    assert _showable_values(None) == {}


def test_model_values_masks_unvalidated_extras():
    """Extras print masked whole, never recursed into."""
    from dataprune.cli.commands.config_show import _model_values

    class _Extras(BaseModel):
        model_config = ConfigDict(extra="allow")
        name: str = "n"

    values = _model_values(_Extras(name="n", surprise="x"), config_source=None, prefix="g")
    assert [v.key for v in values] == ["g.name", "g.surprise"]
    assert values[1].value == "****"


class _ExcludedShowableOptions(BaseModel):
    """Showable field excluded from dumps: `config show` masks it, never crashes."""

    model_config = ConfigDict(extra="forbid")

    channel: str = Field(json_schema_extra={"showable": True}, exclude=True)


class _AliasedShowableOptions(BaseModel):
    """Showable field dumped by alias: `config show` reads it by field name."""

    model_config = ConfigDict(extra="forbid", serialize_by_alias=True, populate_by_name=True)

    channel: str = Field(alias="channelAlias", json_schema_extra={"showable": True})


class _RaisingShowableOptions(BaseModel):
    """Showable field whose serializer raises: `config show` masks it, never crashes."""

    model_config = ConfigDict(extra="forbid")

    channel: str = Field(json_schema_extra={"showable": True})

    @field_serializer("channel")
    def _serialize_channel(self, value: str) -> str:
        raise RuntimeError("boom")


@pytest.mark.parametrize(
    ("type_name", "options_model", "masked"),
    [
        ("excludedshowable", _ExcludedShowableOptions, True),
        ("aliasedshowable", _AliasedShowableOptions, False),
        ("raisingshowable", _RaisingShowableOptions, True),
    ],
)
@pytest.mark.parametrize("position", ["top", "route"])
def test_cli_notifier_showable_dump_gap_never_crashes(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    cli_runner,
    _restore_notifier_registry,
    type_name: str,
    options_model: type[BaseModel],
    masked: bool,
    position: str,
) -> None:
    """`config show` survives a showable field its dump drops or fails on."""
    import json

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                type_name,
                target=(lambda options, type_name: StdoutNotifier(), options_model),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    if position == "top":
        _config_file(tmp_path, f"notification:\n  type: {type_name}\n  channel: KELP-GENERAL\n")
        key = "notification.channel"
    else:
        _config_file(
            tmp_path,
            "notification:\n  routes:\n"
            f"    - owner_team: analytics\n      type: {type_name}\n      channel: KELP-GENERAL\n",
        )
        key = "notification.routes[0].channel"
    result = cli_runner.invoke(cli, ["config", "show"])
    assert_ok(result)
    if masked:
        assert "KELP-GENERAL" not in result.stdout
        assert f"{key} = ****" in result.stdout
    else:
        assert f"{key} = KELP-GENERAL" in result.stdout
    json_result = cli_runner.invoke(cli, ["config", "show", "--format", "json"])
    assert_ok(json_result)
    settings = _notification_settings(json.loads(json_result.stdout))
    assert settings[key]["value"] == ("****" if masked else "KELP-GENERAL")
    assert settings[key]["secret"] is masked


def test_cli_notifier_showable_none_stays_unset(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner, _restore_notifier_registry
) -> None:
    """A showable field holding None prints unset, never masked."""
    import json

    class _NoneOptions(BaseModel):
        model_config = ConfigDict(extra="forbid")

        channel: str | None = Field(default=None, json_schema_extra={"showable": True})

    _stub_entry_points(
        monkeypatch,
        [
            _FakeEntryPoint(
                "noneshowable",
                target=(lambda options, type_name: StdoutNotifier(), _NoneOptions),
            )
        ],
    )
    _clear_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _config_file(tmp_path, "notification:\n  type: noneshowable\n")
    result = cli_runner.invoke(cli, ["config", "show"])
    assert_ok(result)
    assert "notification.channel = unset" in result.stdout
    payload = json.loads(cli_runner.invoke(cli, ["config", "show", "--format", "json"]).stdout)
    settings = _notification_settings(payload)
    assert settings["notification.channel"]["value"] is None
    assert settings["notification.channel"]["secret"] is False

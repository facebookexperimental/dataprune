# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Snowflake connection profiles: loader and resolution.

Loader tests use the real connector with a swapped ``CONFIG_MANAGER``
pointing at a tmp profile file, so file permissions, the env string,
and the TOML value shapes are the connector's own. Resolution tests
monkeypatch the reader, so they never touch a real profile file.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from dataprune.adapters.options import ConnectionProfile, resolve_options
from dataprune.adapters.snowflake import SnowflakeAdapter, SnowflakeAdapterError

SECRET = "s3cr3t-value"

PROFILES = {
    "prod": {
        "account": "PROF_ACCT",
        "user": "prof_user",
        "password": SECRET,
        "warehouse": "PROF_WH",
        "role": "PROF_ROLE",
        "database": "PROF_DB",
        "schema": "PROF_SCH",
    },
    "partial": {"user": "partial_user", "password": SECRET},
    "oauthprof": {"account": "OAUTH_ACCT", "authenticator": "oauth_authorization_code"},
    "badauth": {"account": "BAD_ACCT", "authenticator": "SNOWFLAKE_JWT"},
}


# --- Loader tests: the real connector ---------------------------------------


@pytest.fixture
def _loader(monkeypatch, tmp_path):
    pytest.importorskip("snowflake.connector")
    from snowflake.connector.config_manager import (
        ConfigManager,
        ConfigSlice,
        ConfigSliceOptions,
    )

    snowflake_dir = tmp_path / ".snowflake"
    snowflake_dir.mkdir()
    connections_file = snowflake_dir / "connections.toml"
    config_file = snowflake_dir / "config.toml"
    # A fresh manager, built like the connector's own CONFIG_MANAGER:
    # same slices, same options.
    import tomlkit

    manager = ConfigManager(
        name="CONFIG_MANAGER",
        file_path=config_file,
        _slices=[
            ConfigSlice(connections_file, ConfigSliceOptions(check_permissions=True), "connections")
        ],
    )
    manager.add_option(name="connections", parse_str=tomlkit.parse, default=dict())
    manager.add_option(name="default_connection_name", default="default")
    monkeypatch.setattr("snowflake.connector.config_manager.CONFIG_MANAGER", manager)
    monkeypatch.delenv("SNOWFLAKE_CONNECTIONS", raising=False)
    monkeypatch.delenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", raising=False)
    monkeypatch.delenv("SF_SKIP_TOKEN_FILE_PERMISSIONS_VERIFICATION", raising=False)
    return SimpleNamespace(connections_file=connections_file, config_file=config_file)


def _write(path, text, mode=0o600):
    path.write_text(text)
    os.chmod(path, mode)  # nonroot: not required (callers keep owner access)


def test_loader_reads_connections_toml(_loader):
    _write(
        _loader.connections_file,
        "[prod]\n"
        'account = "PROF_ACCT"\nuser = "prof_user"\npassword = "s3cr3t-value"\n'
        'warehouse = "PROF_WH"\nlogin_timeout = 30\nhost = "ignored.example"\n',
    )
    profile = SnowflakeAdapter.read_connection_profile("prod")
    assert profile.name == "prod"
    assert "connections.toml" in profile.location
    assert profile.values["account"] == "PROF_ACCT"
    assert profile.values["user"] == "prof_user"
    assert profile.values["password"] == SECRET
    assert profile.values["warehouse"] == "PROF_WH"
    assert profile.values["login_timeout"] == "30"
    assert "host" not in profile.values
    assert SECRET not in repr(profile)


def test_loader_unknown_name_lists_profiles(_loader):
    _write(_loader.connections_file, '[prod]\naccount = "A"\npassword = "s3cr3t-value"\n')
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("nope")
    message = str(caught.value)
    assert "No Snowflake connection profile 'nope'" in message
    assert "profiles: ['prod']" in message
    assert SECRET not in message


def test_loader_reads_config_toml_table(_loader):
    _write(_loader.config_file, '[connections.prod]\naccount = "CFG_ACCT"\n')
    profile = SnowflakeAdapter.read_connection_profile("prod")
    assert profile.values["account"] == "CFG_ACCT"
    assert "config.toml" in profile.location


def test_loader_missing_file(_loader):
    with pytest.raises(SnowflakeAdapterError, match=r"profiles: \[\]"):
        SnowflakeAdapter.read_connection_profile("prod")


def test_loader_warns_on_readable_by_others(_loader):
    _write(_loader.connections_file, '[prod]\naccount = "A"\n', mode=0o644)
    with pytest.warns(UserWarning, match="Bad owner or permissions"):
        profile = SnowflakeAdapter.read_connection_profile("prod")
    assert profile.values["account"] == "A"


def test_loader_refuses_world_writable(_loader):
    _write(_loader.connections_file, '[prod]\naccount = "A"\n', mode=0o666)
    with pytest.raises(SnowflakeAdapterError, match="writable by group or others"):
        SnowflakeAdapter.read_connection_profile("prod")
    with pytest.raises(SnowflakeAdapterError, match="chmod 600"):
        SnowflakeAdapter.read_connection_profile("prod")
    # A writable config.toml is refused too, even with a clean connections file.
    _write(_loader.connections_file, '[prod]\naccount = "A"\n', mode=0o600)
    _write(_loader.config_file, '[connections.prod]\naccount = "A"\n', mode=0o666)
    with pytest.raises(SnowflakeAdapterError, match="config.toml"):
        SnowflakeAdapter.read_connection_profile("prod")


def test_loader_env_string_replaces_files(_loader, monkeypatch):
    monkeypatch.setenv(
        "SNOWFLAKE_CONNECTIONS",
        '[envprof]\naccount = "ENV_ACCT"\n',
    )
    profile = SnowflakeAdapter.read_connection_profile("envprof")
    assert profile.location == "SNOWFLAKE_CONNECTIONS"
    assert profile.values["account"] == "ENV_ACCT"
    # A world-writable file is ignored when the env string replaces the files.
    _write(_loader.connections_file, '[prod]\naccount = "A"\n', mode=0o666)
    profile = SnowflakeAdapter.read_connection_profile("envprof")
    assert profile.values["account"] == "ENV_ACCT"


@pytest.mark.parametrize(
    ("snippet", "typename"),
    [
        ("login_timeout = true", "bool"),
        ("login_timeout = 1.5", "Float"),
        ("login_timeout = [1]", "Array"),
        ("login_timeout = {a = 1}", "InlineTable"),
    ],
)
def test_loader_refuses_non_string_values(_loader, snippet, typename):
    _write(_loader.connections_file, f'[prod]\naccount = "A"\n{snippet}\n')
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("prod")
    assert f"login_timeout must be a string or an integer, got {typename}" in str(caught.value)


def _assert_secret_safe_parse_error(caught, *expected):
    """A parse refusal names the source and nothing from the TOML itself."""
    message = str(caught.value)
    for text in expected:
        assert text in message
    assert SECRET not in message
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


# Malformed in a way whose parser error names the secret (a duplicated
# key), so echoing or chaining that error would print the credential.
_BAD_TOML = f'[prod]\npassword = "{SECRET}"\n"{SECRET}" = 1\n"{SECRET}" = 2\n'


def test_loader_env_parse_error_never_carries_the_secret(_loader, monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_CONNECTIONS", _BAD_TOML)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("prod")
    assert str(caught.value) == "Could not parse SNOWFLAKE_CONNECTIONS as TOML."
    _assert_secret_safe_parse_error(caught, "Could not parse SNOWFLAKE_CONNECTIONS")


def test_loader_connections_file_parse_error_never_carries_the_secret(_loader):
    _write(_loader.connections_file, _BAD_TOML)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("prod")
    _assert_secret_safe_parse_error(
        caught, "Could not read Snowflake connection profiles from ", "connections.toml"
    )


def test_loader_config_file_parse_error_never_carries_the_secret(_loader):
    _write(_loader.config_file, _BAD_TOML.replace("[prod]", "[connections.prod]"))
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("prod")
    _assert_secret_safe_parse_error(
        caught, "Could not read Snowflake connection profiles from ", "config.toml"
    )


def test_loader_invalid_utf8_never_carries_the_secret(_loader):
    _loader.connections_file.write_bytes(f'[prod]\npassword = "{SECRET}'.encode() + b'\xff"\n')
    os.chmod(_loader.connections_file, 0o600)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("prod")
    _assert_secret_safe_parse_error(
        caught, "Could not read Snowflake connection profiles from ", "connections.toml"
    )


def test_loader_refuses_non_table_connections(_loader):
    _write(_loader.config_file, f'connections = "{SECRET}"\n')
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("prod")
    message = str(caught.value)
    assert "Could not read Snowflake connection profiles from " in message
    assert "config.toml: expected a table of profiles, got " in message
    assert SECRET not in message


def test_loader_refuses_non_table_profile(_loader, monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_CONNECTIONS", f'prod = "{SECRET}"\n')
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.read_connection_profile("prod")
    assert str(caught.value) == (
        "Connection profile 'prod' in SNOWFLAKE_CONNECTIONS must be a table of settings."
    )
    assert SECRET not in str(caught.value)


def test_loader_missing_driver(monkeypatch):
    monkeypatch.setitem(sys.modules, "snowflake.connector.config_manager", None)
    with pytest.raises(SnowflakeAdapterError, match="not installed"):
        SnowflakeAdapter.read_connection_profile("prod")


# --- Resolution tests: the reader is faked ----------------------------------


@pytest.fixture
def _reader(monkeypatch):
    calls: list[str] = []

    def fake_read(cls, name):
        calls.append(name)
        if name not in PROFILES:
            raise SnowflakeAdapterError(
                f"No Snowflake connection profile {name!r}; profiles: {sorted(PROFILES)}"
            )
        return ConnectionProfile(name, "~/.snowflake/connections.toml", PROFILES[name])

    monkeypatch.setattr(SnowflakeAdapter, "read_connection_profile", classmethod(fake_read))
    monkeypatch.setattr(SnowflakeAdapter, "driver_available", classmethod(lambda cls: True))
    monkeypatch.delenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", raising=False)
    monkeypatch.delenv("SNOWFLAKE_CONNECTIONS", raising=False)
    return SimpleNamespace(calls=calls)


def _clear_snowflake_env(monkeypatch):
    for var in (
        "SNOWFLAKE_ACCOUNT",
        "SNOWFLAKE_USER",
        "SNOWFLAKE_PASSWORD",
        "SNOWFLAKE_AUTHENTICATOR",
        "SNOWFLAKE_WAREHOUSE",
        "SNOWFLAKE_DEFAULT_CONNECTION_NAME",
        "SNOWFLAKE_CONNECTIONS",
    ):
        monkeypatch.delenv(var, raising=False)


def test_flag_beats_env_beats_profile(_reader, monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_WAREHOUSE", "ENV_WH")
    adapter = SnowflakeAdapter.from_options(
        {"connection": "prod", "warehouse": "FLAG_WH"}, table_name="t"
    )
    assert adapter.warehouse == "FLAG_WH"
    adapter = SnowflakeAdapter.from_options({"connection": "prod"}, table_name="t")
    assert adapter.warehouse == "ENV_WH"
    monkeypatch.delenv("SNOWFLAKE_WAREHOUSE")
    adapter = SnowflakeAdapter.from_options({"connection": "prod"}, table_name="t")
    assert adapter.warehouse == "PROF_WH"
    assert adapter.account == "PROF_ACCT"
    assert adapter.user == "prof_user"
    assert adapter.password == SECRET


def test_connection_from_env_names_profile(_reader, monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "prod")
    adapter = SnowflakeAdapter.from_options({}, table_name="t")
    assert _reader.calls == ["prod"]
    assert adapter.account == "PROF_ACCT"
    monkeypatch.setenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "  ")
    _reader.calls.clear()
    with pytest.raises(SnowflakeAdapterError, match="is missing account"):
        SnowflakeAdapter.from_options({}, table_name="t")
    assert _reader.calls == []


def test_connection_flag_beats_env(_reader, monkeypatch):
    monkeypatch.setenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "nope")
    adapter = SnowflakeAdapter.from_options({"connection": "prod"}, table_name="t")
    assert _reader.calls == ["prod"]
    assert adapter.account == "PROF_ACCT"


def test_required_sets_per_authenticator(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_options({"authenticator": "password"}, table_name="t")
    assert str(caught.value) == (
        "Snowflake is missing account, user, password. Set each one of these ways:\n"
        "  account: --adapter-option account=…, SNOWFLAKE_ACCOUNT, or account in a connection profile\n"
        "  user: --adapter-option user=…, SNOWFLAKE_USER, or user in a connection profile\n"
        "  password (secret): SNOWFLAKE_PASSWORD, or password in a connection profile\n"
        "Name a connection profile with --adapter-option connection=…, "
        "or SNOWFLAKE_DEFAULT_CONNECTION_NAME."
    )
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "ACCT")
    with pytest.raises(SnowflakeAdapterError, match="Snowflake is missing user"):
        SnowflakeAdapter.from_options({"authenticator": "externalbrowser"}, table_name="t")
    adapter = SnowflakeAdapter.from_options(
        {"authenticator": "externalbrowser", "user": "u"}, table_name="t"
    )
    assert adapter.account == "ACCT"
    assert adapter.user == "u"
    assert adapter.password is None
    # The OAuth code flow needs no user.
    adapter = SnowflakeAdapter.from_options(
        {"authenticator": "oauth_authorization_code"}, table_name="t"
    )
    assert adapter.account == "ACCT"
    assert adapter.user is None


def test_missing_account_error_hides_profile_secret(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_options({"connection": "partial"}, table_name="t")
    assert SECRET not in str(caught.value)
    assert "Snowflake is missing account" in str(caught.value)


def test_password_flag_refused(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    with pytest.raises(SnowflakeAdapterError, match="password is a secret"):
        SnowflakeAdapter.from_options({"password": "x"}, table_name="t")


def test_unknown_option_suggests(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_options({"warehous": "WH"}, table_name="t")
    assert "Unknown Snowflake option(s): warehous (did you mean warehouse?)" in str(caught.value)


def test_invalid_authenticator_names_profile_source(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    with pytest.raises(SnowflakeAdapterError) as caught:
        SnowflakeAdapter.from_options({"connection": "badauth"}, table_name="t")
    message = str(caught.value)
    assert "Authenticator 'SNOWFLAKE_JWT' (from profile badauth" in message
    assert SECRET not in message
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "ACCT")
    monkeypatch.setenv("SNOWFLAKE_AUTHENTICATOR", "SNOWFLAKE_JWT")
    with pytest.raises(SnowflakeAdapterError, match=r"\(from SNOWFLAKE_AUTHENTICATOR\)"):
        SnowflakeAdapter.from_options({}, table_name="t")


def test_account_and_user_are_flags(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", SECRET)
    adapter = SnowflakeAdapter.from_options(
        {"account": "FLAG_ACCT", "user": "flag_user"}, table_name="t"
    )
    assert adapter.account == "FLAG_ACCT"
    assert adapter.user == "flag_user"


def test_from_options_accepts_resolved_options(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    resolved = resolve_options(
        SnowflakeAdapter.option_specs,
        adapter="Snowflake",
        flags={"connection": "prod"},
        config={},
        environ=os.environ,
        read_profile=SnowflakeAdapter.read_connection_profile,
        config_label="dataprune.yml",
    )
    adapter = SnowflakeAdapter.from_options(resolved, table_name="t")
    assert adapter.account == "PROF_ACCT"
    assert adapter.warehouse == "PROF_WH"


def _captured_connect(monkeypatch, adapter):
    """Connect kwargs from one ``_connect()`` call, with setup skipped."""
    captured: dict = {}

    def fake_connect(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    driver = SimpleNamespace(connect=fake_connect)
    monkeypatch.setitem(sys.modules, "snowflake", SimpleNamespace(connector=driver))
    monkeypatch.setitem(sys.modules, "snowflake.connector", driver)
    monkeypatch.setattr(SnowflakeAdapter, "_setup_connection", lambda self, conn: None)
    adapter._connect()
    return captured


def test_connect_kwargs_use_resolved_values_and_no_profile_name(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    adapter = SnowflakeAdapter.from_options({"connection": "prod"}, table_name="t")
    kwargs = _captured_connect(monkeypatch, adapter)
    assert kwargs == {
        "account": "PROF_ACCT",
        "user": "prof_user",
        "password": SECRET,
        "warehouse": "PROF_WH",
        "database": "PROF_DB",
        "schema": "PROF_SCH",
        "role": "PROF_ROLE",
        "paramstyle": "pyformat",
    }
    assert "connection_name" not in kwargs


def test_browser_mode_never_passes_password(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    monkeypatch.setenv("SNOWFLAKE_AUTHENTICATOR", "externalbrowser")
    adapter = SnowflakeAdapter.from_options({"connection": "prod"}, table_name="t")
    assert adapter.password is None
    kwargs = _captured_connect(monkeypatch, adapter)
    assert "password" not in kwargs
    assert "connection_name" not in kwargs
    assert kwargs["authenticator"] == "EXTERNALBROWSER"
    assert kwargs["user"] == "prof_user"


def test_oauth_mode_kwargs_omit_user_and_password(_reader, monkeypatch):
    _clear_snowflake_env(monkeypatch)
    adapter = SnowflakeAdapter.from_options({"connection": "oauthprof"}, table_name="t")
    kwargs = _captured_connect(monkeypatch, adapter)
    assert kwargs["account"] == "OAUTH_ACCT"
    assert kwargs["authenticator"] == "OAUTH_AUTHORIZATION_CODE"
    assert "user" not in kwargs
    assert "password" not in kwargs
    assert "connection_name" not in kwargs

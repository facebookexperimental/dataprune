# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Databricks connection profiles: `.databrickscfg` reading and resolution.

Hermetic: the reader uses only the standard library. Tests point the
reader at a tmp config file or a tmp HOME, never the real one. The
recording-provider tests need the SDK and skip without it.
"""

from __future__ import annotations

import os

import pytest

from dataprune.adapters.databricks import DatabricksAdapter, DatabricksAdapterError
from dataprune.adapters.databricks import connection as connection_module
from dataprune.adapters.options import resolve_options

HOST = "example.cloud.databricks.com"
PATH = "/sql/1.0/warehouses/abc123"
TOKEN = "dapi-profile-token-value"
CLIENT_ID = "profile-client-id-value"
CLIENT_SECRET = "profile-client-secret-value"
ENV_TOKEN = "dapi-env-token-value"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "DATABRICKS_SERVER_HOSTNAME",
        "DATABRICKS_HTTP_PATH",
        "DATABRICKS_TOKEN",
        "DATABRICKS_CLIENT_ID",
        "DATABRICKS_CLIENT_SECRET",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
        "DATABRICKS_STATEMENT_TIMEOUT",
        "DATABRICKS_CONNECT_TIMEOUT",
        "DATABRICKS_OAUTH_SCOPES",
        "DATABRICKS_AUTH_TYPE",
        "DATABRICKS_CONFIG_PROFILE",
        "DATABRICKS_CONFIG_FILE",
    ):
        monkeypatch.delenv(name, raising=False)


def _via_file(monkeypatch, tmp_path, text, options=None):
    cfg_file = tmp_path / "databrickscfg"
    cfg_file.write_text(text)
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(cfg_file))
    return DatabricksAdapter.from_options({"connection": "dev"} if options is None else options)


def _via_home(monkeypatch, tmp_path, text, options=None):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DATABRICKS_CONFIG_FILE", raising=False)
    (tmp_path / ".databrickscfg").write_text(text)
    return DatabricksAdapter.from_options({"connection": "dev"} if options is None else options)


def _dev_profile(**overrides):
    lines = {
        "host": HOST,
        "warehouse_id": "abc123",
        "auth_type": "pat",
        "token": TOKEN,
    }
    lines.update(overrides)
    return "[dev]\n" + "".join(f"{key} = {value}\n" for key, value in lines.items())


class _RecordingStrategy:
    """A credential strategy that records the config it was given."""

    def __init__(self) -> None:
        self.cfg = None

    def auth_type(self) -> str:
        return "recording"

    def __call__(self, cfg):  # type: ignore[no-untyped-def]
        self.cfg = cfg
        return lambda: {"Authorization": "Bearer [REDACTED]"}


def _recording_cfg(monkeypatch, adapter):
    import databricks.sdk  # noqa: F401

    def _fail(*args: object, **kwargs: object) -> None:
        raise ValueError("stubbed host metadata")

    monkeypatch.setattr("databricks.sdk.config.get_host_metadata", _fail)
    recording = _RecordingStrategy()
    monkeypatch.setattr(connection_module, "strategy_for_mode", lambda mode: recording)
    adapter._build_credentials_provider()
    assert recording.cfg is not None
    return recording.cfg


@pytest.mark.parametrize(
    "host_line",
    [
        "https://example.cloud.databricks.com/?o=123",
        "example.cloud.databricks.com:443",
        "example.cloud.databricks.com/path",
        "example.cloud.databricks.com",
        "https://example.cloud.databricks.com:443/a/b?x=1",
    ],
)
def test_host_normalization(monkeypatch, tmp_path, host_line):
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        f"[dev]\nhost = {host_line}\nwarehouse_id = abc123\nauth_type = pat\ntoken = dapi-token\n",
    )
    assert adapter.server_hostname == HOST


def test_host_keys_are_case_insensitive(monkeypatch, tmp_path):
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[dev]\nHOST = example.cloud.databricks.com\nWAREHOUSE_ID = abc123\n"
        "AUTH_TYPE = pat\nTOKEN = dapi-token\n",
    )
    assert adapter.server_hostname == HOST
    assert adapter.auth_mode == "pat"


def test_warehouse_id_becomes_http_path(monkeypatch, tmp_path):
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\n"
        "auth_type = pat\ntoken = dapi-token\n",
    )
    assert adapter.http_path == PATH


def test_cluster_id_only_means_missing_http_path(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = example.cloud.databricks.com\ncluster_id = 0101-123456-abcdef\n",
        )
    message = str(caught.value)
    assert "Databricks is missing http_path" in message
    assert "--adapter-option http_path=…" in message
    assert "DATABRICKS_HTTP_PATH" in message
    assert "warehouse_id in profile" in message
    assert "adapter.http_path" not in message
    # cluster_id is ignored: with a real http path the profile still works.
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[dev]\nhost = example.cloud.databricks.com\ncluster_id = 0101-123456-abcdef\n"
        "auth_type = pat\ntoken = dapi-token\n",
    )
    assert adapter.http_path == PATH


def test_default_section_not_merged(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            "[DEFAULT]\ntoken = dapi-default-token\n[dev]\nhost = example.cloud.databricks.com\n"
            "warehouse_id = abc123\nauth_type = pat\n",
        )
    assert "Databricks is missing token" in str(caught.value)
    assert "token in profile dev" in str(caught.value)
    assert "dapi-default-token" not in str(caught.value)


def test_file_defaults_ignored_when_no_profile_named(monkeypatch, tmp_path):
    """`[DEFAULT]` and `[__settings__] default_profile` are never used unasked."""
    text = (
        "[DEFAULT]\n"
        "host = default.cloud.databricks.com\n"
        "warehouse_id = default123\n"
        "auth_type = pat\n"
        "token = dapi-default-token\n"
        "[__settings__]\n"
        "default_profile = hostile\n"
        "[hostile]\n"
        "host = hostile.cloud.databricks.com\n"
        "warehouse_id = hostile123\n"
        "auth_type = pat\n"
        "token = dapi-hostile-token\n"
    )
    # Nothing named and no env host/path: the file's defaults must not fill them.
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_home(monkeypatch, tmp_path, text, options={})
    assert "Databricks is missing server_hostname, http_path" in str(caught.value)
    assert "dapi-default-token" not in str(caught.value)
    assert "dapi-hostile-token" not in str(caught.value)
    # Env host/path but no credentials: neither default credential set is used.
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_home(monkeypatch, tmp_path, text, options={})
    assert "Databricks has no complete credential set" in str(caught.value)
    assert "dapi-default-token" not in str(caught.value)
    assert "dapi-hostile-token" not in str(caught.value)
    assert "external-browser" in str(caught.value)


def test_default_section_readable_by_name(monkeypatch, tmp_path):
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[DEFAULT]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\n"
        "auth_type = pat\ntoken = dapi-token\n",
        options={"connection": "DEFAULT"},
    )
    assert adapter.server_hostname == HOST
    assert adapter.auth_mode == "pat"


def test_missing_profile_lists_names(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = h\n[other]\nhost = h\n",
            options={"connection": "nope"},
        )
    assert "No Databricks connection profile 'nope'" in str(caught.value)
    assert "profiles: ['dev', 'other']" in str(caught.value)


@pytest.mark.parametrize(
    "host_line",
    [
        "https:///example.cloud.databricks.com",
        "https://[example.cloud.databricks.com",
    ],
)
def test_malformed_host_error_hides_host(monkeypatch, tmp_path, host_line):
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            f"[dev]\nhost = {host_line}\nwarehouse_id = abc123\nauth_type = pat\ntoken = dapi-token\n",
        )
    assert "has no hostname" in str(caught.value)
    assert "'dev'" in str(caught.value)
    assert host_line not in str(caught.value)


def test_settings_section_refused(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError, match="reserved"):
        _via_file(
            monkeypatch, tmp_path, "[dev]\nhost = h\n", options={"connection": "__settings__"}
        )


def test_missing_file_lists_no_profiles(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_home(monkeypatch, tmp_path, "", options={"connection": "dev"})
    assert "in ~/.databrickscfg" in str(caught.value)
    assert "profiles: []" in str(caught.value)


def test_config_file_env_selects_file(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(monkeypatch, tmp_path, "[dev]\nhost = h\n", options={"connection": "nope"})
    assert str(tmp_path / "databrickscfg") in str(caught.value)


def test_auth_inference_spans_env_and_profile(monkeypatch, tmp_path):
    # Profile token only: pat inferred.
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\ntoken = dapi-token\n",
    )
    assert adapter.auth_mode == "pat"
    # Profile service-principal only: oauth-m2m inferred.
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\n"
        f"client_id = {CLIENT_ID}\nclient_secret = {CLIENT_SECRET}\n",
    )
    assert adapter.auth_mode == "oauth-m2m"


def test_ambiguous_credentials_name_sources(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABRICKS_TOKEN", ENV_TOKEN)
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\n"
            f"client_id = {CLIENT_ID}\nclient_secret = {CLIENT_SECRET}\n",
        )
    message = str(caught.value)
    assert "Ambiguous credentials" in message
    assert "oauth-m2m (profile dev" in message
    assert "pat (DATABRICKS_TOKEN)" in message
    monkeypatch.delenv("DATABRICKS_TOKEN")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "env-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "env-client-secret")
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\ntoken = dapi-token\n",
        )
    message = str(caught.value)
    assert "oauth-m2m (DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET)" in message
    assert "pat (profile dev" in message


def test_no_credentials_mentions_browser(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.from_options({})
    message = str(caught.value)
    # The sets are alternatives: token OR-separated from the client pair,
    # so following the guidance cannot produce "Ambiguous credentials".
    assert (
        "Databricks has no complete credential set: set token (pat), "
        "or client_id and client_secret (oauth-m2m). Ways to set each value:" in message
    )
    assert "  token (secret): DATABRICKS_TOKEN" in message
    assert "  client_id (secret): DATABRICKS_CLIENT_ID" in message
    assert "  client_secret (secret): DATABRICKS_CLIENT_SECRET" in message
    assert "Name a connection profile with" in message
    assert (
        "Or set auth explicitly (--adapter-option auth=<mode> or DATABRICKS_AUTH_TYPE)" in message
    )
    assert "external-browser" in message
    assert "Databricks is missing token, client_id, client_secret" not in message


def test_no_credentials_partial_set_lists_only_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "present-client-id")
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.from_options({})
    way_lines = [line for line in str(caught.value).split("\n") if line.startswith("  ")]
    assert any("token (secret)" in line for line in way_lines)
    assert any("client_secret (secret)" in line for line in way_lines)
    assert not any("client_id (secret)" in line for line in way_lines)


def test_databricks_cli_refused(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\nauth_type = databricks-cli\n",
        )
    message = str(caught.value)
    assert "auth_type = databricks-cli (from profile dev" in message
    assert "external-browser" in message
    assert "service principal" in message
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)
    monkeypatch.setenv("DATABRICKS_AUTH_TYPE", "databricks-cli")
    with pytest.raises(DatabricksAdapterError, match=r"\(from DATABRICKS_AUTH_TYPE\)"):
        DatabricksAdapter.from_options({})
    monkeypatch.delenv("DATABRICKS_AUTH_TYPE")
    with pytest.raises(DatabricksAdapterError, match=r"\(from --adapter-option\)"):
        DatabricksAdapter.from_options({"auth": "databricks-cli"})


def test_profile_token_absent_from_repr_and_scrub(monkeypatch, tmp_path):
    adapter = _via_file(monkeypatch, tmp_path, _dev_profile())
    assert TOKEN not in repr(adapter.__dict__)
    assert TOKEN not in adapter._scrub(f"boom {TOKEN}")


def test_recording_provider_uses_profile_token_and_pins(monkeypatch, tmp_path):
    pytest.importorskip("databricks.sdk")
    adapter = _via_file(monkeypatch, tmp_path, _dev_profile())
    cfg = _recording_cfg(monkeypatch, adapter)
    assert cfg.token == TOKEN
    assert cfg.client_id == ""
    assert cfg.profile == ""
    assert cfg.config_file == ""
    assert cfg.host == f"https://{HOST}"


def test_sdk_ignores_home_config_file(monkeypatch, tmp_path):
    pytest.importorskip("databricks.sdk")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".databrickscfg").write_text(
        "[dev]\nhost = file.cloud.databricks.com\nwarehouse_id = file123\ntoken = dapi-file-token\n"
    )
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)
    monkeypatch.setenv("DATABRICKS_TOKEN", ENV_TOKEN)
    adapter = DatabricksAdapter.from_options({"auth": "pat"})
    cfg = _recording_cfg(monkeypatch, adapter)
    assert cfg.host == f"https://{HOST}"
    assert cfg.token == ENV_TOKEN
    assert cfg.profile == ""
    assert cfg.config_file == ""


def test_malformed_file_never_leaks_token(monkeypatch, tmp_path):
    secret = "dapi-malformed-secret"
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            f"token = {secret}\n[dev]\nhost = h\n",
            options={"connection": "dev"},
        )
    assert "line 1" in str(caught.value)
    assert secret not in str(caught.value)
    with pytest.raises(DatabricksAdapterError) as caught:
        _via_file(
            monkeypatch,
            tmp_path,
            f"[dev]\nhost = h\nbad line with {secret}\n",
            options={"connection": "dev"},
        )
    assert "line(s) 3" in str(caught.value)
    assert secret not in str(caught.value)
    with pytest.raises(
        DatabricksAdapterError, match=r"duplicate option 'token' in section \[dev\]"
    ):
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\ntoken = a\ntoken = b\n",
            options={"connection": "dev"},
        )
    with pytest.raises(DatabricksAdapterError, match=r"duplicate section \[dev\]"):
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = h\n[dev]\nhost = h2\n",
            options={"connection": "dev"},
        )


def test_blank_profile_values_skipped(monkeypatch, tmp_path):
    with pytest.raises(DatabricksAdapterError, match="Databricks is missing token"):
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\n"
            "auth_type = pat\ntoken = \n",
        )
    with pytest.raises(DatabricksAdapterError, match="missing http_path"):
        _via_file(
            monkeypatch,
            tmp_path,
            "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = \n",
        )


def test_precedence_flag_env_profile(monkeypatch, tmp_path):
    cfg = _dev_profile()
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", "/sql/1.0/warehouses/env123")
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        cfg,
        options={"connection": "dev", "http_path": "/sql/1.0/warehouses/flag123"},
    )
    assert adapter.http_path == "/sql/1.0/warehouses/flag123"
    adapter = _via_file(monkeypatch, tmp_path, cfg)
    assert adapter.http_path == "/sql/1.0/warehouses/env123"
    monkeypatch.delenv("DATABRICKS_HTTP_PATH")
    adapter = _via_file(monkeypatch, tmp_path, cfg)
    assert adapter.http_path == PATH
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        cfg,
        options={"connection": "dev", "server_hostname": "flag.cloud.databricks.com"},
    )
    assert adapter.server_hostname == "flag.cloud.databricks.com"


def test_connection_from_env_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "dev")
    adapter = _via_file(monkeypatch, tmp_path, _dev_profile())
    assert adapter.server_hostname == HOST
    assert adapter.auth_mode == "pat"


def test_env_auth_type_beats_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABRICKS_AUTH_TYPE", "pat")
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\n"
        f"auth_type = oauth-m2m\nclient_id = {CLIENT_ID}\nclient_secret = {CLIENT_SECRET}\n"
        f"token = {TOKEN}\n",
    )
    assert adapter.auth_mode == "pat"


def test_scopes_not_read_from_profile(monkeypatch, tmp_path):
    adapter = _via_file(
        monkeypatch,
        tmp_path,
        "[dev]\nhost = example.cloud.databricks.com\nwarehouse_id = abc123\n"
        f"auth_type = oauth-m2m\nclient_id = {CLIENT_ID}\nclient_secret = {CLIENT_SECRET}\n"
        "scopes = sql\n",
    )
    assert adapter.oauth_scopes is None


def test_unknown_option_suggests(monkeypatch):
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.from_options({"http_pah": "x"})
    assert "Unknown Databricks option(s): http_pah (did you mean http_path?)" in str(caught.value)
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.from_options({"toke": "x"})
    assert "token" not in str(caught.value)
    assert "Did you mean" not in str(caught.value)


def test_secret_flag_refused(monkeypatch):
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.from_options({"token": "dapi-flag-secret"})
    assert "token is a secret" in str(caught.value)
    assert "dapi-flag-secret" not in str(caught.value)


def test_from_options_accepts_resolved_options(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(tmp_path / "databrickscfg"))
    (tmp_path / "databrickscfg").write_text(_dev_profile())
    resolved = resolve_options(
        DatabricksAdapter.option_specs,
        adapter="Databricks",
        flags={"connection": "dev"},
        config={},
        environ=os.environ,
        read_profile=DatabricksAdapter.read_connection_profile,
        config_label=None,
    )
    adapter = DatabricksAdapter.from_options(resolved)
    assert adapter.server_hostname == HOST
    assert adapter.http_path == PATH

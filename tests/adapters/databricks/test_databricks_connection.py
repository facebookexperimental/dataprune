# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Connection, auth selection, allowlist, scrubbing and session tests.

No network, no browser, no Databricks packages: auth selection is pure,
and every live path runs against the canned cursor in
``tests/databricks_canned.py``, except the TLS pre-check, which opens
TLS connections to localhost.
"""

import logging
import os
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import types
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler

import pytest
from databricks_canned import CannedConnection, executed_sql, inventory_handler, make_adapter

from dataprune.adapters.databricks import DatabricksAdapter, DatabricksAdapterError
from dataprune.adapters.databricks.connection import (
    _check_tls,
    _https_proxy_applies,
    _sdk_tls_context,
    _tls_handshake,
    allowlist_refusal,
    install_log_scrubbing,
    map_driver_error,
    resolve_auth_mode,
    scrub_text,
    sqlglot_refusal,
)
from dataprune.adapters.databricks.statements import (
    COLUMNS_SQL,
    IDENTITY_SQL,
    LINEAGE_STATEMENTS,
    RECENCY_SQL,
    TABLE_META_SQL,
    USAGE_COUNT_STATEMENTS,
    USAGE_GATE_STATEMENTS,
    WAREHOUSE_CLOCK_SQL,
)
from dataprune.adapters.protocols import ScanContext

_SCAN_NOW = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)
_SCAN_TODAY = _SCAN_NOW.astimezone().date()


HOST = "example.cloud.databricks.com"
PATH = "/sql/1.0/warehouses/abc123"
TOKEN = "dapi-fake-token-value-12345"
SECRET = "fake-oauth-secret-value-67890"
CLIENT_ID = "fake-client-id-abcdef-123456"
EMAIL = "someone@example.org"


@pytest.fixture(autouse=True)
def _clean_databricks_env(monkeypatch):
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
        "DATABRICKS_CONFIG_PROFILE",
        "DATABRICKS_CONFIG_FILE",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "CI",
        "SSH_CONNECTION",
        "SSH_TTY",
    ):
        monkeypatch.delenv(name, raising=False)


def _set_credential_env(monkeypatch, *, token=False, oauth=False):
    if token:
        monkeypatch.setenv("DATABRICKS_TOKEN", TOKEN)
    if oauth:
        monkeypatch.setenv("DATABRICKS_CLIENT_ID", CLIENT_ID)
        monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", SECRET)


def _base_env(monkeypatch):
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)


# --- auth selection ---------------------------------------------------------


def test_resolve_auth_explicit_modes(monkeypatch):
    _set_credential_env(monkeypatch, token=True)
    assert resolve_auth_mode("pat") == "pat"
    _set_credential_env(monkeypatch, oauth=True)
    assert resolve_auth_mode("oauth-m2m") == "oauth-m2m"
    assert resolve_auth_mode("external-browser") == "external-browser"


def test_resolve_auth_rejects_unknown_mode():
    with pytest.raises(DatabricksAdapterError, match="Invalid auth mode"):
        resolve_auth_mode("saml")


def test_resolve_auth_explicit_needs_its_credentials(monkeypatch):
    with pytest.raises(DatabricksAdapterError, match="DATABRICKS_TOKEN"):
        resolve_auth_mode("pat")
    with pytest.raises(DatabricksAdapterError, match="DATABRICKS_CLIENT_SECRET"):
        resolve_auth_mode("oauth-m2m")


def test_resolve_auth_infers_single_credential_set(monkeypatch):
    _set_credential_env(monkeypatch, token=True)
    assert resolve_auth_mode(None) == "pat"
    _set_credential_env(monkeypatch, oauth=True)
    with pytest.raises(DatabricksAdapterError, match="Ambiguous"):
        resolve_auth_mode(None)


def test_resolve_auth_missing_names_options(monkeypatch):
    with pytest.raises(DatabricksAdapterError, match="external-browser"):
        resolve_auth_mode(None)


def test_resolve_auth_browser_never_inferred(monkeypatch):
    with pytest.raises(DatabricksAdapterError):
        resolve_auth_mode(None)


# --- from_options -----------------------------------------------------------


def test_from_options_rejects_unknown_options(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, token=True)
    with pytest.raises(DatabricksAdapterError, match="Unknown Databricks option"):
        DatabricksAdapter.from_options({"warehouse": "x"})
    # Options accepted before but without effect are refused, not ignored.
    for stale in ("keep_alive_tag", "pii_tag_keys", "latency_hours", "lineage_lookback_days"):
        with pytest.raises(DatabricksAdapterError, match="Unknown Databricks option"):
            DatabricksAdapter.from_options({stale: "x"})


def test_from_options_requires_host_and_path(monkeypatch):
    _set_credential_env(monkeypatch, token=True)
    with pytest.raises(DatabricksAdapterError, match="DATABRICKS_SERVER_HOSTNAME"):
        DatabricksAdapter.from_options({})


def test_from_options_validates_values(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, token=True)
    with pytest.raises(DatabricksAdapterError, match="Invalid statement_timeout"):
        DatabricksAdapter.from_options({"statement_timeout": "soon"})
    with pytest.raises(DatabricksAdapterError, match="Invalid statement_timeout"):
        DatabricksAdapter.from_options({"statement_timeout": "200000"})
    with pytest.raises(DatabricksAdapterError, match="Invalid connect_timeout"):
        DatabricksAdapter.from_options({"connect_timeout": "0"})


@pytest.mark.parametrize(
    ("key", "raw"),
    [
        ("statement_timeout", "١٢"),
        ("statement_timeout", "+60"),
        ("statement_timeout", "1_0"),
        ("connect_timeout", "١٢"),
        ("connect_timeout", "+60"),
        ("connect_timeout", "1_0"),
    ],
)
def test_from_options_refuses_non_ascii_timeout_spellings(monkeypatch, key, raw):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, token=True)
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter.from_options({key: raw})
    message = str(caught.value)
    assert key in message
    assert "--adapter-option" in message


def test_from_options_accepts_timeout_edges(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, token=True)
    adapter = DatabricksAdapter.from_options(
        {"statement_timeout": "0", "connect_timeout": "1"},
    )
    assert adapter.statement_timeout == 0
    assert adapter.connect_timeout == 1
    adapter = DatabricksAdapter.from_options(
        {"statement_timeout": "172800", "connect_timeout": "600"},
    )
    assert adapter.statement_timeout == 172800
    assert adapter.connect_timeout == 600


@pytest.mark.parametrize(
    ("key", "bounds", "bad"),
    [
        ("statement_timeout", "0 to 172800", -5),
        ("statement_timeout", "0 to 172800", 172801),
        ("statement_timeout", "0 to 172800", 10**9),
        ("statement_timeout", "0 to 172800", True),
        ("statement_timeout", "0 to 172800", 1.5),
        ("statement_timeout", "0 to 172800", "5"),
        ("connect_timeout", "1 to 600", -5),
        ("connect_timeout", "1 to 600", 0),
        ("connect_timeout", "1 to 600", 601),
        ("connect_timeout", "1 to 600", 10**9),
        ("connect_timeout", "1 to 600", None),
        ("connect_timeout", "1 to 600", True),
        ("connect_timeout", "1 to 600", 1.5),
        ("connect_timeout", "1 to 600", "5"),
    ],
)
def test_constructor_refuses_timeouts_out_of_bounds(key, bounds, bad):
    with pytest.raises(DatabricksAdapterError) as caught:
        DatabricksAdapter(**{key: bad})
    message = str(caught.value)
    assert key in message
    assert "from the constructor" in message
    assert bounds in message


def test_constructor_accepts_timeout_edges_defaults_and_unset():
    adapter = DatabricksAdapter()
    assert adapter.statement_timeout == 300
    assert adapter.connect_timeout == 60
    adapter = DatabricksAdapter(statement_timeout=None)
    assert adapter.statement_timeout is None
    adapter = DatabricksAdapter(statement_timeout=0, connect_timeout=1)
    assert adapter.statement_timeout == 0
    assert adapter.connect_timeout == 1
    adapter = DatabricksAdapter(statement_timeout=172800, connect_timeout=600)
    assert adapter.statement_timeout == 172800
    assert adapter.connect_timeout == 600


def test_from_options_reads_options_and_env(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    adapter = DatabricksAdapter.from_options(
        {
            "auth": "oauth-m2m",
            "catalog": "Main",
            "statement_timeout": "60",
            "connect_timeout": "15",
        },
    )
    assert adapter.auth_mode == "oauth-m2m"
    assert adapter.catalog == "main"
    assert adapter.statement_timeout == 60
    assert adapter.connect_timeout == 15


def test_from_options_oauth_scopes_option_beats_env(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    monkeypatch.setenv("DATABRICKS_OAUTH_SCOPES", "sql:read")
    adapter = DatabricksAdapter.from_options(
        {"auth": "oauth-m2m", "oauth_scopes": "sql:read:restricted-query"},
    )
    assert adapter.oauth_scopes == ("sql:read:restricted-query",)


def test_from_options_oauth_scopes_env_used_when_option_absent(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    monkeypatch.setenv("DATABRICKS_OAUTH_SCOPES", "sql:read")
    adapter = DatabricksAdapter.from_options({"auth": "oauth-m2m"})
    assert adapter.oauth_scopes == ("sql:read",)


def test_from_options_oauth_scopes_blank_option_falls_back_to_env(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    monkeypatch.setenv("DATABRICKS_OAUTH_SCOPES", "sql:read")
    adapter = DatabricksAdapter.from_options({"auth": "oauth-m2m", "oauth_scopes": "   "})
    assert adapter.oauth_scopes == ("sql:read",)


def test_from_options_oauth_scopes_blank_env_means_unset(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    monkeypatch.setenv("DATABRICKS_OAUTH_SCOPES", "   ")
    adapter = DatabricksAdapter.from_options({"auth": "oauth-m2m"})
    assert adapter.oauth_scopes is None


def test_from_options_oauth_scopes_parses_space_and_comma(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    adapter = DatabricksAdapter.from_options(
        {"auth": "oauth-m2m", "oauth_scopes": "sql:read, sql offline_access sql"},
    )
    assert adapter.oauth_scopes == ("sql:read", "sql", "offline_access")


@pytest.mark.parametrize(
    "invalid",
    ["sql::read", "sql:read!", ",", "sql:read, bad!scope", "-sql", "sql:"],
)
def test_from_options_oauth_scopes_rejects_invalid(monkeypatch, invalid):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    with pytest.raises(DatabricksAdapterError, match="Invalid oauth_scopes"):
        DatabricksAdapter.from_options({"auth": "oauth-m2m", "oauth_scopes": invalid})


def test_oauth_scopes_warns_once_for_other_modes(monkeypatch):
    import warnings

    import dataprune.adapters.databricks as package

    monkeypatch.setattr(package, "_OAUTH_SCOPES_IGNORED_WARNED", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DatabricksAdapter(
            server_hostname=HOST, http_path=PATH, auth_mode="pat", oauth_scopes=("sql:read",)
        )
        DatabricksAdapter(
            server_hostname=HOST,
            http_path=PATH,
            auth_mode="external-browser",
            oauth_scopes=("sql:read",),
        )
    assert len(caught) == 1
    assert "only applies to auth='oauth-m2m'" in str(caught[0].message)
    assert "ignoring it for auth='pat'" in str(caught[0].message)


def test_oauth_scopes_does_not_warn_for_m2m(monkeypatch):
    import warnings

    import dataprune.adapters.databricks as package

    monkeypatch.setattr(package, "_OAUTH_SCOPES_IGNORED_WARNED", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DatabricksAdapter(
            server_hostname=HOST,
            http_path=PATH,
            auth_mode="oauth-m2m",
            oauth_scopes=("sql:read",),
        )
    assert caught == []


def test_from_options_oauth_scopes_invalid_env_names_env(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, oauth=True)
    monkeypatch.setenv("DATABRICKS_OAUTH_SCOPES", "bad!scope")
    with pytest.raises(DatabricksAdapterError, match="Invalid DATABRICKS_OAUTH_SCOPES"):
        DatabricksAdapter.from_options({"auth": "oauth-m2m"})


def test_from_options_hostname_and_path_validation(monkeypatch):
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", "https://example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)
    _set_credential_env(monkeypatch, token=True)
    with pytest.raises(DatabricksAdapterError, match="bare hostname"):
        DatabricksAdapter.from_options({})
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", "warehouses/abc")
    with pytest.raises(DatabricksAdapterError, match="SQL warehouse path"):
        DatabricksAdapter.from_options({})


def test_legacy_endpoints_http_path_is_accepted(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, token=True)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", "/sql/1.0/endpoints/abc123")
    adapter = DatabricksAdapter.from_options({})
    assert adapter.http_path == "/sql/1.0/endpoints/abc123"


def test_cluster_http_path_is_refused(monkeypatch):
    _base_env(monkeypatch)
    _set_credential_env(monkeypatch, token=True)
    monkeypatch.setenv(
        "DATABRICKS_HTTP_PATH", "/sql/protocolv1/o/1234567890123456/1234-123456-abc123"
    )
    with pytest.raises(DatabricksAdapterError, match="SQL warehouse path"):
        DatabricksAdapter.from_options({})


# --- allowlist --------------------------------------------------------------


def test_allowlist_accepts_adapter_templates():
    assert allowlist_refusal("SET STATEMENT_TIMEOUT = 300") is None
    assert allowlist_refusal("set statement_timeout = 0") is None
    assert allowlist_refusal("SELECT current_user(), current_catalog(), current_schema()") is None
    assert allowlist_refusal(TABLE_META_SQL) is None
    assert allowlist_refusal(COLUMNS_SQL) is None
    assert allowlist_refusal(RECENCY_SQL) is None
    for template in USAGE_GATE_STATEMENTS:
        assert allowlist_refusal(template) is None
    for template in USAGE_COUNT_STATEMENTS:
        assert allowlist_refusal(template) is None
    for sql in LINEAGE_STATEMENTS:
        assert allowlist_refusal(sql) is None
    assert allowlist_refusal(TABLE_META_SQL + ";") is None
    assert allowlist_refusal("  " + TABLE_META_SQL.replace("  ", "   ")) is None


def test_canned_handler_raises_on_unknown_statement():
    with pytest.raises(ValueError, match="Unhandled statement"):
        inventory_handler()("SELECT 1", {})


def test_allowlist_refuses_non_templates():
    for sql in (
        "SELECT table_type FROM system.information_schema.tables WHERE table_catalog = :cat",
        "WITH t AS (SELECT 1 AS x FROM system.information_schema.tables) SELECT x FROM t",
        "SELECT 1",
        "DROP TABLE main.demo.t",
        "DESCRIBE TABLE main.demo.t",
        "USE CATALOG main",
        "GRANT SELECT ON TABLE main.demo.t TO someone",
    ):
        assert allowlist_refusal(sql) is not None


@pytest.mark.parametrize(
    "sql",
    [
        # Comma join: a second table after a comma is not after FROM/JOIN.
        "SELECT a FROM system.information_schema.tables, main.demo.secret",
        # Parenthesised target.
        "SELECT a FROM system.information_schema.tables JOIN (main.demo.secret) ON true",
        # Comment instead of whitespace.
        "SELECT a FROM system.information_schema.tables WHERE EXISTS (SELECT 1 FROM/**/main.demo.secret)",
        # WINDOW alias taken for a table.
        "SELECT a FROM system.information_schema.tables JOIN w ON true WINDOW w AS (SELECT 1)",
    ],
)
def test_sqlglot_refuses_bypass_shapes(sql):
    assert sqlglot_refusal(sql) is not None


def test_sqlglot_allows_system_tables_and_ctes():
    assert (
        sqlglot_refusal(
            "SELECT a FROM system.information_schema.tables "
            "JOIN system.information_schema.columns ON true"
        )
        is None
    )
    assert (
        sqlglot_refusal(
            "WITH t AS (SELECT 1 AS x FROM system.information_schema.tables) SELECT x FROM t"
        )
        is None
    )


def test_fetch_refuses_bypass_without_executing():
    adapter, connection = make_adapter()
    with pytest.raises(DatabricksAdapterError, match="Refused statement"):
        adapter._fetch("SELECT a FROM system.information_schema.tables, main.demo.secret")
    assert executed_sql(connection) == [
        "SET STATEMENT_TIMEOUT = 300",
        "SELECT current_user(), current_catalog(), current_schema()",
    ]


def test_raw_execute_on_refuses_non_templates_without_executing():
    adapter, connection = make_adapter()
    conn = adapter._connect()
    with pytest.raises(DatabricksAdapterError, match="Refused statement"):
        adapter._raw_execute_on(conn, "DROP TABLE main.demo.t")
    assert executed_sql(connection) == [
        "SET STATEMENT_TIMEOUT = 300",
        "SELECT current_user(), current_catalog(), current_schema()",
    ]


def test_clock_check_refuses_when_its_statement_leaves_the_allowlist(monkeypatch):
    import dataprune.adapters.databricks.connection as connection_mod

    adapter, connection = make_adapter()
    monkeypatch.setattr(
        connection_mod,
        "ALLOWED_STATEMENTS",
        tuple(
            template
            for template in connection_mod.ALLOWED_STATEMENTS
            if template != WAREHOUSE_CLOCK_SQL
        ),
    )
    with pytest.raises(DatabricksAdapterError, match="Refused statement"):
        adapter.get_column_usage("main.demo.wide_events", 7)
    assert "unix_micros" not in "".join(executed_sql(connection))


# --- session safety ---------------------------------------------------------


def test_session_sets_timeout_reads_identity_and_close_owns():
    adapter, connection = make_adapter()
    adapter.get_all_columns("main.demo.wide_events")
    sql = executed_sql(connection)
    assert sql[0].startswith("SET STATEMENT_TIMEOUT = 300")
    assert "current_user()" in sql[1]
    # The first read checks the warehouse clock before the statement.
    assert sql[2] == WAREHOUSE_CLOCK_SQL
    assert "system.information_schema" in sql[3]
    adapter.close()
    assert connection.closed


def test_injected_connection_is_not_closed():
    connection = CannedConnection(inventory_handler())
    adapter = DatabricksAdapter(
        connection=connection,
        server_hostname=HOST,
        http_path=PATH,
        auth_mode="pat",
    )
    adapter.get_all_columns("main.demo.wide_events")
    adapter.close()
    assert not connection.closed


def test_timeout_failure_drops_connection():
    adapter, connection = make_adapter(
        inventory_handler(fail_on="SET STATEMENT_TIMEOUT", fail_with=RuntimeError("timeout boom")),
    )
    with pytest.raises(DatabricksAdapterError):
        adapter.get_all_columns("main.demo.wide_events")
    assert connection.closed
    assert adapter._connection is None


def test_identity_bad_shape_drops_connection():
    def handle(sql, params):
        if "CURRENT_USER()" in sql.upper():
            return []
        return inventory_handler()(sql, params)

    adapter, connection = make_adapter(handle)
    with pytest.raises(DatabricksAdapterError, match="Identity read"):
        adapter.get_all_columns("main.demo.wide_events")
    assert connection.closed


def test_browser_mode_refuses_without_tty(monkeypatch):
    monkeypatch.setenv("CI", "true")
    adapter = DatabricksAdapter(
        server_hostname=HOST,
        http_path=PATH,
        auth_mode="external-browser",
    )
    with pytest.raises(DatabricksAdapterError, match="local browser"):
        adapter._build_credentials_provider()


def test_browser_mode_refuses_over_ssh(monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 22 10.0.0.2 1234")
    adapter = DatabricksAdapter(
        server_hostname=HOST,
        http_path=PATH,
        auth_mode="external-browser",
    )
    with pytest.raises(DatabricksAdapterError, match="local browser"):
        adapter._build_credentials_provider()


# --- scrubbing --------------------------------------------------------------


def test_scrub_text_redacts_every_category():
    text = (
        f"failed at {HOST} path {PATH} token {TOKEN} secret {SECRET} "
        f"client {CLIENT_ID} by {EMAIL} Bearer {TOKEN} Authorization: Bearer {TOKEN} "
        "workspace_id=1234567890123456 and /sql/1.0/warehouses/xyz-123"
    )
    scrubbed = scrub_text(text, hostname=HOST, http_path=PATH, secrets=(TOKEN, SECRET, CLIENT_ID))
    for secret in (HOST, PATH, TOKEN, SECRET, CLIENT_ID, EMAIL, "1234567890123456", "xyz-123"):
        assert secret not in scrubbed
    assert "<workspace-host>" in scrubbed
    assert "<email>" in scrubbed


def test_scrub_text_redacts_cloud_host_patterns():
    for host in (
        "dbc-123.cloud.databricks.com",
        "dbc-123.cloud.databricks.us",
        "adb-123.azuredatabricks.net",
        "dbc-123.gcp.databricks.com",
    ):
        assert host not in scrub_text(f"at {host}", secrets=())


def test_scrub_text_redacts_basic_authorization():
    encoded = "Q2xpbnQ6U2VjcmV0VmFsdWUtdG9j"  # base64 of client id : secret
    text = f"Authorization: Basic {encoded}"
    scrubbed = scrub_text(text, secrets=())
    assert encoded not in scrubbed
    assert "Basic" not in scrubbed


def test_scrub_text_is_host_case_insensitive():
    scrubbed = scrub_text(f"at {HOST.lower()}", hostname=HOST.upper(), secrets=())
    assert HOST.lower() not in scrubbed


def test_scrub_text_redacts_jwts():
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signature-part"
    assert jwt not in scrub_text(f"access_token={jwt}", secrets=())
    assert "eyJ" not in scrub_text(f"access_token={jwt}", secrets=())


def test_scrub_text_redacts_encoded_secret_variants():
    secret = "tok:en/with+plus=1"
    encoded = "tok%3Aen%2Fwith%2Bplus%3D1"
    assert secret not in scrub_text(f"token={secret} encoded={encoded}", secrets=(secret,))
    assert encoded not in scrub_text(f"token={secret} encoded={encoded}", secrets=(secret,))


def test_scrub_text_redacts_json_escaped_secret():
    secret = 'tok"en\\back'
    escaped = 'tok\\"en\\\\back'
    assert escaped not in scrub_text(f'{{"token": "{escaped}"}}', secrets=(secret,))


def test_scrub_text_redacts_short_secrets():
    assert "abc" not in scrub_text("abc", secrets=("abc",))


def _clear_proxy_env(monkeypatch):
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)


def test_precheck_refused_host_fails_fast(monkeypatch):
    _clear_proxy_env(monkeypatch)
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        _check_tls("127.0.0.1", timeout=5)


def test_precheck_unencodable_host_fails_fast(monkeypatch):
    _clear_proxy_env(monkeypatch)
    started = time.monotonic()
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        _check_tls("x" * 300 + ".invalid", timeout=5)
    assert time.monotonic() - started < 5


def test_dns_guard_fails_fast_for_non_loopback_names():
    """The hermetic-DNS guard fails non-loopback lookups instantly.

    Loopback names and IP literals still resolve, so the local
    fixtures keep working; a test expecting a DNS failure still gets
    one (gaierror / herror), only without waiting on the runner's
    resolver.
    """
    started = time.monotonic()
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("example.invalid", 443)
    with pytest.raises(socket.gaierror):
        socket.gethostbyname("example.invalid")
    with pytest.raises(socket.gaierror):
        socket.gethostbyname_ex("example.invalid")
    with pytest.raises(socket.herror):
        socket.gethostbyaddr("example.invalid")
    with pytest.raises(socket.gaierror):
        socket.getfqdn("example.invalid")
    assert time.monotonic() - started < 5
    assert socket.getaddrinfo("127.0.0.1", 443)
    assert socket.getaddrinfo("localhost", 443)
    assert isinstance(socket.getfqdn(), str)


def test_precheck_skipped_when_https_proxy_applies(monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    assert _https_proxy_applies("203.0.113.1") is True
    # Returns without connecting, even though nothing listens there.
    assert _check_tls("203.0.113.1", timeout=5) is None


def test_precheck_runs_for_no_proxy_host(monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    assert _https_proxy_applies("127.0.0.1") is False
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        _check_tls("127.0.0.1", timeout=5)


def _make_test_certs(tmp_path):
    """A test CA, CA-signed certs for 127.0.0.1 and other.test, and a self-signed cert."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl is not available to generate test certificates")
    # Same extensions as the chain helper: Python 3.13+ applies strict
    # X.509 verification, which rejects a CA without critical
    # basicConstraints/keyUsage and a leaf without basicConstraints,
    # keyUsage, and serverAuth.
    san = tmp_path / "san.cnf"
    san.write_text(
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=IP:127.0.0.1,DNS:localhost\n"
    )
    san_other = tmp_path / "san-other.cnf"
    san_other.write_text(
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=DNS:other.test\n"
    )

    def run(*args):
        result = subprocess.run(["openssl", *args], cwd=tmp_path, capture_output=True, text=True)
        if result.returncode != 0:
            pytest.skip(f"openssl failed: {result.stderr.strip()[:200]}")

    run(
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-keyout",
        "ca.key",
        "-out",
        "ca.crt",
        "-days",
        "2",
        "-nodes",
        "-subj",
        "/CN=TestCA",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
        "-addext",
        "keyUsage=critical,keyCertSign,cRLSign",
    )
    run(
        "req",
        "-newkey",
        "rsa:2048",
        "-keyout",
        "srv.key",
        "-out",
        "srv.csr",
        "-nodes",
        "-subj",
        "/CN=127.0.0.1",
    )
    run(
        "x509",
        "-req",
        "-in",
        "srv.csr",
        "-CA",
        "ca.crt",
        "-CAkey",
        "ca.key",
        "-CAcreateserial",
        "-out",
        "srv.crt",
        "-days",
        "2",
        "-extfile",
        "san.cnf",
    )
    run(
        "req",
        "-newkey",
        "rsa:2048",
        "-keyout",
        "other.key",
        "-out",
        "other.csr",
        "-nodes",
        "-subj",
        "/CN=other.test",
    )
    run(
        "x509",
        "-req",
        "-in",
        "other.csr",
        "-CA",
        "ca.crt",
        "-CAkey",
        "ca.key",
        "-CAcreateserial",
        "-out",
        "other.crt",
        "-days",
        "2",
        "-extfile",
        "san-other.cnf",
    )
    run(
        "req",
        "-newkey",
        "rsa:2048",
        "-keyout",
        "self.key",
        "-out",
        "self.csr",
        "-nodes",
        "-subj",
        "/CN=127.0.0.1",
    )
    run(
        "x509",
        "-req",
        "-in",
        "self.csr",
        "-signkey",
        "self.key",
        "-out",
        "self.crt",
        "-days",
        "2",
        "-extfile",
        "san.cnf",
    )
    return {
        name: tmp_path / name
        for name in (
            "ca.crt",
            "srv.crt",
            "srv.key",
            "other.crt",
            "other.key",
            "self.crt",
            "self.key",
        )
    }


def _make_chain_certs(tmp_path):
    """A root CA, an intermediate CA, and a leaf for 127.0.0.1 signed by it.

    Returns the root bundle, the intermediate-only bundle, and a chain
    file (leaf + intermediate) for the server to present.
    """
    if shutil.which("openssl") is None:
        pytest.skip("openssl is not available to generate test certificates")
    inter_ext = tmp_path / "inter-ext.cnf"
    inter_ext.write_text(
        "basicConstraints=critical,CA:TRUE,pathlen:0\nkeyUsage=critical,keyCertSign,cRLSign\n"
    )
    leaf_ext = tmp_path / "leaf-ext.cnf"
    leaf_ext.write_text(
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=IP:127.0.0.1,DNS:localhost\n"
    )

    def run(*args):
        result = subprocess.run(["openssl", *args], cwd=tmp_path, capture_output=True, text=True)
        if result.returncode != 0:
            pytest.skip(f"openssl failed: {result.stderr.strip()[:200]}")

    run(
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-keyout",
        "root.key",
        "-out",
        "root.crt",
        "-days",
        "2",
        "-nodes",
        "-subj",
        "/CN=TestRoot",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
        "-addext",
        "keyUsage=critical,keyCertSign,cRLSign",
    )
    run(
        "req",
        "-newkey",
        "rsa:2048",
        "-keyout",
        "inter.key",
        "-out",
        "inter.csr",
        "-nodes",
        "-subj",
        "/CN=TestIntermediate",
    )
    run(
        "x509",
        "-req",
        "-in",
        "inter.csr",
        "-CA",
        "root.crt",
        "-CAkey",
        "root.key",
        "-CAcreateserial",
        "-out",
        "inter.crt",
        "-days",
        "2",
        "-extfile",
        "inter-ext.cnf",
    )
    run(
        "req",
        "-newkey",
        "rsa:2048",
        "-keyout",
        "leaf.key",
        "-out",
        "leaf.csr",
        "-nodes",
        "-subj",
        "/CN=127.0.0.1",
    )
    run(
        "x509",
        "-req",
        "-in",
        "leaf.csr",
        "-CA",
        "inter.crt",
        "-CAkey",
        "inter.key",
        "-CAcreateserial",
        "-out",
        "leaf.crt",
        "-days",
        "2",
        "-extfile",
        "leaf-ext.cnf",
    )
    chain = tmp_path / "chain.crt"
    chain.write_bytes((tmp_path / "leaf.crt").read_bytes() + (tmp_path / "inter.crt").read_bytes())
    return {
        "root.crt": tmp_path / "root.crt",
        "inter.crt": tmp_path / "inter.crt",
        "chain.crt": chain,
        "leaf.key": tmp_path / "leaf.key",
    }


def _serve_tls_once(certfile, keyfile, *, count=1, handshake_delay=0.0):
    """Serve up to ``count`` TLS handshakes on a localhost port; return the port."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile, keyfile)
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(count)
    listener.settimeout(5)
    port = listener.getsockname()[1]

    def serve():
        try:
            for _ in range(count):
                conn, _ = listener.accept()
                try:
                    if handshake_delay:
                        time.sleep(handshake_delay)
                    # The returned socket owns the fd: close it through
                    # the context manager, on every path. Safe on 3.11+:
                    # a failed wrap closes its own socket there.
                    with context.wrap_socket(conn, server_side=True):
                        pass
                except Exception:  # noqa: S110 - handshake teardown errors are expected
                    pass
                finally:
                    conn.close()
        except Exception:  # noqa: S110 - listener teardown errors are expected
            pass
        finally:
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return port


def _serve_silent_once():
    """Accept one TCP connection and never handshake; return the port."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def serve():
        try:
            conn, _ = listener.accept()
            time.sleep(10)
            conn.close()
        except Exception:  # noqa: S110 - listener teardown errors are expected
            pass
        finally:
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return port


def _serve_reset_once():
    """Accept one TCP connection and reset it, like a sinkhole; return the port."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def serve():
        try:
            conn, _ = listener.accept()
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            conn.close()
        except Exception:  # noqa: S110 - listener teardown errors are expected
            pass
        finally:
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return port


def _serve_fin_once():
    """Accept one TCP connection and FIN-close it; return the port."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def serve():
        try:
            conn, _ = listener.accept()
            conn.close()
        except Exception:  # noqa: S110 - listener teardown errors are expected
            pass
        finally:
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return port


def _serve_http_once():
    """Accept one TCP connection and answer with plain HTTP; return the port."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def serve():
        try:
            conn, _ = listener.accept()
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            time.sleep(2)
            conn.close()
        except Exception:  # noqa: S110 - listener teardown errors are expected
            pass
        finally:
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return port


def test_tls_precheck_self_signed_fails_fast(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    certs = _make_test_certs(tmp_path)
    port = _serve_tls_once(str(certs["self.crt"]), str(certs["self.key"]))
    started = time.monotonic()
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port)
    assert "TLS certificate verification failed" in str(excinfo.value)
    assert "SSL_CERT_FILE" in str(excinfo.value)
    assert time.monotonic() - started < 5


def test_tls_precheck_trusted_ca_passes(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(certs["ca.crt"]))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    assert _check_tls("127.0.0.1", timeout=5, port=port) is None


def test_tls_precheck_skipped_when_https_proxy_applies(monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    assert _check_tls("203.0.113.1", timeout=5) is None


def test_tls_precheck_timeout_bounds_silent_server(monkeypatch):
    _clear_proxy_env(monkeypatch)
    port = _serve_silent_once()
    started = time.monotonic()
    # A host that accepts TCP but never speaks TLS reads as network, not TLS.
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        _check_tls("127.0.0.1", timeout=1, port=port)
    assert time.monotonic() - started < 5


def test_tls_precheck_reset_host_reports_network_not_tls(monkeypatch):
    _clear_proxy_env(monkeypatch)
    port = _serve_reset_once()
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port)
    assert "host or network" in str(excinfo.value)
    assert "TLS" not in str(excinfo.value)


def test_tls_precheck_fin_close_reports_network_not_tls(monkeypatch):
    _clear_proxy_env(monkeypatch)
    port = _serve_fin_once()
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port)
    assert "host or network" in str(excinfo.value)
    assert "TLS" not in str(excinfo.value)


def test_tls_precheck_reset_peer_leaves_no_open_socket(monkeypatch):
    """A peer that resets before the wrap reports network and leaks no socket.

    The reset lands while the connect returns, so wrapping a connected
    socket can lose the new socket when the wrap fails after detaching
    the old one. Dropping the failure chain and collecting forces the
    leaked socket's finalizer to run inside the test, where the
    warning filters turn it into an error.
    """
    import gc

    _clear_proxy_env(monkeypatch)
    port = _serve_reset_once()
    real_create_connection = socket.create_connection

    def slow_connect(*args, **kwargs):
        sock = real_create_connection(*args, **kwargs)
        time.sleep(0.2)
        return sock

    monkeypatch.setattr(socket, "create_connection", slow_connect)
    real_connect = ssl.SSLSocket.connect
    connect_calls: list[tuple[str, int]] = []

    def delayed_connect(self, address):
        # Record first: when the reset lands inside connect() itself,
        # real_connect raises and an append after it never runs, even
        # though the seam was reached.
        connect_calls.append(address)
        result = real_connect(self, address)
        time.sleep(0.2)
        return result

    monkeypatch.setattr(ssl.SSLSocket, "connect", delayed_connect)
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port)
    assert "host or network" in str(excinfo.value)
    assert "TLS" not in str(excinfo.value)
    assert connect_calls, "patched SSLSocket.connect was never called"
    del excinfo
    gc.collect()


def test_tls_precheck_reset_during_connect_leaves_no_open_socket(monkeypatch):
    """A peer that resets during connect reports network and leaks no socket.

    No delay is added after connect: the server resets immediately on
    accept, so on slower runners the reset lands inside connect()
    itself and connect raises. The attempt is recorded before the
    real connect, so the seam is still seen to have been reached.
    Dropping the failure chain and collecting forces the leaked
    socket's finalizer to run inside the test, where the warning
    filters turn it into an error.
    """
    import gc

    _clear_proxy_env(monkeypatch)
    port = _serve_reset_once()
    real_connect = ssl.SSLSocket.connect
    connect_calls: list[tuple[str, int]] = []

    def counting_connect(self, address):
        connect_calls.append(address)
        return real_connect(self, address)

    monkeypatch.setattr(ssl.SSLSocket, "connect", counting_connect)
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port)
    assert "host or network" in str(excinfo.value)
    assert "TLS" not in str(excinfo.value)
    assert connect_calls, "patched SSLSocket.connect was never called"
    del excinfo
    gc.collect()


def _infos(*sockaddrs):
    """getaddrinfo-shaped entries for the given IPv4 sockaddr tuples."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", addr) for addr in sockaddrs]


def test_tls_handshake_falls_back_to_next_address(monkeypatch, tmp_path):
    """A refused first address falls back to the next one, like create_connection."""
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    attempts: list[tuple[str, int]] = []
    real_connect = ssl.SSLSocket.connect

    def counting_connect(self, address):
        attempts.append(address)
        return real_connect(self, address)

    monkeypatch.setattr(ssl.SSLSocket, "connect", counting_connect)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: _infos(("127.0.0.1", 9), ("127.0.0.1", port)),
    )
    context = ssl.create_default_context(cafile=str(certs["ca.crt"]))
    _tls_handshake("127.0.0.1", time.monotonic() + 5, port, context, store="sdk")
    assert [address[1] for address in attempts] == [9, port]


def test_tls_handshake_raises_only_last_connect_error(monkeypatch):
    """Every address refused: only the last connect error is raised, as its cause."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: _infos(("127.0.0.1", 9), ("127.0.0.1", 10)),
    )

    def refusing_connect(self, address):
        raise OSError(f"refused {address[1]}")

    monkeypatch.setattr(ssl.SSLSocket, "connect", refusing_connect)
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _tls_handshake(
            "127.0.0.1", time.monotonic() + 5, 443, ssl.create_default_context(), store="sdk"
        )
    assert "refused 10" in str(excinfo.value)
    assert "refused 9" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, OSError)
    assert str(excinfo.value.__cause__) == "refused 10"


def test_tls_handshake_connect_timeout_uses_remaining_budget(monkeypatch):
    """Each connect attempt gets the remaining budget, floored at one second."""
    _clear_proxy_env(monkeypatch)
    timeouts: list[float | None] = []

    def recording_connect(self, address):
        timeouts.append(self.gettimeout())
        raise OSError("refused")

    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: _infos(("127.0.0.1", 9)))
    monkeypatch.setattr(ssl.SSLSocket, "connect", recording_connect)
    context = ssl.create_default_context()
    with pytest.raises(DatabricksAdapterError):
        _tls_handshake("127.0.0.1", time.monotonic() + 0.5, 443, context, store="sdk")
    assert timeouts == [1.0]
    with pytest.raises(DatabricksAdapterError):
        _tls_handshake("127.0.0.1", time.monotonic() + 30, 443, context, store="sdk")
    assert len(timeouts) == 2
    assert timeouts[1] is not None and 10 < timeouts[1] <= 30


def test_tls_handshake_empty_address_list_reports_network(monkeypatch):
    """An empty getaddrinfo result reads as network, keeping its cause."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [])
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _tls_handshake(
            "127.0.0.1", time.monotonic() + 5, 443, ssl.create_default_context(), store="sdk"
        )
    assert "host or network" in str(excinfo.value)
    cause = excinfo.value.__cause__
    assert isinstance(cause, OSError)
    assert str(cause) == "getaddrinfo returns an empty list"


def test_tls_precheck_plain_http_reports_network_not_tls(monkeypatch):
    _clear_proxy_env(monkeypatch)
    port = _serve_http_once()
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port)
    assert "host or network" in str(excinfo.value)
    assert "TLS" not in str(excinfo.value)


def test_tls_precheck_deadline_bounds_slow_handshake(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(certs["ca.crt"]))
    # Both the connect and the handshake are slow: the handshake must
    # get only the budget that remains after connect, not a fresh one.
    # With a fresh budget the handshake would succeed at ~3 s; with the
    # shared deadline it times out at ~2.5 s with a network verdict.
    # The precheck connects through SSLSocket.connect, so the slow
    # seam is that method, not create_connection.
    real_connect = ssl.SSLSocket.connect

    def slow_connect(self, addr):
        time.sleep(1.5)
        return real_connect(self, addr)

    monkeypatch.setattr(ssl.SSLSocket, "connect", slow_connect)
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]), handshake_delay=1.5)
    started = time.monotonic()
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        _check_tls("127.0.0.1", timeout=2, port=port)
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("mode", ["pat", "oauth-m2m"])
def test_tls_precheck_hostname_mismatch(monkeypatch, tmp_path, mode):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(certs["ca.crt"]))
    if mode == "oauth-m2m":
        monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(certs["ca.crt"]))
    port = _serve_tls_once(str(certs["other.crt"]), str(certs["other.key"]))
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port, auth_mode=mode)
    message = str(excinfo.value)
    assert "does not match the workspace host" in message
    assert "DATABRICKS_SERVER_HOSTNAME" in message
    assert "SSL_CERT_FILE" not in message


def test_tls_precheck_sdk_store_failure_names_requests_bundle(monkeypatch, tmp_path):
    pytest.importorskip("certifi")
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    # The connector store trusts the test CA; the SDK store (certifi)
    # does not, so the SDK handshake must fail with its own remedy.
    monkeypatch.setenv("SSL_CERT_FILE", str(certs["ca.crt"]))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port, auth_mode="oauth-m2m")
    message = str(excinfo.value)
    assert "TLS certificate verification failed" in message
    assert "REQUESTS_CA_BUNDLE" in message
    assert "SSL_CERT_FILE" not in message


def test_tls_precheck_both_stores_trusted_passes(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(certs["ca.crt"]))
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(certs["ca.crt"]))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]), count=2)
    assert _check_tls("127.0.0.1", timeout=5, port=port, auth_mode="oauth-m2m") is None


def test_tls_precheck_connector_store_failure_names_ssl_cert_file(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    # The SDK store trusts the test CA; the connector store (system
    # store, no SSL_CERT_FILE) does not.
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(certs["ca.crt"]))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]), count=2)
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=port, auth_mode="oauth-m2m")
    message = str(excinfo.value)
    assert "TLS certificate verification failed" in message
    assert "SSL_CERT_FILE" in message
    assert "REQUESTS_CA_BUNDLE" not in message


def test_sdk_tls_context_matches_requests_flags(monkeypatch, tmp_path):
    # urllib3 sets the strict X.509 flags only on 3.13+; the constants
    # also exist on late 3.12, where neither side sets them.
    if sys.version_info < (3, 13):
        pytest.skip("interpreter cannot express strict X.509 verification flags")
    certs = _make_test_certs(tmp_path)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(certs["ca.crt"]))
    context = _sdk_tls_context()
    assert context is not None
    assert context.check_hostname is True
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN
    assert context.verify_flags & ssl.VERIFY_X509_STRICT


def test_sdk_tls_context_accepts_intermediate_only_bundle(monkeypatch, tmp_path):
    if sys.version_info < (3, 13):
        pytest.skip("interpreter cannot express partial-chain verification")
    chain = _make_chain_certs(tmp_path)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(chain["inter.crt"]))
    port = _serve_tls_once(str(chain["chain.crt"]), str(chain["leaf.key"]))
    context = _sdk_tls_context()
    assert context is not None
    # The bundle holds only the intermediate: without partial-chain
    # verification this handshake would refuse.
    _tls_handshake("127.0.0.1", time.monotonic() + 5, port, context, store="sdk")


def test_tls_precheck_intermediate_only_sdk_bundle(monkeypatch, tmp_path):
    if sys.version_info < (3, 13):
        pytest.skip("interpreter cannot express partial-chain verification")
    chain = _make_chain_certs(tmp_path)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(chain["inter.crt"]))
    monkeypatch.setenv("SSL_CERT_FILE", str(chain["root.crt"]))
    port = _serve_tls_once(str(chain["chain.crt"]), str(chain["leaf.key"]), count=2)
    assert _check_tls("127.0.0.1", timeout=5, port=port, auth_mode="oauth-m2m") is None


def test_tls_precheck_curl_bundle_is_used(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(certs["ca.crt"]))
    monkeypatch.setenv("CURL_CA_BUNDLE", str(certs["ca.crt"]))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]), count=2)
    assert _check_tls("127.0.0.1", timeout=5, port=port, auth_mode="oauth-m2m") is None


def _hashed_ca_directory(tmp_path, ca, name="ca.d"):
    """A CA directory holding the cert under its OpenSSL hash name."""
    directory = tmp_path / name
    directory.mkdir()
    (directory / "ca.crt").write_bytes(ca.read_bytes())
    digest = subprocess.run(
        ["openssl", "x509", "-hash", "-noout", "-in", str(ca)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (directory / f"{digest}.0").write_bytes(ca.read_bytes())
    return directory


def _cert_dir_warnings(caplog):
    return [
        record.getMessage() for record in caplog.records if "SSL_CERT_DIR" in record.getMessage()
    ]


def test_tls_precheck_directory_bundle_is_used(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    ca = certs["ca.crt"]
    bundle_dir = _hashed_ca_directory(tmp_path, ca, "bundle.d")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca))
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(bundle_dir))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]), count=2)
    assert _check_tls("127.0.0.1", timeout=5, port=port, auth_mode="oauth-m2m") is None


def test_tls_precheck_rejects_unusable_ssl_cert_file(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing-ca.pem"))
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=1)
    assert "SSL_CERT_FILE" in str(excinfo.value)
    assert "unusable" in str(excinfo.value)
    garbage = tmp_path / "garbage.pem"
    garbage.write_text("not a PEM bundle\n")
    monkeypatch.setenv("SSL_CERT_FILE", str(garbage))
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=1)
    assert "SSL_CERT_FILE" in str(excinfo.value)
    assert "unusable" in str(excinfo.value)


def test_tls_precheck_rejects_unusable_requests_bundle(monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/nonexistent/ca-bundle.pem")
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=1, auth_mode="oauth-m2m")
    assert "REQUESTS_CA_BUNDLE" in str(excinfo.value)
    assert "unusable" in str(excinfo.value)


def test_tls_precheck_ssl_cert_dir_list_is_used(monkeypatch, tmp_path, caplog):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    empty_dir = tmp_path / "empty.d"
    empty_dir.mkdir()
    ca_dir = _hashed_ca_directory(tmp_path, certs["ca.crt"])
    # Trust can only come from the second entry, so a passing handshake
    # means the whole list reached OpenSSL as a list.
    monkeypatch.setenv("SSL_CERT_DIR", os.pathsep.join([str(empty_dir), str(ca_dir)]))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    with caplog.at_level(logging.WARNING, logger="dataprune.adapters.databricks.connection"):
        assert _check_tls("127.0.0.1", timeout=5, port=port) is None
    assert _cert_dir_warnings(caplog) == []


def test_tls_precheck_ssl_cert_dir_missing_entry_warns_and_passes(monkeypatch, tmp_path, caplog):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    ca_dir = _hashed_ca_directory(tmp_path, certs["ca.crt"])
    missing = tmp_path / "missing.d"
    monkeypatch.setenv("SSL_CERT_DIR", os.pathsep.join([str(missing), str(ca_dir)]))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    with caplog.at_level(logging.WARNING, logger="dataprune.adapters.databricks.connection"):
        assert _check_tls("127.0.0.1", timeout=5, port=port) is None
    warnings = _cert_dir_warnings(caplog)
    assert len(warnings) == 1
    assert str(missing) in warnings[0]


def test_tls_precheck_ssl_cert_dir_non_directories_share_one_warning(monkeypatch, tmp_path, caplog):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    ca_dir = _hashed_ca_directory(tmp_path, certs["ca.crt"])
    missing = tmp_path / "missing.d"
    entries = [str(ca_dir), str(missing), str(certs["ca.crt"])]
    monkeypatch.setenv("SSL_CERT_DIR", os.pathsep.join(entries))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    with caplog.at_level(logging.WARNING, logger="dataprune.adapters.databricks.connection"):
        assert _check_tls("127.0.0.1", timeout=5, port=port) is None
    warnings = _cert_dir_warnings(caplog)
    assert len(warnings) == 1
    assert str(missing) in warnings[0]
    assert str(certs["ca.crt"]) in warnings[0]


def test_tls_precheck_ssl_cert_dir_ignores_empty_and_spaced_entries(monkeypatch, tmp_path, caplog):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    empty_dir = tmp_path / "empty.d"
    empty_dir.mkdir()
    ca_dir = _hashed_ca_directory(tmp_path, certs["ca.crt"])
    entries = ["", f"  {empty_dir}  ", str(ca_dir), ""]
    monkeypatch.setenv("SSL_CERT_DIR", os.pathsep.join(entries))
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    with caplog.at_level(logging.WARNING, logger="dataprune.adapters.databricks.connection"):
        assert _check_tls("127.0.0.1", timeout=5, port=port) is None
    assert _cert_dir_warnings(caplog) == []


def test_tls_precheck_ssl_cert_dir_all_entries_missing_is_refused(monkeypatch, tmp_path):
    _clear_proxy_env(monkeypatch)
    missing = [tmp_path / "missing.d", tmp_path / "also-missing.d"]
    monkeypatch.setenv("SSL_CERT_DIR", os.pathsep.join(str(path) for path in missing))
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=1)
    assert "SSL_CERT_DIR" in str(excinfo.value)
    assert "unusable" in str(excinfo.value)
    assert all(str(path) in str(excinfo.value) for path in missing)
    assert "fix the variable or unset it" in str(excinfo.value)


def test_tls_precheck_ssl_cert_dir_separators_only_is_refused(monkeypatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("SSL_CERT_DIR", os.pathsep.join(["", "", ""]))
    with pytest.raises(DatabricksAdapterError) as excinfo:
        _check_tls("127.0.0.1", timeout=5, port=1)
    assert "SSL_CERT_DIR" in str(excinfo.value)
    assert "unusable" in str(excinfo.value)


@pytest.mark.parametrize("value", ["", "   "])
def test_tls_precheck_ssl_cert_dir_blank_is_unset(monkeypatch, tmp_path, value):
    _clear_proxy_env(monkeypatch)
    certs = _make_test_certs(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(certs["ca.crt"]))
    monkeypatch.setenv("SSL_CERT_DIR", value)
    port = _serve_tls_once(str(certs["srv.crt"]), str(certs["srv.key"]))
    assert _check_tls("127.0.0.1", timeout=5, port=port) is None


def test_tls_precheck_refused_host_reports_network(monkeypatch):
    _clear_proxy_env(monkeypatch)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        _check_tls("127.0.0.1", timeout=5, port=closed_port)


def test_driver_error_dedupes_doubled_server_text():
    """A connector RequestError repeats the server text: map it once."""
    principal = "<sp>"
    server = (
        f"PERMISSION_DENIED: {principal} is not authorized to use this SQL Endpoint. "
        "Please contact your administrator."
    )
    doubled = f"Error during request to server: {server}. {server}"
    mapped = map_driver_error(RuntimeError(doubled), "connection", lambda text: text)
    assert mapped.count(server) == 1
    assert "not authorized to use the warehouse" in mapped


def test_driver_error_bad_pat_shape_unchanged():
    """The bad-PAT shape (trailing '.. ') is not a doubled message: leave it."""
    raw = "Error during request to server: : Invalid access token.. "
    mapped = map_driver_error(RuntimeError(raw), "connection", lambda text: text)
    assert "Invalid access token" in mapped
    assert mapped.count("Invalid access token") == 1


def test_driver_error_two_different_halves_not_collapsed():
    """Two different halves of the right shape are two errors, not one doubled."""
    from dataprune.adapters.databricks.connection import _dedupe_doubled_message

    raw = "Error during request to server: AAA.. BBB."
    assert _dedupe_doubled_message(raw) == raw
    assert _dedupe_doubled_message("Error during request to server: AAA.. AAA.") == (
        "Error during request to server: AAA."
    )


def test_driver_error_mapping():
    assert (
        "permission denied"
        in map_driver_error(
            RuntimeError("[PERMISSION_DENIED] denied"), "query", lambda t: t
        ).lower()
    )
    assert (
        "not found or not visible"
        in map_driver_error(
            RuntimeError("[TABLE_OR_VIEW_NOT_FOUND] missing"), "query", lambda t: t
        ).lower()
    )
    assert (
        "timed out"
        in map_driver_error(RuntimeError("[STATEMENT_TIMEOUT] slow"), "query", lambda t: t).lower()
    )
    assert (
        "authentication failed"
        in map_driver_error(
            RuntimeError("[UNAUTHENTICATED] bad token"), "query", lambda t: t
        ).lower()
    )
    assert (
        "too much data"
        in map_driver_error(
            RuntimeError("System Table query returned too much data"), "query", lambda t: t
        ).lower()
    )
    assert (
        "warehouse unavailable"
        in map_driver_error(
            RuntimeError("WAREHOUSE UNAVAILABLE for path"), "query", lambda t: t
        ).lower()
    )
    assert (
        "host or network"
        in map_driver_error(
            RuntimeError("Failed to establish a new connection: Name or service not known"),
            "connection",
            lambda t: t,
        ).lower()
    )


def test_raised_messages_carry_no_secrets(monkeypatch):
    monkeypatch.setenv("DATABRICKS_TOKEN", TOKEN)
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", SECRET)
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", CLIENT_ID)
    leaky = (
        f"boom at {HOST} {PATH} {TOKEN} {SECRET} {CLIENT_ID} {EMAIL} "
        "workspace_id=1234567890123456 Authorization: Bearer abc"
    )

    def handle(sql, params):
        if "INFORMATION_SCHEMA.TABLES" in sql.upper():
            raise RuntimeError(leaky)
        return inventory_handler()(sql, params)

    adapter, _connection = make_adapter(handle)
    with pytest.raises(DatabricksAdapterError) as excinfo:
        adapter.get_all_columns("main.demo.wide_events")
    message = str(excinfo.value)
    for secret in (HOST, PATH, TOKEN, SECRET, CLIENT_ID, EMAIL, "1234567890123456"):
        assert secret not in message


def test_warn_scrubs_and_describe_hides_identity(monkeypatch):
    monkeypatch.setenv("DATABRICKS_TOKEN", TOKEN)
    adapter, _connection = make_adapter()
    adapter._warn("main.demo.t", f"leak {TOKEN} by {EMAIL} at {HOST}")
    warnings = adapter.get_schema_warnings()
    assert TOKEN not in warnings["main.demo.t"]
    assert EMAIL not in warnings["main.demo.t"]
    assert HOST not in warnings["main.demo.t"]
    description = adapter.describe()
    assert HOST not in str(description)
    assert PATH not in str(description)
    assert description["auth_mode"] == "pat"
    assert description["identity_read"] is False


def test_library_logs_are_scrubbed(caplog):
    install_log_scrubbing(HOST, PATH)
    sdk_logger = logging.getLogger("databricks.sdk")
    with caplog.at_level(logging.WARNING, logger="databricks.sdk"):
        sdk_logger.warning("fetch failed at %s with %s", HOST, TOKEN)
    assert HOST not in caplog.text


def test_login_url_is_promoted_to_warning(caplog):
    install_log_scrubbing(HOST, PATH)
    sdk_logger = logging.getLogger("databricks.sdk")
    url = "https://example.cloud.databricks.com/oauth2/authorize?client_id=x"
    with caplog.at_level(logging.INFO, logger="databricks.sdk"):
        sdk_logger.info("Opening %s in a browser", url)
    assert url in caplog.text
    assert "login URL" in caplog.text


def test_library_logs_scrub_tracebacks(caplog):
    install_log_scrubbing(HOST, PATH)
    sdk_logger = logging.getLogger("databricks.sdk")
    try:
        raise RuntimeError(f"401 for https://{HOST} Authorization: Bearer {TOKEN}")
    except RuntimeError as err:
        exc = (type(err), err, err.__traceback__)
    with caplog.at_level(logging.ERROR, logger="databricks.sdk"):
        sdk_logger.error("request failed", exc_info=exc)
    assert TOKEN not in caplog.text
    assert HOST not in caplog.text
    assert "401" in caplog.text


def test_scrubbing_handler_scrubs_exc_text_and_stack_info(monkeypatch):
    from dataprune.adapters.databricks.connection import _ScrubbingHandler

    monkeypatch.setenv("DATABRICKS_TOKEN", TOKEN)
    handler = _ScrubbingHandler()
    record = logging.LogRecord(
        name="databricks.sdk",
        level=logging.ERROR,
        pathname="x.py",
        lineno=1,
        msg="boom",
        args=(),
        exc_info=None,
    )
    record.exc_text = f"RuntimeError: Bearer {TOKEN} at {HOST}"
    record.stack_info = f"frame line with {TOKEN}"
    handler.emit(record)
    assert TOKEN not in str(record.exc_text)
    assert HOST not in str(record.exc_text)
    assert TOKEN not in str(record.stack_info)
    assert record.exc_info is None


def test_scrubbing_handler_covers_every_installed_host(caplog):
    install_log_scrubbing(HOST, PATH)
    other_host = "other-workspace.privatelink.example.com"
    install_log_scrubbing(other_host, PATH)
    sdk_logger = logging.getLogger("databricks.sql")
    with caplog.at_level(logging.WARNING, logger="databricks.sql"):
        sdk_logger.warning("retry against %s", other_host)
    assert other_host not in caplog.text


def test_scrub_text_redacts_bare_basic():
    encoded = "Q2xpbnQ6U2VjcmV0VmFsdWUtdG9j"
    assert encoded not in scrub_text(f"sent 'Basic {encoded}' to the endpoint", secrets=())
    assert "Basic authentication" in scrub_text("Basic authentication required", secrets=())


def test_driver_error_maps_unreachable_host_as_network_error():
    message = map_driver_error(
        RuntimeError(
            "HTTPSConnectionPool: Failed to establish a new connection: "
            "[Errno -2] Name or service not known (oauth token endpoint)"
        ),
        "connection",
        lambda t: t,
    )
    assert "host or network" in message
    assert "check the credentials" not in message


def test_sqlglot_refuses_qualified_cte_names():
    assert (
        sqlglot_refusal(
            "WITH x AS (SELECT 1 FROM system.information_schema.tables) SELECT * FROM main.x"
        )
        is not None
    )
    assert (
        sqlglot_refusal(
            "WITH secret AS (SELECT 1 FROM system.information_schema.tables) "
            "SELECT * FROM demo.secret"
        )
        is not None
    )


def test_sqlglot_refuses_inner_cte_reused_in_outer_from():
    assert (
        sqlglot_refusal(
            "SELECT * FROM (WITH x AS (SELECT 1 FROM system.information_schema.tables) "
            "SELECT * FROM x) AS sub, x"
        )
        is not None
    )


def test_sqlglot_allows_outer_cte_in_subquery():
    assert (
        sqlglot_refusal(
            "WITH x AS (SELECT 1 FROM system.information_schema.tables) "
            "SELECT * FROM (SELECT * FROM x) AS sub"
        )
        is None
    )


class _QuietIdleHandler(BaseHTTPRequestHandler):
    def handle_error(self, request, client_address):
        pass

    def do_GET(self):
        pass

    def log_message(self, *args):
        pass


def test_redirect_wait_bounds_idle_client():
    import functools
    import socket
    import threading

    from dataprune.adapters.databricks.connection import _bound_browser_wait

    oauth = pytest.importorskip("databricks.sdk.oauth")
    done = threading.Event()
    started = time.monotonic()
    with _bound_browser_wait(2):
        server = oauth.HTTPServer(("127.0.0.1", 0), functools.partial(oauth._OAuthCallback, []))

        def serve():
            server.handle_request()
            done.set()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        sock = socket.create_connection(("127.0.0.1", server.server_address[1]))
        try:
            assert done.wait(timeout=10)
        finally:
            sock.close()
            server.server_close()
    assert time.monotonic() - started < 10


def test_redirect_wait_fallback_bounds_idle_client(monkeypatch):
    import socket
    import threading
    from http.server import HTTPServer

    from dataprune.adapters.databricks.connection import _bound_browser_wait

    try:
        from databricks.sdk import oauth
    except ImportError:
        pass
    else:
        monkeypatch.delattr(oauth, "HTTPServer", raising=False)
        monkeypatch.delattr(oauth, "_OAuthCallback", raising=False)
    server = HTTPServer(("127.0.0.1", 0), _QuietIdleHandler)
    done = threading.Event()

    def serve():
        server.handle_request()
        done.set()

    started = time.monotonic()
    with _bound_browser_wait(2):
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        sock = socket.create_connection(("127.0.0.1", server.server_address[1]))
        try:
            assert done.wait(timeout=10)
        finally:
            sock.close()
    assert time.monotonic() - started < 10
    server.server_close()


def test_preexisting_handler_gets_scrubbed_records():
    lib_logger = logging.getLogger("databricks.sql")
    saved = list(lib_logger.handlers)
    lib_logger.handlers.clear()
    captured: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    lib_logger.addHandler(_Capture())
    try:
        install_log_scrubbing(HOST, PATH)
        lib_logger.warning("boom at %s Bearer %s", HOST, TOKEN)
    finally:
        lib_logger.handlers.clear()
        lib_logger.handlers.extend(saved)
    assert captured
    assert HOST not in captured[0]
    assert TOKEN not in captured[0]


def test_driver_error_maps_empty_discovery_as_network_error():
    message = map_driver_error(
        RuntimeError(
            "oauth-m2m auth: Invalid URL '': No scheme supplied. Perhaps you meant https://?"
        ),
        "authentication setup",
        lambda t: t,
    )
    assert "host or network" in message
    assert "check the credentials" not in message


class _FakeCursor:
    """A DBAPI-shaped cursor answering setup reads.

    ``execute`` records the statement; ``fetchall`` answers the
    identity read with one well-formed row, the warehouse clock
    read with the live time in microseconds, and every other read
    with no rows.
    """

    def __init__(self, executed: list[str]) -> None:
        self._executed = executed
        self._rows: list[tuple[str, ...]] = []
        self.closed = False

    def execute(self, sql, params=None) -> None:
        self._executed.append(sql)
        if sql == IDENTITY_SQL:
            self._rows = [("user@example.org", "main", "demo")]
        elif sql == WAREHOUSE_CLOCK_SQL:
            self._rows = [(int(datetime.now(UTC).timestamp() * 1_000_000),)]
        else:
            self._rows = []

    def fetchall(self):
        return self._rows

    def close(self) -> None:
        self.closed = True


class _FakeConnection:
    """A fake databricks.sql Connection: close() closes cursors, then the session.

    Models client.py: ``close()`` (line 754) calls ``_close()``
    (line 758), which closes every open cursor and then the
    session; ``__del__`` (line 673) closes an open connection the
    same way.
    """

    def __init__(self) -> None:
        self.executed: list[str] = []
        self._cursors: list[_FakeCursor] = []
        self.closed = False
        self.close_calls = 0

    def cursor(self) -> _FakeCursor:
        cursor = _FakeCursor(self.executed)
        self._cursors.append(cursor)
        return cursor

    def close(self) -> None:
        self.close_calls += 1
        for cursor in self._cursors:
            cursor.close()
        self.closed = True


class _InterruptCursor(_FakeCursor):
    """A cursor whose execute raises KeyboardInterrupt (setup paths)."""

    def execute(self, sql, params=None) -> None:
        raise KeyboardInterrupt("interrupted in setup")


class _InterruptSetupConnection(_FakeConnection):
    """A connection whose cursors raise KeyboardInterrupt on execute."""

    def cursor(self) -> _InterruptCursor:
        cursor = _InterruptCursor(self.executed)
        self._cursors.append(cursor)
        return cursor


class _InterruptOnceConnection(_FakeConnection):
    """A connection whose first close() raises KeyboardInterrupt."""

    def close(self) -> None:
        if self.close_calls == 0:
            self.close_calls += 1
            raise KeyboardInterrupt("interrupted in close")
        super().close()


class _SlowCloseConnection(_FakeConnection):
    """A connection whose close() wedges until released (a stuck session close)."""

    def __init__(self) -> None:
        super().__init__()
        self.release_close = threading.Event()
        self.close_thread: threading.Thread | None = None

    def close(self) -> None:
        self.close_calls += 1
        self.close_thread = threading.current_thread()
        # Wedged until the test lets it go, after the deadline has
        # passed; the bound only keeps a failing test from parking it.
        self.release_close.wait(timeout=30)
        self.closed = True


def _connect_errors(adapter: DatabricksAdapter, rounds: int = 3) -> list[str]:
    """Error text of ``rounds`` failed connects (one per table)."""
    errors: list[str] = []
    for _ in range(rounds):
        with pytest.raises(DatabricksAdapterError) as excinfo:
            adapter._connect()
        errors.append(str(excinfo.value))
    return errors


def test_failed_factory_connect_attempts_once_per_scan() -> None:
    """3 tables after a failed factory connect give 1 open and the same error."""
    calls: list[int] = []

    def factory():
        calls.append(1)
        raise RuntimeError("warehouse down")

    adapter = DatabricksAdapter(connection_factory=factory)
    errors = _connect_errors(adapter)
    assert len(calls) == 1
    assert errors[0] == errors[1] == errors[2]


def test_remembered_connect_failure_clears_on_new_scan() -> None:
    """A failed connect gives 1 open; after set_scan_context the next connect retries."""
    calls: list[int] = []

    def factory():
        calls.append(1)
        raise RuntimeError("warehouse down")

    adapter = DatabricksAdapter(connection_factory=factory)
    _connect_errors(adapter)
    assert len(calls) == 1
    adapter.set_scan_context(
        ScanContext(
            tables=(),
            usage_window_days=7,
            min_age_days=90,
            lineage_enabled=False,
            now=_SCAN_NOW,
            today=_SCAN_TODAY,
        )
    )
    _connect_errors(adapter)
    assert len(calls) == 2


def test_failed_pat_connect_attempts_once_per_scan(monkeypatch) -> None:
    """3 tables after a failed PAT connect give 1 TLS check, 1 connect, one error."""
    tls_calls: list[int] = []
    connect_calls: list[int] = []

    def fake_tls(*args, **kwargs) -> None:
        tls_calls.append(1)

    def failing_connect(**kwargs):
        connect_calls.append(1)
        raise RuntimeError("warehouse down")

    monkeypatch.setattr("dataprune.adapters.databricks.connection._check_tls", fake_tls)
    fake_sql = types.SimpleNamespace(connect=failing_connect)
    monkeypatch.setitem(sys.modules, "databricks", types.SimpleNamespace(sql=fake_sql))
    monkeypatch.setitem(sys.modules, "databricks.sql", fake_sql)
    adapter = DatabricksAdapter(server_hostname=HOST, http_path=PATH, auth_mode="pat")
    monkeypatch.setattr(adapter, "_build_credentials_provider", lambda budget=None: lambda: {})
    errors = _connect_errors(adapter)
    assert len(tls_calls) == 1
    assert len(connect_calls) == 1
    assert errors[0] == errors[1] == errors[2]


def test_failed_m2m_signin_attempts_once_per_scan(monkeypatch) -> None:
    """3 tables after a failed M2M sign-in give 1 TLS check, 1 provider build, one error."""
    tls_calls: list[int] = []
    provider_calls: list[int] = []

    def fake_tls(*args, **kwargs) -> None:
        tls_calls.append(1)

    def failing_provider(budget=None):
        provider_calls.append(1)
        raise DatabricksAdapterError("M2M sign-in failed")

    def unreachable_connect(**kwargs):
        raise AssertionError("must not connect")

    monkeypatch.setattr("dataprune.adapters.databricks.connection._check_tls", fake_tls)
    fake_sql = types.SimpleNamespace(connect=unreachable_connect)
    monkeypatch.setitem(sys.modules, "databricks", types.SimpleNamespace(sql=fake_sql))
    monkeypatch.setitem(sys.modules, "databricks.sql", fake_sql)
    adapter = DatabricksAdapter(server_hostname=HOST, http_path=PATH, auth_mode="oauth-m2m")
    monkeypatch.setattr(adapter, "_build_credentials_provider", failing_provider)
    errors = _connect_errors(adapter)
    assert len(tls_calls) == 1
    assert len(provider_calls) == 1
    assert errors[0] == errors[1] == errors[2]


def test_keyboard_interrupt_in_setup_closes_and_retries() -> None:
    """A KeyboardInterrupt during setup closes the local connection and is not sticky."""
    conns: list[_InterruptSetupConnection] = []

    def factory():
        conn = _InterruptSetupConnection()
        conns.append(conn)
        return conn

    adapter = DatabricksAdapter(connection_factory=factory)
    with pytest.raises(KeyboardInterrupt, match="interrupted in setup"):
        adapter._connect()
    assert conns[0].closed is True
    assert adapter._connection is None
    # Not sticky: the next connect retries the open.
    with pytest.raises(KeyboardInterrupt, match="interrupted in setup"):
        adapter._connect()
    assert len(conns) == 2


def test_close_interrupted_first_time_closes_on_retry() -> None:
    """An interrupt in close() keeps the connection; a second close() closes it."""
    conn = _InterruptOnceConnection()
    adapter = DatabricksAdapter(connection_factory=lambda: conn)
    adapter._connect()
    assert adapter._connection is conn
    with pytest.raises(KeyboardInterrupt, match="interrupted in close"):
        adapter.close()
    assert adapter._connection is conn
    adapter.close()
    assert conn.closed is True
    assert conn.close_calls == 2
    assert adapter._connection is None


def test_slow_close_returns_within_deadline() -> None:
    """A wedged connector close returns from adapter.close() in under 7 s."""
    conn = _SlowCloseConnection()
    adapter = DatabricksAdapter(connection_factory=lambda: conn)
    adapter._connect()
    try:
        started_at = time.monotonic()
        adapter.close()
        assert time.monotonic() - started_at < 7
        assert adapter._connection is None
    finally:
        # The product abandons the close at its deadline; the test
        # owns stopping it.
        conn.release_close.set()
    assert conn.close_thread is not None
    conn.close_thread.join(timeout=10)
    assert not conn.close_thread.is_alive()
    assert conn.closed is True


def test_injected_connection_survives_close() -> None:
    """An injected connection reads, survives close(), and reads again unclosed."""
    conn = _FakeConnection()
    adapter = DatabricksAdapter(connection=conn)
    assert adapter._fetch(IDENTITY_SQL) == [("user@example.org", "main", "demo")]
    adapter.close()
    assert conn.closed is False
    assert conn.close_calls == 0
    assert adapter._fetch(IDENTITY_SQL) == [("user@example.org", "main", "demo")]
    assert conn.closed is False


def test_sdk_wait_bound_leaves_stdlib_alone():
    """The redirect-wait bound touches only the SDK classes, never the stdlib."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from dataprune.adapters.databricks.connection import _bound_browser_wait

    oauth = pytest.importorskip("databricks.sdk.oauth")
    with _bound_browser_wait():
        assert HTTPServer.timeout is None
        assert BaseHTTPRequestHandler.timeout is None
    assert HTTPServer.timeout is None
    assert BaseHTTPRequestHandler.timeout is None
    assert oauth.HTTPServer.timeout == 300
    assert oauth._OAuthCallback.timeout == 300


def test_sdk_server_subclass_is_left_alone(monkeypatch):
    """An SDK-provided HTTPServer subclass is never swapped; the fallback bounds the wait."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from dataprune.adapters.databricks.connection import _bound_browser_wait

    oauth = pytest.importorskip("databricks.sdk.oauth")

    class _SdkRedirectServer(HTTPServer):
        """Stands in for a future SDK that ships its own server class."""

    monkeypatch.setattr(oauth, "HTTPServer", _SdkRedirectServer)
    with _bound_browser_wait(2):
        assert oauth.HTTPServer is _SdkRedirectServer
        assert HTTPServer.timeout == 2
        assert BaseHTTPRequestHandler.timeout == 2
    assert oauth.HTTPServer is _SdkRedirectServer
    assert HTTPServer.timeout is None
    assert BaseHTTPRequestHandler.timeout is None


def test_bound_wait_fallback_nests_across_overlap(monkeypatch):
    """Overlapping fallback waits: the first exit must not lift the bound."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from dataprune.adapters.databricks.connection import _bound_browser_wait

    try:
        from databricks.sdk import oauth
    except ImportError:
        pass
    else:
        monkeypatch.delattr(oauth, "HTTPServer", raising=False)
        monkeypatch.delattr(oauth, "_OAuthCallback", raising=False)
    first = _bound_browser_wait(2)
    second = _bound_browser_wait(2)
    first.__enter__()
    try:
        second.__enter__()
        try:
            assert HTTPServer.timeout == 2
            assert BaseHTTPRequestHandler.timeout == 2
        finally:
            first.__exit__(None, None, None)
        assert HTTPServer.timeout == 2
        assert BaseHTTPRequestHandler.timeout == 2
    finally:
        second.__exit__(None, None, None)
    assert HTTPServer.timeout is None
    assert BaseHTTPRequestHandler.timeout is None


@pytest.fixture
def _clean_scrub_registries():
    from dataprune.adapters.databricks import connection as connection_module

    saved = {}
    for name in ("_SCRUB_SECRETS", "_SCRUB_HOSTS", "_SCRUB_PATHS"):
        registry = getattr(connection_module, name)
        if hasattr(registry, "snapshot"):
            saved[name] = registry.snapshot()
        else:
            saved[name] = set(registry)
    yield
    for name, values in saved.items():
        registry = getattr(connection_module, name)
        if hasattr(registry, "_values"):
            registry._values = tuple(values)
        else:
            registry.clear()
            registry.update(values)


def test_scrub_registry_thread_hammer(_clean_scrub_registries):
    """Concurrent scrub adds never break concurrent scrub reads."""
    from dataprune.adapters.databricks.connection import (
        _env_secrets,
        _scrub_for_logs,
        install_log_scrubbing,
        register_profile_secrets,
    )

    for i in range(2000):
        install_log_scrubbing(f"hammer-{i}.example.com", f"/hammer/path-{i}")
    stop = time.monotonic() + 2
    errors: list[BaseException] = []

    def add_loop(n: int) -> None:
        try:
            i = 0
            while time.monotonic() < stop:
                install_log_scrubbing(f"writer-{n}-{i}.example.com", f"/writer-{n}/{i}")
                register_profile_secrets(
                    {"token": f"tok-{n}-{i}", "client_id": "", "client_secret": ""}
                )
                i += 1
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def read_loop() -> None:
        try:
            text = "retry against hammer-1.example.com with bearer tok-x"
            while time.monotonic() < stop:
                _scrub_for_logs(text)
                _env_secrets()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=add_loop, args=(n,)) for n in range(2)]
    threads += [threading.Thread(target=read_loop) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []

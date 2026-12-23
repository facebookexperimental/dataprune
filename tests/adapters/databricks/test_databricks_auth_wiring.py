# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Real-library auth checks (optional): skipped without the SDK installed.

Construction-time choices only, except for the provider tests, which run
the adapter's own provider builder against a recording strategy. No token
is acquired and no browser opens: the recording strategy never talks to
a server, and the connector is stubbed where a connection is needed.
"""

import ssl
import time

import pytest

databricks_sdk = pytest.importorskip("databricks.sdk")

from databricks_canned import CannedConnection, inventory_handler  # noqa: E402

from dataprune.adapters.databricks import DatabricksAdapter  # noqa: E402
from dataprune.adapters.databricks import connection as connection_module  # noqa: E402
from dataprune.adapters.databricks.connection import strategy_for_mode  # noqa: E402

HOST = "example.cloud.databricks.com"
PATH = "/sql/1.0/warehouses/abc123"
INVALID_HOST = "example.invalid"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "DATABRICKS_SERVER_HOSTNAME",
        "DATABRICKS_HTTP_PATH",
        "DATABRICKS_TOKEN",
        "DATABRICKS_CLIENT_ID",
        "DATABRICKS_CLIENT_SECRET",
        "DATABRICKS_CONFIG_PROFILE",
        "DATABRICKS_CONFIG_FILE",
        "DATABRICKS_OAUTH_SCOPES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", HOST)
    monkeypatch.setenv("DATABRICKS_HTTP_PATH", PATH)


class _RecordingStrategy:
    """A credential strategy that records the config it was given."""

    def __init__(self) -> None:
        self.cfg = None

    def auth_type(self) -> str:
        return "recording"

    def __call__(self, cfg):  # type: ignore[no-untyped-def]
        self.cfg = cfg
        return lambda: {"Authorization": "Bearer recorded-token"}


def _stub_host_metadata(monkeypatch):
    """Stub the SDK's host-metadata lookup: Config must not touch the network."""

    def _fail(*args: object, **kwargs: object) -> None:
        raise ValueError("stubbed host metadata")

    monkeypatch.setattr("databricks.sdk.config.get_host_metadata", _fail)


@pytest.fixture(autouse=True)
def _no_sdk_network(monkeypatch):
    """Every test in this module builds Config without network access."""
    _stub_host_metadata(monkeypatch)


def _recording_provider(monkeypatch, adapter):
    """Build the adapter's provider with a recording strategy; return cfg."""
    recording = _RecordingStrategy()
    monkeypatch.setattr(
        connection_module,
        "strategy_for_mode",
        lambda mode: recording,
    )
    adapter._build_credentials_provider()
    assert recording.cfg is not None
    return recording.cfg


def _stray_env(monkeypatch, tmp_path):
    """Credentials and a config file for modes other than the selected one."""
    monkeypatch.setenv("DATABRICKS_TOKEN", "stray-pat-token")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "stray-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "stray-client-secret")
    monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "probe")
    profile_file = tmp_path / "databrickscfg"
    profile_file.write_text("[DEFAULT]\ntoken = file-token\nclient_id = file-client\n")
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(profile_file))


@pytest.mark.parametrize(
    ("mode", "env"),
    [
        ("external-browser", {}),
        ("oauth-m2m", {"DATABRICKS_CLIENT_ID": "cid", "DATABRICKS_CLIENT_SECRET": "csec"}),
        ("pat", {"DATABRICKS_TOKEN": "dapi-token"}),
    ],
)
def test_construction_time_auth_choice(monkeypatch, mode, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    adapter = DatabricksAdapter.from_options({"auth": mode})
    assert adapter.auth_mode == mode
    assert strategy_for_mode(mode).auth_type() == mode
    assert "dapi-token" not in repr(adapter.__dict__)
    assert "csec" not in repr(adapter.__dict__)


def test_sdk_registers_all_three_strategies():
    assert {
        strategy_for_mode(mode).auth_type() for mode in ("external-browser", "oauth-m2m", "pat")
    } == {
        "external-browser",
        "oauth-m2m",
        "pat",
    }


def test_config_uses_only_the_selected_mode_pat(monkeypatch, tmp_path):
    _stray_env(monkeypatch, tmp_path)
    monkeypatch.setenv("DATABRICKS_TOKEN", "selected-pat-token")
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=5,
    )
    cfg = _recording_provider(monkeypatch, adapter)
    assert cfg.token == "selected-pat-token"
    assert cfg.client_id == ""
    assert cfg.client_secret == ""
    assert cfg.profile == ""
    assert cfg.get_scopes() == ["sql"]


def test_config_uses_only_the_selected_mode_oauth(monkeypatch, tmp_path):
    _stray_env(monkeypatch, tmp_path)
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "selected-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "selected-client-secret")
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode="oauth-m2m",
        connect_timeout=5,
    )
    cfg = _recording_provider(monkeypatch, adapter)
    assert cfg.client_id == "selected-client-id"
    assert cfg.client_secret == "selected-client-secret"
    assert cfg.token == ""
    assert cfg.profile == ""
    # Least-privilege default: the plain "sql" scope is no longer offered.
    assert cfg.get_scopes() == ["sql:read:restricted-query"]


def test_config_oauth_scopes_option_applies(monkeypatch):
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "selected-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "selected-client-secret")
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", INVALID_HOST)
    adapter = DatabricksAdapter.from_options(
        {"auth": "oauth-m2m", "oauth_scopes": "sql:read", "connect_timeout": "5"},
    )
    cfg = _recording_provider(monkeypatch, adapter)
    assert cfg.get_scopes() == ["sql:read"]


def test_config_oauth_scopes_env_applies(monkeypatch):
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "selected-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "selected-client-secret")
    monkeypatch.setenv("DATABRICKS_OAUTH_SCOPES", "sql:read, offline_access")
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", INVALID_HOST)
    adapter = DatabricksAdapter.from_options({"auth": "oauth-m2m", "connect_timeout": "5"})
    cfg = _recording_provider(monkeypatch, adapter)
    # The SDK sorts and dedupes the scopes it receives.
    assert cfg.get_scopes() == ["offline_access", "sql:read"]


@pytest.mark.parametrize("mode", ["pat", "external-browser"])
def test_config_oauth_scopes_ignored_for_other_modes(monkeypatch, mode):
    if mode == "pat":
        monkeypatch.setenv("DATABRICKS_TOKEN", "selected-pat-token")
    else:
        monkeypatch.setattr(connection_module, "is_interactive", lambda: True)
    monkeypatch.setenv("DATABRICKS_SERVER_HOSTNAME", INVALID_HOST)
    adapter = DatabricksAdapter.from_options(
        {"auth": mode, "oauth_scopes": "sql:read", "connect_timeout": "5"},
    )
    cfg = _recording_provider(monkeypatch, adapter)
    assert cfg.get_scopes() == ["sql"]


def test_config_browser_ignores_service_principal_env(monkeypatch, tmp_path):
    _stray_env(monkeypatch, tmp_path)
    monkeypatch.setattr(connection_module, "is_interactive", lambda: True)
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode="external-browser",
        connect_timeout=5,
    )
    cfg = _recording_provider(monkeypatch, adapter)
    assert cfg.client_id == ""
    assert cfg.client_secret == ""
    assert cfg.token == ""
    assert cfg.profile == ""
    assert cfg.get_scopes() == ["sql"]


def test_adapter_provider_end_to_end(monkeypatch):
    import databricks.sql as sql_module

    captured: dict = {}
    connection = CannedConnection(inventory_handler())

    def fake_connect(**kwargs):
        captured.update(kwargs)
        return connection

    monkeypatch.setattr(sql_module, "connect", fake_connect)
    monkeypatch.setattr(connection_module, "_check_tls", lambda *args, **kwargs: None)
    recording = _RecordingStrategy()
    monkeypatch.setattr(
        connection_module,
        "strategy_for_mode",
        lambda mode: recording,
    )
    monkeypatch.setenv("DATABRICKS_TOKEN", "selected-pat-token")
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=5,
    )
    from dataprune.adapters.protocols import Known, SchemaColumn

    assert adapter.get_all_columns("main.demo.wide_events") == [
        SchemaColumn(name="user_id", kind=Known("native"), data_type=Known("BIGINT")),
        SchemaColumn(name="event_name", kind=Known("native"), data_type=Known("STRING")),
        SchemaColumn(name="Mixed_Case", kind=Known("native"), data_type=Known("STRING")),
    ]
    assert captured["server_hostname"] == INVALID_HOST
    assert captured["http_path"] == PATH
    assert captured["user_agent_entry"] == "dataprune"
    # Per-request retries are decoupled from the connect budget: the
    # connector defaults govern count and duration, with retries spaced
    # by _retry_delay_max.
    assert captured["_retry_delay_max"] == 5
    assert "_retry_stop_after_attempts_duration" not in captured
    assert "_retry_stop_after_attempts_count" not in captured
    assert captured["_socket_timeout"] == 30
    provider = captured["credentials_provider"]
    assert provider()() == {"Authorization": "Bearer recorded-token"}
    assert recording.cfg is not None
    assert recording.cfg.get_scopes() == ["sql"]


def test_bad_host_reports_network_error(monkeypatch):
    import socket

    import databricks.sql as sql_module

    from dataprune.adapters.databricks import DatabricksAdapterError

    # Hold the probe bound but not listening for the whole test: the
    # port stays refused, and no other process can take it between the
    # probe and the connect. (A released port could be grabbed by
    # another worker's fixture server, turning a fast refusal into
    # a hung read.)
    # Small retry count and a tiny retry floor: the connector's
    # connect-error backoff is min(2**attempt * delay_min, delay_max),
    # so delay_min alone caps every retry sleep.
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    closed_port = probe.getsockname()[1]
    try:
        real_connect = sql_module.connect

        def redirect(**kwargs):
            kwargs["_connection_uri"] = f"http://127.0.0.1:{closed_port}/sql/1.0/warehouses/w1"
            kwargs["enable_telemetry"] = False
            kwargs["_retry_stop_after_attempts_count"] = 2
            kwargs["_retry_delay_min"] = 0.1
            return real_connect(**kwargs)

        monkeypatch.setattr(sql_module, "connect", redirect)
        monkeypatch.setattr(connection_module, "_check_tls", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            connection_module,
            "strategy_for_mode",
            lambda mode: _RecordingStrategy(),
        )
        monkeypatch.setenv("DATABRICKS_TOKEN", "fake-token")
        adapter = DatabricksAdapter(
            server_hostname="127.0.0.1",
            http_path=PATH,
            auth_mode="pat",
            connect_timeout=5,
        )
        # Warm the connector's Thrift backend before starting the timer:
        # importing the generated ttypes module costs ~37 s under
        # coverage tracing, and that import must not count against the
        # connection timeout below.
        import databricks.sql.backend.thrift_backend  # noqa: F401

        started = time.monotonic()
        with pytest.raises(DatabricksAdapterError, match="host or network"):
            adapter.get_all_columns("main.demo.wide_events")
        assert time.monotonic() - started < 20
    finally:
        probe.close()


def test_connect_precheck_refuses_before_connector(monkeypatch):
    import databricks.sql as sql_module

    from dataprune.adapters.databricks import DatabricksAdapterError

    for name in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    calls = []
    monkeypatch.setattr(sql_module, "connect", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setenv("DATABRICKS_TOKEN", "fake-token")
    adapter = DatabricksAdapter(
        server_hostname="127.0.0.1",
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=5,
    )
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        adapter.get_all_columns("main.demo.wide_events")
    assert calls == []


def test_connect_runs_tls_precheck_before_connector(monkeypatch):
    import databricks.sql as sql_module
    from databricks_canned import CannedConnection, inventory_handler

    order: list[str] = []
    monkeypatch.setattr(
        connection_module,
        "_check_tls",
        lambda *args, **kwargs: order.append("tls"),
    )
    connection = CannedConnection(inventory_handler())

    def fake_connect(**kwargs):
        order.append("connect")
        return connection

    monkeypatch.setattr(sql_module, "connect", fake_connect)
    monkeypatch.setattr(
        connection_module,
        "strategy_for_mode",
        lambda mode: _RecordingStrategy(),
    )
    monkeypatch.setenv("DATABRICKS_TOKEN", "fake-token")
    adapter = DatabricksAdapter(
        server_hostname="probe.invalid",
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=5,
    )
    adapter.get_all_columns("main.demo.wide_events")
    assert order == ["tls", "connect"]


def test_connect_tls_precheck_timeout_is_capped(monkeypatch):
    import databricks.sql as sql_module
    from databricks_canned import CannedConnection, inventory_handler

    seen: list[float] = []
    monkeypatch.setattr(
        connection_module,
        "_check_tls",
        lambda host, timeout, *args, **kwargs: seen.append(timeout),
    )
    connection = CannedConnection(inventory_handler())
    monkeypatch.setattr(sql_module, "connect", lambda **kwargs: connection)
    monkeypatch.setattr(
        connection_module,
        "strategy_for_mode",
        lambda mode: _RecordingStrategy(),
    )
    monkeypatch.setenv("DATABRICKS_TOKEN", "fake-token")
    adapter = DatabricksAdapter(
        server_hostname="probe.invalid",
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=60,
    )
    adapter.get_all_columns("main.demo.wide_events")
    assert seen == [30]
    adapter = DatabricksAdapter(
        server_hostname="probe.invalid",
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=10,
    )
    adapter.get_all_columns("main.demo.wide_events")
    assert seen == [30, 10]


_HOSTILE_ENV = {
    "DATABRICKS_TOKEN": "hostile-pat-token",
    "DATABRICKS_CLIENT_ID": "hostile-client-id",
    "DATABRICKS_CLIENT_SECRET": "hostile-client-secret",
    "DATABRICKS_CONFIG_PROFILE": "hostile-profile",
    "DATABRICKS_CONFIG_FILE": "/tmp/hostile-databrickscfg",
    "DATABRICKS_ACCOUNT_ID": "hostile-account",
    "DATABRICKS_WORKSPACE_ID": "hostile-workspace",
    "DATABRICKS_GROUP_ID": "hostile-group",
    "DATABRICKS_CLOUD": "aws",
    "DATABRICKS_DISCOVERY_URL": "http://127.0.0.1:9/.well-known/oauth-authorization-server",
    "DATABRICKS_TOKEN_AUDIENCE": "hostile-audience",
    "DATABRICKS_USERNAME": "hostile-user",
    "DATABRICKS_PASSWORD": "hostile-password",
    "DATABRICKS_OIDC_TOKEN_ENV": "HOSTILE_OIDC",
    "DATABRICKS_OIDC_TOKEN_FILE": "/tmp/hostile-oidc",
    "DATABRICKS_GOOGLE_SERVICE_ACCOUNT": "hostile-sa",
    "GOOGLE_CREDENTIALS": "hostile-google",
    "DATABRICKS_AZURE_RESOURCE_ID": "hostile-resource",
    "ARM_USE_MSI": "true",
    "ARM_CLIENT_SECRET": "hostile-azure-secret",
    "ARM_CLIENT_ID": "hostile-azure-id",
    "ARM_TENANT_ID": "hostile-tenant",
    "ARM_ENVIRONMENT": "hostile-env",
    "DATABRICKS_CLI_PATH": "/tmp/hostile-cli",
    "DATABRICKS_CLUSTER_ID": "hostile-cluster",
    "DATABRICKS_WAREHOUSE_ID": "hostile-warehouse",
    "DATABRICKS_SERVERLESS_COMPUTE_ID": "hostile-compute",
    "DATABRICKS_METADATA_SERVICE_URL": "http://127.0.0.1:9/metadata",
    "DATABRICKS_DEBUG_HEADERS": "true",
}


@pytest.mark.parametrize("mode", ["pat", "oauth-m2m", "external-browser"])
def test_config_blanks_every_env_sourced_field(monkeypatch, mode):
    for name, value in _HOSTILE_ENV.items():
        monkeypatch.setenv(name, value)
    if mode == "pat":
        monkeypatch.setenv("DATABRICKS_TOKEN", "selected-pat-token")
    if mode == "oauth-m2m":
        monkeypatch.setenv("DATABRICKS_CLIENT_ID", "selected-client-id")
        monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "selected-client-secret")
    if mode == "external-browser":
        monkeypatch.setattr(connection_module, "is_interactive", lambda: True)
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode=mode,
        connect_timeout=5,
    )
    cfg = _recording_provider(monkeypatch, adapter)
    assert cfg.host == f"https://{INVALID_HOST}"
    assert cfg.discovery_url == ""
    assert cfg.token_audience == ""
    assert cfg.account_id == ""
    assert cfg.workspace_id == ""
    assert cfg.group_id == ""
    assert cfg.cloud is None
    assert cfg.azure_environment == ""
    assert cfg.databricks_cli_path == ""
    assert cfg.cluster_id == ""
    assert cfg.warehouse_id == ""
    assert cfg.serverless_compute_id == ""
    assert cfg.config_file == ""
    assert cfg.debug_headers is False
    assert cfg.profile == ""
    if mode == "pat":
        assert cfg.token == "selected-pat-token"
        assert cfg.client_id == ""
    elif mode == "oauth-m2m":
        assert cfg.client_id == "selected-client-id"
        assert cfg.token == ""
    else:
        assert cfg.token == ""
        assert cfg.client_id == ""


def test_hostile_discovery_url_receives_no_request(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    requests_seen: list[str] = []

    class _RecordingHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests_seen.append(self.path)
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            requests_seen.append(self.path)
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv(
            "DATABRICKS_DISCOVERY_URL",
            f"http://127.0.0.1:{port}/.well-known/oauth-authorization-server",
        )
        monkeypatch.setenv("DATABRICKS_CLIENT_ID", "sp-client-id")
        monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "sp-secret-value")
        adapter = DatabricksAdapter(
            server_hostname=INVALID_HOST,
            http_path=PATH,
            auth_mode="oauth-m2m",
            connect_timeout=5,
        )
        from dataprune.adapters.databricks import DatabricksAdapterError

        with pytest.raises(DatabricksAdapterError):
            adapter._build_credentials_provider()
    finally:
        server.shutdown()
        server.server_close()
    assert requests_seen == []


def test_provider_uses_remaining_connect_budget(monkeypatch):
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=20,
    )
    recording = _RecordingStrategy()
    monkeypatch.setattr(
        connection_module,
        "strategy_for_mode",
        lambda mode: recording,
    )
    adapter._build_credentials_provider(budget=15)
    assert recording.cfg is not None
    assert recording.cfg.retry_timeout_seconds == 5
    adapter._build_credentials_provider()
    assert recording.cfg.retry_timeout_seconds == 10


def test_m2m_unreachable_host_reports_network_error(monkeypatch):
    import time as _time

    from dataprune.adapters.databricks import DatabricksAdapterError

    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "sp-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "sp-secret-value")
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode="oauth-m2m",
        connect_timeout=5,
    )
    started = _time.monotonic()
    with pytest.raises(DatabricksAdapterError, match="host or network"):
        adapter._build_credentials_provider()
    assert _time.monotonic() - started < 30


def test_from_options_blank_value_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-token")
    monkeypatch.setenv("DATABRICKS_CATALOG", "env_catalog")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "env_schema")
    monkeypatch.setenv("DATABRICKS_STATEMENT_TIMEOUT", "90")
    monkeypatch.setenv("DATABRICKS_CONNECT_TIMEOUT", "25")
    adapter = DatabricksAdapter.from_options(
        {
            "auth": "pat",
            "catalog": "",
            "schema": "   ",
            "statement_timeout": "",
            "connect_timeout": "   ",
        },
    )
    assert adapter.catalog == "env_catalog"
    assert adapter.schema == "env_schema"
    assert adapter.statement_timeout == 90
    assert adapter.connect_timeout == 25


def test_from_options_blank_env_value_means_unset(monkeypatch):
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-token")
    monkeypatch.setenv("DATABRICKS_CATALOG", "   ")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "  ")
    monkeypatch.setenv("DATABRICKS_STATEMENT_TIMEOUT", "   ")
    monkeypatch.setenv("DATABRICKS_CONNECT_TIMEOUT", "  ")
    adapter = DatabricksAdapter.from_options({"auth": "pat"})
    assert adapter.catalog is None
    assert adapter.schema is None
    assert adapter.statement_timeout == 300
    assert adapter.connect_timeout == 60


def test_config_retry_budget_reserves_one_request_timeout(monkeypatch):
    adapter = DatabricksAdapter(
        server_hostname=INVALID_HOST,
        http_path=PATH,
        auth_mode="pat",
        connect_timeout=60,
    )
    kwargs = adapter._config_kwargs(budget=60)
    assert kwargs["retry_timeout_seconds"] == 50
    assert kwargs["http_timeout_seconds"] == 10


def test_mapping_uses_real_connector_exception_shapes(monkeypatch):
    import urllib3
    from databricks.sql.exc import (
        MaxRetryDurationError,
        RequestError,
        ServerOperationError,
    )

    from dataprune.adapters.databricks.connection import map_driver_error

    def mapped(exc):
        return map_driver_error(exc, "query", lambda t: t)

    assert "warehouse unavailable or throttled" in mapped(
        RequestError("Error during request to server: x", {"http-code": 503}, None)
    )
    assert "warehouse unavailable or throttled" in mapped(
        RequestError("Error during request to server: x", {"http-code": 429}, None)
    )
    assert "HTTP 503" in mapped(
        RequestError("Error during request to server: x", {"http-code": 503}, None)
    )
    assert "warehouse unavailable or throttled" in mapped(
        MaxRetryDurationError(
            "Retry request would exceed Retry policy max retry duration of 900 seconds",
            {"http-code": 503},
            None,
        )
    )
    pool = urllib3.HTTPConnectionPool("127.0.0.1", 80)
    assert "warehouse unavailable or throttled" in mapped(
        urllib3.exceptions.MaxRetryError(
            pool,
            "/sql",
            urllib3.exceptions.ResponseError("too many 503 error responses"),
        )
    )
    assert "warehouse unavailable or throttled" in mapped(
        urllib3.exceptions.MaxRetryError(
            pool,
            "/sql",
            urllib3.exceptions.ResponseError("too many 429 error responses"),
        )
    )
    assert "host or network" in mapped(
        urllib3.exceptions.MaxRetryError(
            pool,
            "/sql",
            urllib3.exceptions.NewConnectionError(None, "Name or service not known"),
        )
    )
    # A bare retry-duration error with no status evidence is not blamed
    # on the warehouse or the host.
    assert "warehouse unavailable" not in mapped(
        MaxRetryDurationError(
            "Retry request would exceed Retry policy max retry duration of 900 seconds",
            None,
            None,
        )
    )
    assert "host or network" not in mapped(
        MaxRetryDurationError(
            "Retry request would exceed Retry policy max retry duration of 900 seconds",
            None,
            None,
        )
    )
    assert "permission denied" in mapped(
        ServerOperationError(" [PERMISSION_DENIED] not allowed", None)
    )
    # Real time-exhaustion shape, built exactly as the connector builds
    # it: a RequestError with no HTTP code, no-retry-reason
    # "non-retryable error", and the MaxRetryDurationError among args.
    from databricks.sql.utils import NoRetryReason, RequestErrorInfo

    duration_error = MaxRetryDurationError(
        "Retry request would exceed Retry policy max retry duration of 900 seconds"
    )
    info = RequestErrorInfo(
        error=duration_error,
        error_message="",
        retry_delay=None,
        http_code=None,
        method="OpenSession",
        request=None,
    )
    context = info.full_info_logging_context(NoRetryReason.NOT_RETRYABLE, 30, 30, 150.0, 900)
    message = info.user_friendly_error_message(NoRetryReason.NOT_RETRYABLE, 30, 150.0)
    assert context["no-retry-reason"] == "non-retryable error"
    assert "may be starting or throttled, or the network is failing" in mapped(
        RequestError(message, context, None, duration_error)
    )
    # The same exhaustion WITH an HTTP 503 is still a warehouse problem.
    assert "warehouse unavailable or throttled" in mapped(
        RequestError(
            "Error during request to server. Retry request would exceed "
            "Retry policy max retry duration of 900 seconds",
            {"http-code": 503, "no-retry-reason": "out of time"},
            None,
        )
    )


def _scope_mismatch_error(
    *, requested="sql", assigned="sql:read:restricted-query", client="<redacted>"
):
    """The recorded scope-mismatch shape: the SDK's ValueError wrapped by the connector.

    The SDK raises ``ValueError("access_denied: ...")`` from the token
    endpoint; the connector wraps it as a RequestError with http-code
    None, an empty error-message, and the ValueError among the args.
    The host URL stays None: passing one would fire connector telemetry.
    """
    from databricks.sql.exc import RequestError
    from databricks.sql.utils import NoRetryReason, RequestErrorInfo

    if assigned is None:
        detail = f"access_denied: Scopes '{requested}' are not assigned to the client {client}"
    else:
        detail = (
            f"access_denied: Scopes '{requested}' are not assigned to the client {client}; "
            f"the client has scope(s) [{assigned}] that cannot send this request"
        )
    sdk_error = ValueError(detail)
    info = RequestErrorInfo(
        error=sdk_error,
        error_message="",
        retry_delay=None,
        http_code=None,
        method="OpenSession",
        request=None,
    )
    context = info.full_info_logging_context(NoRetryReason.NOT_RETRYABLE, 30, 30, 150.0, 900)
    text = info.user_friendly_error_message(NoRetryReason.NOT_RETRYABLE, 30, 150.0)
    assert context["http-code"] is None
    assert context["error-message"] == ""
    return RequestError(text, context, None, sdk_error)


def test_mapping_scope_mismatch_names_scopes_and_remedy():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _scope_mismatch_error(),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    # Assert on the verdict prefix, not substrings: the raw text appended
    # at the end also contains the scopes, so substring checks would pass
    # even if the scope regexes never matched.
    assert message.startswith(
        "Databricks authentication failed: OAuth scope mismatch: requested scope(s) "
        "'sql' are not assigned to the client; the client has scope(s) "
        "[sql:read:restricted-query]. Set DATABRICKS_OAUTH_SCOPES "
        "(or --adapter-option oauth_scopes=...) to 'sql:read:restricted-query' "
        "so the requested scopes match the assigned scopes: "
    )
    assert "[unknown]" not in message
    assert "check the credentials" not in message


def test_mapping_scope_mismatch_remedy_uses_assigned_scopes():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _scope_mismatch_error(assigned="sql:read"),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert message.startswith(
        "Databricks authentication failed: OAuth scope mismatch: requested scope(s) "
        "'sql' are not assigned to the client; the client has scope(s) [sql:read]. "
        "Set DATABRICKS_OAUTH_SCOPES (or --adapter-option oauth_scopes=...) to 'sql:read' "
        "so the requested scopes match the assigned scopes: "
    )


def test_mapping_scope_mismatch_names_requested_scope():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _scope_mismatch_error(requested="all-apis", assigned="sql:read"),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert message.startswith(
        "Databricks authentication failed: OAuth scope mismatch: requested scope(s) "
        "'all-apis' are not assigned to the client; the client has scope(s) [sql:read]. "
    )
    assert "[unknown]" not in message


def test_mapping_scope_mismatch_needs_access_denied_gate():
    from databricks.sql.exc import RequestError

    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        RequestError(
            "Scopes 'sql' are not assigned to the client <redacted>",
            {"method": "OpenSession"},
            None,
        ),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert "OAuth scope mismatch" not in message


@pytest.mark.parametrize(
    ("mode", "remedy"),
    [
        ("pat", "check the token in DATABRICKS_TOKEN"),
        ("external-browser", "Sign in again with an account/client granted the requested scopes"),
    ],
)
def test_mapping_scope_mismatch_remedy_depends_on_mode(mode, remedy):
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _scope_mismatch_error(),
        "connection",
        lambda t: t,
        auth_mode=mode,
    )
    assert "OAuth scope mismatch" in message
    assert remedy in message
    assert "DATABRICKS_OAUTH_SCOPES" not in message


def test_mapping_scope_mismatch_without_assigned_scopes_names_default():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _scope_mismatch_error(assigned=None),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert message.startswith(
        "Databricks authentication failed: OAuth scope mismatch: requested scope(s) "
        "'sql' are not assigned to the client; the client has scope(s) [unknown]. "
        "Set DATABRICKS_OAUTH_SCOPES (or --adapter-option oauth_scopes=...) "
        "to 'sql:read:restricted-query' so the requested scopes match the assigned scopes: "
    )


def test_mapping_scope_mismatch_scrubs_client_and_host():
    from dataprune.adapters.databricks.connection import map_driver_error, scrub_text

    client_id = "fake-client-id-abcdef-123456"
    message = map_driver_error(
        _scope_mismatch_error(client=client_id),
        "connection",
        lambda t: scrub_text(t, hostname=HOST, secrets=(client_id,)),
        auth_mode="oauth-m2m",
    )
    assert "OAuth scope mismatch" in message
    assert client_id not in message
    assert HOST not in message


def _session_403_error(*, error_message, method="OpenSession", error=None):
    """A 403 RequestError built exactly as the connector builds it.

    The connector's error object carries an EOFError (an empty string
    when rendered), so the real message for an empty server message is
    "Error during request to server. ", not "... None".
    """
    from databricks.sql.exc import RequestError
    from databricks.sql.utils import NoRetryReason, RequestErrorInfo

    info = RequestErrorInfo(
        error=EOFError() if error is None else error,
        error_message=error_message,
        retry_delay=None,
        http_code=403,
        method=method,
        request=None,
    )
    context = info.full_info_logging_context(NoRetryReason.NOT_RETRYABLE, 30, 30, 150.0, 900)
    text = info.user_friendly_error_message(NoRetryReason.NOT_RETRYABLE, 30, 150.0)
    return RequestError(text, context, None)


def test_mapping_empty_403_names_restricted_query():
    from dataprune.adapters.databricks.connection import map_driver_error

    # Recorded live shape: OpenSession fails with HTTP 403 and an empty
    # server message, built exactly as the connector builds it.
    message = map_driver_error(
        _session_403_error(error_message=""),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert "refused the SQL session (HTTP 403)" in message
    assert "Restricted query" in message
    assert "sql:read:restricted-query" in message
    assert "'Can use'" in message
    assert "Databricks SQL access" in message
    assert message.endswith(": Error during request to server.")


def test_mapping_empty_403_keeps_connector_detail():
    from dataprune.adapters.databricks.connection import map_driver_error

    # Empty server message but the connector error carries detail: the
    # OpenSession branch must fire (the boilerplate check alone would
    # not) and the detail must be appended.
    message = map_driver_error(
        _session_403_error(error_message="", error=EOFError("TSocket read 0 bytes")),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert "refused the SQL session (HTTP 403)" in message
    assert message.endswith(": Error during request to server. TSocket read 0 bytes")


def test_mapping_empty_403_non_session_refuses_request():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _session_403_error(error_message="", method="ExecuteStatement"),
        "query",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert "refused the request (HTTP 403)" in message
    assert "refused the SQL session" not in message


@pytest.mark.parametrize(
    ("mode", "remedy"),
    [
        ("pat", "check DATABRICKS_TOKEN"),
        ("external-browser", "sign in again"),
    ],
)
def test_mapping_empty_403_remedy_depends_on_mode(mode, remedy):
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _session_403_error(error_message=""),
        "connection",
        lambda t: t,
        auth_mode=mode,
    )
    assert "refused the SQL session (HTTP 403)" in message
    assert remedy in message
    assert "OAuth scope level" not in message


def test_mapping_bad_pat_token_is_rejected():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _session_403_error(error_message="Invalid access token."),
        "connection",
        lambda t: t,
        auth_mode="pat",
    )
    assert message.startswith(
        "Databricks authentication failed: the personal access token was rejected; "
        "check DATABRICKS_TOKEN: "
    )
    assert "refused the SQL session" not in message


def test_mapping_invalid_token_m2m_names_service_principal():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _session_403_error(error_message="Invalid access token."),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert "the OAuth access token was rejected" in message
    assert "DATABRICKS_CLIENT_ID" in message


def test_mapping_wrong_warehouse_names_http_path_and_can_use():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _session_403_error(
            error_message=(
                "PERMISSION_DENIED: test-principal is not authorized to use this SQL Endpoint"
            ),
        ),
        "connection",
        lambda t: t,
        auth_mode="pat",
    )
    assert "not authorized to use the warehouse" in message
    assert "DATABRICKS_HTTP_PATH" in message
    assert "CAN USE" in message
    assert "lacks a needed grant" not in message


def test_mapping_query_time_token_text_is_not_a_rejected_token():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        RuntimeError("storage error: Invalid access token for the mounted path"),
        "query",
        lambda t: t,
        auth_mode="pat",
    )
    assert "the personal access token was rejected" not in message
    assert "check DATABRICKS_TOKEN" not in message


@pytest.mark.parametrize(
    ("mode", "remedy"),
    [
        ("pat", "check DATABRICKS_TOKEN"),
        ("oauth-m2m", "check DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET"),
        ("external-browser", "sign in again in the browser"),
        (None, "check the credentials in the environment"),
    ],
)
def test_mapping_generic_auth_remedy_depends_on_mode(mode, remedy):
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        RuntimeError("[UNAUTHENTICATED] bad credentials"),
        "connection",
        lambda t: t,
        auth_mode=mode,
    )
    assert "Databricks authentication failed" in message
    assert remedy in message


def test_mapping_403_with_message_is_not_empty_403():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _session_403_error(error_message="[PERMISSION_DENIED] not allowed"),
        "connection",
        lambda t: t,
        auth_mode="oauth-m2m",
    )
    assert "permission denied" in message
    assert "refused the SQL session" not in message


def _verification_error(*, code=18, message="self-signed certificate"):
    """An SSLCertVerificationError shaped like OpenSSL's real one."""
    error = ssl.SSLCertVerificationError(message)
    error.verify_code = code
    error.verify_message = message
    return error


def _tls_chain_error():
    """The recorded connector TLS shape: cert failure at the bottom of the chain.

    RequestError (message + retry-exhaustion context, the
    MaxRetryDurationError among the args) -> MaxRetryDurationError ->
    urllib3 SSLError -> SSLCertVerificationError, linked by __context__
    exactly as the connector's retry path raises them. The certificate
    text appears nowhere except in the deepest exception, so a detector
    that skips the chain or reads only the top level cannot find it.
    """
    import urllib3
    from databricks.sql.exc import MaxRetryDurationError, RequestError
    from databricks.sql.utils import NoRetryReason, RequestErrorInfo

    cert_error = _verification_error()
    duration_error = None
    try:
        raise cert_error
    except ssl.SSLError:
        try:
            raise urllib3.exceptions.SSLError(cert_error)
        except urllib3.exceptions.SSLError:
            # Raised, not just constructed: only a raise while handling
            # links __context__ the way the connector's retry path does.
            # (The `as` target is deleted at block exit, so capture it.)
            try:
                raise MaxRetryDurationError(
                    "Retry request would exceed Retry policy max retry duration of 900 seconds"
                )
            except MaxRetryDurationError as caught:
                duration_error = caught
    assert duration_error is not None
    info = RequestErrorInfo(
        error=duration_error,
        error_message="",
        retry_delay=None,
        http_code=None,
        method="OpenSession",
        request=None,
    )
    context = info.full_info_logging_context(NoRetryReason.NOT_RETRYABLE, 30, 30, 150.0, 900)
    text = info.user_friendly_error_message(NoRetryReason.NOT_RETRYABLE, 30, 150.0)
    return RequestError(text, context, None, duration_error)


def test_mapping_tls_verification_beats_max_retries():
    import urllib3

    from dataprune.adapters.databricks.connection import map_driver_error

    def mapped(exc):
        return map_driver_error(exc, "connection", lambda t: t)

    # The chain: _retry_exhausted is true for it, so a TLS branch
    # placed after the retries-exhausted branch would misreport it.
    assert "TLS certificate verification failed" in mapped(_tls_chain_error())
    assert "SSL_CERT_FILE" in mapped(_tls_chain_error())
    assert "retries exhausted" not in mapped(_tls_chain_error())
    assert "host or network" not in mapped(_tls_chain_error())
    # An urllib3 MaxRetryError chain: the MaxRetryError text itself says
    # "Max retries exceeded", which must not win over the TLS verdict.
    # The certificate error is reachable only through the reason link:
    # MaxRetryError keeps the reason out of its args.
    pool = urllib3.HTTPConnectionPool("127.0.0.1", 443)
    chained = urllib3.exceptions.MaxRetryError(
        pool,
        "/sql",
        urllib3.exceptions.SSLError(_verification_error()),
    )
    assert "TLS certificate verification failed" in mapped(chained)
    assert "SSL_CERT_FILE" in mapped(chained)
    assert "host or network" not in mapped(chained)


def test_mapping_tls_sdk_chain_names_requests_bundle():
    import requests
    import urllib3

    from dataprune.adapters.databricks.connection import map_driver_error

    cert_error = _verification_error()
    try:
        raise cert_error
    except ssl.SSLError:
        try:
            raise urllib3.exceptions.SSLError(cert_error)
        except urllib3.exceptions.SSLError as urllib_error:
            sdk_error = requests.exceptions.SSLError(urllib_error)
    assert "REQUESTS_CA_BUNDLE" in map_driver_error(sdk_error, "connection", lambda t: t)
    assert "SSL_CERT_FILE" not in map_driver_error(sdk_error, "connection", lambda t: t)


def test_mapping_tls_hostname_mismatch_names_host():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _verification_error(code=62, message="Hostname mismatch"),
        "connection",
        lambda t: t,
    )
    assert "does not match the workspace host" in message
    assert "DATABRICKS_SERVER_HOSTNAME" in message
    assert "SSL_CERT_FILE" not in message


def test_mapping_tls_expired_certificate_names_clock():
    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        _verification_error(code=10, message="certificate has expired"),
        "connection",
        lambda t: t,
    )
    assert "system clock" in message
    assert "SSL_CERT_FILE" not in message


def test_mapping_server_diagnostic_text_is_not_client_tls():
    from databricks.sql.exc import ServerOperationError

    from dataprune.adapters.databricks.connection import map_driver_error

    message = map_driver_error(
        ServerOperationError(
            "[CANNOT_CONNECT] failed to connect",
            {"diagnostic-info": "CERTIFICATE_VERIFY_FAILED in server log"},
        ),
        "query",
        lambda t: t,
    )
    assert "TLS" not in message


def test_mapping_plain_ssl_error_connect_is_tls_query_is_network():
    import ssl

    from dataprune.adapters.databricks.connection import map_driver_error

    connect_message = map_driver_error(
        ssl.SSLError("SSL: WRONG_VERSION_NUMBER wrong version number"),
        "connection",
        lambda t: t,
    )
    assert "TLS failure" in connect_message
    assert "host or network" not in connect_message
    query_message = map_driver_error(
        ssl.SSLEOFError("SSL: EOF occurred"),
        "query",
        lambda t: t,
    )
    assert "host or network" in query_message
    assert "TLS" not in query_message


def test_fetch_maps_throttled_warehouse_through_real_path(monkeypatch):
    from databricks.sql.exc import RequestError
    from databricks_canned import CannedConnection

    def handle(sql, params):
        if "INFORMATION_SCHEMA.TABLES" in sql.upper():
            raise RequestError("Error during request to server: x", {"http-code": 503}, None)
        return inventory_handler()(sql, params)

    connection = CannedConnection(handle)
    adapter = DatabricksAdapter(
        connection_factory=lambda: connection,
        server_hostname="example.cloud.databricks.com",
        http_path=PATH,
        auth_mode="pat",
    )
    with pytest.raises(Exception, match="warehouse unavailable or throttled"):
        adapter.get_all_columns("main.demo.wide_events")


def test_connector_retries_fit_with_small_delay_max(monkeypatch):
    import threading
    import time as _time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import databricks.sql as sql_module

    hits: list[float] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
            hits.append(_time.monotonic())
            self.send_response(503)
            self.send_header("Retry-After", "1")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        real_connect = sql_module.connect

        def redirect(**kwargs):
            kwargs["_connection_uri"] = (
                f"http://127.0.0.1:{server.server_address[1]}/sql/1.0/warehouses/w1"
            )
            kwargs["enable_telemetry"] = False
            # Bound only for the test: the adapter itself passes no count.
            kwargs["_retry_stop_after_attempts_count"] = 2
            return real_connect(**kwargs)

        monkeypatch.setattr(sql_module, "connect", redirect)
        monkeypatch.setattr(connection_module, "_check_tls", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            connection_module,
            "strategy_for_mode",
            lambda mode: _RecordingStrategy(),
        )
        monkeypatch.setenv("DATABRICKS_TOKEN", "probe-token")
        adapter = DatabricksAdapter(
            server_hostname="probe.invalid",
            http_path=PATH,
            auth_mode="pat",
            connect_timeout=5,
        )
        with pytest.raises(Exception, match="warehouse unavailable or throttled"):
            adapter.get_all_columns("main.demo.t")
    finally:
        server.shutdown()
        server.server_close()
    assert len(hits) == 3
    gaps = [round(b - a, 1) for a, b in zip(hits, hits[1:])]
    assert all(2 <= gap <= 20 for gap in gaps), gaps


def test_connector_time_exhaustion_reports_ambiguous_cause(monkeypatch):
    import threading
    import time as _time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import databricks.sql as sql_module

    from dataprune.adapters.databricks import DatabricksAdapterError

    class _Close(BaseHTTPRequestHandler):
        def handle_one_request(self):
            self.close_connection = True
            self.connection.close()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Close)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        real_connect = sql_module.connect

        def redirect(**kwargs):
            kwargs["_connection_uri"] = (
                f"http://127.0.0.1:{server.server_address[1]}/sql/1.0/warehouses/w1"
            )
            kwargs["enable_telemetry"] = False
            # Tiny duration, bound only for the test: the adapter itself
            # passes no duration.
            kwargs["_retry_stop_after_attempts_duration"] = 6
            return real_connect(**kwargs)

        monkeypatch.setattr(sql_module, "connect", redirect)
        monkeypatch.setattr(connection_module, "_check_tls", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            connection_module,
            "strategy_for_mode",
            lambda mode: _RecordingStrategy(),
        )
        monkeypatch.setenv("DATABRICKS_TOKEN", "probe-token")
        adapter = DatabricksAdapter(
            server_hostname="probe.invalid",
            http_path=PATH,
            auth_mode="pat",
            connect_timeout=5,
        )
        # Warm the connector's Thrift backend before starting the timer:
        # importing the generated ttypes module costs ~37 s under
        # coverage tracing, and that import must not count against the
        # connection timeout below.
        import databricks.sql.backend.thrift_backend  # noqa: F401

        started = _time.monotonic()
        with pytest.raises(
            DatabricksAdapterError,
            match="may be starting or throttled, or the network is failing",
        ):
            adapter.get_all_columns("main.demo.t")
        assert _time.monotonic() - started < 60
    finally:
        server.shutdown()
        server.server_close()


def test_missing_sdk_reports_sdk_not_connector(monkeypatch):
    import importlib.abc
    import sys

    from dataprune.adapters.databricks import DatabricksAdapterError

    blocked_names = {"databricks.sdk"}
    removed = {}

    class _BlockSdk(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name in blocked_names or any(name.startswith(f"{n}.") for n in blocked_names):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    finder = _BlockSdk()
    for name in list(sys.modules):
        if name == "databricks.sdk" or name.startswith("databricks.sdk."):
            removed[name] = sys.modules.pop(name)
    sys.meta_path.insert(0, finder)
    try:
        assert DatabricksAdapter.driver_available() is False
        # The pre-check is orthogonal to the missing-SDK path; stub it so
        # the test does not depend on sandbox DNS or proxy behavior.
        monkeypatch.setattr(connection_module, "_check_tls", lambda *args, **kwargs: None)
        adapter = DatabricksAdapter(
            server_hostname=INVALID_HOST,
            http_path=PATH,
            auth_mode="pat",
        )
        monkeypatch.setenv("DATABRICKS_TOKEN", "fake-token")
        with pytest.raises(DatabricksAdapterError, match="databricks-sdk is not installed"):
            adapter.get_all_columns("main.demo.t")
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(removed)


def test_missing_connector_reports_connector(monkeypatch):
    import importlib.abc
    import sys

    blocked_names = {"databricks.sql"}
    removed = {}

    class _BlockConnector(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name in blocked_names or any(name.startswith(f"{n}.") for n in blocked_names):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    finder = _BlockConnector()
    for name in list(sys.modules):
        if name == "databricks.sql" or name.startswith("databricks.sql."):
            removed[name] = sys.modules.pop(name)
    sys.meta_path.insert(0, finder)
    try:
        assert DatabricksAdapter.driver_available() is False
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(removed)

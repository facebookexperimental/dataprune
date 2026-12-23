# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Connection, auth, scrubbing and the statement allowlist."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import socket
import ssl
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import build_scope

from dataprune.adapters._session import WarehouseSession
from dataprune.adapters.databricks._scope import _ScanScope
from dataprune.adapters.databricks.statements import (
    ALLOWED_STATEMENTS,
    IDENTITY_SQL,
    WAREHOUSE_CLOCK_SQL,
)
from dataprune.adapters.options import AdapterOptionsError, ResolvedOptions
from dataprune.adapters.protocols import AdapterError, ScanContext
from dataprune.core.clock import clock_skew_refusal, unreadable_clock_refusal
from dataprune.core.text import install_command

logger = logging.getLogger(__name__)


class DatabricksAdapterError(AdapterError):
    """Databricks is unreachable, misconfigured, or returned unusable data."""


_MISSING_DRIVER_MESSAGE = (
    "databricks-sql-connector is not installed: run "
    f"`{install_command('dataprune[databricks]')}` from your DataPrune checkout."
)
_MISSING_SDK_MESSAGE = (
    "databricks-sdk is not installed: it is required for Databricks authentication."
)

TOKEN_CACHE_LOCATION = "~/.config/databricks-sdk-py/oauth"
AUTH_MODES = ("external-browser", "oauth-m2m", "pat")
# Least-privilege M2M scopes, proven sufficient for inventory and session
# setup. The SDK's Config declares no env var for scopes, so the adapter
# owns the env name: DATABRICKS_OAUTH_SCOPES.
DEFAULT_OAUTH_SCOPES: tuple[str, ...] = ("sql:read:restricted-query",)
OAUTH_SCOPES_ENV = "DATABRICKS_OAUTH_SCOPES"
_SCOPE_TOKEN_RE = re.compile(r"^[A-Za-z0-9]+(?:[._:-][A-Za-z0-9]+)*$")
_BROWSER_WAIT_SECONDS = 300
_SOCKET_TIMEOUT = 30
# The connector waits at least delay_max before each retry (its sleep
# floors at delay_max), so 5 spaces retries about 5 s apart. The retry
# count binds first: about 150 s of 429/503 retries (30 attempts), not
# the 900 s duration default. Whether that is enough for a cold
# warehouse depends on Retry-After behavior, unverified until a
# workspace exists.
_RETRY_DELAY_MAX = 5

_CREDENTIAL_ENV: dict[str, tuple[str, ...]] = {
    "oauth-m2m": ("DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"),
    "pat": ("DATABRICKS_TOKEN",),
}
_CI_ENV_VARS = (
    "CI",
    "CONTINUOUS_INTEGRATION",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "CIRCLECI",
    "BUILDKITE",
    "TEAMCITY_VERSION",
    "JENKINS_URL",
)
_AUTH_CONFIG_FIELDS = (
    "token",
    "username",
    "password",
    "client_id",
    "client_secret",
    "oidc_token_env",
    "oidc_token_filepath",
    "google_service_account",
    "google_credentials",
    "azure_workspace_resource_id",
    "azure_client_secret",
    "azure_client_id",
    "azure_tenant_id",
    "metadata_service_url",
)
# Config fields that steer where credentials go or which host is trusted.
# They are blanked too: the SDK would otherwise fill them from the
# environment, and a stray value could redirect a credential.
_PINNED_CONFIG_FIELDS = (
    "account_id",
    "workspace_id",
    "group_id",
    "cloud",
    "discovery_url",
    "token_audience",
    "config_file",
    "azure_environment",
    "databricks_cli_path",
    "cluster_id",
    "warehouse_id",
    "serverless_compute_id",
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BEARER_RE = re.compile(r"(Bearer[ \t]+)[A-Za-z0-9._\-~+/=]+", re.IGNORECASE)
_AUTHORIZATION_RE = re.compile(
    r"(Authorization[\"'\s:=]+)(?:Bearer|Basic)?[ \t]*[^\s\"',}]+", re.IGNORECASE
)
_BARE_BASIC_RE = re.compile(r"(Basic[ \t]+)[A-Za-z0-9+/]*[0-9+/=][A-Za-z0-9+/=]*")
_HOST_RE = re.compile(
    r"[A-Za-z0-9_.-]+\.(?:cloud\.databricks\.(?:com|us)|azuredatabricks\.net|gcp\.databricks\.com|databricks\.com)",
    re.IGNORECASE,
)
_ID_RE = re.compile(
    r"((?:workspace_id|account_id|metastore_id|workspaceId|accountId|metastoreId)"
    r"[\"'\s:=]+)[A-Za-z0-9_-]+",
    re.IGNORECASE,
)
_HTTP_PATH_RE = re.compile(
    r"(/sql/(?:1\.0/)?(?:warehouses|endpoints|protocolv1)/)[A-Za-z0-9_.\-/]+"
)
_WORKSPACE_PATH_RE = re.compile(r"(/o/)\d+")
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
_SET_TIMEOUT_RE = re.compile(r"^SET\s+STATEMENT_TIMEOUT\s*=\s*\d+$", re.IGNORECASE)
_WAREHOUSE_PATH_RE = re.compile(r"^/sql/1\.0/(?:warehouses|endpoints)/[A-Za-z0-9_-]+$")
_LOGIN_URL_RE = re.compile(r"https?://\S+")


def validate_http_path(http_path: str) -> str:
    """Accept only SQL warehouse HTTP paths."""
    if not _WAREHOUSE_PATH_RE.match(http_path.strip()):
        raise DatabricksAdapterError(
            "Databricks HTTP path must be a SQL warehouse path "
            "(/sql/1.0/warehouses/<id> or /sql/1.0/endpoints/<id>); cluster "
            "paths are refused because the statement timeout is a SQL "
            "warehouse setting and may not bound queries on a "
            "general-purpose cluster.",
        )
    return http_path.strip()


def _credential_value(name: str, passed: str | None) -> str | None:
    """A credential: the passed value, else the environment, else None."""
    if passed is not None:
        return passed or None
    return os.environ.get(name, "") or None


def resolve_auth_mode(
    explicit: str | None,
    *,
    source: str | None = None,
    token: str | None = None,
    token_source: str | None = None,
    client_id: str | None = None,
    client_id_source: str | None = None,
    client_secret: str | None = None,
    client_secret_source: str | None = None,
    resolved: ResolvedOptions | None = None,
) -> str:
    """Resolve the auth mode from an explicit option or the credential sets.

    ``explicit`` is the resolved ``auth`` value; ``source`` is where it
    came from. Credentials fall back to the environment when not passed;
    the adapter passes the resolved values, so inference spans env and profile.
    When ``resolved`` is given, missing-credential errors go through
    ``require``, so they name the profile keys and how to name a profile.
    """
    where = f" (from {source})" if source else ""
    passed = {
        "DATABRICKS_TOKEN": token,
        "DATABRICKS_CLIENT_ID": client_id,
        "DATABRICKS_CLIENT_SECRET": client_secret,
    }
    sources = {
        "DATABRICKS_TOKEN": token_source,
        "DATABRICKS_CLIENT_ID": client_id_source,
        "DATABRICKS_CLIENT_SECRET": client_secret_source,
    }
    if explicit is not None:
        mode = explicit.strip()
        if mode == "databricks-cli":
            raise DatabricksAdapterError(
                "auth_type = databricks-cli" + where + " is not supported: use "
                "auth_type = external-browser, a token, or a service principal instead.",
            )
        if mode not in AUTH_MODES:
            raise DatabricksAdapterError(
                f"Invalid auth mode {explicit!r}{where}: expected one of "
                + ", ".join(AUTH_MODES)
                + ".",
            )
        if mode in _CREDENTIAL_ENV:
            missing = [
                name
                for name in _CREDENTIAL_ENV[mode]
                if _credential_value(name, passed[name]) is None
            ]
            if missing:
                if resolved is not None:
                    keys = {"pat": ["token"], "oauth-m2m": ["client_id", "client_secret"]}[mode]
                    try:
                        resolved.require(keys, adapter="Databricks")
                    except AdapterOptionsError as exc:
                        raise DatabricksAdapterError(str(exc)) from exc
                raise DatabricksAdapterError(
                    f"Auth mode {mode!r} needs "
                    + ", ".join(missing)
                    + " in the environment or the connection profile.",
                )
        return mode
    present: list[str] = []
    for mode, names in _CREDENTIAL_ENV.items():
        if all(_credential_value(name, passed[name]) is not None for name in names):
            present.append(mode)
    if len(present) == 1:
        return present[0]
    if len(present) > 1:
        parts: list[str] = []
        for mode in present:
            seen: list[str] = []
            for name in _CREDENTIAL_ENV[mode]:
                origin = sources.get(name) or name
                if origin not in seen:
                    seen.append(origin)
            parts.append(f"{mode} ({' and '.join(seen)})")
        raise DatabricksAdapterError(
            "Ambiguous credentials: "
            + " and ".join(parts)
            + " are present. Set auth explicitly to one of "
            + ", ".join(AUTH_MODES)
            + " with --adapter-option auth=<mode>.",
        )
    if resolved is not None:
        # The sets are alternatives, so list each set's ways on its own:
        # asking for all three at once would read as ambiguous credentials.
        way_lines: list[str] = []
        name_line: str | None = None
        for keys in (["token"], ["client_id", "client_secret"]):
            try:
                resolved.require(keys, adapter="Databricks")
            except AdapterOptionsError as exc:
                for line in str(exc).split("\n"):
                    if line.startswith("  "):
                        way_lines.append(line)
                    elif line.startswith("Name a connection profile"):
                        name_line = line
        parts = [
            "Databricks has no complete credential set: set token (pat), "
            "or client_id and client_secret (oauth-m2m). Ways to set each value:",
            *way_lines,
        ]
        if name_line is not None:
            parts.append(name_line)
        parts.append(
            "Or set auth explicitly (--adapter-option auth=<mode> or DATABRICKS_AUTH_TYPE); "
            "browser mode (external-browser) is never inferred."
        )
        raise DatabricksAdapterError("\n".join(parts))
    raise DatabricksAdapterError(
        "No credentials in the environment or the connection profile. Set auth explicitly with "
        "--adapter-option auth=<mode> and provide its credentials, or set "
        "exactly one credential set: oauth-m2m (DATABRICKS_CLIENT_ID + "
        "DATABRICKS_CLIENT_SECRET) or pat (DATABRICKS_TOKEN). Browser mode "
        "(external-browser) is never inferred; request it explicitly on an "
        "interactive terminal.",
    )


def _validate_scope_tokens(tokens: list[str], *, source: str, raw: str) -> tuple[str, ...]:
    """Deduplicated scope tokens, or a clean config error for invalid input."""
    invalid = [token for token in tokens if _SCOPE_TOKEN_RE.match(token) is None]
    if not tokens or invalid:
        raise DatabricksAdapterError(
            f"Invalid {source}={raw!r}: expected space- or comma-separated OAuth scopes "
            "(for example 'sql:read:restricted-query').",
        )
    seen: set[str] = set()
    scopes: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            scopes.append(token)
    return tuple(scopes)


def parse_oauth_scopes(raw: str, *, source: str = "oauth_scopes") -> tuple[str, ...]:
    """Parse space- or comma-separated OAuth scopes (blank is unset upstream)."""
    return _validate_scope_tokens(
        [token for token in re.split(r"[\s,]+", raw.strip()) if token],
        source=source,
        raw=raw,
    )


def is_interactive() -> bool:
    """True when a local browser could actually open for a login."""
    if any(os.environ.get(n, "").strip().lower() not in ("", "0", "false") for n in _CI_ENV_VARS):
        return False
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    try:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return False
    except Exception:
        # A TTY probe failure reads as non-interactive.
        return False
    if sys.platform.startswith("linux"):
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            return False
    return True


def strategy_for_mode(mode: str) -> Any:
    """The SDK credential strategy for ``mode`` (no config, no token)."""
    try:
        from databricks.sdk import credentials_provider as provider_module
    except ImportError as exc:
        raise DatabricksAdapterError(_MISSING_SDK_MESSAGE) from exc
    strategies = {
        "external-browser": provider_module.external_browser,
        "oauth-m2m": provider_module.oauth_service_principal,
        "pat": provider_module.pat_auth,
    }
    try:
        return strategies[mode]
    except KeyError as exc:
        raise DatabricksAdapterError(f"Invalid auth mode {mode!r}.") from exc


def _encoded_variants(secret: str) -> set[str]:
    """Raw, URL-encoded and JSON-escaped spellings of one secret value."""
    # surrogateescape: a secret read from a surrogateescape
    # environment encodes back to its original bytes instead of
    # raising, so scrubbing redacts it like any other secret.
    variants = {
        secret,
        urllib.parse.quote(secret, safe="", encoding="utf-8", errors="surrogateescape"),
        urllib.parse.quote_plus(secret, encoding="utf-8", errors="surrogateescape"),
    }
    for ensure_ascii in (False, True):
        variants.add(json.dumps(secret, ensure_ascii=ensure_ascii)[1:-1])
    return {variant for variant in variants if variant}


def scrub_text(
    text: str,
    *,
    hostname: str | None = None,
    http_path: str | None = None,
    secrets: tuple[str, ...] = (),
) -> str:
    """Redact workspace identifiers and credential values from ``text``."""
    redacted = str(text)
    for secret in secrets:
        if secret:
            for variant in _encoded_variants(secret):
                redacted = redacted.replace(variant, "<redacted>")
    if hostname:
        redacted = re.sub(re.escape(hostname), "<workspace-host>", redacted, flags=re.IGNORECASE)
    if http_path:
        redacted = redacted.replace(http_path, "<http-path>")
    redacted = _HOST_RE.sub("<workspace-host>", redacted)
    redacted = _HTTP_PATH_RE.sub(r"\1<redacted>", redacted)
    redacted = _WORKSPACE_PATH_RE.sub(r"\1<redacted>", redacted)
    redacted = _ID_RE.sub(r"\1<redacted>", redacted)
    redacted = _JWT_RE.sub("<redacted>", redacted)
    redacted = _BEARER_RE.sub(r"\1<redacted>", redacted)
    redacted = _AUTHORIZATION_RE.sub(r"\1<redacted>", redacted)
    redacted = _BARE_BASIC_RE.sub(r"\1<redacted>", redacted)
    return _EMAIL_RE.sub("<email>", redacted)


class _ScrubRegistry:
    """Thread-safe set of scrub strings, read as immutable snapshots.

    Adds happen under a lock; readers iterate a snapshot tuple, so
    a concurrent add never raises inside a log handler.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: tuple[str, ...] = ()

    def add(self, value: str) -> None:
        """Append ``value`` if absent."""
        with self._lock:
            if value not in self._values:
                self._values = (*self._values, value)

    def snapshot(self) -> tuple[str, ...]:
        """The current values; a lock-free attribute read."""
        return self._values


# Secrets that arrived in a connection profile, registered at adapter
# construction so scrubbing covers them exactly like env secrets.
_SCRUB_SECRETS = _ScrubRegistry()


def register_profile_secrets(resolved: ResolvedOptions) -> None:
    """Register a resolved profile's secrets for scrubbing, never storing them elsewhere."""
    for key in ("token", "client_id", "client_secret"):
        value = resolved.get(key)
        if value:
            _SCRUB_SECRETS.add(value)


def _env_secrets() -> tuple[str, ...]:
    values = [
        value
        for name in ("DATABRICKS_TOKEN", "DATABRICKS_CLIENT_SECRET", "DATABRICKS_CLIENT_ID")
        if (value := os.environ.get(name, ""))
    ]
    values.extend(secret for secret in _SCRUB_SECRETS.snapshot() if secret not in values)
    return tuple(values)


_SCRUB_HOSTS = _ScrubRegistry()
_SCRUB_PATHS = _ScrubRegistry()


def _scrub_for_logs(text: str) -> str:
    """Scrub library log text against every configured workspace host."""
    redacted = text
    for hostname in _SCRUB_HOSTS.snapshot():
        redacted = re.sub(re.escape(hostname), "<workspace-host>", redacted, flags=re.IGNORECASE)
    for http_path in _SCRUB_PATHS.snapshot():
        redacted = redacted.replace(http_path, "<http-path>")
    return scrub_text(redacted, secrets=_env_secrets())


def _scrub_or_redact(text: str) -> str:
    """Scrub ``text``; a scrub failure redacts the whole text.

    Scrubbing protects the error paths that call it: it must
    never replace the real error with its own failure, and
    unscrubbed text must never pass because scrubbing broke.
    """
    try:
        return _scrub_for_logs(text)
    except Exception:
        return "<redacted>"


class _ScrubbingHandler(logging.Handler):
    """Scrub library log records in place, without emitting anything."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = record.getMessage()
        except Exception:
            # Scrubbing is best-effort: never break logging.
            return
        if record.exc_info and record.exc_info[0] is not None:
            try:
                exc_text = "".join(traceback.format_exception(*record.exc_info))
            except Exception:
                # An unformattable traceback scrubs to empty.
                exc_text = ""
            if exc_text:
                record.exc_text = _scrub_or_redact(exc_text)
            record.exc_info = None
        elif getattr(record, "exc_text", None):
            record.exc_text = _scrub_or_redact(str(record.exc_text))
        if record.stack_info:
            record.stack_info = _scrub_or_redact(str(record.stack_info))
        record.msg = _scrub_or_redact(text)
        record.args = ()


class _LoginUrlPromoter(logging.Handler):
    """Re-emit the browser login URL at WARNING so the operator sees it."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = record.getMessage()
        except Exception:
            # Best-effort promotion: never break logging.
            return
        if "Opening http" not in text or "browser" not in text:
            return
        match = _LOGIN_URL_RE.search(text)
        if match is None:
            return
        logger.warning(
            "Opening the login URL in a browser (if no browser opened, visit it): %s",
            match.group(0),
        )


def install_log_scrubbing(hostname: str | None, http_path: str | None) -> None:
    """Scrub SDK/connector/HTTP-client logs; surface the browser login URL.

    Records handled here are swallowed, never printed: without a logging
    config, library warnings vanish instead of reaching stderr, which is
    leak-safe by design.
    """
    if hostname:
        _SCRUB_HOSTS.add(hostname)
    if http_path:
        _SCRUB_PATHS.add(http_path)
    # Handler order is call order: handlers are prepended ahead of any
    # pre-existing handler on the logger, so a handler attached before
    # the adapter connects still receives scrubbed records.
    # Promoter first: it reads the login URL before the scrubber rewrites it.
    sdk_logger = logging.getLogger("databricks.sdk")
    if not any(isinstance(h, _LoginUrlPromoter) for h in sdk_logger.handlers):
        sdk_logger.handlers.insert(0, _LoginUrlPromoter())
    for name in ("databricks.sdk", "databricks.sql", "urllib3"):
        lib_logger = logging.getLogger(name)
        if not any(isinstance(h, _ScrubbingHandler) for h in lib_logger.handlers):
            insert_at = 0
            for index, handler in enumerate(lib_logger.handlers):
                if isinstance(handler, _LoginUrlPromoter):
                    insert_at = index + 1
                    break
            lib_logger.handlers.insert(insert_at, _ScrubbingHandler())


@contextlib.contextmanager
def _browser_logging() -> Iterator[None]:
    """Let the login-URL record through while the browser flow runs."""
    sdk_logger = logging.getLogger("databricks.sdk")
    previous = sdk_logger.level
    sdk_logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        sdk_logger.setLevel(previous)


class _BoundedRedirectServer(HTTPServer):
    """Localhost redirect server with a bounded wait, for the SDK browser flow.

    Only ``databricks.sdk.oauth`` uses this class; no other HTTP
    server in the process changes. The bound is permanent: it is set
    when it first installs and never removed, so it stays for the
    life of the process and a host's own later SDK browser login
    waits at most as long too.
    """


_SDK_WAIT_BOUND_LOCK = threading.Lock()
_FALLBACK_WAIT_LOCK = threading.Lock()
_FALLBACK_WAIT_COUNT = 0
_FALLBACK_WAIT_SAVED: tuple[Any, Any] | None = None


def _install_sdk_wait_bound(seconds: int) -> bool:
    """Scope the redirect-wait bound to the SDK; False when it cannot install.

    Only the plain stdlib ``HTTPServer`` is swapped (or our own
    bounded subclass, on a repeat install). An SDK that ships its own
    ``HTTPServer`` subclass keeps its behaviour, and the counted
    stdlib fallback bounds the wait instead. The install is permanent
    and process-wide (see ``_BoundedRedirectServer``).
    """
    try:
        from databricks.sdk import oauth
    except ImportError:
        return False
    server = getattr(oauth, "HTTPServer", None)
    callback = getattr(oauth, "_OAuthCallback", None)
    if server is not HTTPServer and server is not _BoundedRedirectServer:
        return False
    if not (isinstance(callback, type) and issubclass(callback, BaseHTTPRequestHandler)):
        return False
    with _SDK_WAIT_BOUND_LOCK:
        if server is not _BoundedRedirectServer:
            # A module attribute rebind: with the SDK installed the type
            # checker sees HTTPServer as a class and refuses a plain
            # assignment to it, so the attribute is set explicitly.
            setattr(oauth, "HTTPServer", _BoundedRedirectServer)  # noqa: B010
        _BoundedRedirectServer.timeout = seconds
        callback.timeout = seconds
    return True


@contextlib.contextmanager
def _bound_browser_wait(seconds: int = _BROWSER_WAIT_SECONDS) -> Iterator[None]:
    """Bound the SDK redirect wait, which otherwise blocks indefinitely.

    When the SDK names are available the bound installs on the SDK
    classes only, as a no-op context that is never restored, so
    overlapping logins cannot race and no other server changes.
    Otherwise (a future SDK, or none) the stdlib patch runs as a
    counted fallback: the first entrant saves and sets, the last
    one out restores.
    """
    global _FALLBACK_WAIT_COUNT, _FALLBACK_WAIT_SAVED
    if _install_sdk_wait_bound(seconds):
        yield
        return
    logger.debug("databricks.sdk.oauth wait-bound names not found; using the stdlib fallback")
    with _FALLBACK_WAIT_LOCK:
        if _FALLBACK_WAIT_COUNT == 0:
            _FALLBACK_WAIT_SAVED = (HTTPServer.timeout, BaseHTTPRequestHandler.timeout)
            HTTPServer.timeout = seconds
            # The handler timeout bounds a connected client that sends nothing.
            BaseHTTPRequestHandler.timeout = seconds
        _FALLBACK_WAIT_COUNT += 1
    try:
        yield
    finally:
        with _FALLBACK_WAIT_LOCK:
            _FALLBACK_WAIT_COUNT -= 1
            if _FALLBACK_WAIT_COUNT == 0 and _FALLBACK_WAIT_SAVED is not None:
                HTTPServer.timeout, BaseHTTPRequestHandler.timeout = _FALLBACK_WAIT_SAVED
                _FALLBACK_WAIT_SAVED = None


def _normalize(sql: str) -> str:
    normalized = " ".join(sql.strip().split())
    if normalized.endswith(";"):
        normalized = normalized[:-1].strip()
    return normalized


def sqlglot_refusal(sql: str) -> str | None:
    """Refusal reason unless every table the statement reads is in ``system``."""
    try:
        statements = sqlglot.parse(sql, read="databricks")
    except Exception:
        return "statement does not parse as Databricks SQL"
    if len(statements) != 1:
        return "exactly one statement is allowed"
    parsed = statements[0]
    if not isinstance(parsed, (exp.Select, exp.Union)):
        return "only SELECT/WITH statements are allowed"
    try:
        root = build_scope(parsed)
    except Exception:
        return "statement scope could not be determined"
    if root is None:
        return "statement has no query scope"
    for scope in root.traverse():
        visible_ctes = {name.lower() for name in scope.cte_sources}
        for table in scope.tables:
            if (table.catalog or "").lower() == "system":
                continue
            # Only an unqualified name resolves to a CTE, and only a CTE
            # defined in an enclosing scope of this table's own scope.
            if not table.catalog and not table.db and table.name.lower() in visible_ctes:
                continue
            return f"statement reads non-system relation {table.sql(dialect='databricks')!r}"
    return None


def allowlist_refusal(sql: str) -> str | None:
    """Refusal reason unless ``sql`` is a statement the adapter builds."""
    normalized = _normalize(sql)
    if not normalized:
        return "empty statement"
    if _SET_TIMEOUT_RE.match(normalized):
        return None
    if normalized not in {_normalize(template) for template in ALLOWED_STATEMENTS}:
        return "statement is not one the adapter builds"
    return sqlglot_refusal(normalized)


def _http_status_code(exc: Exception) -> int | None:
    """HTTP status from a connector error's real context, if present."""
    context = getattr(exc, "context", None)
    if isinstance(context, Mapping):
        code = context.get("http-code")
        if isinstance(code, int):
            return code
    return None


def _throttled_text(haystack: str) -> bool:
    return (
        "TOO MANY 429" in haystack
        or "TOO MANY 503" in haystack
        or "HTTP 429" in haystack
        or "HTTP 503" in haystack
        or "429 TOO MANY" in haystack
        or "503 SERVICE UNAVAILABLE" in haystack
        or "THROTTLED" in haystack
    )


def _https_proxy_applies(host: str) -> bool:
    """True when the connector would route this host through an HTTPS proxy.

    Mirrors the connector's proxy rule: the ``https`` proxy from the
    environment applies unless the host bypasses it.
    """
    try:
        proxy = urllib.request.getproxies().get("https")
    except (KeyError, AttributeError):
        return False
    if not proxy:
        return False
    return not urllib.request.proxy_bypass(host)


def _host_network_message(detail: str) -> str:
    """Host/network verdict: the workspace host could not be reached."""
    return (
        "Databricks host or network error: the configured workspace host "
        "could not be reached; check DATABRICKS_SERVER_HOSTNAME and the "
        f"network: {detail}"
    )


def _tls_config_message(var: str, detail: str) -> str:
    """TLS verdict for a CA-bundle env var that is set but unusable."""
    return (
        f"Databricks TLS configuration error: {var} is set but unusable ({detail}); "
        "fix the variable or unset it."
    )


def _validate_ca_file(var: str, *, allow_dir: bool) -> None:
    """Reject a CA-bundle env var that names nothing loadable.

    OpenSSL silently ignores a missing or garbage bundle file, so the
    handshake would fail later with a misleading verification verdict.
    """
    path = os.environ.get(var, "").strip()
    if not path:
        return
    if os.path.isdir(path):
        if allow_dir:
            return
        raise DatabricksAdapterError(
            _tls_config_message(var, f"{path} is a directory, not a CA bundle file")
        )
    if not os.path.isfile(path):
        raise DatabricksAdapterError(
            _tls_config_message(var, f"{path} does not name a readable file")
        )
    try:
        probe = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        probe.load_verify_locations(cafile=path)
    except (OSError, ssl.SSLError) as exc:
        raise DatabricksAdapterError(
            _tls_config_message(var, f"{path} could not be loaded as a CA bundle: {exc}")
        ) from exc


def _validate_cert_dir() -> None:
    """Reject a set ``SSL_CERT_DIR`` that lists no directory.

    OpenSSL reads the value as an ``os.pathsep``-separated list and
    skips entries that are not directories, so one usable directory
    is enough to connect; the skipped entries are named in a warning
    because OpenSSL itself is silent about them.
    """
    value = os.environ.get("SSL_CERT_DIR", "").strip()
    if not value:
        return
    entries = [entry.strip() for entry in value.split(os.pathsep)]
    entries = [entry for entry in entries if entry]
    skipped = [entry for entry in entries if not os.path.isdir(entry)]
    if not entries or len(skipped) == len(entries):
        raise DatabricksAdapterError(
            _tls_config_message("SSL_CERT_DIR", f"no entry in {value} is a directory")
        )
    if skipped:
        logger.warning(
            "OpenSSL skips SSL_CERT_DIR entries that are not directories: %s",
            ", ".join(skipped),
        )


def _validate_ca_env_vars(*, check_sdk: bool) -> None:
    """Reject set-but-unusable CA-bundle env vars for the stores in use."""
    _validate_ca_file("SSL_CERT_FILE", allow_dir=False)
    _validate_cert_dir()
    if check_sdk:
        _validate_ca_file("REQUESTS_CA_BUNDLE", allow_dir=True)
        _validate_ca_file("CURL_CA_BUNDLE", allow_dir=True)


def _sdk_ca_bundle_path() -> str | None:
    """The CA bundle requests will use for the SDK's fetches, if known.

    requests resolves its bundle as REQUESTS_CA_BUNDLE, then
    CURL_CA_BUNDLE, then its default (``requests.certs.where()``).
    Without requests/certifi and without an env var, the SDK store
    cannot be checked.
    """
    for var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        path = os.environ.get(var, "").strip()
        if path:
            return path
    try:
        from requests.certs import where as requests_certs_where
    except ImportError:
        try:
            import certifi
        except ImportError:
            return None
        return str(certifi.where())
    return str(requests_certs_where())


def _sdk_tls_context() -> ssl.SSLContext | None:
    """A verifying context for the SDK store, or None when unknown.

    Built exactly as requests builds it: ``ssl.create_default_context``
    with only the resolved bundle loaded, so the flags (including the
    strict X.509 checks on Python 3.13+) match requests on every version.
    """
    bundle = _sdk_ca_bundle_path()
    if bundle is None:
        return None
    if os.path.isdir(bundle):
        context = ssl.create_default_context(capath=bundle)
    else:
        context = ssl.create_default_context(cafile=bundle)
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


# A connection that ends mid-handshake, or answers with plain HTTP,
# is the host (or a sinkhole) failing to speak TLS at all, not a
# certificate problem. These read as host/network, not TLS.
_NOT_TLS_REASONS = ("WRONG_VERSION_NUMBER", "HTTP_REQUEST", "UNEXPECTED_EOF_WHILE_READING")


def _tls_handshake(
    host: str, deadline: float, port: int, context: ssl.SSLContext, *, store: str
) -> None:
    """One verifying handshake, bounded by the shared deadline.

    The socket is wrapped before it connects: wrapping a connected
    socket detaches it, so a wrap failure after the detach loses the
    new socket with its fd still open. TCP connect and the TLS
    handshake are separate steps inside one ``with``, so every path
    closes the one object that owns the fd. The socket timeout is
    re-applied after connect, so the handshake gets only the budget
    that remains instead of a fresh full timeout. TCP, reset, EOF,
    and plain-HTTP failures read as network.
    """
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        # UnicodeError: the hostname cannot even be encoded for lookup.
        raise DatabricksAdapterError(_host_network_message(str(exc))) from exc
    if not infos:
        raise DatabricksAdapterError(
            _host_network_message("getaddrinfo returns an empty list")
        ) from OSError("getaddrinfo returns an empty list")
    last_error: Exception | None = None
    for family, socktype, proto, _canonname, sockaddr in infos:
        try:
            raw = socket.socket(family, socktype, proto)
        except OSError as exc:
            last_error = exc
            continue
        try:
            ssock = context.wrap_socket(raw, server_hostname=host, do_handshake_on_connect=False)
        except Exception:
            # The wrap owns the fd once it detaches the raw socket, so
            # a failed wrap still closes it through the raw object when
            # the detach did not happen; re-raise either way.
            raw.close()
            raise
        with ssock:
            ssock.settimeout(max(1.0, deadline - time.monotonic()))
            try:
                ssock.connect(sockaddr)
            except OSError as exc:
                # A failed connect tries the next address, as
                # create_connection does; the handshake below is
                # definitive and raises instead of retrying.
                last_error = exc
                continue
            ssock.settimeout(max(1.0, deadline - time.monotonic()))
            try:
                ssock.do_handshake()
            except ssl.SSLCertVerificationError as exc:
                raise DatabricksAdapterError(
                    _tls_verification_message(
                        scrub_text(str(exc), hostname=host),
                        store=store,
                        verify_exc=exc,
                    )
                ) from exc
            except ssl.SSLError as exc:
                if isinstance(exc, ssl.SSLEOFError) or (
                    getattr(exc, "reason", None) in _NOT_TLS_REASONS
                ):
                    raise DatabricksAdapterError(
                        _host_network_message(scrub_text(str(exc), hostname=host))
                    ) from exc
                raise DatabricksAdapterError(
                    _tls_generic_message(scrub_text(str(exc), hostname=host))
                ) from exc
            except OSError as exc:
                raise DatabricksAdapterError(_host_network_message(str(exc))) from exc
        return
    assert last_error is not None
    raise DatabricksAdapterError(_host_network_message(str(last_error))) from last_error


def _check_tls(host: str, timeout: float, port: int = 443, *, auth_mode: str = "pat") -> None:
    """Fail fast when the workspace host fails a real TLS handshake.

    A handshake with SNI against the host, verified against each CA
    store the connect will use: the SDK store (the certifi /
    REQUESTS_CA_BUNDLE bundle the SDK's requests fetches use) for
    oauth-m2m and browser login, and the default context the connector
    will use (``ssl.create_default_context()``, honoring
    ``SSL_CERT_FILE`` / ``SSL_CERT_DIR``). The first failing store
    reports its own remedy. A shared deadline bounds the whole
    pre-check to the timeout. Verification is never weakened.
    Skipped when an HTTPS proxy applies, since the connector then
    talks to the proxy, not the host.
    """
    if _https_proxy_applies(host):
        return
    use_sdk_store = auth_mode in ("oauth-m2m", "external-browser")
    _validate_ca_env_vars(check_sdk=use_sdk_store)
    deadline = time.monotonic() + timeout
    if use_sdk_store:
        sdk_context = _sdk_tls_context()
        if sdk_context is not None:
            _tls_handshake(host, deadline, port, sdk_context, store="sdk")
    _tls_handshake(host, deadline, port, ssl.create_default_context(), store="connector")


def _retry_exhausted(exc: Exception) -> bool:
    """True when retries ran out without an HTTP response to blame.

    The connector's time-exhaustion shape is a ``RequestError`` with no
    HTTP code, ``no-retry-reason`` of "non-retryable error", and the
    ``MaxRetryDurationError`` among the args; the original-exception
    text carries the duration message.
    """
    context = getattr(exc, "context", None)
    if not isinstance(context, Mapping):
        return False
    if context.get("http-code") is not None:
        return False
    if context.get("no-retry-reason") in ("out of time", "out of attempts"):
        return True
    if "max retry duration" in str(context.get("original-exception", "")).lower():
        return True
    try:
        from databricks.sql.exc import MaxRetryDurationError
    except ImportError:
        return False
    return any(isinstance(arg, MaxRetryDurationError) for arg in exc.args)


def _tls_verification_message(
    detail: str,
    *,
    store: str,
    verify_exc: ssl.SSLCertVerificationError | None = None,
) -> str:
    """TLS verdict for a verification failure, with the side's own remedy.

    ``store`` is "sdk" (the SDK's requests fetches) or "connector"
    (the connector's urllib3 fetches). Hostname mismatches and expired
    certificates get their own verdicts, never the CA-store remedy.
    """
    code = getattr(verify_exc, "verify_code", None) if verify_exc is not None else None
    text = ""
    if verify_exc is not None:
        text = f"{getattr(verify_exc, 'verify_message', '') or ''} {verify_exc}".upper()
    if (
        code in (62, 64)
        or "HOSTNAME MISMATCH" in text
        or "IP ADDRESS MISMATCH" in text
        or "CERTIFICATE IS NOT VALID FOR" in text
    ):
        # 62 is a DNS-name mismatch, 64 an IP-address mismatch.
        return (
            "Databricks TLS certificate verification failed: the server's certificate "
            "does not match the workspace host. Check DATABRICKS_SERVER_HOSTNAME, "
            f"or an intercepting proxy: {detail}"
        )
    if code in (9, 10) or "NOT YET VALID" in text or "HAS EXPIRED" in text:
        return (
            "Databricks TLS certificate verification failed: the server's certificate "
            f"is not yet valid or has expired. Check the system clock: {detail}"
        )
    if store == "sdk":
        return (
            "Databricks TLS certificate verification failed: the SDK's CA bundle "
            "(certifi, unless REQUESTS_CA_BUNDLE is set) does not trust the server's "
            "certificate issuer. Set REQUESTS_CA_BUNDLE to a CA bundle that trusts "
            "the issuer (behind a TLS-inspecting proxy, that bundle must include the "
            f"proxy's root CA; certifi alone is not enough) and retry: {detail}"
        )
    return (
        "Databricks TLS certificate verification failed: the Python runtime's CA store "
        "does not trust the server's certificate issuer. Set SSL_CERT_FILE to a CA bundle "
        "that trusts the issuer (behind a TLS-inspecting proxy, that bundle must "
        f"include the proxy's root CA) and retry: {detail}"
    )


def _tls_generic_message(detail: str) -> str:
    """TLS verdict for a handshake failure that is not a verification failure."""
    return (
        "Databricks TLS failure: the TLS handshake with the workspace host failed; "
        f"check DATABRICKS_SERVER_HOSTNAME and the network path: {detail}"
    )


def _exception_chain(exc: Exception) -> Iterator[BaseException]:
    """The exception, its causes, contexts, urllib3/requests reasons and args."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        for attr in ("__cause__", "__context__", "reason"):
            nxt = getattr(node, attr, None)
            if isinstance(nxt, BaseException):
                stack.append(nxt)
        for arg in getattr(node, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)


def _is_client_ssl_error(node: BaseException) -> bool:
    """True for the client-side TLS exception types: stdlib, urllib3, requests."""
    if isinstance(node, ssl.SSLError):
        return True
    return type(node).__name__ == "SSLError" and type(node).__module__ in (
        "urllib3.exceptions",
        "requests.exceptions",
    )


def _tls_failure(
    exc: Exception,
) -> tuple[str, ssl.SSLCertVerificationError | None, str] | None:
    """The TLS failure in the cause chain, from exception types only.

    Returns (kind, verification exception, store): kind is
    "verification" for a certificate-verification failure, else "tls"
    for any other client-side TLS error. Server-sent text is never
    read: a diagnostic payload naming a certificate does not make a
    server error a client TLS failure. The store is "sdk" when the
    chain holds a requests SSLError, else "connector".
    """
    verification: ssl.SSLCertVerificationError | None = None
    ssl_error = False
    saw_requests = False
    for node in _exception_chain(exc):
        if isinstance(node, ssl.SSLCertVerificationError):
            if verification is None:
                verification = node
            ssl_error = True
        elif _is_client_ssl_error(node):
            ssl_error = True
        if type(node).__name__ == "SSLError" and type(node).__module__ == "requests.exceptions":
            saw_requests = True
    if verification is not None:
        return ("verification", verification, "sdk" if saw_requests else "connector")
    if ssl_error:
        return ("tls", None, "sdk" if saw_requests else "connector")
    return None


def _context_method(exc: Exception) -> str | None:
    """The connector RPC method from the exception context, if present."""
    context = getattr(exc, "context", None)
    if isinstance(context, Mapping):
        method = context.get("method")
        if isinstance(method, str):
            return method
    return None


def _is_connect_time(exc: Exception, what: str) -> bool:
    """True when the failure happened while opening the session."""
    method = _context_method(exc)
    if method is not None:
        return method == "OpenSession"
    return what in ("connection", "authentication setup")


_SCOPE_MISMATCH_RE = re.compile(r"Scopes\s+'([^']+)'\s+are not assigned", re.IGNORECASE)
_ASSIGNED_SCOPES_RE = re.compile(r"has scope\(s\)\s*\[([^\]]+)\]", re.IGNORECASE)


def _scope_mismatch_message(raw: str, *, auth_mode: str | None) -> str | None:
    """OAuth scope-mismatch verdict, or None when this is not one."""
    if "ACCESS_DENIED" not in raw.upper() or "ARE NOT ASSIGNED" not in raw.upper():
        return None
    requested = _SCOPE_MISMATCH_RE.search(raw)
    assigned = _ASSIGNED_SCOPES_RE.search(raw)
    requested_text = requested.group(1) if requested else "unknown"
    assigned_text = assigned.group(1).strip() if assigned else ""
    head = (
        "Databricks authentication failed: OAuth scope mismatch: requested scope(s) "
        f"'{requested_text}' are not assigned to the client; the client has scope(s) "
        f"[{assigned_text or 'unknown'}]. "
    )
    if auth_mode == "pat":
        return (
            head + "The token does not carry the requested scopes; "
            f"check the token in DATABRICKS_TOKEN: {raw}"
        )
    if auth_mode == "external-browser":
        return head + f"Sign in again with an account/client granted the requested scopes: {raw}"
    remedy_scopes = " ".join(assigned_text.replace(",", " ").split())
    if not remedy_scopes:
        remedy_scopes = " ".join(DEFAULT_OAUTH_SCOPES)
    return (
        head + "Set DATABRICKS_OAUTH_SCOPES (or --adapter-option oauth_scopes=...) "
        f"to '{remedy_scopes}' so the requested scopes match the assigned scopes: {raw}"
    )


def _invalid_token_message(auth_mode: str | None, raw: str) -> str:
    """Verdict for a rejected access token, with the mode's own remedy."""
    if auth_mode == "pat":
        return (
            "Databricks authentication failed: the personal access token was rejected; "
            f"check DATABRICKS_TOKEN: {raw}"
        )
    if auth_mode == "oauth-m2m":
        return (
            "Databricks authentication failed: the OAuth access token was rejected; "
            f"check DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET: {raw}"
        )
    if auth_mode == "external-browser":
        return (
            "Databricks authentication failed: the browser login token was rejected; "
            f"sign in again: {raw}"
        )
    return (
        "Databricks authentication failed: the access token was rejected; "
        f"check the credentials in the environment: {raw}"
    )


def _empty_403_message(auth_mode: str | None, raw: str, *, method: str | None) -> str:
    """Verdict for a 403 with no server message, with the mode's own remedy."""
    target = "the SQL session" if method == "OpenSession" else "the request"
    if auth_mode == "pat":
        remedy = (
            "the personal access token may be invalid or the principal may lack access; "
            "check DATABRICKS_TOKEN, 'Can use' on the warehouse, and Databricks SQL access"
        )
    elif auth_mode == "external-browser":
        remedy = (
            "the browser login may have expired or the principal may lack access; "
            "sign in again, and check 'Can use' on the warehouse and Databricks SQL access"
        )
    elif auth_mode == "oauth-m2m":
        remedy = (
            "the OAuth scope level must include Restricted query "
            "(sql:read:restricted-query); also check 'Can use' on the warehouse "
            "and Databricks SQL access"
        )
    else:
        remedy = (
            "the principal may lack access; check the credentials, 'Can use' on the "
            "warehouse, and Databricks SQL access"
        )
    return f"Databricks refused {target} (HTTP 403): {remedy}: {raw}"


def _auth_remedy(auth_mode: str | None) -> str:
    """Credential remedy for the generic authentication branch, by mode."""
    if auth_mode == "pat":
        return "check DATABRICKS_TOKEN"
    if auth_mode == "oauth-m2m":
        return "check DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET"
    if auth_mode == "external-browser":
        return "sign in again in the browser"
    return "check the credentials in the environment"


def _is_boilerplate_only(raw: str) -> bool:
    """True when the message is only the connector's empty-error boilerplate."""
    text = raw.upper().strip()
    text = re.sub(r"^ERROR DURING REQUEST TO SERVER[.:]?\s*", "", text)
    text = re.sub(r"\bNONE\b", "", text)
    return not re.sub(r"[\s.:;,\-]*", "", text)


def _is_empty_403(exc: Exception, raw: str) -> bool:
    """True for an HTTP 403 carrying no server message."""
    if _http_status_code(exc) != 403:
        return False
    context = getattr(exc, "context", None)
    if isinstance(context, Mapping):
        error_message = context.get("error-message")
        if isinstance(error_message, str) and error_message.strip():
            return False
        if context.get("method") == "OpenSession":
            return True
    return _is_boilerplate_only(raw)


def _dedupe_doubled_message(text: str) -> str:
    """Collapse a message that repeats its own body verbatim (``H + ". " + H``).

    The connector's ``RequestError`` repeats the server text for some
    failures (e.g. a wrong warehouse: ``...administrator.. <same
    text again>``). Only an exact doubling collapses: a body that is
    not two identical halves passes through untouched, so a trailing
    ``.. `` (bad-PAT) or any non-doubled text is never altered.
    """
    body = text
    prefix = ""
    match = re.match(r"^(Error during request to server[.:]?\s+)(.*)$", text)
    if match:
        prefix, body = match.group(1), match.group(2)
    if len(body) >= 2:
        half = (len(body) - 2) // 2
        if (len(body) - 2) % 2 == 0 and half > 0:
            first, second = body[:half], body[half + 2 :]
            if body[half : half + 2] == ". " and first == second and first.endswith("."):
                return prefix + first
    return text


def map_driver_error(
    exc: Exception, what: str, scrub: Callable[[str], str], *, auth_mode: str | None = None
) -> str:
    """Cause-and-remedy text for a driver failure; the detail is scrubbed."""
    raw = _dedupe_doubled_message(" ".join(scrub(str(exc)).split()))
    haystack = raw.upper()
    normalized = re.sub(r"[_\s]+", " ", haystack)
    status = _http_status_code(exc)
    # TLS first: an SSL failure wrapped in retries would otherwise read as
    # a host/network error ("Max retries exceeded") or as exhausted retries.
    tls = _tls_failure(exc)
    if tls is not None:
        kind, verify_exc, store = tls
        if kind == "verification":
            return _tls_verification_message(raw, store=store, verify_exc=verify_exc)
        if _is_connect_time(exc, what):
            return _tls_generic_message(raw)
        return _host_network_message(raw)
    scope_mismatch = _scope_mismatch_message(raw, auth_mode=auth_mode)
    if scope_mismatch is not None:
        return scope_mismatch
    # A rejected token only at connect time or on a 403: a query-time
    # storage error that happens to name a token is not one.
    if "INVALID ACCESS TOKEN" in normalized and (status == 403 or _is_connect_time(exc, what)):
        return _invalid_token_message(auth_mode, raw)
    if (
        "NOT AUTHORIZED TO USE THIS SQL ENDPOINT" in normalized
        or "NOT AUTHORIZED TO USE THIS WAREHOUSE" in normalized
    ):
        return (
            "Databricks not authorized to use the warehouse: check the warehouse id "
            "in DATABRICKS_HTTP_PATH and the CAN USE grant on the "
            f"warehouse: {raw}"
        )
    if _is_empty_403(exc, raw):
        return _empty_403_message(auth_mode, raw, method=_context_method(exc))
    if "PERMISSION_DENIED" in haystack or "INSUFFICIENT_PERMISSIONS" in haystack:
        return f"Databricks permission denied: the scan principal lacks a needed grant: {raw}"
    if "TABLE_OR_VIEW_NOT_FOUND" in haystack:
        return (
            "Databricks table or view not found or not visible (TABLE_OR_VIEW_NOT_FOUND): "
            f"the table may not exist, the principal may not see it, or a system schema may be disabled: {raw}"
        )
    if status in (429, 503) or _throttled_text(haystack):
        detail = f"HTTP {status}" if status in (429, 503) else "throttled"
        return (
            f"Databricks warehouse unavailable or throttled ({detail}): the warehouse "
            f"may be starting, overloaded, or throttling requests; retry the scan: {raw}"
        )
    if _retry_exhausted(exc):
        return (
            "Databricks request retries exhausted: the warehouse may be starting "
            f"or throttled, or the network is failing: {raw}"
        )
    if (
        "FAILED TO ESTABLISH" in haystack
        or "NAME OR SERVICE NOT KNOWN" in haystack
        or "TEMPORARY FAILURE IN NAME RESOLUTION" in haystack
        or "GETADDRINFO" in haystack
        or "NO ROUTE TO HOST" in haystack
        or "CONNECTION REFUSED" in haystack
        or "CONNECTION RESET" in haystack
        or "MAX RETRIES EXCEEDED" in haystack
        or "NETWORK IS UNREACHABLE" in haystack
        or "UNREACHABLE" in haystack
        # The SDK swallows the host-metadata network error and then fails
        # on the empty discovery URL; that failure is a host problem,
        # not a credential problem.
        or "INVALID URL" in haystack
        or "DISCOVERY" in haystack
    ):
        return _host_network_message(raw)
    if (
        "STATEMENT_TIMEOUT" in haystack
        or "STATEMENT TIMEOUT" in haystack
        or "TIMED OUT" in haystack
    ):
        return f"Databricks statement timed out: narrow the window or raise the statement timeout: {raw}"
    if (
        "UNAUTHENTICATED" in haystack
        or "AUTHENTICATION" in haystack
        or "INVALID_ACCESS_TOKEN" in haystack
        or "TOKEN_EXPIRED" in haystack
        or "OAUTH" in haystack
    ):
        return f"Databricks authentication failed: {_auth_remedy(auth_mode)}: {raw}"
    if "TOO MUCH DATA" in haystack or "TOO_MUCH_DATA" in haystack:
        return f"Databricks system-table query returned too much data: narrow the window: {raw}"
    if "WAREHOUSE" in haystack and (
        "UNAVAILABLE" in haystack or "STOPPED" in haystack or "NOT_FOUND" in haystack
    ):
        return f"Databricks warehouse unavailable: check the warehouse behind the configured HTTP path: {raw}"
    return f"Databricks {what} failed: {raw}"


class ConnectionMixin:
    """Connection and credential handling."""

    server_hostname: str | None
    http_path: str | None
    auth_mode: str
    oauth_scopes: tuple[str, ...] | None
    statement_timeout: int | None
    connect_timeout: int
    _resolved: ResolvedOptions | None = None
    _session: WarehouseSession
    _connection_factory: Callable[[], Any] | None
    _identity: tuple[str, str, str] | None
    _scope: _ScanScope
    _schema_warnings: dict[str, list[str]]
    _scan_now: datetime | None
    _clock_lock: threading.Lock
    _clock_state_lock: threading.Lock
    _clock_generation: int
    _clock_checked: bool
    _clock_refusal: str | None

    @property
    def _connection(self) -> Any | None:
        """The live connection, owned or injected (read-only: the session owns it)."""
        return self._session.connection

    @property
    def _owns_connection(self) -> bool:
        """Whether the adapter opened the connection (read-only)."""
        return self._session.owned

    def _scrub(self, text: str) -> str:
        return scrub_text(
            text, hostname=self.server_hostname, http_path=self.http_path, secrets=_env_secrets()
        )

    def _scrubbed(self, text: str) -> str:
        return " ".join(self._scrub(text).split())

    def _driver_error_text(self, exc: Exception, what: str) -> str:
        return map_driver_error(exc, what, self._scrub, auth_mode=self.auth_mode)

    def _warn(self, table: str, message: str) -> None:
        seen = self._schema_warnings.setdefault(table, [])
        scrubbed = self._scrubbed(message)
        if scrubbed not in seen:
            seen.append(scrubbed)

    def get_schema_warnings(self) -> dict[str, str]:
        """Warnings gathered during resolution, keyed by table."""
        return {table: "; ".join(messages) for table, messages in self._schema_warnings.items()}

    def _check_allowlist(self, sql: str) -> None:
        refusal = allowlist_refusal(sql)
        if refusal is not None:
            raise DatabricksAdapterError(
                f"Refused statement ({self._scrubbed(refusal)}): {self._scrubbed(sql)}",
            )

    def _config_kwargs(self, budget: int | None = None) -> dict[str, Any]:
        """SDK config values: only the selected mode carries credentials."""
        # Explicit "" for every unused credential field and every field
        # that steers trust or destination: the SDK fills gaps from the
        # environment and a config-file profile, so a blank is the only
        # way to keep the selected mode isolated.
        kwargs: dict[str, Any] = {
            field: "" for field in (*_AUTH_CONFIG_FIELDS, *_PINNED_CONFIG_FIELDS)
        }
        kwargs["azure_use_msi"] = False
        kwargs["debug_headers"] = False
        # The retry budget reserves one in-flight request timeout, so the
        # total stays within the overall budget instead of overrunning it
        # by a full request.
        request_timeout = 10
        retry_budget = (budget if budget is not None else self.connect_timeout) - request_timeout
        kwargs.update(
            {
                "host": f"https://{self.server_hostname}",
                "auth_type": self.auth_mode,
                "profile": "",
                "retry_timeout_seconds": max(1, retry_budget),
                "http_timeout_seconds": request_timeout,
            }
        )
        # Scopes apply to oauth-m2m only: browser and PAT keep the scopes
        # they already sent.
        if self.auth_mode == "oauth-m2m":
            kwargs["scopes"] = list(self.oauth_scopes or DEFAULT_OAUTH_SCOPES)
        else:
            kwargs["scopes"] = ["sql"]
        if self.auth_mode == "oauth-m2m":
            kwargs["client_id"] = self._credential("client_id", "DATABRICKS_CLIENT_ID")
            kwargs["client_secret"] = self._credential("client_secret", "DATABRICKS_CLIENT_SECRET")
        elif self.auth_mode == "pat":
            kwargs["token"] = self._credential("token", "DATABRICKS_TOKEN")
        return kwargs

    def _credential(self, key: str, env_name: str) -> str:
        """A credential from the resolved options (env + profile), else the environment."""
        if self._resolved is not None:
            return self._resolved.get(key) or ""
        return os.environ.get(env_name, "")

    def _build_credentials_provider(
        self, budget: int | None = None
    ) -> Callable[[], Callable[[], dict[str, str]]]:
        """Build the SDK provider for the resolved auth mode (connect time)."""
        install_log_scrubbing(self.server_hostname, self.http_path)
        if self.auth_mode == "external-browser" and not is_interactive():
            raise DatabricksAdapterError(
                "Browser login needs a local browser and refuses to run without one: "
                "no interactive terminal, a remote shell session, a headless "
                "session without a display, or a CI environment. Run on a laptop, "
                f"or set auth to 'oauth-m2m' or 'pat'. Cached tokens live under {TOKEN_CACHE_LOCATION}.",
            )
        try:
            from databricks.sdk.core import Config
        except ImportError as exc:
            raise DatabricksAdapterError(_MISSING_SDK_MESSAGE) from exc
        try:
            if self.auth_mode == "external-browser":
                with _browser_logging(), _bound_browser_wait():
                    config = Config(
                        credentials_strategy=strategy_for_mode(self.auth_mode),
                        **self._config_kwargs(budget),
                    )
            else:
                config = Config(
                    credentials_strategy=strategy_for_mode(self.auth_mode),
                    **self._config_kwargs(budget),
                )
        except DatabricksAdapterError:
            raise
        except Exception as exc:
            raise DatabricksAdapterError(
                self._driver_error_text(exc, "authentication setup")
            ) from exc
        return lambda: config.authenticate

    def _connect(self) -> Any:
        """Return the shared connection, opening and setting it up once.

        A failed connect or sign-in is remembered for the rest of the
        scan: every later table fails with the same error, with no
        retry per table, until ``close()``.
        """
        return self._session.connect(self._open_connection, self._setup_session)

    def _open_connection(self) -> Any:
        """Open a new connection, unpublished: factory or driver."""
        install_log_scrubbing(self.server_hostname, self.http_path)
        if self._connection_factory is not None:
            factory = self._connection_factory
            try:
                return factory()
            except Exception as exc:
                raise DatabricksAdapterError(self._driver_error_text(exc, "connection")) from exc
        return self._connect_via_driver()

    def _connect_via_driver(self) -> Any:
        if not self.server_hostname or not self.http_path:
            raise DatabricksAdapterError(
                "No connection configured: set DATABRICKS_SERVER_HOSTNAME and "
                "DATABRICKS_HTTP_PATH in the environment.",
            )
        try:
            from databricks import sql as databricks_sql
        except ImportError as exc:
            raise DatabricksAdapterError(_MISSING_DRIVER_MESSAGE) from exc
        try:
            # A real TLS handshake first: refused, unresolvable,
            # dropping, and untrusted hosts fail here instead of
            # burning the connector's retry budget. The handshake
            # covers the TCP connect, so no separate reachability
            # probe is needed.
            _check_tls(
                self.server_hostname,
                min(self.connect_timeout, 30),
                auth_mode=self.auth_mode,
            )
            # connect_timeout bounds only the SDK lookup. The connector's
            # per-request retry policy is decoupled from it: count and
            # duration stay at the connector defaults, with retries spaced
            # by _RETRY_DELAY_MAX, so a starting or throttled warehouse
            # gets real retries instead of failing on the first 503/429.
            provider = self._build_credentials_provider(budget=self.connect_timeout)
            return databricks_sql.connect(
                server_hostname=self.server_hostname,
                http_path=self.http_path,
                credentials_provider=provider,
                user_agent_entry="dataprune",
                _retry_delay_max=_RETRY_DELAY_MAX,
                _socket_timeout=_SOCKET_TIMEOUT,
            )
        except DatabricksAdapterError:
            raise
        except Exception as exc:
            raise DatabricksAdapterError(self._driver_error_text(exc, "connection")) from exc

    def _setup_session(self, conn: Any) -> None:
        """Bound the session and read its identity on a new connection.

        Runs on the local connection before it is published; failure
        closes it, and an adapter failure is remembered.
        """
        if self.statement_timeout is not None:
            self._raw_execute_on(conn, f"SET STATEMENT_TIMEOUT = {int(self.statement_timeout)}")
        rows = self._raw_execute_on(conn, IDENTITY_SQL)
        if (
            len(rows) != 1
            or len(rows[0]) != 3
            or any(not isinstance(cell, str) or not cell for cell in rows[0])
        ):
            raise DatabricksAdapterError(
                "Identity read returned an unexpected shape; refusing to scan.",
            )
        self._identity = (str(rows[0][0]), str(rows[0][1]), str(rows[0][2]))

    def set_scan_context(self, context: ScanContext) -> None:
        """Start a fresh per-scan evidence scope for this scan.

        Core calls this once per scan, before the first per-table
        call. The scope is replaced wholesale, so a later scan
        re-reads instead of serving the previous scan's evidence or
        replaying its cached failures. A remembered connect failure
        clears too: the failure is remembered per scan, as in
        Snowflake. The scan's instant freezes here, and the clock
        check resets, so the new scan checks the warehouse clock
        again. No prefetch, and it never raises.
        """
        self._scope = _ScanScope()
        self._session.reset_failure()
        self._scan_now = context.now
        self._reset_clock_check()

    def close(self) -> None:
        """Close the owned connection; an injected one stays usable.

        The clock check resets first, without waiting on an
        in-flight clock read, so a later use checks again. The scan
        instant clears too: a later use without a new context reads
        the live clock.
        """
        self._reset_clock_check()
        self._scan_now = None
        self._scope = _ScanScope()
        self._session.close()

    def _close_connection(self, conn: Any) -> None:
        """Close one connection, with its failure scrubbed as today.

        A close failure is logged at debug with secrets scrubbed, on
        a logger the Databricks scrubbing handler covers; a
        non-``Exception`` (KeyboardInterrupt) propagates.
        """
        try:
            conn.close()
        except Exception as exc:
            logger.debug("Failed to close connection: %s", self._scrubbed(str(exc)))

    def _now(self) -> datetime:
        """Now for time-derived query bounds: the scan's instant once set."""
        if self._scan_now is not None:
            return self._scan_now
        return datetime.now(UTC)

    def _scan_epoch(self) -> int:
        """The scan's instant as whole seconds, for the :scan_epoch bind."""
        return int(self._now().timestamp())

    def _reset_clock_check(self) -> None:
        """Forget the clock check's outcome: the next read checks again.

        Bumps the clock generation under the small state lock, which is
        never held across I/O, so a check still reading the clock does
        not store its now-stale outcome, and the caller (``close``,
        ``set_scan_context``) never waits on that read.
        """
        with self._clock_state_lock:
            self._clock_generation += 1
            self._clock_checked = False
            self._clock_refusal = None

    def _clock_outcome(self) -> bool:
        """True when this generation's check already ran; raise its refusal if any."""
        with self._clock_state_lock:
            if not self._clock_checked:
                return False
            refusal = self._clock_refusal
        if refusal is not None:
            raise DatabricksAdapterError(refusal)
        return True

    def _check_warehouse_clock(self, conn: Any) -> None:
        """Refuse when the warehouse clock disagrees, once per scan.

        Time bounds bind the client instant, so a client clock
        running ahead would judge columns older than they are. The
        first read fetches ``SELECT unix_micros(current_timestamp())``
        through the normal execute path and checks it against the
        client bracket. Direct calls with no scan context check too:
        their bounds read the client clock as well. The outcome is
        sticky: later reads and tables raise the same refusal without
        re-querying, until ``set_scan_context`` or ``close`` resets
        it. A clock read that fails as a read (cursor, driver error)
        propagates unmarked, so the next caller retries the check.

        ``_clock_lock`` only serializes checkers, so concurrent first
        uses read the clock once; it is held across the read, and
        nothing else takes it. The outcome lives under the small
        ``_clock_state_lock`` and is stored only if no reset bumped
        the generation during the read.
        """
        if self._clock_outcome():
            return
        with self._clock_lock:
            if self._clock_outcome():
                return
            with self._clock_state_lock:
                generation = self._clock_generation
            read_started = datetime.now(UTC)
            rows = self._raw_execute_on(conn, WAREHOUSE_CLOCK_SQL, {})
            read_finished = datetime.now(UTC)
            micros = rows[0][0] if rows and rows[0] else None
            if isinstance(micros, bool) or not isinstance(micros, int):
                refusal: str | None = unreadable_clock_refusal(
                    warehouse="Databricks", statement=WAREHOUSE_CLOCK_SQL
                )
            else:
                server_now = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=micros)
                refusal = clock_skew_refusal(
                    warehouse="Databricks",
                    server_now=server_now,
                    read_started=read_started,
                    read_finished=read_finished,
                )
            with self._clock_state_lock:
                if self._clock_generation == generation:
                    self._clock_checked = True
                    self._clock_refusal = refusal
        if refusal is not None:
            raise DatabricksAdapterError(refusal)

    def _raw_execute(
        self, sql: str, params: Mapping[str, Any] | None = None
    ) -> list[tuple[Any, ...]]:
        """Execute an allowlisted statement on the live connection.

        The allowlist runs first, so a refused statement triggers no
        clock read; then the warehouse clock check, then the statement
        (``_raw_execute_on`` checks the allowlist again, so every
        executed statement passes it).
        """
        self._check_allowlist(sql)
        conn = self._connection
        if conn is None:
            raise DatabricksAdapterError("Connection is not open.")
        self._check_warehouse_clock(conn)
        return self._raw_execute_on(conn, sql, params)

    def _raw_execute_on(
        self, conn: Any, sql: str, params: Mapping[str, Any] | None = None
    ) -> list[tuple[Any, ...]]:
        """Execute an allowlisted statement on the given connection."""
        self._check_allowlist(sql)
        try:
            cursor = conn.cursor()
        except Exception as exc:
            raise DatabricksAdapterError(
                f"Failed to open a cursor: {self._scrubbed(str(exc))}",
            ) from exc
        try:
            try:
                if params:
                    cursor.execute(sql, dict(params))
                else:
                    cursor.execute(sql)
                raw_rows = list(cursor.fetchall())
            except Exception as exc:
                raise DatabricksAdapterError(self._driver_error_text(exc, "query")) from exc
            rows: list[tuple[Any, ...]] = []
            for row in raw_rows:
                try:
                    rows.append(tuple(row))
                except TypeError as exc:
                    raise DatabricksAdapterError(
                        "Query returned an unusable row shape; refusing to scan.",
                    ) from exc
            return rows
        finally:
            try:
                cursor.close()
            except Exception as exc:
                logger.debug("Failed to close cursor: %s", self._scrubbed(str(exc)))

    def _fetch(self, sql: str, params: Mapping[str, Any] | None = None) -> list[tuple[Any, ...]]:
        """Execute an allowlisted statement, connecting first if needed."""
        self._connect()
        return self._raw_execute(sql, params)

    def describe(self) -> dict[str, Any]:
        """Summary of what the adapter is reading (no secrets, no host)."""
        return {
            "adapter": "databricks",
            "auth_mode": self.auth_mode,
            "statement_timeout": self.statement_timeout,
            "catalog_default": getattr(self, "catalog", None),
            "schema_default": getattr(self, "schema", None),
            "identity_read": self._identity is not None,
            "driver": "databricks.sql",
            "driver_extra": "dataprune[databricks]",
            "token_cache": TOKEN_CACHE_LOCATION if self.auth_mode == "external-browser" else None,
        }

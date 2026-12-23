# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Connection and auth helpers for the Snowflake adapter."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import os
import stat
import sys
import threading
import time
import urllib.parse
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from datetime import UTC, datetime
from typing import Any

from dataprune.adapters._session import WarehouseSession
from dataprune.adapters.options import (
    ConnectionProfile,
    ConnectionReport,
    ReportEntry,
    ResolvedOptions,
)
from dataprune.adapters.prefetch import PrefetchMiss, PrefetchQueue
from dataprune.adapters.protocols import ScanContext
from dataprune.adapters.snowflake.errors import (
    _CONNECTOR_AUTHENTICATORS,
    ErrorMixin,
    SnowflakeAdapterError,
    SnowflakeUsageUnavailableError,
)
from dataprune.adapters.snowflake.statements import (
    _CANCEL_DEADLINE_SECONDS,
    _CANCEL_ID_WAIT_SECONDS,
    _CANCEL_JOIN_SLICE_SECONDS,
    _cancel_sql_text,
    _Query,
)
from dataprune.core.clock import clock_skew_refusal, unreadable_clock_refusal
from dataprune.core.text import escape_comment_text, install_command
from dataprune.core.types import parse_ascii_integer

logger = logging.getLogger(__name__)


# User-facing authenticator names (option ``authenticator`` /
# ``SNOWFLAKE_AUTHENTICATOR``), in the order the validation error lists
# them. ``password`` is the default: today's behavior, including a PAT
# passed as the password. The other two sign in through the browser.
_AUTHENTICATORS = ("password", "externalbrowser", "oauth_authorization_code")


# Connector authenticator names DataPrune does not support. These get
# their own error: SNOWFLAKE_AUTHENTICATOR is shared with other
# Snowflake tools, so a value set for another tool must say so instead
# of reading as a typo.
_UNSUPPORTED_CONNECTOR_AUTHENTICATORS = frozenset(
    {
        "SNOWFLAKE_JWT",
        "PROGRAMMATIC_ACCESS_TOKEN",
        "USERNAME_PASSWORD_MFA",
        "OAUTH_CLIENT_CREDENTIALS",
        "WORKLOAD_IDENTITY",
        "OAUTH",
    }
)


_SUPPORTED_AUTHENTICATORS_TEXT = (
    "password (or snowflake), externalbrowser, oauth_authorization_code"
)


def _authenticator_value(raw: str | None, *, source: str | None = None) -> str:
    """Normalized user-facing authenticator (``password`` when unset).

    Accepted values are the ``_AUTHENTICATORS`` names, case-insensitive,
    plus ``snowflake`` as an alias of ``password`` — the connector's own
    name for password auth, matching its vocabulary, not a compat shim.
    Anything else fails fast naming the supported values and its source.
    """
    suffix = f" (from {source})" if source else ""
    value = (raw or "").strip().lower()
    if not value or value == "snowflake":
        return "password"
    if value in _AUTHENTICATORS:
        return value
    if value.upper() in _UNSUPPORTED_CONNECTOR_AUTHENTICATORS:
        raise SnowflakeAdapterError(
            f"Authenticator {raw!r}{suffix} is a Snowflake connector authenticator that "
            "DataPrune does not support. DataPrune supports: "
            + _SUPPORTED_AUTHENTICATORS_TEXT
            + ". SNOWFLAKE_AUTHENTICATOR is shared with other Snowflake tools, so "
            "a value set for another tool can break DataPrune; unset it or set "
            "one of the supported values.",
        )
    raise SnowflakeAdapterError(
        f"Invalid authenticator={raw!r}{suffix}: expected one of: "
        + _SUPPORTED_AUTHENTICATORS_TEXT
        + " (option authenticator or SNOWFLAKE_AUTHENTICATOR).",
    )


def _browser_timeout_value(raw: str | None, *, source: str | None = None) -> int | None:
    """Positive integer seconds for ``external_browser_timeout`` (None when unset).

    The connector waits this long for the OAuth callback before failing
    (its default is 120 s). The SAML wait in ``externalbrowser`` mode has
    no timeout in the connector: Ctrl-C aborts it.
    """
    suffix = f" (from {source})" if source else ""
    if raw is None:
        return None
    error = (
        f"Invalid external_browser_timeout={raw!r}{suffix}: expected a positive integer "
        "number of seconds (option external_browser_timeout or "
        "SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT)."
    )
    try:
        value = parse_ascii_integer(raw.strip())
    except ValueError as exc:
        raise SnowflakeAdapterError(error) from exc
    if value < 1:
        raise SnowflakeAdapterError(error)
    return value


# Minimum connector for the OAuth code flow with the built-in
# local-application client, from Snowflake's "Using Snowflake OAuth
# for local applications" supported-clients table (Python v3.16.0).
# Password-mode users keep the extra's floor (>=3.0,<5): no check.
_OAUTH_MIN_CONNECTOR_VERSION = (3, 16, 0)


def _check_oauth_connector_version(connector: Any, authenticator: str) -> None:
    """Fail fast when the connector is too old for the OAuth code flow.

    Only for OAuth mode: older connectors fail with 251007 (unknown
    authenticator) or 251013 (no client id) instead of signing in.
    A module without a ``VERSION`` tuple (a fake, an exotic install)
    cannot be checked, so it proceeds.
    """
    if authenticator != "oauth_authorization_code":
        return
    version = getattr(connector, "VERSION", None)
    if not isinstance(version, tuple) or len(version) < 3:
        return
    numeric = tuple(part if isinstance(part, int) else 0 for part in version[:3])
    if numeric < _OAUTH_MIN_CONNECTOR_VERSION:
        found = ".".join(str(part) for part in version[:3])
        raise SnowflakeAdapterError(
            "Snowflake OAuth for local applications needs "
            "snowflake-connector-python ≥ 3.16.0 (found "
            f"{found}): upgrade snowflake-connector-python to ≥ 3.16.0."
        )


def _keyring_importable() -> bool:
    """True when the ``keyring`` package is importable.

    The connector's credential cache on macOS/Windows needs ``keyring``
    (``dataprune[snowflake]`` does not install it).
    """
    try:
        return importlib.util.find_spec("keyring") is not None
    except (ImportError, ValueError):
        return False


def _request_credential_caching() -> bool:
    """True when DataPrune requests credential caching for a browser sign-in.

    Only where the connector would use a keyring (macOS/Windows) and
    only when ``keyring`` is importable. Never True on Linux: the
    connector deliberately keeps its plaintext on-disk token cache
    opt-in there, and DataPrune must not turn it on just because some
    package pulled in ``keyring``. One prompt per run holds either way
    via the shared connection.
    """
    return sys.platform in ("darwin", "win32") and _keyring_importable()


def _oauth_redirect_uri_value(raw: str | None, *, source: str | None = None) -> str | None:
    """Validated ``oauth_redirect_uri`` (None when unset: the connector default).

    The built-in local-application integration only accepts a loopback
    ``http://127.0.0.1[:port][/path]`` redirect URL: the connector passes
    the value to the authorization and token requests and binds that
    port, so anything else can only fail later. Bad values fail here,
    at config time, instead of mid-sign-in.
    """
    suffix = f" (from {source})" if source else ""
    if raw is None:
        return None
    value = raw.strip()
    # The scheme must be literally lowercase ``http://``: urlparse
    # lowercases it, but the connector's check is case-sensitive, so an
    # uppercase scheme would pass here and fail at the authorize step.
    if not value.startswith("http://"):
        raise SnowflakeAdapterError(
            f"Invalid oauth_redirect_uri={raw!r}{suffix}: expected a lowercase "
            "http://127.0.0.1[:port][/path] URL "
            "(option oauth_redirect_uri or SNOWFLAKE_OAUTH_REDIRECT_URI)."
        )
    try:
        parsed = urllib.parse.urlparse(value)
        # Accessing .port raises ValueError on an invalid port.
        _port = parsed.port
    except ValueError as exc:
        raise SnowflakeAdapterError(
            f"Invalid oauth_redirect_uri={raw!r}{suffix}: expected a lowercase "
            "http://127.0.0.1[:port][/path] URL "
            "(option oauth_redirect_uri or SNOWFLAKE_OAUTH_REDIRECT_URI)."
        ) from exc
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise SnowflakeAdapterError(
            f"Invalid oauth_redirect_uri={raw!r}{suffix}: expected a lowercase "
            "http://127.0.0.1[:port][/path] URL "
            "(option oauth_redirect_uri or SNOWFLAKE_OAUTH_REDIRECT_URI)."
        )
    return value


# OAuth/browser options set under an authenticator that ignores them:
# warned once per process, not on every adapter build.
_WARNED_IGNORED_OPTIONS: set[str] = set()


def _warn_ignored_option(key: str, message: str) -> None:
    """Warn once that an option is ignored under the current authenticator."""
    if key in _WARNED_IGNORED_OPTIONS:
        return
    _WARNED_IGNORED_OPTIONS.add(key)
    logger.warning(message)


def _browser_sign_in_notice(user: str | None, role: str | None) -> str:
    """One-line browser sign-in confirmation.

    The user and role appear when known; the account and host never
    appear (they are redacted elsewhere). Both are escaped: they are
    user-controlled and must stay on one output line. The line goes
    to stderr through the logger, the path the Databricks adapter's
    browser-login line uses, so a command that connects in browser
    mode keeps stdout for its payload.
    """
    if user:
        notice = f"Signed in to Snowflake as {escape_comment_text(user)}"
        if role:
            notice += f" with role {escape_comment_text(role)}"
        return notice + "; continuing."
    if role:
        return f"Signed in to Snowflake with role {escape_comment_text(role)}; continuing."
    return "Signed in to Snowflake; continuing."


_MISSING_DRIVER_MESSAGE = (
    "snowflake-connector-python is not installed: run "
    f"`{install_command('dataprune[snowflake]')}` from your DataPrune checkout."
)


def _profile_file_paths(manager: Any) -> list[Any]:
    """The files the connector's manager reads, connections file first.

    Taken from the manager itself — the same paths its loader reads —
    rather than the import-time constants, so a swapped manager (tests)
    and the real one agree. Falls back to the constants when the
    manager does not expose them.
    """
    paths: list[Any] = []
    for slice_ in getattr(manager, "_slices", ()) or ():
        sliced = getattr(slice_, "path", None)
        if sliced is not None and sliced not in paths:
            paths.append(sliced)
    file_path = getattr(manager, "file_path", None)
    if file_path is not None and file_path not in paths:
        paths.append(file_path)
    if not paths:
        from snowflake.connector.constants import CONFIG_FILE, CONNECTIONS_FILE

        paths = [CONNECTIONS_FILE, CONFIG_FILE]
    return paths


def _profile_location(manager: Any) -> str:
    """Display location for profile errors: the env var, or the file that holds profiles."""
    if os.environ.get("SNOWFLAKE_CONNECTIONS", "").strip():
        return "SNOWFLAKE_CONNECTIONS"
    paths = _profile_file_paths(manager)
    for path in paths:
        try:
            if os.path.exists(path):
                return _display_path(path)
        except OSError:
            continue
    return _display_path(paths[0]) if paths else "Snowflake connection profiles"


def _refuse_writable_profile_files(manager: Any) -> None:
    """Refuse group/other-writable profile files before the connector reads them.

    The connector only refuses these from 4.0 (at 3.x it warns); DataPrune
    refuses on every connector version, because a world-writable file lets
    another user rewrite the credentials a scan runs with. A file
    readable by others still only warns, via the connector's own check
    when it reads. Skipped when the profiles come from
    ``SNOWFLAKE_CONNECTIONS`` (no file is read) and on Windows, where
    POSIX permission bits carry no meaning.
    """
    if os.name == "nt":
        return
    if os.environ.get("SNOWFLAKE_CONNECTIONS", "").strip():
        return
    for path in _profile_file_paths(manager):
        try:
            if not os.path.exists(path):
                continue
            mode = os.stat(path).st_mode
        except OSError:
            continue
        if mode & (stat.S_IWGRP | stat.S_IWOTH):
            display = _display_path(path)
            raise SnowflakeAdapterError(
                f"Refusing to read Snowflake connection profile file {display}: it is "
                f"writable by group or others (mode {mode & 0o777:03o}); "
                f"restrict it with `chmod 600 {display}`.",
            )


def _profile_value(profile_name: str, location: str, key: str, raw: Any) -> str:
    """A profile file value as a string.

    Booleans are refused first: ``True`` is an ``int`` in Python, and must
    never read as the string ``"True"``. Anything other than a string or
    an integer is refused, naming the key and the profile.
    """
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        raise SnowflakeAdapterError(
            f"Connection profile {profile_name!r} in {location}: {key} must be a "
            f"string or an integer, got {type(raw).__name__}",
        )
    return str(raw)


def _display_path(path: Any) -> str:
    """``path`` with the home directory shown as ``~``."""
    text = str(path)
    home = os.path.expanduser("~")
    if home and (text == home or text.startswith(home + os.sep)):
        return "~" + text[len(home) :]
    return text


def _resolved_source(resolved: ResolvedOptions, key: str) -> str | None:
    """The ``(from ...)`` source label for a resolved value, or None when unset."""
    if key not in resolved:
        return None
    origin = resolved.origin(key)
    if origin == "profile" and resolved.profile is not None:
        return f"profile {resolved.profile.name} ({resolved.profile.location})"
    return origin


@dataclass(frozen=True)
class _SessionIdentity:
    """Session account identity, upper-cased for row matching.

    ``organization`` is None when the session reports none: the org
    veto then cannot apply.
    """

    account_name: str
    account_locator: str
    organization: str | None


_SESSION_IDENTITY_SQL = (
    "SELECT CURRENT_ACCOUNT_NAME(), CURRENT_ACCOUNT(), CURRENT_ORGANIZATION_NAME()"
)


_WAREHOUSE_CLOCK_SQL = "SELECT CURRENT_TIMESTAMP()"


class _ReadCancelledError(SnowflakeAdapterError):
    """A read refused because a cancel round began before it registered.

    A distinct subclass so the refusal passes through ``_execute_on``
    unmapped while every other error keeps today's mapping.
    """


def _row_is_current_account(
    row: tuple[Any, ...],
    name_idx: int | None,
    loc_idx: int | None,
    org_idx: int | None,
    ident: _SessionIdentity,
) -> bool:
    """Whether a SHOW row's account columns name the session account.

    A locator match is decisive; a name match needs the row's org to
    agree, since names repeat across orgs. A row from another org is
    never ours, even when its name matches.
    """
    if org_idx is not None and ident.organization is not None and org_idx < len(row):
        org = row[org_idx]
        if isinstance(org, str) and org.strip() and org.strip().upper() != ident.organization:
            return False
    for idx, want in ((name_idx, ident.account_name), (loc_idx, ident.account_locator)):
        if idx is None or idx >= len(row):
            continue
        cell = row[idx]
        if isinstance(cell, str) and cell.strip().upper() == want:
            return True
    return False


def _flag_on(cell: Any) -> bool:
    """INFORMATION_SCHEMA YES/NO flag (or driver bool) as a bool."""
    if cell is None:
        return False
    if isinstance(cell, bool):
        return cell
    if isinstance(cell, (int, float)):
        return cell != 0
    return str(cell).strip().upper() in ("YES", "TRUE", "1", "T", "Y")


def _strict_flag(cell: object) -> bool | None:
    """A YES/NO flag as True/False, or None when unknown.

    Only the documented spellings read as a value: booleans as
    themselves, integer 1/0, and the trimmed, case-insensitive
    strings Y/YES/TRUE/T/1 and N/NO/FALSE/F/0. Anything else
    (None, blank, another string or number) is unknown evidence,
    never disabled. For flags whose unknown reading must refuse
    rather than read as absent.
    """
    if isinstance(cell, bool):
        return cell
    if isinstance(cell, int):
        return {1: True, 0: False}.get(cell)
    if isinstance(cell, str):
        text = cell.strip().upper()
        if text in ("Y", "YES", "TRUE", "T", "1"):
            return True
        if text in ("N", "NO", "FALSE", "F", "0"):
            return False
    return None


def _max_concurrency_value(raw: str | None, *, source: str | None = None) -> int | None:
    """Parsed ``max_concurrency`` (None means the default), or a config error.

    ASCII digits only, 1-32: ``int()`` would also accept ``1_000``, ``+8``
    and non-ASCII digits, and an unbounded pool would swamp the warehouse.
    Anything else is refused, so a typo fails loudly at config time
    instead of silently serializing. The error names its source.
    """
    suffix = f" (from {source})" if source else ""
    if raw is None:
        return None
    error = (
        f"Invalid max_concurrency={raw!r}{suffix}: expected an ASCII integer 1-32 "
        "(option max_concurrency or SNOWFLAKE_MAX_CONCURRENCY)."
    )
    try:
        value = parse_ascii_integer(raw.strip())
    except ValueError as exc:
        raise SnowflakeAdapterError(error) from exc
    if not 1 <= value <= 32:
        raise SnowflakeAdapterError(error)
    return value


class ConnectionMixin(ErrorMixin):
    """Connection lifecycle: connect, execute, cancel, close, fetch, timeouts.

    Host attributes: the connection settings (connection,
    connection_factory, account, user, password, authenticator,
    oauth_redirect_uri, warehouse, database, schema, role, resolved),
    the timeouts (login_timeout, network_timeout, statement_timeout,
    external_browser_timeout), the connection state (_session,
    _inflight_cursors, _inflight_lock, _read_epoch,
    _paramstyle_refusal, _sign_in_notice_printed,
    _secondary_roles_warning_issued), and
    the scan state (_scan_now, _scan_tables_canonical,
    _schema_warnings, _unshared_tables, _prefetch,
    _prefetch_current_table, _prefetch_keys_by_table,
    _scan_context, _clock_lock, _clock_state_lock, _clock_generation,
    _clock_checked, _clock_refusal).
    """

    _session: WarehouseSession
    _connection_factory: Any | None
    _paramstyle_refusal: SnowflakeAdapterError | None
    _resolved: ResolvedOptions | None
    user: str | None
    password: str | None
    authenticator: str
    oauth_redirect_uri: str | None
    external_browser_timeout: int | None
    warehouse: str | None
    database: str | None
    schema: str | None
    role: str | None
    login_timeout: int | None
    network_timeout: int | None
    statement_timeout: int | None
    _inflight_cursors: dict[int, tuple[Any, str | None]]
    _inflight_lock: threading.Lock
    _read_epoch: int
    _clock_lock: threading.Lock
    _clock_state_lock: threading.Lock
    _clock_generation: int
    _clock_checked: bool
    _clock_refusal: str | None
    _scan_context: ScanContext | None
    _scan_now: datetime | None
    _scan_tables_canonical: tuple[str, ...]
    _schema_warnings: dict[str, list[str]]
    _secondary_roles_warning_issued: bool
    _sign_in_notice_printed: bool
    _unshared_tables: set[str]
    _prefetch: PrefetchQueue[_Query, tuple[list[tuple[Any, ...]], list[str]]] | None
    _prefetch_current_table: str | None
    _prefetch_keys_by_table: dict[str, set[_Query]]
    _PROFILE_KEYS: tuple[str, ...]
    _session_identity_cache: _SessionIdentity | None

    @property
    def _connection(self) -> Any | None:
        """The live connection, owned or injected (read-only: the session owns it)."""
        return self._session.connection

    @property
    def _owns_connection(self) -> bool:
        """Whether the adapter opened the connection (read-only)."""
        return self._session.owned

    def _reset_scan_caches(self) -> None:
        """Host-provided per-scan cache reset."""

    @classmethod
    def read_connection_profile(cls, name: str) -> ConnectionProfile:
        """One named entry from the Snowflake connections file, via the connector's loader.

        The connector's ``CONFIG_MANAGER`` reads the ``[connections]``
        table of ``config.toml``, or ``connections.toml`` when that file
        exists, from the Snowflake home directory — or the
        ``SNOWFLAKE_CONNECTIONS`` TOML string, which replaces the files.
        A profile is never taken from the file's default: the caller
        names it. The connect call never receives the profile name, so
        unmapped keys in a shared file cannot change connector behavior.
        """
        try:
            # The 3.x connector's vendored requests raises a pyopenssl
            # DeprecationWarning on import; silence exactly that warning,
            # so construction never prints a stray Warning: line for it.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"'urllib3\.contrib\.pyopenssl' module is deprecated",
                    category=DeprecationWarning,
                )
                import snowflake.connector.config_manager as config_manager
        except ImportError as exc:
            raise SnowflakeAdapterError(
                _MISSING_DRIVER_MESSAGE + f" A connection profile {name!r} needs the driver."
            ) from exc
        manager = config_manager.CONFIG_MANAGER
        location = _profile_location(manager)
        _refuse_writable_profile_files(manager)
        try:
            connections = manager["connections"]
        except Exception as exc:
            if os.environ.get("SNOWFLAKE_CONNECTIONS", "").strip():
                # The TOML string's parse error can carry file content;
                # never repeat it, and never chain it.
                raise SnowflakeAdapterError(
                    "Could not parse SNOWFLAKE_CONNECTIONS as TOML."
                ) from None
            # The loader's error can carry file content too (a TOML
            # parse error echoes the bad line): name the file and the
            # error type only, and never chain it.
            raise SnowflakeAdapterError(
                "Could not read Snowflake connection profiles from "
                f"{location}: {type(exc).__name__}."
            ) from None
        if not isinstance(connections, Mapping):
            raise SnowflakeAdapterError(
                f"Could not read Snowflake connection profiles from {location}: "
                f"expected a table of profiles, got {type(connections).__name__}",
            )
        if name not in connections:
            raise SnowflakeAdapterError(
                f"No Snowflake connection profile {name!r} in {location}; "
                f"profiles: {sorted(connections)}",
            )
        raw = connections[name]
        if not isinstance(raw, Mapping):
            raise SnowflakeAdapterError(
                f"Connection profile {name!r} in {location} must be a table of settings.",
            )
        values = {
            key: _profile_value(name, location, key, raw[key])
            for key in cls._PROFILE_KEYS
            if key in raw
        }
        return ConnectionProfile(name, location, values)

    def describe_connection(self) -> ConnectionReport | None:
        """The connection report: the options this mode used, in spec order.

        Nothing without resolved options. The authenticator shows its
        default when unset; the mode-ignored options (a password outside
        password mode, the OAuth options outside the OAuth code flow)
        are dropped, since the adapter never used them.
        """
        if self._resolved is None:
            return None
        extra: list[ReportEntry] = []
        if "authenticator" not in self._resolved:
            extra.append(ReportEntry("authenticator", "default", "password"))
        report = self._resolved.report(display_name="Snowflake", extra=extra)
        ignored = {"password", "oauth_redirect_uri", "external_browser_timeout"}
        if self.authenticator == "password":
            ignored.discard("password")
        if self.authenticator == "oauth_authorization_code":
            ignored.discard("oauth_redirect_uri")
            ignored.discard("external_browser_timeout")
        return dataclass_replace(
            report,
            entries=tuple(entry for entry in report.entries if entry.key not in ignored),
        )

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def _connect(self) -> Any:
        """Return the shared connection, opening and setting it up once.

        One connection per scan: concurrent callers share the one
        authenticated connection instead of each opening one, so a
        browser sign-in happens at most once per adapter. Prefetch
        workers never call this — they use the captured connection —
        and the cancel path reuses it too. A failed connect or
        sign-in, in every mode, is remembered and re-raised for
        every later table until ``close()`` or a new scan context,
        so one denied consent fails every table with the same
        message instead of re-prompting per table. A KeyboardInterrupt
        during the browser wait propagates unwrapped (it is a
        ``BaseException``, not ``Exception``), is never remembered,
        and the CLI turns it into exit 130. An injected connection
        whose binding is not pyformat is refused the same way:
        remembered until ``close()`` or a new scan context.
        """
        conn = self._session.connect(self._open_connection, self._setup_connection)
        if not self._session.owned:
            # Injected connections skip setup, so their binding is
            # checked here, once: the refusal is remembered per scan,
            # like a connect failure, and cleared by close() and by a
            # new scan context.
            if self._paramstyle_refusal is not None:
                raise self._paramstyle_refusal
            try:
                self._refuse_unless_pyformat(conn, origin="injected")
            except SnowflakeAdapterError as exc:
                self._paramstyle_refusal = exc
                raise
        return conn

    def _refuse_unless_pyformat(self, conn: Any, *, origin: str) -> None:
        """Refuse a connection whose parameter binding is not pyformat.

        The adapter binds ``%s`` parameters, so a ``qmark`` (or other)
        connection fails every read. ``origin`` is ``"injected"`` or
        ``"factory"`` for the message. Feature-detected on
        ``is_pyformat`` (a property on connector 4.8.1,
        ``connection.py:1137``): a connection without the attribute
        (fakes, other drivers) is accepted unchanged.
        """
        probe = getattr(conn, "is_pyformat", None)
        if probe is None:
            return
        if callable(probe):
            probe = probe()
        if probe:
            return
        style = getattr(conn, "_paramstyle", None) or "unknown"
        if origin == "injected":
            where = "The injected Snowflake connection"
        else:
            where = "The Snowflake connection from connection_factory"
        raise SnowflakeAdapterError(
            f"{where} binds parameters as '{style}'; DataPrune needs "
            "pyformat: open it with paramstyle='pyformat'."
        )

    def _open_connection(self) -> Any:
        """Open a new connection, unpublished: factory or driver.

        Session setup runs separately, on the local connection; the
        session publishes it only after setup succeeds.
        """
        if self._connection_factory is not None:
            try:
                return self._connection_factory()
            except SnowflakeAdapterError:
                raise
            except Exception as exc:
                raise SnowflakeAdapterError(
                    f"Failed to open a Snowflake cursor: {' '.join(self._scrub_text(str(exc)).split())}"
                ) from exc
        # Required settings depend on the authenticator (see from_options).
        missing: list[str] = []
        if not self.account:
            missing.append("SNOWFLAKE_ACCOUNT")
        if self.authenticator == "password":
            if not self.user:
                missing.append("SNOWFLAKE_USER")
            if not self.password:
                missing.append("SNOWFLAKE_PASSWORD")
        elif self.authenticator == "externalbrowser":
            if not self.user:
                missing.append("SNOWFLAKE_USER")
        if missing:
            raise SnowflakeAdapterError(
                "No Snowflake connection configured: pass a connection or "
                "connection_factory, or set " + ", ".join(missing) + ".",
            )
        try:
            import snowflake.connector
        except ImportError as exc:
            raise SnowflakeAdapterError(_MISSING_DRIVER_MESSAGE) from exc
        _check_oauth_connector_version(snowflake.connector, self.authenticator)
        connect_kwargs: dict[str, Any] = {
            "account": self.account,
            "warehouse": self.warehouse,
            "database": self.database,
            "schema": self.schema,
            "role": self.role,
            # The adapter binds %s (pyformat) parameters. The
            # connector falls back to its module-global paramstyle
            # when this is unset, so a host that changed the global
            # would break every read; pin it on our connections.
            "paramstyle": "pyformat",
        }
        if self.authenticator == "password":
            connect_kwargs["user"] = self.user
            connect_kwargs["password"] = self.password
        else:
            # Browser modes: the connector's authenticator value. No
            # password is passed even if one was set: the browser flow
            # must not fall back to it. The user is required for
            # externalbrowser; for the OAuth code flow it is sent as
            # the login name and must match the identity used in the
            # browser. Omit it there when unset so the connector
            # default applies.
            connect_kwargs["authenticator"] = _CONNECTOR_AUTHENTICATORS[self.authenticator]
            if self.user is not None:
                connect_kwargs["user"] = self.user
            # No client id is passed: without a client secret the
            # connector replaces any value with LOCAL_APPLICATION, so
            # the OAuth flow always uses the built-in local-application
            # client. Unset redirect URI means the connector default
            # ``http://127.0.0.1``.
            if (
                self.authenticator == "oauth_authorization_code"
                and self.oauth_redirect_uri is not None
            ):
                connect_kwargs["oauth_redirect_uri"] = self.oauth_redirect_uri
            # Credential caching is requested only where the connector
            # would use a keyring and only when keyring is importable
            # (see _request_credential_caching). Password mode does not
            # pass the flag at all.
            connect_kwargs["client_store_temporary_credential"] = _request_credential_caching()
            if (
                self.authenticator == "oauth_authorization_code"
                and self.external_browser_timeout is not None
            ):
                # OAuth only: passing it in other modes would change
                # their connect kwargs for a value the connector
                # ignores there.
                connect_kwargs["external_browser_timeout"] = self.external_browser_timeout
        if self.login_timeout is not None:
            connect_kwargs["login_timeout"] = self.login_timeout
        if self.network_timeout is not None:
            connect_kwargs["network_timeout"] = self.network_timeout
        try:
            conn = snowflake.connector.connect(**connect_kwargs)
        except Exception as exc:
            raise SnowflakeAdapterError(
                self._driver_error_text(exc, "connection", authenticator=self.authenticator)
            ) from exc
        return conn

    def _setup_connection(self, conn: Any) -> None:
        """Session setup on a still-local connection.

        Statement timeout first, then ``USE SECONDARY ROLES NONE``.
        Raw exceptions (for example a connector error from
        ``cursor()`` on a connection that died right after sign-in)
        are wrapped so ``_connect`` remembers them; the session
        closes the local connection on any failure, so no
        unpublished connection leaks. ``KeyboardInterrupt`` and
        other ``BaseException``s propagate without wrapping.
        """
        if self._connection_factory is not None:
            # Factory connections cannot be pinned at open, so a
            # non-pyformat one is refused here: the session closes
            # the local connection and remembers the refusal.
            self._refuse_unless_pyformat(conn, origin="factory")
        # Browser modes made the user wait through a sign-in: confirm it
        # as soon as the connect returns, before the reads that follow.
        # Password mode has no wait, and a failed connect never reaches
        # here. Once per adapter, so a close-then-reconnect stays quiet.
        # The line goes to stderr through the logger, so stdout stays
        # for the payload of a command that connects in browser mode.
        # Driver-opened connections only: factory connections never
        # signed in through the browser.
        if (
            self._connection_factory is None
            and self.authenticator != "password"
            and not self._sign_in_notice_printed
        ):
            self._sign_in_notice_printed = True
            logger.warning(_browser_sign_in_notice(self.user, self.role))
        try:
            self._apply_session_timeouts(conn)
            self._apply_secondary_roles_none(conn)
        except SnowflakeAdapterError:
            raise
        except Exception as exc:
            raise SnowflakeAdapterError(
                self._driver_error_text(exc, "connection", authenticator=self.authenticator)
            ) from exc

    def _warn(self, table: str, message: str) -> None:
        seen = self._schema_warnings.setdefault(table, [])
        if message not in seen:
            seen.append(message)

    def _apply_secondary_roles_none(self, conn: Any) -> None:
        """Run USE SECONDARY ROLES NONE when a role is configured.

        With DEFAULT_SECONDARY_ROLES=ALL a session "as role X" also
        carries the user's other roles' privileges, so a scan would not
        run with exactly the configured role. Only on connections this
        adapter opened; injected connections are the caller's. On
        failure, warn once and proceed: extra privileges only widen
        visibility and never make a prune less safe. Takes the
        still-local connection (publish-last).
        """
        if not self.role or conn is None:
            return
        cursor = conn.cursor()
        try:
            try:
                cursor.execute("USE SECONDARY ROLES NONE")
            except Exception as exc:
                err = getattr(exc, "errno", None)
                try:
                    code = int(err) if err is not None else None
                except (TypeError, ValueError):
                    code = None
                if code == 3107:
                    # A role-restricted PAT session rejects the statement:
                    # its role restriction already pins the session to
                    # one role, so there are no secondary roles to
                    # disable. Not a warning: the session is already
                    # restricted, which is the desired state.
                    logger.debug(
                        "USE SECONDARY ROLES NONE rejected (003107): the "
                        "session is already restricted by the PAT's role "
                        "restriction; proceeding."
                    )
                elif not self._secondary_roles_warning_issued:
                    self._secondary_roles_warning_issued = True
                    logger.warning(
                        "Failed to disable secondary roles (%s); the scan proceeds "
                        "with the account's secondary-role defaults.",
                        " ".join(self._scrub_text(str(exc)).split()),
                    )
        finally:
            try:
                cursor.close()
            except Exception as exc:
                logger.debug("Failed to close Snowflake cursor: %s", exc)

    def _apply_session_timeouts(self, conn: Any) -> None:
        """Bound per-statement runtime on a connection this adapter opened.

        Takes the still-local connection (publish-last); injected
        connections are the caller's: untouched.
        """
        if self.statement_timeout is None or conn is None:
            return
        cursor = conn.cursor()
        try:
            try:
                cursor.execute(
                    "ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = "
                    f"{int(self.statement_timeout)}"
                )
            except Exception as exc:
                raise SnowflakeAdapterError(
                    f"Failed to set STATEMENT_TIMEOUT_IN_SECONDS: {' '.join(self._scrub_text(str(exc)).split())}"
                ) from exc
        finally:
            try:
                cursor.close()
            except Exception as exc:
                logger.debug("Failed to close Snowflake cursor: %s", exc)

    def _cancel_inflight(self) -> None:
        """Cancel running worker statements server-side by request id (best effort).

        The connector assigns each cursor a ``_request_id`` just
        before sending (cursor.py: the ``uuid`` assignment ahead of
        ``_execute_helper``), and ``connection._cancel_query(sql,
        request_id)`` aborts that request (connection.py: the
        ``/queries/v1/abort-request`` POST) — the same endpoint the
        connector's own SIGINT handler uses, with the exact SQL text
        the connector sent (see ``_cancel_sql_text``: the
        ``_cancel_query`` docstring says "the exact SQL query").
        The query id (``cursor._sfqid``) is assigned only after
        execute returns, so it is ``None`` for every running read
        and cannot cancel anything. This keeps the synchronous
        execute path, so results and error mapping stay
        byte-identical.

        The private API is feature-detected (attribute plus
        signature); on absence or failure, close() falls back to
        closing the queue without waiting and exits — never hangs.
        A cursor whose request id is not assigned yet is polled
        briefly (bounded); one that never assigns, a cursor
        without the attribute, and a read with no registered
        cancel text (unknown binding — never guessed) are left
        to run out. Cancels run concurrently on daemon threads
        under one total deadline (the connector's cancel POST has
        no timeout of its own); after the deadline close() moves
        on. The registry is cleared when the round starts, so a
        re-entrant or exit-backstop close skips the round instead
        of waiting again. An interrupt during the join propagates
        out of close(): it must not be swallowed here, or a
        close that runs after a normally completed scan would
        turn a first Ctrl-C into an exit 0 instead of 130. The
        exit backstop finds an empty registry, so it cannot
        re-enter the wait. Cancels are logged at debug level only.

        The read epoch bumps first, before every early return: a
        read that has not registered when this round begins is
        refused, never started — even when no cancel is possible
        below. Clearing the registry that early is harmless, since
        workers pop their own entries.
        """
        with self._inflight_lock:
            self._read_epoch += 1
            snapshot = list(self._inflight_cursors.values())
            # Clear now: a re-entrant or exit-backstop close must not
            # re-run this round. Workers that finish later unregister
            # with a pop that is harmless once the entry is gone.
            self._inflight_cursors.clear()
        conn = self._connection
        if conn is None:
            return
        cancel_query = getattr(conn, "_cancel_query", None)
        if not callable(cancel_query):
            logger.debug("Connection has no _cancel_query; in-flight reads will run out")
            return
        try:
            params = list(inspect.signature(cancel_query).parameters)
        except (TypeError, ValueError):
            logger.debug("Could not inspect _cancel_query; in-flight reads will run out")
            return
        if "sql" not in params or "request_id" not in params:
            logger.debug("Connection _cancel_query has no (sql, request_id) signature")
            return
        # Only cursors with the attribute can ever assign an id: the
        # connector pre-initializes _request_id to None (cursor.py),
        # so hasattr distinguishes real cursors from fakes. Reads
        # with no cancel text are not cancellable (never guessed).
        pending: list[tuple[Any, str]] = [
            (cursor, cancel_text)
            for cursor, cancel_text in snapshot
            if cancel_text is not None and hasattr(cursor, "_request_id")
        ]
        deadline = time.monotonic() + _CANCEL_ID_WAIT_SECONDS
        found: list[tuple[str, Any]] = []
        remaining = pending
        while remaining:
            still: list[tuple[Any, str]] = []
            for cursor, cancel_text in remaining:
                request_id = cursor._request_id
                if request_id is None:
                    still.append((cursor, cancel_text))
                else:
                    found.append((cancel_text, request_id))
            if not still or time.monotonic() >= deadline:
                break
            time.sleep(0.01)
            remaining = still
        threads: list[threading.Thread] = []
        for cancel_text, request_id in found:
            thread = threading.Thread(
                target=self._run_cancel,
                args=(cancel_query, cancel_text, request_id),
                name="snowflake-cancel",
                daemon=True,
            )
            thread.start()
            threads.append(thread)
        cancel_deadline = time.monotonic() + _CANCEL_DEADLINE_SECONDS
        for thread in threads:
            # Join in slices: a single join up to the deadline never
            # wakes for an interrupt that landed on another thread,
            # so the round would only notice it when the deadline
            # expired.
            while thread.is_alive():
                remaining_seconds = cancel_deadline - time.monotonic()
                if remaining_seconds <= 0:
                    break
                thread.join(timeout=min(_CANCEL_JOIN_SLICE_SECONDS, remaining_seconds))
            if time.monotonic() >= cancel_deadline:
                break

    @staticmethod
    def _run_cancel(cancel_query: Any, cancel_text: str, request_id: Any) -> None:
        """One cancel attempt on its own daemon thread (failures are debug-logged)."""
        try:
            cancel_query(sql=cancel_text, request_id=request_id)
        except Exception as exc:
            logger.debug("Could not cancel query %s: %s", request_id, exc)
        else:
            logger.debug("Cancelled in-flight query %s", request_id)

    def _close_queue_and_cancel(
        self, prefetch: PrefetchQueue[_Query, tuple[list[tuple[Any, ...]], list[str]]] | None
    ) -> None:
        """Close the queue, then cancel the running reads (never the reverse).

        The queue goes first so pending futures are cancelled and no
        worker can start a new read while the cancels are in flight:
        cancelling first would free a worker to pick up a pending
        read that is never cancelled. Never raises.
        """
        if prefetch is not None:
            try:
                prefetch.close(wait=False)
            except Exception as exc:
                logger.debug("Failed to close prefetch queue: %s", exc)
        try:
            self._cancel_inflight()
        except Exception as exc:
            logger.debug("Failed to cancel in-flight queries: %s", exc)

    def close(self) -> None:
        """Close the connection when this adapter opened it.

        Injected connections belong to the caller and stay usable;
        closing twice is a no-op. Order: close the queue without
        waiting for unconsumed reads (their results are dropped;
        cancelled reads fail fast), then cancel in-flight statements
        server-side by request id (interrupt and scan end alike),
        then close the connection. The bound is real: the cancel
        round (up to about 2 s) plus the connection close (a single
        attempt, up to about 5 s). Cleanup failures are logged,
        never reported as scan failures, and pool threads are
        daemon, so abandoned work never blocks process exit.
        """
        prefetch, self._prefetch = self._prefetch, None
        self._scan_now = None
        # A later use of this adapter checks the warehouse clock again.
        # Never through _clock_lock: a check holds it across the clock
        # read, and close must reach the cancel round below at once.
        self._reset_clock_check()
        self._scan_tables_canonical = ()
        self._unshared_tables = set()
        self._prefetch_keys_by_table = {}
        self._prefetch_current_table = None
        # The per-scan data caches drop too: a later use of this
        # adapter re-reads instead of serving this scan's evidence.
        self._reset_scan_caches()
        self._close_queue_and_cancel(prefetch)
        # Clears the remembered failure too: a later use of this
        # adapter retries the sign-in instead of replaying the old
        # error. An injected connection stays usable.
        self._paramstyle_refusal = None
        self._session.close()

    def _close_connection(self, conn: Any) -> None:
        """Close one connection without the connector's retry loop.

        ``close(retry=False)`` skips the retry loop (telemetry close
        plus ``delete_session`` up to 3 x 5 s); the parameter is
        feature-detected, and a close without it is called plainly.
        A close failure is logged at debug, as today; a
        non-``Exception`` propagates.
        """
        try:
            signature = inspect.signature(conn.close)
        except (TypeError, ValueError):
            has_retry = False
        else:
            has_retry = "retry" in signature.parameters
        try:
            if has_retry:
                conn.close(retry=False)
            else:
                conn.close()
        except Exception as exc:
            logger.debug("Failed to close Snowflake connection: %s", exc)

    def _fetch(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        rows, _ = self._fetch_with_columns(sql, params)
        return rows

    def _connection_for_read(self) -> Any:
        """Connection for a read, with setup failures mapped like serial.

        Both paths use this: ``_connect()`` itself lets non-adapter
        errors escape raw (a failing connection factory, a ``cursor()``
        failing inside session setup), and serial code used to map
        them at the first ``_fetch``. Mapping here keeps the two paths
        identical, with the account host and name redacted. The
        warehouse clock check runs here too, at the first connection
        use after ``set_scan_context``: every mode connects through
        this before any warehouse read or prefetch wave.
        """
        try:
            conn = self._connect()
        except SnowflakeAdapterError:
            raise
        except Exception as exc:
            raise SnowflakeAdapterError(
                f"Failed to open a Snowflake cursor: {' '.join(self._scrub_text(str(exc)).split())}"
            ) from exc
        self._check_warehouse_clock(conn)
        return conn

    def _reset_clock_check(self) -> None:
        """Forget the clock check's outcome: the next connection use checks again.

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
            raise SnowflakeAdapterError(refusal)
        return True

    def _check_warehouse_clock(self, conn: Any) -> None:
        """Refuse when the warehouse clock disagrees, once per scan.

        Time bounds bind the client instant, so a client clock
        running ahead would judge columns older than they are. The
        first connection use reads ``SELECT CURRENT_TIMESTAMP()``
        through the normal read path (so close and interrupt cancel
        it like any read) and checks it against the client bracket.
        Direct calls with no scan context check too: their bounds
        read the client clock as well. The outcome is sticky: later
        reads and tables raise the same refusal without re-querying,
        until ``set_scan_context`` or ``close`` resets it. A clock
        read that fails as a read (cursor, cancel, driver error)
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
            rows, _columns = self._execute_on(
                conn, _WAREHOUSE_CLOCK_SQL, (), epoch=self._read_epoch
            )
            read_finished = datetime.now(UTC)
            server_now = rows[0][0] if rows and rows[0] else None
            if (
                not isinstance(server_now, datetime)
                or server_now.tzinfo is None
                or server_now.utcoffset() is None
            ):
                refusal: str | None = unreadable_clock_refusal(
                    warehouse="Snowflake", statement="SELECT CURRENT_TIMESTAMP()"
                )
            else:
                refusal = clock_skew_refusal(
                    warehouse="Snowflake",
                    server_now=server_now.astimezone(UTC),
                    read_started=read_started,
                    read_finished=read_finished,
                )
            with self._clock_state_lock:
                if self._clock_generation == generation:
                    self._clock_checked = True
                    self._clock_refusal = refusal
        if refusal is not None:
            raise SnowflakeAdapterError(refusal)

    def _fetch_with_columns(
        self, sql: str, params: tuple[Any, ...] = ()
    ) -> tuple[list[tuple[Any, ...]], list[str]]:
        """Rows and column names for one read, prefetched or synchronous.

        A prefetched result is consumed at exactly the point where
        today's code executes the statement, and a worker's exception
        re-raises here, so the existing error mapping applies
        unchanged. A miss executes synchronously as today: a miss
        costs time, never correctness.
        """
        prefetch = self._prefetch
        if prefetch is not None:
            # One atomic take, never contains() then get(): a concurrent
            # consumer could take the entry in between and turn this
            # miss into a KeyError.
            result = prefetch.take((sql, params))
            if not isinstance(result, PrefetchMiss):
                return result
        return self._execute_with_columns(sql, params)

    def _execute_with_columns(
        self, sql: str, params: tuple[Any, ...] = ()
    ) -> tuple[list[tuple[Any, ...]], list[str]]:
        """Execute one read now, on the calling thread (synchronous path)."""
        epoch = self._read_epoch
        return self._execute_on(self._connection_for_read(), sql, params, epoch=epoch)

    def _execute_on(
        self, conn: Any, sql: str, params: tuple[Any, ...] = (), *, epoch: int | None = None
    ) -> tuple[list[tuple[Any, ...]], list[str]]:
        """Execute one read on the given connection: open a cursor, fetch, close it.

        Runs on the calling thread: the main thread for a synchronous
        read, a pool worker for a prefetched one. Workers share the
        connection (the driver's threadsafety is 2: threads may share a
        connection, not cursors) but each opens its own cursor and
        closes it. The connection (and its session setup: login,
        statement timeout, ``USE SECONDARY ROLES NONE``) is captured
        on the main thread at submit time, so workers never connect,
        never race connection setup, and never leak connections.

        ``epoch`` is the read epoch captured at submit time (prefetch)
        or entry time (synchronous). A read that has not registered
        when a cancel round begins — its epoch differs — is refused,
        never executed, so no read starts after close begins.
        ``None`` captures at call time.
        """
        if epoch is None:
            epoch = self._read_epoch
        try:
            cursor = conn.cursor()
        except SnowflakeAdapterError:
            raise
        except Exception as exc:
            raise SnowflakeAdapterError(
                f"Failed to open a Snowflake cursor: {' '.join(self._scrub_text(str(exc)).split())}"
            ) from exc
        # The cancel text is computed before execute, with the
        # connector's own interpolation routine (see
        # _cancel_sql_text): it must be exactly what the connector
        # sends, not the %s template.
        cancel_text = _cancel_sql_text(cursor, conn, sql, params)
        try:
            with self._inflight_lock:
                if epoch != self._read_epoch:
                    raise _ReadCancelledError(
                        "read cancelled: the adapter closed or a new scan started before this read began"
                    )
                self._inflight_cursors[id(cursor)] = (cursor, cancel_text)
            try:
                cursor.execute(sql, params)
            finally:
                # Finished or failed: fetchall only downloads, so a
                # finished query must not be cancelled.
                with self._inflight_lock:
                    self._inflight_cursors.pop(id(cursor), None)
            rows = list(cursor.fetchall())
            columns = [str(d[0]) for d in (cursor.description or []) if d]
            return rows, columns
        except _ReadCancelledError:
            # The epoch refusal keeps its exact text, unmapped; every
            # other error is mapped exactly as today.
            raise
        except Exception as exc:
            raise SnowflakeAdapterError(
                self._driver_error_text(exc, "query", authenticator=self.authenticator)
            ) from exc
        finally:
            try:
                cursor.close()
            except Exception as exc:
                logger.debug("Failed to close Snowflake cursor: %s", exc)

    def _session_identity(self) -> _SessionIdentity:
        """Session account identity, read once per scan.

        The configured SNOWFLAKE_ACCOUNT cannot identify rows: the
        preferred orgname-account_name form starts with the org name,
        and account names repeat across orgs. The session functions
        report the truth; an unreadable answer refuses.
        """
        if self._session_identity_cache is not None:
            return self._session_identity_cache
        self._session_identity_cache = self._fetch_session_identity()
        return self._session_identity_cache

    def _fetch_session_identity(self) -> _SessionIdentity:
        """Session account identity, uncached."""
        rows, _ = self._fetch_with_columns(_SESSION_IDENTITY_SQL)
        if len(rows) != 1 or len(rows[0]) < 3:
            raise SnowflakeAdapterError("session account identity returned no usable row")
        name, locator, org = rows[0][0], rows[0][1], rows[0][2]
        if not isinstance(name, str) or not name.strip():
            raise SnowflakeAdapterError("session account name is missing")
        if not isinstance(locator, str) or not locator.strip():
            raise SnowflakeAdapterError("session account locator is missing")
        return _SessionIdentity(
            account_name=name.strip().upper(),
            account_locator=locator.strip().upper(),
            organization=org.strip().upper() if isinstance(org, str) and org.strip() else None,
        )

    # ------------------------------------------------------------------
    # Usage
    # ------------------------------------------------------------------
    def _access_rows(self, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        try:
            return self._fetch(sql, params)
        except SnowflakeAdapterError as exc:
            raise SnowflakeUsageUnavailableError(str(exc)) from exc

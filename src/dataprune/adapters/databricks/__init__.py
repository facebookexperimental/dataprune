# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Databricks adapter: connection, auth, identifiers and inventory.

Usage counts come from Unity Catalog column lineage (projection reads
only). Recency proves column age from LAST_ALTERED. Lineage reads
Unity Catalog lineage events and same-catalog views. Registered under
the ``databricks`` entry point.
See docs/databricks.md for auth options and env vars.
"""

from __future__ import annotations

import configparser
import os
import threading
import urllib.parse
import warnings
from collections.abc import Callable, Mapping
from dataclasses import replace as dataclass_replace
from typing import Any, TypeVar

from dataprune.adapters._seconds_options import (
    constructor_seconds,
    ensure_seconds,
    optional_constructor_seconds,
    resolve_typed_options,
    resolved_seconds,
)
from dataprune.adapters._session import WarehouseSession
from dataprune.adapters._three_part import offline_option
from dataprune.adapters.databricks._scope import _ScanScope
from dataprune.adapters.databricks.connection import (
    AUTH_MODES,
    OAUTH_SCOPES_ENV,
    DatabricksAdapterError,
    parse_oauth_scopes,
    register_profile_secrets,
    resolve_auth_mode,
    validate_http_path,
)
from dataprune.adapters.databricks.identifiers import (
    parse_table_reference,
    split_segments,
    validate_container_name,
)
from dataprune.adapters.databricks.lineage import LineageMixin
from dataprune.adapters.databricks.recency import RecencyMixin
from dataprune.adapters.databricks.usage import UsageMixin
from dataprune.adapters.options import (
    AdapterOptionsError,
    ConnectionProfile,
    ConnectionReport,
    OptionSpec,
    ReportEntry,
    ResolvedOptions,
)
from dataprune.adapters.protocols import ADAPTER_API_VERSION
from dataprune.core.types import Seconds

__all__ = [
    "DatabricksAdapter",
    "DatabricksAdapterError",
]

_T = TypeVar("_T")

# The oauth_scopes-ignored warning fires once per process: adapter
# construction happens per scan, and repeating it would bury the scan.
_OAUTH_SCOPES_IGNORED_WARNED = False


def _resolved_source(resolved: ResolvedOptions, key: str) -> str | None:
    """The ``(from ...)`` source label for a resolved value, or None when unset."""
    if key not in resolved:
        return None
    origin = resolved.origin(key)
    if origin == "profile" and resolved.profile is not None:
        return f"profile {resolved.profile.name} ({resolved.profile.location})"
    return origin


def _with_source(resolved: ResolvedOptions, key: str, func: Callable[[], _T]) -> _T:
    """``func()``, with the resolved value's source appended to an adapter failure."""
    try:
        return func()
    except DatabricksAdapterError as exc:
        source = _resolved_source(resolved, key)
        raise DatabricksAdapterError(f"{exc} (from {source})") from exc


def _validate_hostname(value: str, *, source: str | None) -> str:
    """A bare workspace hostname; a scheme, path, or whitespace is refused."""
    if "://" in value or "/" in value or any(char.isspace() for char in value):
        suffix = f" (from {source})" if source else ""
        raise DatabricksAdapterError(
            f"Invalid server_hostname={value!r}{suffix}: expected a bare hostname, "
            "without a scheme, path, or whitespace.",
        )
    return value


def _defaults(resolved: ResolvedOptions) -> tuple[str | None, str | None]:
    """Configured catalog/schema defaults, validated as identifier parts."""
    out: list[str | None] = []
    for key in ("catalog", "schema"):
        raw = resolved.get(key)
        if not raw:
            out.append(None)
            continue
        try:
            out.append(validate_container_name(raw, key))
        except ValueError as exc:
            raise DatabricksAdapterError(f"{exc} (from {_resolved_source(resolved, key)})") from exc
    return (out[0], out[1])


def _oauth_scopes(resolved: ResolvedOptions) -> tuple[str, ...] | None:
    """Configured M2M OAuth scopes, else None for the least-privilege default.

    Only oauth-m2m uses the value. The error names the key for a flag
    value and the env var for an environment value.
    """
    raw = resolved.get("oauth_scopes")
    if raw is None:
        return None
    subject = (
        resolved.origin("oauth_scopes")
        if resolved.source("oauth_scopes") == "env"
        else "oauth_scopes"
    )
    return parse_oauth_scopes(raw, source=subject or "oauth_scopes")


def _age_proof(resolved: ResolvedOptions) -> bool:
    """Whether the LAST_ALTERED age proof runs: `on` (default) or `off`.

    Off proves nothing: every column reads "age proof disabled". Blank
    means unset, so it falls through to the default.
    """
    raw = resolved.get("age_proof")
    if raw is None:
        return True
    if raw not in ("on", "off"):
        raise DatabricksAdapterError(
            f"Invalid age_proof={raw!r} (from {_resolved_source(resolved, 'age_proof')}): "
            "expected 'on' or 'off'.",
        )
    return raw == "on"


def _offline_option(options: Mapping[str, str | None] | None, key: str, env: str) -> str | None:
    """Offline option ``key``: a non-empty value wins as given.

    A present key with a non-empty value wins; an explicitly empty
    value (``database=``) falls back to the environment, as does a
    missing key; a present ``None`` value means "no value, no fallback".
    ``options=None`` behaves like ``{}``.
    """
    return offline_option(options, key, env)


def _canonical_parts(
    ref: str, catalog_default: str | None, schema_default: str | None
) -> tuple[str, str, str] | None:
    """Lowercased ``(catalog, schema, table)`` parts, or None if unparseable."""
    try:
        return parse_table_reference(ref, catalog_default, schema_default)
    except ValueError:
        return None


def _tag_matches_table(
    stored_table: str,
    stored_column: str,
    table: str,
    column: str,
    catalog_default: str | None = None,
    schema_default: str | None = None,
) -> bool:
    """Whether a stored (table, column) pair names this table and column.

    Table parts compare lowercased; the column compares casefolded.
    Partial spellings resolve against the explicit catalog/schema defaults
    when both are present, else against the scanned table's own parts.
    Anything unparseable, or a table that is not this one, never matches.
    """
    if not isinstance(table, str) or not isinstance(column, str):
        return False
    if stored_column.casefold() != column.casefold():
        return False
    scan_parts = _canonical_parts(table, catalog_default, schema_default)
    if scan_parts is None:
        return False
    if catalog_default is not None and schema_default is not None:
        defaults = (catalog_default, schema_default)
    else:
        defaults = (scan_parts[0], scan_parts[1])
    stored_parts = _canonical_parts(stored_table, defaults[0], defaults[1])
    if stored_parts is None:
        return False
    return stored_parts == scan_parts


def _tag_removal_match(
    stored_table: str,
    stored_column: str,
    table: str,
    column: str,
    catalog_default: str | None = None,
    schema_default: str | None = None,
) -> bool:
    """Whether remove may lift a stored pair: exact or canonically owned.

    Reads tolerate bare spellings, but removal is destructive: a bare
    spelling in the store may belong to another adapter, so only
    an exact spelling — or a fully-qualified spelling resolving to this
    table — lifts.
    """
    if stored_table == table and stored_column == column:
        return True
    try:
        segments = split_segments(stored_table)
    except ValueError:
        return False
    if len(segments) != 3:
        return False
    return _tag_matches_table(
        stored_table, stored_column, table, column, catalog_default, schema_default
    )


def _timeouts(resolved: ResolvedOptions) -> tuple[int, int]:
    """Statement timeout, and the SDK lookup budget in seconds."""
    statement = resolved_seconds(resolved, "statement_timeout")
    connect = resolved_seconds(resolved, "connect_timeout")
    return (
        300 if statement is None else statement,
        60 if connect is None else connect,
    )


def _display_path(path: str) -> str:
    """``path`` with the home directory shown as ``~``."""
    home = os.path.expanduser("~")
    if home and (path == home or path.startswith(home + os.sep)):
        return "~" + path[len(home) :]
    return path


def _profile_hostname(raw: str, *, profile_name: str, location: str) -> str:
    """The hostname of a profile's ``host`` value (scheme, path, query dropped).

    A malformed value names the profile and location only: the raw
    host is the workspace identifier, masked everywhere else.
    """
    candidate = raw.strip()
    if "://" not in candidate:
        candidate = "//" + candidate
    try:
        host = urllib.parse.urlparse(candidate).hostname
    except ValueError as exc:
        raise DatabricksAdapterError(
            f"Connection profile {profile_name!r} in {location} has no hostname.",
        ) from exc
    if not host:
        raise DatabricksAdapterError(
            f"Connection profile {profile_name!r} in {location} has no hostname.",
        )
    return host


def _parse_error_message(location: str, exc: configparser.Error) -> str:
    """A parse failure naming the file and the line number or section only (never a line)."""
    base = f"Could not parse Databricks connection profiles from {location}"
    if isinstance(exc, configparser.MissingSectionHeaderError):
        return f"{base}: content before the first section header at line {exc.lineno}."
    if isinstance(exc, configparser.DuplicateSectionError):
        return f"{base}: duplicate section [{exc.section}]."
    if isinstance(exc, configparser.DuplicateOptionError):
        return f"{base}: duplicate option {exc.option!r} in section [{exc.section}]."
    if isinstance(exc, configparser.ParsingError):
        lines = sorted({lineno for lineno, _ in exc.errors})
        return f"{base}: invalid content at line(s) {', '.join(map(str, lines))}."
    return f"{base}: {type(exc).__name__}."


class DatabricksAdapter(UsageMixin, RecencyMixin, LineageMixin):
    """Read a Databricks table as a DataPrune adapter."""

    adapter_api_version = ADAPTER_API_VERSION

    # Usage supports any window the config accepts (1..30): the
    # usage queries parameterize the day count.
    supported_usage_windows = frozenset(range(1, 31))

    # Column kinds follow a known type/format mapping, so an
    # all-unknown result means "no known storage kind", never
    # "kinds don't apply".
    declared_capabilities: dict[str, bool] = {
        "cleanup_list": False,
        "owner": False,
        "column_kind": True,
    }

    usage_latency_note = (
        "Databricks usage from Unity Catalog column lineage, complete up to "
        "~1 h ago; filter-only and join-key reads are not recorded, so "
        "low-usage columns go to REVIEW"
    )

    @classmethod
    def scan_warning_key(cls, warning: str) -> str | None:
        """Result-warnings key for usage-gate and column-kind warnings.

        The usage check runs first: a joined per-table string
        carrying both warnings files under the usage key. A kind
        warning standing alone files under the column-kind key.
        """
        if "Databricks usage is UNKNOWN for " in warning:
            return "databricks_usage_quality"
        if warning.startswith("column kind unknown: "):
            return "databricks_column_kind"
        return None

    # Adapter-declared hooks (see docs/adapter-protocol.md): core looks these
    # up through the registry instead of branching on the adapter name.
    display_name = "Databricks"
    emit_dialect = "databricks"
    lineage_guard_default = (True, "Unity Catalog lineage decides REVIEW routing")

    @classmethod
    def emit_header_notes(cls, record: Any) -> list[str]:
        """Usage caveat, DROP COLUMN prerequisite, and data-removal notes."""
        return [
            "Databricks usage backing this recommendation comes from Unity Catalog "
            "column lineage: lineage records projection reads only, so filter-only "
            "and join-key reads are not recorded, and low-usage columns went to REVIEW.",
            "DROP COLUMN needs delta.columnMapping.mode = 'name' on the table.",
            "DROP COLUMN removes the column from the schema; the data remains until "
            "REORG TABLE ... APPLY (PURGE) and VACUUM, and time travel can still read it.",
        ]

    @classmethod
    def canonical_table_offline(cls, table: str, options: Mapping[str, str] | None = None) -> str:
        """Canonical stored-name FQN for offline commands; no connection.

        Catalog/schema defaults come from ``options`` first, then the
        environment. Scans prefer the instance's ``canonical_table``.
        """
        catalog = _offline_option(options, "database", "DATABRICKS_CATALOG")
        schema = _offline_option(options, "schema", "DATABRICKS_SCHEMA")
        return ".".join(parse_table_reference(table, catalog, schema))

    @classmethod
    def keep_alive_tag_matcher(
        cls,
        options: Mapping[str, str | None] | None = None,
        for_removal: bool = False,
    ):
        """Spelling-tolerant tag matcher, or None for exact key matching.

        ``options=None`` returns the bare matcher: partial keys resolve
        against the scanned table's own parts. A dict resolves missing keys
        from the environment (``DATABRICKS_CATALOG``/``DATABRICKS_SCHEMA``);
        with both defaults present, partial keys resolve against them. For
        removal, only exact or fully-qualified owned keys match, so a bare
        key that may belong to another adapter survives.
        """
        func = _tag_removal_match if for_removal else _tag_matches_table
        if options is None:
            return func
        catalog = _offline_option(options, "database", "DATABRICKS_CATALOG")
        schema = _offline_option(options, "schema", "DATABRICKS_SCHEMA")
        if catalog is None or schema is None:
            return func

        def match(stored_table: str, stored_column: str, table: str, column: str) -> bool:
            return func(stored_table, stored_column, table, column, catalog, schema)

        return match

    @classmethod
    def quoted_identifier_refusal(cls, table: str) -> str | None:
        """Why backtick syntax refuses a spelling, or None when it parses."""
        try:
            split_segments(table)
        except ValueError as exc:
            return str(exc)
        return None

    @classmethod
    def offline_context_evident(cls) -> bool:
        """True when Databricks connection/default context is in the env."""
        return any(
            os.environ.get(var, "").strip()
            for var in (
                "DATABRICKS_SERVER_HOSTNAME",
                "DATABRICKS_HTTP_PATH",
                "DATABRICKS_CATALOG",
                "DATABRICKS_SCHEMA",
            )
        )

    driver_spec = "databricks.sql"
    driver_extra = "dataprune[databricks]"

    @classmethod
    def driver_available(cls) -> bool:
        """True when the connector and the SDK both import-resolve."""
        try:
            import importlib.util

            return all(
                importlib.util.find_spec(spec) is not None
                for spec in (cls.driver_spec, "databricks.sdk")
            )
        except (ImportError, ValueError):
            # ValueError: a loaded stub without __spec__ reads as missing.
            return False

    # Every option the adapter reads (see docs/adapter-protocol.md): the
    # flag/config key, the env vars, the profile key, and where the
    # option may be set. Secrets and credential-steering keys are
    # never flags or config.
    # show_value: config show prints only the profile name, the auth
    # method, the closed-vocabulary OAuth scopes, the behavior toggle,
    # and plain timeout numbers. The host, the warehouse path, the
    # credential holder, and every catalog/schema name mask: they
    # identify the workspace or carry its internal naming.
    option_specs = (
        OptionSpec(key="connection", env=("DATABRICKS_CONFIG_PROFILE",), show_value=True),
        OptionSpec(
            key="server_hostname",
            env=("DATABRICKS_SERVER_HOSTNAME",),
            profile_key="host",
            config=False,
            show_value=False,
            source_identity=True,
            source_identity_lowercase=True,
        ),
        OptionSpec(
            key="http_path",
            env=("DATABRICKS_HTTP_PATH",),
            profile_key="warehouse_id",
            show_value=False,
            source_identity=True,
        ),
        OptionSpec(
            key="auth",
            env=("DATABRICKS_AUTH_TYPE",),
            profile_key="auth_type",
            display_value=True,
            show_value=True,
        ),
        OptionSpec(
            key="token",
            env=("DATABRICKS_TOKEN",),
            profile_key="token",
            secret=True,
            flag=False,
            config=False,
            show_value=False,
        ),
        OptionSpec(
            key="client_id",
            env=("DATABRICKS_CLIENT_ID",),
            profile_key="client_id",
            secret=True,
            flag=False,
            config=False,
            show_value=False,
        ),
        OptionSpec(
            key="client_secret",
            env=("DATABRICKS_CLIENT_SECRET",),
            profile_key="client_secret",
            secret=True,
            flag=False,
            config=False,
            show_value=False,
        ),
        OptionSpec(key="oauth_scopes", env=(OAUTH_SCOPES_ENV,), show_value=True),
        OptionSpec(
            key="catalog", env=("DATABRICKS_CATALOG",), offline_key="database", show_value=False
        ),
        OptionSpec(
            key="schema", env=("DATABRICKS_SCHEMA",), offline_key="schema", show_value=False
        ),
        OptionSpec(key="statement_timeout", env=("DATABRICKS_STATEMENT_TIMEOUT",), show_value=True),
        OptionSpec(key="connect_timeout", env=("DATABRICKS_CONNECT_TIMEOUT",), show_value=True),
        OptionSpec(key="age_proof", show_value=True),
    )

    # Private bounded-seconds declaration, read by internal resolution
    # and by the constructor.
    _seconds_options = {
        "statement_timeout": Seconds(0, 172800),
        "connect_timeout": Seconds(1, 600),
    }

    @classmethod
    def read_connection_profile(cls, name: str) -> ConnectionProfile:
        """One named entry from ``.databrickscfg``, with the SDK's file rules.

        The file is ``DATABRICKS_CONFIG_FILE``, else ``~/.databrickscfg``.
        ``[DEFAULT]`` is a plain section, never merged into a named
        profile, and the file's defaults are never used: a profile is
        read only when named. ``__settings__`` is reserved. Keys map as:
        ``host`` to the hostname only, ``warehouse_id`` to the HTTP
        path, ``auth_type`` to ``auth``, credentials as they are;
        the rest is ignored. The SDK is never asked to read the file:
        its constructor merges env vars, authenticates, and sends a request.
        """
        if name == "__settings__":
            raise DatabricksAdapterError(
                "Connection profile '__settings__' is reserved and cannot be used as a profile."
            )
        config_file = os.environ.get("DATABRICKS_CONFIG_FILE", "").strip()
        if config_file:
            path = config_file
            location = _display_path(path)
        else:
            path = os.path.expanduser("~/.databrickscfg")
            location = "~/.databrickscfg"
        parser = configparser.ConfigParser(
            default_section="__dataprune_no_defaults__", interpolation=None
        )
        try:
            with open(path, encoding="utf-8") as handle:
                parser.read_file(handle, source=path)
        except FileNotFoundError:
            pass  # No file: no profiles.
        except UnicodeDecodeError:
            # The decode error holds the file bytes, which can
            # hold a token: name the file only, never chain it.
            raise DatabricksAdapterError(
                f"Could not read Databricks connection profiles from {location}: "
                "file is not valid UTF-8"
            ) from None
        except OSError as exc:
            raise DatabricksAdapterError(
                f"Could not read Databricks connection profiles from {location}: {exc}"
            ) from exc
        except configparser.Error as exc:
            # The chained parse error echoes the bad line, which can
            # hold a token: never chain it. The message names the file
            # and the line numbers only.
            raise DatabricksAdapterError(_parse_error_message(location, exc)) from None
        if name not in parser.sections():
            raise DatabricksAdapterError(
                f"No Databricks connection profile {name!r} in {location}; "
                f"profiles: {parser.sections()}",
            )
        values: dict[str, str] = {}
        for key, raw in parser.items(name):
            if not raw.strip():
                continue
            if key == "host":
                values["server_hostname"] = _profile_hostname(
                    raw, profile_name=name, location=location
                )
            elif key == "warehouse_id":
                values["http_path"] = f"/sql/1.0/warehouses/{raw.strip()}"
            elif key == "auth_type":
                values["auth"] = raw.strip()
            elif key in ("token", "client_id", "client_secret"):
                values[key] = raw
        return ConnectionProfile(name, location, values)

    @classmethod
    def from_options(
        cls, options: Mapping[str, str] | ResolvedOptions, table_name: str = ""
    ) -> DatabricksAdapter:
        """Build from resolved options, or resolve a plain flag mapping first."""
        try:
            if isinstance(options, ResolvedOptions):
                resolved = ensure_seconds(options, cls.option_specs, cls._seconds_options)
            else:
                resolved = resolve_typed_options(
                    cls.option_specs,
                    adapter="Databricks",
                    seconds_options=cls._seconds_options,
                    flags=options,
                    config={},
                    environ=os.environ,
                    read_profile=cls.read_connection_profile,
                    # Direct construction carries no config block, so
                    # messages list only the flag, env, and profile ways.
                    config_label=None,
                )
        except AdapterOptionsError as exc:
            raise DatabricksAdapterError(str(exc)) from exc
        try:
            resolved.require(["server_hostname", "http_path"], adapter="Databricks")
        except AdapterOptionsError as exc:
            raise DatabricksAdapterError(str(exc)) from exc
        hostname = _validate_hostname(
            resolved["server_hostname"],
            source=_resolved_source(resolved, "server_hostname"),
        )
        http_path = _with_source(
            resolved, "http_path", lambda: validate_http_path(resolved["http_path"])
        )
        catalog, schema = _defaults(resolved)
        statement_timeout, connect_timeout = _timeouts(resolved)
        return cls(
            table_name=table_name,
            server_hostname=hostname,
            http_path=http_path,
            auth_mode=resolve_auth_mode(
                resolved.get("auth"),
                source=_resolved_source(resolved, "auth"),
                token=resolved.get("token"),
                token_source=_resolved_source(resolved, "token"),
                client_id=resolved.get("client_id"),
                client_id_source=_resolved_source(resolved, "client_id"),
                client_secret=resolved.get("client_secret"),
                client_secret_source=_resolved_source(resolved, "client_secret"),
                resolved=resolved,
            ),
            oauth_scopes=_oauth_scopes(resolved),
            catalog=catalog,
            schema=schema,
            statement_timeout=statement_timeout,
            connect_timeout=connect_timeout,
            age_proof=_age_proof(resolved),
            resolved=resolved,
        )

    @classmethod
    def from_cli(cls, table_name: str = "") -> DatabricksAdapter:
        """Build the adapter from environment variables."""
        return cls.from_options({}, table_name=table_name)

    def describe_connection(self) -> ConnectionReport | None:
        """The connection report: the options this auth mode used, in spec order.

        Nothing without resolved options. The auth mode shows as
        inferred when it was not set; the credentials another mode
        would use are dropped, since the adapter never used them.
        """
        if self._resolved is None:
            return None
        extra: list[ReportEntry] = []
        if "auth" not in self._resolved:
            extra.append(ReportEntry("auth", "inferred", self.auth_mode))
        report = self._resolved.report(display_name="Databricks", extra=extra)
        ignored = {"token", "client_id", "client_secret", "oauth_scopes"}
        if self.auth_mode == "pat":
            ignored.discard("token")
        if self.auth_mode == "oauth-m2m":
            ignored.discard("client_id")
            ignored.discard("client_secret")
            ignored.discard("oauth_scopes")
        return dataclass_replace(
            report,
            entries=tuple(entry for entry in report.entries if entry.key not in ignored),
        )

    def __init__(
        self,
        table_name: str = "",
        connection: Any | None = None,
        connection_factory: Callable[[], Any] | None = None,
        server_hostname: str | None = None,
        http_path: str | None = None,
        auth_mode: str = "pat",
        oauth_scopes: tuple[str, ...] | None = None,
        catalog: str | None = None,
        schema: str | None = None,
        statement_timeout: int | None = 300,
        connect_timeout: int = 60,
        age_proof: bool = True,
        resolved: ResolvedOptions | None = None,
    ) -> None:
        if auth_mode not in AUTH_MODES:
            raise DatabricksAdapterError(
                f"Invalid auth mode {auth_mode!r}: expected one of " + ", ".join(AUTH_MODES) + ".",
            )
        global _OAUTH_SCOPES_IGNORED_WARNED
        if oauth_scopes and auth_mode != "oauth-m2m" and not _OAUTH_SCOPES_IGNORED_WARNED:
            _OAUTH_SCOPES_IGNORED_WARNED = True
            warnings.warn(
                f"oauth_scopes only applies to auth='oauth-m2m'; ignoring it for auth={auth_mode!r}.",
                UserWarning,
                stacklevel=2,
            )
        if http_path is not None:
            validate_http_path(http_path)
        try:
            statement_timeout = optional_constructor_seconds(
                self._seconds_options, "statement_timeout", statement_timeout
            )
            connect_timeout = constructor_seconds(
                self._seconds_options, "connect_timeout", connect_timeout
            )
        except AdapterOptionsError as exc:
            raise DatabricksAdapterError(str(exc)) from exc
        self.table_name = table_name
        self._session = WarehouseSession(
            injected=connection,
            error_type=DatabricksAdapterError,
            closer=self._close_connection,
            name="databricks",
        )
        self._connection_factory = connection_factory
        self.server_hostname = server_hostname
        self.http_path = http_path
        self.auth_mode = auth_mode
        # The resolved options are the only place secrets live on the
        # adapter: their repr is masked, and the connect path reads the
        # credentials from them. Direct construction has none.
        self._resolved = resolved
        if resolved is not None:
            register_profile_secrets(resolved)
        self.oauth_scopes = oauth_scopes
        self.catalog = catalog
        self.schema = schema
        self.statement_timeout = statement_timeout
        self.connect_timeout = connect_timeout
        self.age_proof = age_proof
        self._scope = _ScanScope()
        # Outside the scope: scan output, read after the scan and
        # never reset, and connection state, set once per connection
        # (a reused injected connection is never set up again, so
        # clearing it per scan would make the report lie).
        self._schema_warnings: dict[str, list[str]] = {}
        self._identity: tuple[str, str, str] | None = None
        # The scan's instant once a context is handed; time bounds
        # bind it, and the warehouse clock is checked against it.
        # None in direct use, where the live clock applies.
        self._scan_now = None
        self._clock_lock = threading.Lock()
        self._clock_state_lock = threading.Lock()
        self._clock_generation = 0
        self._clock_checked = False
        self._clock_refusal = None

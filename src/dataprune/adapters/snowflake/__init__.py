# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Snowflake adapter — schema from INFORMATION_SCHEMA, usage from ACCESS_HISTORY.

Usage source: ``SNOWFLAKE.ACCOUNT_USAGE.ACCESS_HISTORY`` (``BASE_OBJECTS_ACCESSED``).
Base objects are the right source for pruning a base table: a column read
through a view still counts as a use of the underlying base-table column,
which ``DIRECT_OBJECTS_ACCESSED`` would miss. ``QUERY_HISTORY`` is not
used: it carries query text, not per-column access, and parsing SQL text
would misattribute columns across views, CTEs, and aliases.

Latency, handled honestly: account-usage views are populated asynchronously
(Snowflake documents a lag, commonly up to about 3 hours). Rows for queries
run minutes ago are typically absent, which is indistinguishable from
"never queried". The adapter therefore never synthesizes zero usage:

- No ``ACCESS_HISTORY`` row for this table in the window -> ``get_column_usage``
  returns ``[]`` and the pipeline treats every column as UNKNOWN (fail closed).
- At least one row for this table in the window proves the view covers this
  table, so schema columns with no row get an explicit ``query_count`` of 0.

Age: Snowflake records no per-column creation time, and a table's
``LAST_ALTERED`` moves on data changes too (verified live: an INSERT moved
it), so table timestamps cannot prove a column's age. ``created_date`` is
therefore always unknown. Recency is proven two ways by
``get_recency_checkpoint_columns``: columns observed in ``ACCESS_HISTORY``
at least ``min_age_days`` ago, or columns of a table created that long ago
with no touching DDL (ADD/RENAME/REPLACE, recreate, swap) in
``OBJECT_MODIFIED_BY_DDL`` since. Anything else stays unproven and is kept
with a truthful "age unknown" reason.

Outage behaviour: any Snowflake query failure raises
``SnowflakeAdapterError`` instead of returning empty data. Empty data would
read as "no usage" / "no columns" downstream; an exception fails the scan
with no recommendations.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from dataprune.adapters._seconds_options import (
    ensure_seconds,
    optional_constructor_seconds,
    resolve_typed_options,
    resolved_seconds,
)
from dataprune.adapters._session import WarehouseSession
from dataprune.adapters._three_part import offline_option
from dataprune.adapters.options import AdapterOptionsError, OptionSpec, ResolvedOptions
from dataprune.adapters.prefetch import PrefetchQueue, SingleFlight
from dataprune.adapters.protocols import (
    ADAPTER_API_VERSION,
    Known,
    ScanContext,
    SourceValue,
)
from dataprune.adapters.snowflake.connection import (
    _MISSING_DRIVER_MESSAGE,
    _authenticator_value,
    _browser_timeout_value,
    _max_concurrency_value,
    _oauth_redirect_uri_value,
    _resolved_source,
    _SessionIdentity,
    _warn_ignored_option,
)
from dataprune.adapters.snowflake.ddl import (
    _CREATE_NOOP_CREATION_MODES,
    _ContainerIndex,
)
from dataprune.adapters.snowflake.errors import (
    SnowflakeAdapterError,
    SnowflakeUsageUnavailableError,
)
from dataprune.adapters.snowflake.identifiers import (
    _canonical_fqn,
    _split_identifier_parts,
    _split_table,
    canonical_table_name,
    tag_key_matches_table,
    tag_key_removal_match,
)
from dataprune.adapters.snowflake.recency import (
    RecencyMixin,
    _SentinelResult,
)
from dataprune.adapters.snowflake.schema import (
    _UNREADABLE_DYNAMIC_WARNING,
    _TableMeta,
)
from dataprune.adapters.snowflake.statements import (
    _columns_query,
    _container_rows_query,
    _flatten_filters,
    _Query,
    _usage_aggregate_query,
    _usage_probe_query,
    _usage_sentinel_query,
)
from dataprune.adapters.snowflake.usage import (
    _USAGE_SOURCE_FILTER,
    _USAGE_WINDOW_FILTER,
    UsageMixin,
)
from dataprune.core.types import Seconds

__all__ = [
    "SnowflakeAdapter",
    "SnowflakeAdapterError",
    "SnowflakeUsageUnavailableError",
]

logger = logging.getLogger(__name__)
assert all(mode == mode.strip().upper() for mode in _CREATE_NOOP_CREATION_MODES), (
    "_CREATE_NOOP_CREATION_MODES entries must be stripped and uppercase: the record's value is upper-cased before comparison"
)


class SnowflakeAdapter(UsageMixin, RecencyMixin):
    """Read a Snowflake table as a DataPrune adapter.

    Args:
        table_name: Default table, used when the caller omits one.
        connection: An open Snowflake DBAPI connection. Owned by the caller;
            the adapter never closes it.
        connection_factory: Callable returning a DBAPI connection, used when
            ``connection`` is not given. Preferred injection point for tests.
        account/user/password/warehouse/database/schema/role: Connection
            parameters used only when neither ``connection`` nor
            ``connection_factory`` is given (see :meth:`from_cli`).
        authenticator: ``password`` (default), ``externalbrowser``, or
            ``oauth_authorization_code``; the browser modes sign in
            through the browser instead of a password. ``oauth_redirect_uri``
            applies to the OAuth code flow only (unset means the
            connector default); ``external_browser_timeout`` bounds the
            OAuth callback wait. The OAuth flow always uses the
            connector's built-in local-application client.
    """

    adapter_api_version = ADAPTER_API_VERSION

    # Usage supports any window the config accepts (1..30): the
    # ACCESS_HISTORY query parameterizes the lookback.
    supported_usage_windows = frozenset(range(1, 31))

    # Snowflake has no cleanup-list or owner source, so those guards read
    # NOT APPLICABLE instead of a fake pass. Lineage below is implemented.
    # Column kinds are reported for every column, so an all-unknown
    # result is a source failure, never "kinds don't apply".
    declared_capabilities: dict[str, bool] = {
        "cleanup_list": False,
        "owner": False,
        "column_kind": True,
    }

    # Usage-evidence caveat: the CLI prints it in the scan header and
    # records it on the result so reports carry it too.
    usage_latency_note = "Snowflake usage complete up to ~3h ago; Access History retains 365 days"

    # Adapter-declared hooks (see docs/adapter-protocol.md): core looks these
    # up through the registry instead of branching on the adapter name.
    # ``emit_dialect`` is the sqlglot dialect for emitted DDL.
    display_name = "Snowflake"
    emit_dialect = "snowflake"

    @classmethod
    def scan_warning_key(cls, warning: str) -> str:
        """Result-warnings key for a schema warning.

        The unreadable-IS_DYNAMIC warning (exact match only: a
        joined per-table string keeps the usage key) files under
        the column-kind key; every other schema warning is a
        usage-quality warning.
        """
        if warning == _UNREADABLE_DYNAMIC_WARNING:
            return "snowflake_column_kind"
        return "snowflake_usage_quality"

    @classmethod
    def offline_context_evident(cls) -> bool:
        """True when Snowflake connection/default context is in the env."""
        return any(
            os.environ.get(var, "").strip()
            for var in (
                "SNOWFLAKE_ACCOUNT",
                "SNOWFLAKE_USER",
                "SNOWFLAKE_PASSWORD",
                "SNOWFLAKE_DATABASE",
                "SNOWFLAKE_SCHEMA",
                "SNOWFLAKE_AUTHENTICATOR",
            )
        )

    @classmethod
    def _option_or_env(
        cls, options: Mapping[str, str | None] | None, key: str, env_var: str
    ) -> str | None:
        """Offline option ``key``: a non-empty value wins as given.

        A present key with a non-empty value wins; an explicitly empty
        value (``database=``) falls back to the environment, as does a
        missing key; a present ``None`` value (already-resolved defaults
        passed by the caller) means "no value, no fallback".
        ``options=None`` behaves like ``{}``. The ``None`` options
        argument to keep_alive_tag_matcher separately means "no
        defaults at all" (bare matcher).
        """
        return offline_option(options, key, env_var)

    @classmethod
    def canonical_table_offline(cls, table: str, options: Mapping[str, str] | None = None) -> str:
        """Canonical stored-name FQN for offline commands; no connection.

        Database/schema defaults come from ``options`` first, then the
        environment. Scans prefer the instance's ``canonical_table``.
        """
        return canonical_table_name(
            table,
            cls._option_or_env(options, "database", "SNOWFLAKE_DATABASE"),
            cls._option_or_env(options, "schema", "SNOWFLAKE_SCHEMA"),
        )

    @classmethod
    def keep_alive_tag_matcher(
        cls, options: Mapping[str, str | None] | None = None, for_removal: bool = False
    ):
        """Spelling-tolerant tag matcher, or None for exact key matching.

        ``options=None`` returns the bare matcher: partial keys resolve
        against the scanned table's own parts. A dict resolves missing keys
        from the environment (``SNOWFLAKE_DATABASE``/``SNOWFLAKE_SCHEMA``);
        with both defaults present, partial keys resolve against them. For
        removal, only exact or fully-qualified owned keys match, so a bare
        key that may belong to another adapter survives.
        """
        func = tag_key_removal_match if for_removal else tag_key_matches_table
        if options is None:
            return func
        database = cls._option_or_env(options, "database", "SNOWFLAKE_DATABASE")
        schema = cls._option_or_env(options, "schema", "SNOWFLAKE_SCHEMA")
        if database is None or schema is None:
            return func

        def match(stored_table: str, stored_column: str, table: str, column: str) -> bool:
            return func(stored_table, stored_column, table, column, database, schema)

        return match

    @classmethod
    def quoted_identifier_refusal(cls, table: str) -> str | None:
        """Why double-quote syntax refuses a spelling, or None when it parses."""
        try:
            _split_identifier_parts(table)
        except SnowflakeAdapterError as exc:
            return str(exc)
        return None

    @classmethod
    def emit_header_notes(cls, record: Any) -> list[str]:
        """Usage-latency caveat heading emitted DDL for a Snowflake record."""
        return [
            "Snowflake usage backing this recommendation is complete up to ~3h ago; "
            "Access History retains 365 days."
        ]

    # Optional-driver declaration for list-adapters: without the driver
    # the row names the extra instead of pretending the adapter works.
    driver_spec = "snowflake.connector"
    driver_extra = "dataprune[snowflake]"

    @classmethod
    def driver_available(cls) -> bool:
        """True when the Snowflake driver import resolves (no import)."""
        try:
            import importlib.util

            return importlib.util.find_spec(cls.driver_spec) is not None
        except (ImportError, ValueError):
            # ValueError: a loaded stub without __spec__ reads as missing.
            return False

    # Every option the adapter reads (see docs/adapter-protocol.md): the
    # flag/config key, the env vars, the profile key, and where the
    # option may be set. Secrets and credential-steering keys are
    # never flags or config.
    # show_value: config show prints only the profile name, the auth
    # method, and plain behavior numbers. Every name (account, user,
    # role, warehouse, database, schema) and every URL masks: names
    # carry internal naming, and config show output is pasted into
    # issues.
    option_specs = (
        OptionSpec(key="connection", env=("SNOWFLAKE_DEFAULT_CONNECTION_NAME",), show_value=True),
        OptionSpec(
            key="account",
            env=("SNOWFLAKE_ACCOUNT",),
            profile_key="account",
            config=False,
            show_value=False,
            source_identity=True,
            source_identity_lowercase=True,
        ),
        OptionSpec(key="user", env=("SNOWFLAKE_USER",), profile_key="user", show_value=False),
        OptionSpec(
            key="password",
            env=("SNOWFLAKE_PASSWORD",),
            profile_key="password",
            secret=True,
            flag=False,
            config=False,
            show_value=False,
        ),
        OptionSpec(
            key="authenticator",
            env=("SNOWFLAKE_AUTHENTICATOR",),
            profile_key="authenticator",
            display_value=True,
            show_value=True,
        ),
        OptionSpec(
            key="oauth_redirect_uri",
            env=("SNOWFLAKE_OAUTH_REDIRECT_URI",),
            profile_key="oauth_redirect_uri",
            show_value=False,
        ),
        OptionSpec(
            key="external_browser_timeout",
            env=("SNOWFLAKE_EXTERNAL_BROWSER_TIMEOUT",),
            profile_key="external_browser_timeout",
            show_value=True,
        ),
        OptionSpec(
            key="warehouse",
            env=("SNOWFLAKE_WAREHOUSE",),
            profile_key="warehouse",
            show_value=False,
        ),
        OptionSpec(key="role", env=("SNOWFLAKE_ROLE",), profile_key="role", show_value=False),
        OptionSpec(
            key="database",
            env=("SNOWFLAKE_DATABASE",),
            profile_key="database",
            offline_key="database",
            show_value=False,
        ),
        OptionSpec(
            key="schema",
            env=("SNOWFLAKE_SCHEMA",),
            profile_key="schema",
            offline_key="schema",
            show_value=False,
        ),
        OptionSpec(
            key="login_timeout",
            env=("SNOWFLAKE_LOGIN_TIMEOUT",),
            profile_key="login_timeout",
            show_value=True,
        ),
        OptionSpec(
            key="network_timeout",
            env=("SNOWFLAKE_NETWORK_TIMEOUT",),
            profile_key="network_timeout",
            show_value=True,
        ),
        OptionSpec(key="statement_timeout", env=("SNOWFLAKE_STATEMENT_TIMEOUT",), show_value=True),
        OptionSpec(key="max_concurrency", env=("SNOWFLAKE_MAX_CONCURRENCY",), show_value=True),
    )

    # Private bounded-seconds declaration, read by internal resolution
    # and by the constructor. The connector documents no upper limit
    # for its login or network retry budget, so one day keeps a typo
    # from becoming an effectively unbounded wait.
    _seconds_options = {
        "login_timeout": Seconds(1, 86400),
        "network_timeout": Seconds(1, 86400),
        "statement_timeout": Seconds(0, 604800),
    }

    # Profile keys in a connections entry that map to options. The rest
    # (statement_timeout, max_concurrency) are not connector parameters,
    # so they are never read from profiles.
    _PROFILE_KEYS = (
        "account",
        "user",
        "password",
        "authenticator",
        "oauth_redirect_uri",
        "external_browser_timeout",
        "warehouse",
        "role",
        "database",
        "schema",
        "login_timeout",
        "network_timeout",
    )

    @classmethod
    def from_options(
        cls, options: Mapping[str, str] | ResolvedOptions, table_name: str = ""
    ) -> SnowflakeAdapter:
        """Build from resolved options, or resolve a plain flag mapping first.

        A plain mapping resolves with flags=options and no config layer.
        """
        resolved = cls._resolve_options(options)
        account = resolved.get("account")
        user = resolved.get("user")
        password = resolved.get("password")
        authenticator = _authenticator_value(
            resolved.get("authenticator"), source=_resolved_source(resolved, "authenticator")
        )
        # The authenticator decides which options apply. OAuth options
        # are strict only in the mode that uses them; outside it, the
        # helpers below warn once and ignore a set value without
        # refusing the scan on a value the connector never receives.
        if authenticator == "oauth_authorization_code":
            oauth_redirect_uri = _oauth_redirect_uri_value(
                resolved.get("oauth_redirect_uri"),
                source=_resolved_source(resolved, "oauth_redirect_uri"),
            )
            external_browser_timeout = _browser_timeout_value(
                resolved.get("external_browser_timeout"),
                source=_resolved_source(resolved, "external_browser_timeout"),
            )
        else:
            oauth_redirect_uri = resolved.get("oauth_redirect_uri")
            external_browser_timeout = None
        _require_credentials(resolved, authenticator)
        oauth_redirect_uri = _drop_ignored_redirect_uri(resolved, authenticator, oauth_redirect_uri)
        _warn_ignored_password(resolved, authenticator, password)
        if authenticator != "oauth_authorization_code":
            external_browser_timeout = _ignored_browser_timeout(resolved, authenticator)
        if not cls.driver_available():
            raise SnowflakeAdapterError(_MISSING_DRIVER_MESSAGE)
        return cls(
            table_name=table_name,
            account=account,
            user=user,
            # __init__ drops the password for browser modes: a browser-mode
            # adapter never holds one.
            password=password,
            authenticator=authenticator,
            oauth_redirect_uri=oauth_redirect_uri,
            external_browser_timeout=external_browser_timeout,
            warehouse=resolved.get("warehouse"),
            database=resolved.get("database"),
            schema=resolved.get("schema"),
            role=resolved.get("role"),
            login_timeout=resolved_seconds(resolved, "login_timeout"),
            network_timeout=resolved_seconds(resolved, "network_timeout"),
            statement_timeout=resolved_seconds(resolved, "statement_timeout"),
            max_concurrency=_max_concurrency_value(
                resolved.get("max_concurrency"),
                source=_resolved_source(resolved, "max_concurrency"),
            ),
            resolved=resolved,
        )

    @classmethod
    def _resolve_options(cls, options: Mapping[str, str] | ResolvedOptions) -> ResolvedOptions:
        """Resolved options with private seconds, from any input shape."""
        try:
            if isinstance(options, ResolvedOptions):
                return ensure_seconds(options, cls.option_specs, cls._seconds_options)
            return resolve_typed_options(
                cls.option_specs,
                adapter="Snowflake",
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
            raise SnowflakeAdapterError(str(exc)) from exc

    def get_relation_name(self, table: str) -> SourceValue[str]:
        """Canonical quoted FQN: the warehouse relation to emit DDL against."""
        return Known(self.canonical_table(table or self.table_name))

    def __init__(
        self,
        table_name: str = "",
        connection: Any | None = None,
        connection_factory: Any | None = None,
        account: str | None = None,
        user: str | None = None,
        password: str | None = None,
        authenticator: str | None = None,
        oauth_redirect_uri: str | None = None,
        external_browser_timeout: int | None = None,
        warehouse: str | None = None,
        database: str | None = None,
        schema: str | None = None,
        role: str | None = None,
        login_timeout: int | None = None,
        network_timeout: int | None = None,
        statement_timeout: int | None = None,
        max_concurrency: int | None = None,
        resolved: ResolvedOptions | None = None,
    ) -> None:
        self.max_concurrency = _validated_max_concurrency(max_concurrency)
        self._init_prefetch_state()
        self._init_connection_settings(
            table_name,
            connection,
            connection_factory,
            account,
            user,
            password,
            authenticator,
            oauth_redirect_uri,
            resolved,
        )
        self.external_browser_timeout = _validated_external_browser_timeout(
            external_browser_timeout
        )
        self.warehouse = warehouse
        self.database = database
        self.schema = schema
        self.role = role
        try:
            self.login_timeout = optional_constructor_seconds(
                self._seconds_options, "login_timeout", login_timeout
            )
            self.network_timeout = optional_constructor_seconds(
                self._seconds_options, "network_timeout", network_timeout
            )
            self.statement_timeout = optional_constructor_seconds(
                self._seconds_options, "statement_timeout", statement_timeout
            )
        except AdapterOptionsError as exc:
            raise SnowflakeAdapterError(str(exc)) from exc
        self._init_caches()

    def _init_prefetch_state(self) -> None:
        """Prefetch and scan state, all defaults."""
        # Prefetch state, all main-thread owned. ``_prefetch`` exists only
        # while a scan context is set AND max_concurrency > 1; otherwise
        # every read executes synchronously as today.
        self._scan_context: ScanContext | None = None
        self._prefetch: PrefetchQueue[_Query, tuple[list[tuple[Any, ...]], list[str]]] | None = None
        # Time bounds frozen once per scan (see _now): prefetch keys and
        # consumption keys must use the same bound, so a prefetched read
        # is consumed instead of re-executed with a newer bound.
        self._scan_now: datetime | None = None
        # Scan tables canonicalized once (see set_scan_context): the
        # lookahead compares per-call (canonical) tables against these,
        # and raw config spellings would silently never match.
        self._scan_tables_canonical: tuple[str, ...] = ()
        # Tables whose shared check passed (canonical FQNs): lineage
        # reads are submitted only for these, at recency entry.
        self._unshared_tables: set[str] = set()
        # Prefetch keys attributed to each table (canonical FQN), so
        # the next table's wave 1 can discard the previous table's
        # unconsumed speculative reads. Retained (scan-wide) keys are
        # not tracked here and are never discarded.
        self._prefetch_keys_by_table: dict[str, set[_Query]] = {}
        # Table currently being evaluated (canonical FQN), for the
        # discard above; None before the first table.
        self._prefetch_current_table: str | None = None
        # Cursors executing right now (id -> (cursor, sql)), for
        # server-side cancel at close(). Workers only execute and
        # fetch; the registry itself is main-thread owned except for
        # register / unregister, which take the lock.
        self._inflight_cursors: dict[int, tuple[Any, str | None]] = {}
        self._inflight_lock = threading.Lock()
        # Read epoch, bumped by every cancel round: a read that has
        # not registered when the round begins is refused, never
        # started, so no read starts after close begins.
        self._read_epoch: int = 0
        # Warehouse clock check, once per scan: whether it ran, and
        # the sticky refusal (None when the clocks agree). Reset by
        # set_scan_context; the lock makes the check run exactly
        # once when several threads use the connection first.
        self._clock_lock = threading.Lock()
        self._clock_state_lock = threading.Lock()
        self._clock_generation = 0
        self._clock_checked = False
        self._clock_refusal: str | None = None

    def _init_connection_settings(
        self,
        table_name: str,
        connection: Any | None,
        connection_factory: Any | None,
        account: str | None,
        user: str | None,
        password: str | None,
        authenticator: str | None,
        oauth_redirect_uri: str | None,
        resolved: ResolvedOptions | None,
    ) -> None:
        """Connection settings: identity, credentials, and the session."""
        self.table_name = table_name
        self._session = WarehouseSession(
            injected=connection,
            error_type=SnowflakeAdapterError,
            closer=self._close_connection,
            name="snowflake",
        )
        self._connection_factory = connection_factory
        # The resolved options are the only place origins live, so the
        # connection report reads them back; None when built directly.
        self._resolved = resolved
        self.account = account
        self.user = user
        # A browser-mode adapter never holds a password: the single
        # enforcement point for every construction path.
        self.password = password if _authenticator_value(authenticator) == "password" else None
        self.authenticator = _authenticator_value(authenticator)
        # Whether the browser sign-in confirmation printed: once per
        # adapter, so a close-then-reconnect never repeats it.
        self._sign_in_notice_printed = False
        # An injected connection's remembered binding refusal, or
        # None: per scan, cleared by close() and set_scan_context().
        self._paramstyle_refusal: SnowflakeAdapterError | None = None
        self.oauth_redirect_uri = _oauth_redirect_uri_value(
            oauth_redirect_uri.strip() if isinstance(oauth_redirect_uri, str) else None
        )

    def _init_caches(self) -> None:
        """Adapter-lifetime state plus the per-scan caches, all empty."""
        # One in-flight fetch per container-rows retention bound, so
        # concurrent callers share the fetch instead of each issuing
        # the query on a cache miss together. Adapter-lifetime: a
        # failed fetch is not retained, so no reset is needed.
        self._single_flight: SingleFlight[
            tuple[str, datetime, tuple[str, ...]], _ContainerIndex
        ] = SingleFlight()
        # Scan output, read after the scan: never reset.
        self._schema_warnings: dict[str, list[str]] = {}
        self._secondary_roles_warning_issued = False
        self._reset_scan_caches()

    def _reset_scan_caches(self) -> None:
        """Drop every per-scan data cache, all empty.

        Called at construction, at each ``set_scan_context``, and
        at ``close``: a new scan (or a later use after close)
        re-reads instead of serving the previous scan's evidence.
        Adapter-lifetime state (connection ownership, the
        secondary-roles warning, the single-flight fetch, and the
        schema warnings output) is not reset.
        """
        self._table_meta_cache: dict[str, _TableMeta] = {}
        self._dependents_cache: dict[tuple[str, str, str], list[str]] = {}
        self._shared_check_cache: dict[tuple[str, str, str], tuple[bool, str | None]] = {}
        self._secondary_db_cache: dict[str, str | None] = {}
        self._session_identity_cache: _SessionIdentity | None = None
        self._replication_groups_cache: (
            list[tuple[str, str, bool | None, frozenset[str]]] | None
        ) = None
        self._replication_groups_error: str | None = None
        self._group_members_cache: dict[tuple[str, str], list[str]] = {}
        self._failover_groups_cache: list[tuple[str, str, bool | None, frozenset[str]]] | None = (
            None
        )
        self._failover_groups_error: str | None = None
        self._failover_members_cache: dict[tuple[str, str], list[str]] = {}
        self._failover_members_error: dict[tuple[str, str], str] = {}
        # This window-wide sentinel cache (keyed by window days)
        # runs the probe once per scan however many tables are
        # scanned.
        self._sentinel_cache: dict[int, _SentinelResult] = {}
        # The DDL truncation sentinel probe is window-wide too: cache
        # its result once per scan, not once per table.
        self._ddl_sentinel_cache: bool | None = None
        # The shortcut's scoped sentinel probe, cached per scan per
        # lookback days.
        self._ddl_container_sentinel_cache: dict[int, bool] = {}
        # The window-check's scoped sentinel probe, cached per scan
        # per lookback days.
        self._ddl_window_sentinel_cache: dict[int, bool] = {}
        # SCHEMA/DATABASE DDL rows in the window, cached once per
        # scan per scanned-database set: the read is narrowed to the
        # scanned databases, and the client-side matcher decides per
        # table.
        self._container_rows_cache: dict[frozenset[str], _ContainerIndex] = {}
        # Current (CREATED, LAST_ALTERED) per container: the
        # container CREATE rule (rule 1) verifies no-ops against
        # CREATED, and the lag guard reads LAST_ALTERED. Re-read
        # at each table's recency entry (evicted there), so
        # within one table's evaluation the first read serves
        # its guards. Keyed by stored container parts (quoted
        # verbatim, unquoted upper-folded), so "demo" and DEMO do
        # not collide.
        self._container_times_cache: dict[
            tuple[str, tuple[str, ...]],
            SourceValue[tuple[datetime | None, datetime | None]],
        ] = {}
        self._columns_cache: dict[
            tuple[str, str, str], tuple[list[str], dict[str, str | None], dict[str, str]]
        ] = {}

    def set_scan_context(self, context: ScanContext) -> None:
        """Remember the scan's resolved facts; start a fresh prefetch epoch.

        Core calls this once per scan, before the first per-table call.
        A new queue per scan keeps prefetched results from leaking
        across scans (a later scan must re-read, never reuse a stale
        result), and the per-scan data caches reset for the same
        reason. Serial mode (``max_concurrency=1``) creates no queue:
        the context is stored but every read stays synchronous. A
        remembered connect failure clears too: the failure is
        remembered per scan, so a new scan retries the sign-in.
        The scan-start instant freezes here in both modes, and the
        warehouse clock check resets with it.
        """
        self._paramstyle_refusal = None
        self._session.reset_failure()
        previous, self._prefetch = self._prefetch, None
        if previous is not None:
            # Same teardown as close(): close the queue first (no
            # new read starts), then cancel the running reads —
            # never previous.close(), which drains (wait=True)
            # and would block a second scan behind the first
            # scan's still-running reads.
            self._close_queue_and_cancel(previous)
        self._reset_scan_caches()
        self._scan_context = context
        # Canonicalize the table list once: context.tables holds raw
        # config spellings, and the lookahead compares per-call
        # (canonical) tables against this list. Names that cannot be
        # parsed are skipped: they fail on their own when the scan
        # reaches them, and must not break the other tables.
        canonical: list[str] = []
        for table in context.tables:
            try:
                db, sch, name = _split_table(table, self.database, self.schema)
            except SnowflakeAdapterError:
                continue
            canonical.append(_canonical_fqn(db, sch, name))
        self._scan_tables_canonical = tuple(canonical)
        self._unshared_tables = set()
        self._prefetch_keys_by_table = {}
        self._prefetch_current_table = None
        if self.max_concurrency > 1:
            self._prefetch = PrefetchQueue(max_workers=self.max_concurrency)
        # One instant per scan, in both modes: the scan context's
        # clock. Every table and every read judges against the
        # scan-start time, so a scan that crosses midnight keeps one
        # usage window, one DDL retention bound, one recency cutoff.
        self._scan_now = context.now
        self._reset_clock_check()

    def _now(self) -> datetime:
        """Now for time-derived query bounds.

        The frozen scan-start time, so the prefetch key and the
        consumption key carry the same bound and a prefetched read
        is consumed instead of re-executed with a newer bound. With
        no scan context (a direct call), live now, exactly as today.
        """
        return self._scan_now if self._scan_now is not None else datetime.now(UTC)

    def _prefetch_reads(self, queries: list[_Query], *, table: str, retain: bool = False) -> None:
        """Submit warehouse reads for concurrent execution.

        Main thread only. Each callable only executes and fetches; all
        decisions, caches, and consumption stay on the main thread. A
        repeat key runs once (exact-key dedupe). Never-consumed results
        are dropped at close(); their errors never surface. ``table``
        attributes the reads (canonical FQN) so the next table's wave 1
        can discard this table's leftovers; ``retain=True`` marks
        scan-wide keys (never discarded, cached across tables).

        Best effort: a submit failure (closed queue, no new thread)
        is logged and skipped, so prefetching can never fail a read
        serial would perform — the read runs synchronously at
        consumption instead. Workers receive the established
        connection captured here and never connect themselves; an
        injected connection first passes the binding check below,
        so no wave ever runs on one that failed it.
        """
        prefetch = self._prefetch
        conn = self._connection
        if prefetch is None or conn is None:
            return
        if not self._session.owned:
            # Injected connections skip setup: only one that passed the
            # binding check may run reads. A refused one prefetches nothing;
            # the synchronous read's _connect() raises the remembered refusal.
            try:
                self._connect()
            except SnowflakeAdapterError:
                return
        epoch = self._read_epoch
        for sql, params in queries:
            key = (sql, params)
            try:
                prefetch.submit(
                    key,
                    functools.partial(self._execute_on, conn, sql, params, epoch=epoch),
                    retain=retain,
                )
            except Exception as exc:
                logger.debug(
                    "Prefetch submit failed for %s; running synchronously at consumption: %s",
                    sql,
                    exc,
                )
                continue
            if not retain:
                self._prefetch_keys_by_table.setdefault(table, set()).add(key)

    def _discard_prefetch_table(self, table: str) -> None:
        """Drop a finished table's unconsumed speculative reads."""
        keys = self._prefetch_keys_by_table.pop(table, set())
        prefetch = self._prefetch
        if prefetch is not None and keys:
            prefetch.discard(keys)

    @classmethod
    def from_cli(cls, table_name: str = "") -> SnowflakeAdapter:
        """Build the adapter from ``SNOWFLAKE_*`` environment variables.

        The connection stays lazy, but configuration is validated now:
        missing credentials or a missing driver raise here, not mid-scan.
        """
        return cls.from_options({}, table_name=table_name)

    def _prefetch_table_after_meta(self, meta: _TableMeta) -> None:
        """Wave 2: schema, usage, and container reads known from ``meta``.

        Submitted once ``meta`` is built, before any of these reads is
        consumed. Usage reads run only when usage will reach them (not
        a hybrid/Iceberg table, visible in account usage). The share
        check, the recency setup (session identity, replication,
        container times), and lineage wait for their own serial
        points (see ``_prefetch_usage_grants``,
        ``_prefetch_recency_entry``, ``_prefetch_lineage``): reading
        them here would widen their time-of-check windows. The
        container rows stay here: the fresh lag guard at recency
        covers the gap (an alteration after this read moves
        LAST_ALTERED into the lag window and vetoes). The
        window-wide sentinel and the container rows submit
        retained, in their own submits, so one execution serves
        the scan; the container read is skipped under a cached
        secondary refusal, which discards it. The pool is FIFO,
        so the submits keep the original order (columns first).
        Consult reads wait for the consult to run (see
        ``_prefetch_window_consult`` / ``_prefetch_consult``);
        group-member reads wait for the group listing (see
        ``_prefetch_group_members``).
        """
        context = self._scan_context
        if context is None:
            return
        table = _canonical_fqn(meta.db, meta.sch, meta.name)
        queries = [_columns_query(meta)]
        sentinel = None
        if meta.is_hybrid is False and meta.is_iceberg is False and meta.in_account_usage:
            window = context.usage_window_days
            window_filter = _USAGE_WINDOW_FILTER
            source_filter = _USAGE_SOURCE_FILTER
            domain_filter, object_filter, spellings = _flatten_filters(meta)
            window_start = self._now() - timedelta(days=window)
            # The usage sentinel is window-wide, not per-table: it is
            # submitted retained, so a repeat submit never
            # re-executes it. A shared or failover-unknown table
            # submits it without consuming it (it returns before
            # the sentinel check), which would otherwise re-submit
            # it on every table.
            if window not in self._sentinel_cache:
                sentinel = _usage_sentinel_query(window_start, window_filter, source_filter)
            queries.append(
                _usage_probe_query(
                    window_start,
                    window_filter,
                    source_filter,
                    domain_filter,
                    object_filter,
                    spellings,
                )
            )
            queries.append(
                _usage_aggregate_query(
                    window_start,
                    window_filter,
                    source_filter,
                    domain_filter,
                    object_filter,
                    spellings,
                )
            )
        dbs = self._container_filter_dbs(meta)
        container = None
        if 0 < context.min_age_days <= 365 and frozenset(dbs) not in self._container_rows_cache:
            # Only when the consumption site would fetch: it caches
            # this read per scan, so a repeat submission would
            # re-execute a read nobody consumes.
            retention_start = self._now() - timedelta(days=365)
            # The DDL container sentinel is NOT here: only the shortcut
            # branch consumes it, so it is submitted at the shortcut
            # branch — submitting it here would execute one speculative
            # read on every consult path.
            if not self._has_cached_refusal(meta.db):
                # Scan-wide and retained: one execution serves every
                # table. A cached refusal means no table will consume
                # it, so later tables skip the submit.
                container = _container_rows_query(retention_start, dbs)
        # The pool is FIFO: submit in the original order, with the
        # retain flag per call, so the schema read still runs first.
        self._prefetch_reads(queries[:1], table=table)
        if sentinel is not None:
            self._prefetch_reads([sentinel], table=table, retain=True)
        if len(queries) > 1:
            self._prefetch_reads(queries[1:], table=table)
        if container is not None:
            self._prefetch_reads([container], table=table, retain=True)


def _validated_max_concurrency(max_concurrency: int | None) -> int:
    """max_concurrency, defaulting to 8."""
    if max_concurrency is not None and (
        type(max_concurrency) is not int or not 1 <= max_concurrency <= 32
    ):
        raise SnowflakeAdapterError(
            f"Invalid max_concurrency={max_concurrency!r}: expected an ASCII integer 1-32.",
        )
    # Default 8: MAX_CONCURRENCY_LEVEL defaults to 8 for every
    # warehouse size. 1 means fully serial with no prefetch,
    # exactly today's behavior.
    return max_concurrency if max_concurrency is not None else 8


def _validated_external_browser_timeout(external_browser_timeout: int | None) -> int | None:
    """external_browser_timeout, validated positive."""
    if external_browser_timeout is not None and (
        type(external_browser_timeout) is not int or external_browser_timeout < 1
    ):
        raise SnowflakeAdapterError(
            f"Invalid external_browser_timeout={external_browser_timeout!r}: expected "
            "a positive integer number of seconds.",
        )
    return external_browser_timeout


def _require_credentials(resolved: ResolvedOptions, authenticator: str) -> None:
    """Require the credentials the authenticator needs, or raise."""
    # Credential requirements depend on the authenticator: the
    # connector needs a user for SAML (it matches the IdP login),
    # no user and no password for the OAuth code flow (when given,
    # the user is sent as the login name and must match the
    # identity used in the browser), and the password for
    # password mode.
    required = ["account"]
    if authenticator == "password":
        required.extend(["user", "password"])
    elif authenticator == "externalbrowser":
        required.append("user")
    try:
        resolved.require(required, adapter="Snowflake")
    except AdapterOptionsError as exc:
        raise SnowflakeAdapterError(str(exc)) from exc


def _drop_ignored_redirect_uri(
    resolved: ResolvedOptions, authenticator: str, oauth_redirect_uri: str | None
) -> str | None:
    """OAuth redirect URI, or None when it does not apply (warned)."""
    if authenticator != "oauth_authorization_code" and oauth_redirect_uri is not None:
        # The OAuth-only redirect URI does not apply under another
        # authenticator: warn once and drop it, so a stray value cannot
        # look like it took effect.
        _warn_ignored_option(
            "oauth_redirect_uri",
            "oauth_redirect_uri is ignored unless authenticator is "
            "oauth_authorization_code; not passing it to the connector. "
            f"(from {_resolved_source(resolved, 'oauth_redirect_uri')})",
        )
        return None
    return oauth_redirect_uri


def _warn_ignored_password(
    resolved: ResolvedOptions, authenticator: str, password: str | None
) -> None:
    """Warn when a password is set but browser modes will ignore it."""
    if authenticator != "password" and password is not None:
        # A stale password in a browser mode is ignored, like the
        # stray OAuth options above: warn once so it cannot look
        # like it took effect.
        if resolved.origin("password") == "profile" and resolved.profile is not None:
            detail = (
                f"password in profile {resolved.profile.name} "
                f"({resolved.profile.location}) is set but ignored in browser modes; "
                "the browser sign-in does not use a password."
            )
        else:
            detail = (
                "SNOWFLAKE_PASSWORD is set but ignored in browser modes; "
                "the browser sign-in does not use a password."
            )
        _warn_ignored_option("password", detail)


def _ignored_browser_timeout(resolved: ResolvedOptions, authenticator: str) -> int | None:
    """Ignored browser timeout, warned once and never refused."""
    raw = resolved.get("external_browser_timeout")
    if raw is None:
        return None
    # The connector only uses this timeout for the OAuth callback
    # wait. It is not passed through in other modes, and the
    # connection report omits it there.
    source = _resolved_source(resolved, "external_browser_timeout")
    if authenticator == "password":
        _warn_ignored_option(
            "external_browser_timeout",
            "external_browser_timeout applies only to "
            "authenticator=oauth_authorization_code; it is ignored "
            f"in password mode. (from {source})",
        )
    else:
        _warn_ignored_option(
            "external_browser_timeout",
            "external_browser_timeout only bounds the OAuth callback wait; "
            "it does not bound the externalbrowser sign-in wait "
            f"(Ctrl-C aborts it). (from {source})",
        )
    try:
        return _browser_timeout_value(raw, source=source)
    except SnowflakeAdapterError:
        # A usable integer stays on the adapter; an unusable spelling
        # has no integer to keep, and the warning already named it.
        return None

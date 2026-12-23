# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DuckDB adapter — synthetic in-memory dataset for demo/testing.

Creates a wide table (~500 columns) with varied characteristics:
- low/high query counts
- old/recent creation dates
- some columns with downstream consumers
- some columns in protected patterns
- some with keep-alive tags and already-cleaned markers
- PII-only cols for review demo

Implements all provider protocols (usage, schema, lineage, owner, keep-alive, cleanup_list).

Determinism contract:
- Same (seed, num_columns, schema_shape) → identical column names, metadata ages,
  owners, downstream, keep-alive, and fingerprint — even across wall-clock days.
- age_days is deterministic from seeded RNG.
- created_date is relative to the scan's day: created_date =
  context.today - age_days once a scan context is handed, so the scan
  judges the seeded ages against its own day. Direct use without a
  context still anchors to the day the state is built.
- The fingerprint hashes age_days (not the ISO date string), so it stays stable across
  days when creation and fingerprint share the same mocked today.
- PYTHONHASHSEED=0 set in the image build for additional cross-process stability.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import string
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, TypedDict

import duckdb

from dataprune.adapters.protocols import (
    ADAPTER_API_VERSION,
    ColumnReport,
    Failed,
    Known,
    ScanContext,
    SchemaColumn,
    SourceValue,
    Unknown,
    known_or_unknown,
)
from dataprune.core.types import (
    PositiveInt,
    UnitFraction,
    checked_positive_int,
    checked_unit_fraction,
)


@dataclass
class _DemoColumn:
    name: str
    table: str
    query_count: int | None
    created_date: str
    data_type: str | None = None
    owner: str | None = None


logger = logging.getLogger(__name__)

# SQL identifier validation — prevent injection via table/column names.
# Must match ^[A-Za-z_][A-Za-z0-9_]*$ and will be double-quoted.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_identifier(name: str) -> str:
    if not _IDENTIFIER_RE.match(name):
        raise ValueError(
            f"Invalid SQL identifier {name!r} — must match ^[A-Za-z_][A-Za-z0-9_]*$",
        )
    # Defence-in-depth: regex already rejects `"`, but double any `"` if present before quoting.
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _quote_qualified_table(name: str) -> str:
    """Validate and quote a possibly schema-qualified table name (``main.foo``).

    Each dot-separated part is validated and quoted independently, so ``main.foo``
    becomes ``"main"."foo"``. A single-part name is the common case and behaves
    exactly like :func:`_quote_identifier`.
    """
    parts = name.split(".")
    try:
        return ".".join(_quote_identifier(part) for part in parts)
    except ValueError as exc:
        raise ValueError(
            f"Invalid table name {name!r} — each dot-separated part must match "
            f"^[A-Za-z_][A-Za-z0-9_]*$ ({exc})",
        ) from exc


if TYPE_CHECKING:
    from dataprune.adapters.schema_shapes import SchemaShapeConfig

PII_DEMO_COLUMNS = [
    "contact_email",
    "user_email",
    "mobile_phone",
    "phone_home",
    "ssn_number",
    "street_address",
    "mailing_address",
    "email_backup",
]


def _rand_team(rng: random.Random) -> str:
    """Synthetic owning team for the demo adapter — a team, never a person.

    The `team-` prefix is load-bearing, not decoration: bare lowercase words
    ("growth", "ads") are shaped exactly like individual user names, so the
    demo must not emit them where production semantics promise teams.
    """
    teams = [
        "team-data-platform",
        "team-growth",
        "team-ml-infra",
        "team-payments",
        "team-search",
        "team-ads",
    ]
    return rng.choice(teams)


def _generate_column_names(
    rng: random.Random,
    num_columns: int,
    include_protected: bool,
    include_pii: bool,
) -> tuple[list[str], set[str]]:
    """Column names plus forced-PII names for one synthetic table."""
    # Protected / PII columns, shared across tables.
    protected_like = [
        "user_id",
        "account_id",
        "email_pii",
        "password_hash",
        "secret_token",
        "id",
        "primary_id",
    ]
    pii_like = PII_DEMO_COLUMNS
    base_names = [
        "created_at",
        "updated_at",
        "deleted_at",
        "is_active",
        "status",
        "version",
        "region",
        "country_code",
        "amount",
        "currency",
        "metadata_json",
        "tags",
        "description",
        "title",
        "score",
        "rank",
        "count",
        "total",
        "avg_value",
        "max_value",
        "min_value",
        "p95_latency",
        "error_count",
        "request_id",
        "trace_id",
        "session_id",
        "device_type",
        "os_version",
        "app_version",
        "experiment_id",
        "cohort",
    ]

    all_names: list[str] = []
    if include_protected:
        all_names.extend(protected_like)
    if include_pii:
        all_names.extend(pii_like)
    all_names.extend(base_names)

    prefixes = [
        "feat_",
        "attr_",
        "dim_",
        "metric_",
        "unused_",
        "legacy_",
        "tmp_",
        "old_",
        "deprecated_",
    ]
    suffixes = [
        "_v1",
        "_v2",
        "_backup",
        "_deprecated",
        "_old",
        "_unused",
        "_temp",
        "",
    ]

    idx = len(all_names)
    while len(all_names) < num_columns:
        if rng.random() < 0.6:
            pref = rng.choice(prefixes)
            mid_len = rng.randint(3, 8)
            mid = "".join(rng.choices(string.ascii_lowercase, k=mid_len))
            suff = rng.choice(suffixes) if rng.random() < 0.3 else ""
            name = f"{pref}{mid}{suff}_{idx}"
        else:
            name = f"col_{idx:04d}"
        if name not in all_names:
            all_names.append(name)
        idx += 1

    all_names = list(dict.fromkeys(all_names))[:num_columns]
    while len(all_names) < num_columns:
        name = f"col_{len(all_names):04d}"
        if name not in all_names:
            all_names.append(name)

    pii_only_forced = set(PII_DEMO_COLUMNS) if include_pii else set()
    return all_names, pii_only_forced


def _generate_column_metadata(
    all_names: list[str],
    rng: random.Random,
    table: str,
    reference_today: date,
    usage_dist: tuple[float, float, float, float],
    age_dist: tuple[float, float, float],
    downstream_rate: float,
    keep_alive_rate: float,
    pii_only_forced: set[str],
    keep_alive_input: set[str] | None,
) -> tuple[
    dict[str, _DemoColumn], dict[str, list[str]], dict[str, str], dict[str, list[str]], list[str]
]:
    """Per-column metadata, relationships, and SQL fragments for one synthetic table."""
    columns_def: list[str] = []
    metadata: dict[str, _DemoColumn] = {}
    downstream: dict[str, list[str]] = {}
    owners: dict[str, str] = {}
    keep_alive: dict[str, list[str]] = {}
    usage_cum_1 = usage_dist[0]
    usage_cum_2 = usage_dist[0] + usage_dist[1]
    usage_cum_3 = usage_dist[0] + usage_dist[1] + usage_dist[2]
    age_cum_1 = age_dist[0]
    age_cum_2 = age_dist[0] + age_dist[1]

    for col_name in all_names:
        if col_name in pii_only_forced:
            q = 0
            age_days = 400
        else:
            r = rng.random()
            if r < usage_cum_1:
                q = 0
            elif r < usage_cum_2:
                q = rng.randint(1, 2)
            elif r < usage_cum_3:
                q = rng.randint(3, 10)
            else:
                q = rng.randint(11, 500)

            r2 = rng.random()
            if r2 < age_cum_1:
                age_days = rng.randint(91, 800)
            elif r2 < age_cum_2:
                age_days = rng.randint(30, 90)
            else:
                age_days = rng.randint(1, 29)

        created = reference_today - timedelta(days=age_days)
        dtype = rng.choice(
            [
                "VARCHAR",
                "BIGINT",
                "DOUBLE",
                "BOOLEAN",
                "TIMESTAMP",
                "JSON",
                "INTEGER",
            ],
        )

        col_meta = _DemoColumn(
            name=col_name,
            table=table,
            query_count=q,
            created_date=created.isoformat(),
            data_type=dtype,
            owner=_rand_team(rng),
        )
        metadata[col_name] = col_meta

        if col_name in pii_only_forced:
            downstream[col_name] = []
        elif rng.random() < downstream_rate:
            num_consumers = rng.randint(1, 3)
            consumers = [
                f"pipeline_{rng.choice(['etl', 'agg', 'ml', 'reporting'])}_{rng.randint(1, 50)}"
                for _ in range(num_consumers)
            ]
            downstream[col_name] = consumers
        else:
            downstream[col_name] = []

        owners[col_name] = col_meta.owner or "unknown"

        if keep_alive_input is not None:
            if col_name in keep_alive_input:
                keep_alive[col_name] = [f"keep-{rng.randint(1, 5)}"]
        else:
            if rng.random() < keep_alive_rate:
                keep_alive[col_name] = [f"keep-{rng.randint(1, 5)}"]

        columns_def.append(f"{_quote_identifier(col_name)} {dtype}")
    return metadata, downstream, owners, keep_alive, columns_def


def _table_exists(conn: duckdb.DuckDBPyConnection, name: str) -> bool:
    """True when the table exists in the schema."""
    # Filter on schema as well as table name: parse a
    # schema-qualified name, defaulting to current schema when unqualified.
    parts = name.split(".")
    if len(parts) == 2:
        schema, base = parts[0], parts[1]
    else:
        base = parts[-1]
        try:
            schema_row = conn.execute("SELECT current_schema()").fetchone()
            schema = schema_row[0] if schema_row and schema_row[0] else "main"
        except Exception as exc:
            logger.debug("Failed to get current_schema, defaulting to main: %s", exc)
            schema = "main"
    try:
        row = conn.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = ? AND table_schema = ? LIMIT 1",
            [base, schema],
        ).fetchone()
        return row is not None
    except Exception as exc:
        logger.debug(
            "information_schema check failed for %s.%s: %s — trying duckdb_tables fallback",
            schema,
            base,
            exc,
        )
        try:
            row = conn.execute(
                "SELECT 1 FROM duckdb_tables() WHERE table_name = ? AND schema_name = ? LIMIT 1",
                [base, schema],
            ).fetchone()
            return row is not None
        except Exception as exc2:
            logger.debug(
                "duckdb_tables fallback failed for %s.%s: %s",
                schema,
                base,
                exc2,
            )
            return False


def _create_physical_table(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    quoted: str,
    all_names: list[str],
    columns_def: list[str],
    metadata: dict[str, _DemoColumn],
) -> None:
    """Create the physical table, never destroying a pre-existing one."""
    # ------------------------------------------------------------------
    # Physical table creation — must never destroy a pre-existing table.
    # Demo seeding always produces a 500-column synthetic table
    # and should never DROP a colliding table such as a real payroll_secret.
    # Check existence via information_schema first and refuse rather than drop.
    # ------------------------------------------------------------------
    if _table_exists(conn, table):
        raise RuntimeError(
            f"Table {table!r} already exists in the database — refusing to drop it during "
            "demo seeding. Use a different table name or :memory: DB for the synthetic demo.",
        )

    create_sql = f"CREATE TABLE {quoted} ({', '.join(columns_def)})"
    try:
        conn.execute(create_sql)
    except Exception as exc:
        # If the failure is because table already exists (race or pre-existing),
        # preserve it — do not DROP.
        msg = str(exc).lower()
        if "already exists" in msg or "table with name" in msg:
            raise RuntimeError(
                f"Table {table!r} already exists — refusing to drop in demo seeding path.",
            ) from exc
        # Fallback for unsupported type — all VARCHAR, no DROP (table does not exist yet)
        fallback_defs = [f"{_quote_identifier(cname)} VARCHAR" for cname in all_names]
        fallback_sql = f"CREATE TABLE {quoted} ({', '.join(fallback_defs)})"
        try:
            conn.execute(fallback_sql)
        except Exception as fallback_exc:
            fb_msg = str(fallback_exc).lower()
            if "already exists" in fb_msg:
                raise RuntimeError(
                    f"Table {table!r} already exists — refusing to drop in fallback path.",
                ) from fallback_exc
            raise
        for cm in metadata.values():
            cm.data_type = "VARCHAR"


def _normalized_table_name(conn: duckdb.DuckDBPyConnection, name: str) -> tuple[str, str]:
    """Split a possibly qualified name into (schema, base)."""
    p = name.split(".")
    if len(p) == 2:
        return p[0], p[1]
    try:
        sr = conn.execute("SELECT current_schema()").fetchone()
        s = sr[0] if sr and sr[0] else "main"
    except Exception:
        # Current-schema lookup is best-effort; default to main.
        s = "main"
    return s, p[-1]


class _DuckDBTableState(TypedDict):
    """Per-table synthetic state: schema, metadata, and seeded relationships."""

    all_columns: list[str]
    columns_metadata: dict[str, _DemoColumn]
    downstream: dict[str, list[str]]
    owners: dict[str, str]
    keep_alive: dict[str, list[str]]
    creation_reference_date: date
    quoted: str
    rng_seed: int


class DuckDBAdapter:
    """All-in-one mock adapter backed by DuckDB in-memory DB."""

    # Explicit capability declarations consumed by guards: the synthetic
    # schema has no native/derived distinction, so column_kind is NOT
    # APPLICABLE here. Lineage and cleanup_list are genuinely implemented
    # below, so they stay applicable and evaluate.
    declared_capabilities: dict[str, bool] = {"column_kind": False}

    adapter_api_version = ADAPTER_API_VERSION

    # Adapter-declared hook: human-facing name for warnings and messages.
    display_name = "DuckDB"

    # Adapter-declared hook: sqlglot dialect for emitted DDL.
    emit_dialect = "duckdb"

    # Adapter-declared hook: this adapter generates its data in memory
    # instead of reading a real table, whatever --table names. Core labels
    # every surface that acts on it (scan header, evidence, emit) from this
    # flag, so invented evidence is never mistaken for a real table's.
    synthetic_data = True

    # Adapter-declared hook: scan targets when the scan names none. The
    # demo table is generated, so scanning it without a --table is safe;
    # real warehouses declare none and the scan refuses instead.
    default_tables = ("synthetic_wide_table",)

    def __init__(
        self,
        table_name: str = "synthetic_wide_table",
        num_columns: PositiveInt | None = None,
        seed: int = 42,
        db_path: str = ":memory:",
        keep_alive_columns: set[str] | None = None,
        cleanup_list_columns: set[str] | None = None,
        schema_shape: SchemaShapeConfig | str | None = None,
        downstream_rate: UnitFraction | None = None,
        keep_alive_rate: UnitFraction | None = None,
    ):
        # Validate eagerly so a bad table name fails at the boundary, not lazily from
        # _ensure_initialized_for_table() mid-pipeline where callers only guard against TypeError.
        # The count and rate overrides are checked here too, before connecting, so
        # a refused value creates no database file. A shape checks its own values.
        _quote_qualified_table(table_name)
        self.table_name = table_name
        # num_columns=None means "use shape default or 500"
        # Explicit int always wins, for both string and SchemaShapeConfig paths.
        self._requested_num_columns: int | None = (
            None if num_columns is None else checked_positive_int("num_columns", num_columns)
        )
        # Internal resolved value, set during __init__ after shape resolution
        self.num_columns: int
        # Per-instance rate overrides, even when a shape is set.
        self._downstream_rate_override = (
            None
            if downstream_rate is None
            else checked_unit_fraction("downstream_rate", downstream_rate)
        )
        self._keep_alive_rate_override = (
            None
            if keep_alive_rate is None
            else checked_unit_fraction("keep_alive_rate", keep_alive_rate)
        )

        self.seed = seed

        # Schema shapes wiring — resolve preset if string, otherwise use config object
        self._schema_shape_name: str | None = None
        self._shape_config: SchemaShapeConfig | None = None
        if schema_shape is not None:
            if isinstance(schema_shape, str):
                # Lazy import to avoid circular at module load
                from dataprune.adapters.schema_shapes import get_preset

                self._shape_config = get_preset(schema_shape)
                self._schema_shape_name = self._shape_config.name
            else:
                # SchemaShapeConfig object passed directly
                self._shape_config = schema_shape
                self._schema_shape_name = schema_shape.name

        # Resolve num_columns with correct precedence:
        # explicit wins > shape default > 500 fallback
        if self._requested_num_columns is not None:
            self.num_columns = self._requested_num_columns
        elif self._shape_config is not None:
            self.num_columns = self._shape_config.num_columns
        else:
            self.num_columns = 500

        self._conn = duckdb.connect(db_path)
        # Table-scoped cleanup — per-table sets
        self._already_cleaned_by_table: dict[str, set[str]] = {
            table_name: set(cleanup_list_columns or set()),
        }
        self._keep_alive_input = keep_alive_columns

        # Multi-table support: synthetic schema is keyed by table name, so
        # t1 != t2; states are seeded deterministically via hash(seed, table)
        # so different tables differ but the same table is stable.
        self._table_states: dict[str, _DuckDBTableState] = {}
        # The scan's day once a context is handed; new states anchor
        # to it, and older states re-anchor. None in direct use.
        self._scan_today: date | None = None

    def _get_downstream_rate(self) -> float:
        if self._downstream_rate_override is not None:
            return self._downstream_rate_override
        if self._shape_config is not None:
            return self._shape_config.downstream_rate
        return 0.10

    def _get_keep_alive_rate(self) -> float:
        if self._keep_alive_rate_override is not None:
            return self._keep_alive_rate_override
        if self._shape_config is not None:
            return self._shape_config.keep_alive_rate
        return 0.03

    def _get_usage_distribution(self) -> tuple[float, float, float, float]:
        if self._shape_config is not None:
            return self._shape_config.usage_distribution
        return (0.40, 0.20, 0.15, 0.25)

    def _get_age_distribution(self) -> tuple[float, float, float]:
        if self._shape_config is not None:
            return self._shape_config.age_distribution
        return (0.70, 0.20, 0.10)

    def _table_effective_seed(self, table: str) -> int:
        """Derive deterministic seed from base seed + table name (stable across runs)."""
        # Use sha256 of "<seed>:<table>" to avoid Python hash randomization.
        digest = hashlib.sha256(f"{self.seed}:{table}".encode()).hexdigest()
        # Use first 8 hex chars as int, xor with base seed for extra mixing
        return self.seed ^ int(digest[:8], 16)

    def _reuse_state_for_default_table(self, table: str, state: _DuckDBTableState) -> None:
        """Reuse a fresh state for the default table when it names the same table."""
        if table != self.table_name and self.table_name not in self._table_states:
            # When requested table is qualified (e.g. main.foo) and default
            # is unqualified (foo) that resolves to same physical table, don't
            # try to create it again — reuse the state we just built.
            try:
                if _normalized_table_name(self._conn, table) == _normalized_table_name(
                    self._conn, self.table_name
                ):
                    self._table_states[self.table_name] = state
                else:
                    # Initialize default table as well if first request was for another table
                    # to keep fingerprint stable for default
                    self._ensure_initialized_for_table(self.table_name)
            except Exception as exc:
                logger.debug("Failed to normalize table names for default reuse check: %s", exc)
                # Fallback: try to init default, let _table_exists guard real collisions
                try:
                    self._ensure_initialized_for_table(self.table_name)
                except RuntimeError:
                    # If default already exists as physical table we just created, reuse
                    if _normalized_table_name(self._conn, table) == _normalized_table_name(
                        self._conn, self.table_name
                    ):
                        self._table_states[self.table_name] = state
                    else:
                        raise

    def _ensure_initialized_for_table(self, table: str) -> _DuckDBTableState:
        """Ensure synthetic data exists for `table`, generating if needed.

        Returns the per-table state dict.
        """
        # Validate identifier eagerly
        quoted = _quote_qualified_table(table)

        # Table-scoped cleanup: new tables start empty, not inheriting global cleaned
        if table not in self._already_cleaned_by_table:
            self._already_cleaned_by_table[table] = set()

        if table in self._table_states:
            return self._table_states[table]

        # First-time for this table: generate deterministic data keyed by table
        effective_seed = self._table_effective_seed(table)
        rng = random.Random(effective_seed)

        reference_today = self._scan_today if self._scan_today is not None else date.today()
        all_columns: list[str] = []

        include_pii = True
        include_protected = True
        if self._shape_config is not None:
            include_pii = self._shape_config.include_pii
            include_protected = self._shape_config.include_protected

        all_names, pii_only_forced = _generate_column_names(
            rng, self.num_columns, include_protected, include_pii
        )
        all_columns = all_names

        usage_dist = self._get_usage_distribution()
        age_dist = self._get_age_distribution()
        downstream_rate = self._get_downstream_rate()
        keep_alive_rate = self._get_keep_alive_rate()

        metadata, downstream, owners, keep_alive, columns_def = _generate_column_metadata(
            all_names,
            rng,
            table,
            reference_today,
            usage_dist,
            age_dist,
            downstream_rate,
            keep_alive_rate,
            pii_only_forced,
            self._keep_alive_input,
        )

        _create_physical_table(self._conn, table, quoted, all_names, columns_def, metadata)

        state: _DuckDBTableState = {
            "all_columns": all_columns,
            "columns_metadata": metadata,
            "downstream": downstream,
            "owners": owners,
            "keep_alive": keep_alive,
            "creation_reference_date": reference_today,
            "quoted": quoted,
            "rng_seed": effective_seed,
        }
        self._table_states[table] = state

        self._reuse_state_for_default_table(table, state)

        return state

    def set_scan_context(self, context: ScanContext) -> None:
        """Anchor seeded ages to the scan's day; re-anchor older states.

        A state built before the context, or for a previous scan,
        keeps its seeded ages: every creation date shifts by the day
        delta, so the scan judges the seeded ages against its own
        day. Without a context (direct use), states anchor to the day
        they are built.
        """
        today = context.today
        self._scan_today = today
        seen: set[int] = set()
        for state in self._table_states.values():
            # The default table may alias another table's state.
            if id(state) in seen:
                continue
            seen.add(id(state))
            delta = today - state["creation_reference_date"]
            if not delta:
                continue
            for meta in state["columns_metadata"].values():
                try:
                    created = date.fromisoformat(meta.created_date)
                except ValueError:
                    continue
                meta.created_date = (created + delta).isoformat()
            state["creation_reference_date"] = today

    # SchemaProvider — table-keyed; the demo declares no kind
    # distinction, so kind stays at the default.
    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        """Schema columns; see ``SchemaProvider``."""
        state = self._ensure_initialized_for_table(table)
        metadata = state["columns_metadata"]
        return [
            SchemaColumn(
                name=name,
                data_type=known_or_unknown(
                    metadata[name].data_type if name in metadata else None, "not reported"
                ),
            )
            for name in state["all_columns"]
        ]

    # UsageProvider
    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        """Usage metadata; see ``UsageProvider``."""
        state = self._ensure_initialized_for_table(table)
        return [
            ColumnReport(
                name=meta.name,
                table=meta.table,
                query_count=known_or_unknown(meta.query_count, "not reported"),
                created_on=Known(date.fromisoformat(meta.created_date)),
                data_type=known_or_unknown(meta.data_type, "not reported"),
            )
            for meta in state["columns_metadata"].values()
        ]

    # LineageProvider
    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        """Downstream consumers; see ``LineageProvider``."""
        state = self._ensure_initialized_for_table(table)
        if column not in state["all_columns"]:
            return Failed(f"unknown column {table}.{column} — cannot determine lineage")
        return Known(state["downstream"].get(column, []))

    # OwnerProvider
    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        """Team; see ``OwnerProvider``."""
        state = self._ensure_initialized_for_table(table)
        return known_or_unknown(state["owners"].get(column), "unknown column")

    # KeepAliveProvider — table-scoped via per-table state
    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        """Keep-alive check; see ``KeepAliveProvider``."""
        state = self._ensure_initialized_for_table(table)
        return Known(column in state["keep_alive"])

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[str]]:
        """Keep-alive tags; see ``KeepAliveProvider``."""
        state = self._ensure_initialized_for_table(table)
        return Known(state["keep_alive"].get(column, []))

    # CleanupListProvider — table-scoped via per-table state
    # Schema is table-keyed; cleanup is table-keyed too, so t2
    # does not return t1's columns, and cleanup state recorded for one table does
    # not block a same-named column in another.
    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        """Cleanup-list membership; see ``CleanupListProvider``."""
        self._ensure_initialized_for_table(table)
        return Known(column in self._already_cleaned_by_table[table])

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        """Cleanup-list version; see ``CleanupListVersionProvider``."""
        self._ensure_initialized_for_table(table)
        return (
            Known("v1")
            if column in self._already_cleaned_by_table[table]
            else Unknown("not on the cleanup list")
        )

    def get_metadata_map(self, table: str | None = None) -> dict[str, _DemoColumn]:
        """Column metadata map for a table, or the default table."""
        state = self._ensure_initialized_for_table(table or self.table_name)
        return dict(state["columns_metadata"])

    def get_determinism_fingerprint(self, table: str | None = None) -> str:
        """Fingerprint for verifying determinism.

        The fingerprint hashes ``age_days`` from the seeded RNG, never the
        ISO string, so the same seed gives the same fingerprint across
        days. Age counts from the stored creation reference date. If
        table is given, fingerprint that table's data.
        """
        state = self._ensure_initialized_for_table(table or self.table_name)
        all_cols = state["all_columns"]
        meta_map = state["columns_metadata"]
        owners = state["owners"]
        downstream = state["downstream"]
        keep_alive = state["keep_alive"]
        ref_date = state["creation_reference_date"]

        h = hashlib.sha256()
        for name in all_cols:
            meta = meta_map[name]
            try:
                created = date.fromisoformat(meta.created_date)
                age_days = (ref_date - created).days
            except Exception:
                # An unparsable date reads as newborn (fail closed).
                age_days = 0
            owner_val = meta.owner or owners.get(name, "unknown")
            downstream_key = ",".join(sorted(downstream.get(name, [])))
            keep_alive_key = ",".join(sorted(keep_alive.get(name, [])))
            h.update(
                f"{name}:{meta.query_count}:{age_days}:{meta.data_type}:{owner_val}:{downstream_key}:{keep_alive_key}".encode(),
            )
        return h.hexdigest()[:32]

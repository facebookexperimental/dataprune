# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Table metadata record for the Snowflake adapter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from dataprune.adapters.protocols import Failed, Known, SchemaColumn, SourceValue, Unknown
from dataprune.adapters.snowflake.connection import ConnectionMixin, _strict_flag
from dataprune.adapters.snowflake.errors import SnowflakeAdapterError
from dataprune.adapters.snowflake.identifiers import (
    _canonical_fqn,
    _parse_created,
    _split_table,
    canonical_table_name,
)
from dataprune.adapters.snowflake.statements import (
    _account_usage_probe_query,
    _columns_query,
    _Query,
    _table_meta_query,
)
from dataprune.core.models import is_placeholder_timestamp

# The unreadable-IS_DYNAMIC schema warning. scan_warning_key
# matches it by exact equality (joined per-table strings stay
# usage-quality), so the text lives in this one constant.
_UNREADABLE_DYNAMIC_WARNING = (
    "column kind unknown: the IS_DYNAMIC flag could not be read; every column is kept"
)


@dataclass
class _TableMeta:
    """Cached table description: type, engine flags, usage visibility.

    ``created_unknown`` / ``last_ddl_unknown`` mark tri-state
    evidence: a placeholder or unparseable timestamp is unknown
    (``created`` / ``last_ddl`` is None and the flag is set). A
    genuine NULL LAST_DDL is known-absent (None with the flag
    clear), the documented clone-arrival state; a NULL CREATED
    has no documented meaning and is unknown. The proof treats
    unknown as possibly changed.
    """

    db: str
    sch: str
    name: str
    table_type: str | None
    # None means unknown: an unreadable engine flag must refuse
    # (usage UNKNOWN, column kind unknown), never read as absent.
    is_dynamic: bool | None = False
    is_hybrid: bool | None = False
    is_iceberg: bool | None = False
    in_account_usage: bool = True
    created: datetime | None = None
    last_ddl: datetime | None = None
    created_unknown: bool = False
    last_ddl_unknown: bool = False
    schema_evolution: bool | None = None


def _evidence_time(cell: object) -> tuple[datetime | None, bool]:
    """One TABLES timestamp cell as (value, unknown).

    A NULL cell is known-absent (the LAST_DDL clone-arrival
    reading; ``_parse_tables_row`` overrides it for CREATED). A
    placeholder sentinel (epoch 0 and similar) or a
    present-but-unparseable cell is unknown: damaged metadata
    must not read as "no DDL since the cutoff".
    """
    if cell is None:
        return None, False
    parsed = _parse_created(cell)
    if parsed is None or is_placeholder_timestamp(parsed):
        return None, True
    return parsed, False


def _parse_tables_row(
    cells: tuple[object, ...],
) -> tuple[str | None, datetime | None, bool, datetime | None, bool]:
    """One TABLES row as (type, CREATED, unknown, LAST_DDL, unknown).

    The single parse for the meta build and the recency re-read,
    so both read type and tri-state timestamps the same way. A
    missing cell is unreadable evidence (unknown). Only a NULL
    LAST_DDL is known-absent (clone arrival); a NULL CREATED is
    unknown, since only LAST_DDL has a documented NULL state.
    """
    table_type = str(cells[0]) if cells and cells[0] is not None else None
    if len(cells) > 1 and cells[1] is not None:
        created, created_unknown = _evidence_time(cells[1])
    else:
        created, created_unknown = None, True
    last_ddl, last_ddl_unknown = _evidence_time(cells[2]) if len(cells) > 2 else (None, True)
    return table_type, created, created_unknown, last_ddl, last_ddl_unknown


class SchemaMixin(ConnectionMixin):
    """Schema reads: table meta, columns, kinds, warnings.

    Host attributes: table_name; caches _table_meta_cache, _columns_cache.
    Host methods: _prefetch_reads, _discard_prefetch_table,
    _prefetch_table_after_meta (prefetch orchestration stays on the host).
    """

    table_name: str
    _table_meta_cache: dict[str, _TableMeta]
    _columns_cache: dict[
        tuple[str, str, str], tuple[list[str], dict[str, str | None], dict[str, str]]
    ]

    def _prefetch_reads(self, queries: list[_Query], *, table: str, retain: bool = False) -> None:
        """Host-provided prefetch submission."""

    def _discard_prefetch_table(self, table: str) -> None:
        """Host-provided discard of a finished table's speculative reads."""

    def _prefetch_table_after_meta(self, meta: _TableMeta) -> None:
        """Host-provided wave-2 prefetch, submitted once meta is built."""

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    def _table_meta(self, table: str) -> _TableMeta:
        """Describe ``table``: type, engine flags, account-usage visibility.

        Cached per table: schema, kind, usage, lineage and recency all
        need it within one scan. Views are refused outright (scan the
        base table instead); hybrid/Iceberg/shared tables are flagged
        for UNKNOWN usage downstream.
        """
        key = table or self.table_name
        cached = self._table_meta_cache.get(key)
        if cached is not None:
            return cached
        db, sch, name = _split_table(key, self.database, self.schema)
        # A new table starts here: drop the previous table's unconsumed
        # speculative reads (its consumed ones are already popped).
        table_key = _canonical_fqn(db, sch, name)
        if self._prefetch_current_table is not None and self._prefetch_current_table != table_key:
            self._discard_prefetch_table(self._prefetch_current_table)
        self._prefetch_current_table = table_key
        # Session setup completes on this thread before any worker runs:
        # _connect() is idempotent, and the first _fetch below would call
        # it anyway. Workers then share the established connection.
        if self._prefetch is not None:
            self._connection_for_read()
            self._prefetch_table_meta(db, sch, name)
        rows = self._fetch(*_table_meta_query(db, sch, name))
        if not rows or not rows[0]:
            raise SnowflakeAdapterError(
                f"Table {db}.{sch}.{name} not found in INFORMATION_SCHEMA.TABLES",
            )
        cells = rows[0]
        table_type, created, created_unknown, last_ddl, last_ddl_unknown = _parse_tables_row(cells)
        if (table_type or "").upper() == "VIEW":
            raise SnowflakeAdapterError(
                f"Table {db}.{sch}.{name} is a VIEW: views can't be scanned — "
                "scan the base table instead.",
            )
        usage_rows = self._fetch(*_account_usage_probe_query(db, sch, name))
        meta = _TableMeta(
            db=db,
            sch=sch,
            name=name,
            table_type=table_type,
            is_dynamic=_strict_flag(cells[3] if len(cells) > 3 else None),
            is_hybrid=_strict_flag(cells[4] if len(cells) > 4 else None),
            is_iceberg=_strict_flag(cells[5] if len(cells) > 5 else None),
            in_account_usage=bool(usage_rows),
            created=created,
            last_ddl=last_ddl,
            created_unknown=created_unknown,
            last_ddl_unknown=last_ddl_unknown,
        )
        self._table_meta_cache[key] = meta
        # A VIEW refusal above already returned: wave 2 runs only for a
        # table the scan will actually evaluate.
        self._prefetch_table_after_meta(meta)
        return meta

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        """Every column of ``table`` with its storage kind."""
        meta = self._table_meta(table)
        # Materialized views, external tables and dynamic tables compute
        # their columns (derived); base tables store them (native). An
        # unreadable IS_DYNAMIC makes the kind Failed, which core reads
        # as unknown, so the column-kind guard keeps the column. Plain
        # views never reach here: _table_meta refuses them outright.
        table_type = (meta.table_type or "").upper()
        if meta.is_dynamic is None:
            # Name the damaged cell: the guard warning alone would
            # not say why every kind is unknown.
            self._warn(table, _UNREADABLE_DYNAMIC_WARNING)
        if table_type in ("MATERIALIZED VIEW", "EXTERNAL TABLE") or meta.is_dynamic is True:
            kind: SourceValue[str] = Known("derived")
        elif meta.is_dynamic is None:
            kind = Failed("the IS_DYNAMIC flag could not be read")
        else:
            kind = Known("native")
        names, types, malformed = self._columns_and_types(table)
        if not names:
            raise SnowflakeAdapterError(
                f"Table {meta.db}.{meta.sch}.{meta.name} has no columns "
                "in INFORMATION_SCHEMA.COLUMNS",
            )
        columns = []
        for name in names:
            if name in malformed:
                data_type: SourceValue[str] = Failed(malformed[name])
            else:
                raw = types.get(name)
                if raw is None or not raw.strip():
                    data_type = Unknown("no DATA_TYPE reported")
                else:
                    data_type = Known(raw)
            columns.append(SchemaColumn(name=name, kind=kind, data_type=data_type))
        return columns

    def _columns_and_types(
        self, table: str
    ) -> tuple[list[str], dict[str, str | None], dict[str, str]]:
        """Column names, types, and malformed-type reasons, fetched once and cached.

        A row too short to have a DATA_TYPE cell, or whose DATA_TYPE
        is not text, is malformed, not untyped: its name maps to the
        reason in the third element, so the schema reports Failed
        instead of Unknown or an invented type for it.
        """
        meta = self._table_meta(table)
        key = (meta.db, meta.sch, meta.name)
        cached = self._columns_cache.get(key)
        if cached is not None:
            return cached
        rows = self._fetch(*_columns_query(meta))
        names: list[str] = []
        types: dict[str, str | None] = {}
        malformed: dict[str, str] = {}
        for row in rows:
            if not row or row[0] is None:
                continue
            name = str(row[0])
            names.append(name)
            if len(row) < 2:
                malformed[name] = "malformed INFORMATION_SCHEMA.COLUMNS row: no DATA_TYPE cell"
                continue
            raw = row[1]
            if raw is None or isinstance(raw, str):
                types[name] = raw
            else:
                malformed[name] = "malformed INFORMATION_SCHEMA.COLUMNS row: DATA_TYPE is not text"
        self._columns_cache[key] = (names, types, malformed)
        return names, types, malformed

    def get_schema_warnings(self) -> dict[str, str]:
        """Warnings gathered during resolution, keyed by table (printed by scan)."""
        return {table: "; ".join(messages) for table, messages in self._schema_warnings.items()}

    # ------------------------------------------------------------------
    # Prefetch waves: batches of independent reads submitted together.
    # Each wave is submitted at the decision point where every read in
    # it is known-independent; consumption still happens in today's
    # order, at today's points. A wave behind a gate that fails is
    # dropped, never consumed.
    # ------------------------------------------------------------------
    def _prefetch_table_meta(self, db: str, sch: str, name: str) -> None:
        """Wave 1: this table's meta reads, plus the next table's probe (lookahead).

        Lookahead is one table and probe-only: the next table in the
        scan's table list gets its slow ACCOUNT_USAGE visibility probe
        started while this table is evaluated, so the probe overlaps
        this table's evaluation. The next table's TABLES read is NOT
        prefetched: it carries CREATED/LAST_DDL, and reading it a
        whole table early would let a column added in between pass
        the age check against a stale LAST_DDL (fail-open). The probe
        is safe to read early: it only gates whether usage is
        attempted, and every proof input (LAST_DDL, COLUMNS, DDL
        history, observations) is still read at the next table's own
        start or later. Comparison is on canonical tables (see
        set_scan_context), so raw config spellings still match.
        """
        table = _canonical_fqn(db, sch, name)
        self._prefetch_reads(
            [_table_meta_query(db, sch, name), _account_usage_probe_query(db, sch, name)],
            table=table,
        )
        if table in self._scan_tables_canonical:
            index = self._scan_tables_canonical.index(table)
            if index + 1 < len(self._scan_tables_canonical):
                nxt = self._scan_tables_canonical[index + 1]
                try:
                    nparts = _split_table(nxt, self.database, self.schema)
                except SnowflakeAdapterError:
                    # A next table that cannot even be parsed is that
                    # table's own failure when the scan reaches it; it
                    # must not break this table's meta read.
                    nparts = None
                if nparts is not None:
                    ndb, nsch, nname = nparts
                    self._prefetch_reads(
                        [_account_usage_probe_query(ndb, nsch, nname)],
                        table=_canonical_fqn(ndb, nsch, nname),
                    )

    def canonical_table(self, table: str) -> str:
        """Canonical stored-name FQN for ``table`` under this adapter's defaults."""
        return canonical_table_name(table, self.database, self.schema)

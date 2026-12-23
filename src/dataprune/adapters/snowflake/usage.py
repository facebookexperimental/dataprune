# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage reads for the Snowflake adapter."""

from __future__ import annotations

from datetime import datetime, timedelta

from dataprune.adapters.protocols import ColumnReport, Known, Unknown
from dataprune.adapters.snowflake.errors import (
    SnowflakeAdapterError,
    SnowflakeUsageUnavailableError,
)
from dataprune.adapters.snowflake.identifiers import (
    _canonical_fqn,
    _match_object_name,
    _normalized_column_name,
    _split_identifier_parts,
    _stored_column_name,
)
from dataprune.adapters.snowflake.lineage import LineageMixin
from dataprune.adapters.snowflake.recency import _SentinelResult
from dataprune.adapters.snowflake.schema import _TableMeta
from dataprune.adapters.snowflake.statements import (
    _flatten_filters,
    _show_grants_query,
    _usage_aggregate_query,
    _usage_probe_query,
    _usage_sentinel_query,
)


def _usage_object_verdict(object_name: object, meta: _TableMeta) -> str:
    """How an aggregate objectName row relates to this table.

    Returns ``"count"``, ``"ignore"`` or ``"unknown"``. Exact rows
    count; fully qualified other tables are ignored; 1-/2-part endings
    and unparseable or same-object-modulo-case spellings are UNKNOWN:
    their reads might be ours, so partial counts would under-read.
    """
    if _match_object_name(object_name, meta.db, meta.sch, meta.name):
        return "count"
    if not isinstance(object_name, str):
        return "unknown"
    try:
        parts = _split_identifier_parts(object_name)
    except SnowflakeAdapterError:
        return "unknown"
    if not parts or len(parts) > 3:
        return "unknown"
    if parts[-1][0].upper() != meta.name.upper():
        return "ignore"
    if len(parts) == 3:
        higher = [text.upper() for text, _quoted in parts[:-1]]
        if higher == [meta.db.upper(), meta.sch.upper()]:
            return "unknown"
        return "ignore"
    return "unknown"


_USAGE_WINDOW_FILTER = "QUERY_START_TIME >= %s"


_USAGE_SOURCE_FILTER = "EVENT_SOURCE = 'snowflake_sql'"


class UsageMixin(LineageMixin):
    """Usage reads from ACCESS_HISTORY.

    Host attributes: cache _sentinel_cache.
    """

    _sentinel_cache: dict[int, _SentinelResult]

    def _now(self) -> datetime:
        """Host-provided now."""
        raise NotImplementedError

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        """Usage metadata for the columns of ``table`` within the window."""
        meta = self._table_meta(table)
        if meta.is_hybrid is None or meta.is_iceberg is None:
            # An unreadable flag cannot rule out another engine:
            # usage is UNKNOWN, exactly as for a known hybrid or
            # Iceberg table below.
            self._warn(
                table,
                "usage unknown: the hybrid/Iceberg flags could not be read; "
                "reads outside Snowflake SQL can't be ruled out",
            )
            return []
        if meta.is_hybrid or meta.is_iceberg:
            # Reads through other engines never land in column access
            # history: any count would under-read, so usage is UNKNOWN.
            engine = "hybrid" if meta.is_hybrid else "Iceberg"
            self._warn(
                table,
                f"usage unknown: {engine} tables miss reads made outside "
                "Snowflake SQL; counts would under-read",
            )
            return []
        try:
            membership = self._failover_membership(meta.db)
        except SnowflakeAdapterError:
            # A listing or member-read failure is reported by the
            # usage_review_reason hook as a data-source failure, as
            # today: raising here would fail the whole table instead
            # of recording a usage failure.
            pass
        else:
            if isinstance(membership, Unknown):
                self._warn(table, f"usage unknown: {membership.reason}")
                return []
        if not meta.in_account_usage:
            # Shared/imported (or newer than the usage latency): the
            # history this scan reads from is incomplete by construction.
            self._warn(
                table,
                "usage unknown: table not visible in SNOWFLAKE.ACCOUNT_USAGE.TABLES "
                "(shared/imported, or newer than the usage latency)",
            )
            return []
        # The share check runs at its serial point: reading it in wave 2
        # would widen its window (see _prefetch_usage_grants). Only
        # when the consumption site would fetch (it caches per table).
        if (meta.db, meta.sch, meta.name) not in self._shared_check_cache:
            self._prefetch_usage_grants(meta)
        shared, shared_reason = self._table_shared_out(table)
        if shared:
            # Consumer reads are invisible to the provider account: any
            # count would under-read, so usage is UNKNOWN.
            self._warn(table, shared_reason or "usage unknown: table is shared")
            return []
        # Unshared: record it so recency entry can submit the lineage
        # reads (their window starts at recency, not at usage).
        self._unshared_tables.add(_canonical_fqn(meta.db, meta.sch, meta.name))
        domain_filter, object_filter, spellings = _flatten_filters(meta)
        window_filter = _USAGE_WINDOW_FILTER
        source_filter = _USAGE_SOURCE_FILTER
        window_start = self._now() - timedelta(days=window_days)
        if self._sentinel_hit(table, window_days, window_start, window_filter, source_filter):
            return []
        probe_rows = self._access_rows(
            *_usage_probe_query(
                window_start,
                window_filter,
                source_filter,
                domain_filter,
                object_filter,
                spellings,
            )
        )
        if probe_rows:
            # Some reads hid their columns: UNKNOWN, never partial counts.
            return self._unknown_truncated(table)
        rows = self._access_rows(
            *_usage_aggregate_query(
                window_start,
                window_filter,
                source_filter,
                domain_filter,
                object_filter,
                spellings,
            )
        )
        counts: dict[str, int] = {}
        table_seen = False
        for row in rows:
            if len(row) < 3:
                raise SnowflakeUsageUnavailableError(
                    "ACCESS_HISTORY aggregate returned a short row; usage unknown",
                )
            verdict = _usage_object_verdict(row[0], meta)
            if verdict == "ignore":
                continue
            if verdict == "unknown":
                self._warn(
                    table,
                    "usage unknown: unattributable object names in the usage "
                    "window (unqualified or truncated endings); hidden reads "
                    "would under-count, never 0",
                )
                return []
            table_seen = True
            col_name = _stored_column_name(row[1])
            if col_name is None or col_name == "" or col_name == "TRUNCATED":
                raise SnowflakeUsageUnavailableError(
                    "ACCESS_HISTORY aggregate returned an unattributable "
                    "column name; usage unknown",
                )
            try:
                uses = int(row[2])
            except (TypeError, ValueError) as exc:
                raise SnowflakeUsageUnavailableError(
                    "ACCESS_HISTORY aggregate returned a non-integer count; usage unknown",
                ) from exc
            counts[col_name] = counts.get(col_name, 0) + uses
        if not table_seen:
            # No query for this table in the window: latency gap and
            # never-queried are indistinguishable, so usage is UNKNOWN.
            self._warn(
                table,
                f"usage unknown: no ACCESS_HISTORY read of this table in the "
                f"{window_days}-day usage window; a latency gap and a never-read "
                "table look the same, so no column reads as 0",
            )
            return []
        schema_columns = [c.name for c in self.get_all_columns(table)]
        schema_set = set(schema_columns)
        for history_name in counts:
            if history_name in schema_set:
                continue
            normalized = _normalized_column_name(history_name)
            matched = sorted(
                col for col in schema_columns if _normalized_column_name(col) == normalized
            )
            if matched:
                # The history name matches a stored column only
                # after trimming, unquoting, or casefolding: it
                # may be that column's reads rendered differently,
                # or another column's. Either way its usage is
                # UNKNOWN, never 0 and never credited to the match.
                self._warn(
                    table,
                    "usage unknown: access-history column name "
                    f"{history_name!r} matches stored column(s) "
                    f"{', '.join(matched)} only after trimming, unquoting, "
                    "or casefolding; counts would under-read, never 0",
                )
                return []
        return [
            ColumnReport(
                name=col,
                table=table,
                query_count=Known(counts.get(col, 0)),
            )
            for col in schema_columns
        ]

    def usage_review_reason(self, table: str) -> str | None:
        """REVIEW reason when the table's database is in a primary failover group.

        A primary FAILOVER group may have promoted: reads on the old
        primary before the promotion are invisible to this account's
        ACCESS_HISTORY, so usage counts may under-count for every
        column. The condition is permanent and structural, not a
        transient gap, so survivors route to REVIEW for a human
        decision instead of pruning. None when the database is in
        no such group, and None when membership is unknown (an empty
        member list): the unknown case is reported by
        get_column_usage, which keeps every column with a warning.
        A failed check propagates as a data-source failure, never a
        REVIEW reason: REVIEW is for positively verified membership.
        """
        meta = self._table_meta(table)
        outcome = self._failover_membership(meta.db)
        if isinstance(outcome, Known):
            return outcome.value
        return None

    def _sentinel_hit(
        self,
        table: str,
        window_days: int,
        window_start: datetime,
        window_filter: str,
        source_filter: str,
    ) -> bool:
        """Whether TRUNCATED object sentinels pollute the usage window.

        A sentinel has no usable name: it might hide this table's
        reads, so a hit reads usage UNKNOWN. Deliberately window-wide
        (no name filter): a truncated name cannot prove it belongs to
        another table. The probe runs once per scan (cached by window);
        the first hit reports the count, sample query ids and how to
        proceed, later tables point at that report.
        """
        cached = self._sentinel_cache.get(window_days)
        if cached is None:
            rows = self._access_rows(
                *_usage_sentinel_query(window_start, window_filter, source_filter)
            )
            cached = _SentinelResult(query_ids=tuple(str(row[0]) for row in rows if row and row[0]))
            self._sentinel_cache[window_days] = cached
        if not cached.query_ids:
            return False
        if cached.reported_by is None:
            cached.reported_by = table
            if len(cached.query_ids) > 10:
                count = f"more than 10 (sample: {', '.join(cached.query_ids[:10])})"
            elif len(cached.query_ids) == 1:
                count = f"1 (query id: {cached.query_ids[0]})"
            else:
                count = f"{len(cached.query_ids)} (query ids: {', '.join(cached.query_ids)})"
            self._warn(
                table,
                "usage unknown: TRUNCATED object sentinels in the usage window "
                f"({count}); ACCESS_HISTORY truncated object names/ids, hiding "
                "which tables were read — narrow the usage window past these "
                "queries or re-run after they age out; counts from this window "
                "would under-count, never 0",
            )
        else:
            self._warn(
                table,
                f"usage unknown: same truncated ACCESS_HISTORY window reported on "
                f"{cached.reported_by}; counts from this window would under-count",
            )
        return True

    def _unknown_truncated(self, table: str) -> list[ColumnReport]:
        """Whole-table UNKNOWN: a row for this table hid its column reads."""
        self._warn(
            table,
            "usage unknown: truncated or malformed column info in "
            "ACCESS_HISTORY; counts would under-read, never 0",
        )
        return []

    def _prefetch_usage_grants(self, meta: _TableMeta) -> None:
        """The share check, submitted at usage entry (its serial point).

        Reading it in wave 2 would widen its window: a grant to a
        share landing between the early read and usage would be
        missed, and consumer reads would under-count. Submitted
        here, it still overlaps the usage reads already in flight.
        """
        self._prefetch_reads(
            [_show_grants_query(meta)],
            table=_canonical_fqn(meta.db, meta.sch, meta.name),
        )

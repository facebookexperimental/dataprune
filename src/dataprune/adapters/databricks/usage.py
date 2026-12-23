# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage counts from Unity Catalog column lineage.

Column lineage records columns that flow into a query's output or target:
projected, aggregated, and grouped columns and function arguments. It
does not record columns used only in filters, join keys, MERGE-ON
conditions, or unused CTE columns, so a zero count means "no recorded
projection reads", never "unused": guard survivors route to REVIEW
through ``usage_review_reason``, never to PRUNE.
"""

from __future__ import annotations

import unicodedata

from dataprune.adapters.databricks.connection import DatabricksAdapterError
from dataprune.adapters.databricks.safety import SafetyMixin, coerce_int
from dataprune.adapters.databricks.schema import TableMeta
from dataprune.adapters.databricks.statements import USAGE_READ_EVENTS_SQL, USAGE_READS_SQL
from dataprune.adapters.protocols import ColumnReport, Known

USAGE_REVIEW_REASON = (
    "Unity Catalog lineage records projection reads only; it does not record "
    "filter-only, join-key, MERGE-ON, or unused-CTE columns, so a zero count "
    "means no recorded projection reads, not unused."
)


def _per_char_case_match(left: str, right: str) -> bool:
    """True when each character matches under per-character upper/lower."""
    if len(left) != len(right):
        return False
    return all(a.upper() == b.upper() or a.lower() == b.lower() for a, b in zip(left, right))


def _loose_match(name: str, stored_names: list[str]) -> bool:
    """True when ``name`` matches a stored column only under a looser key.

    Looser keys are NFKC + casefold, or per-character upper/lower. Either
    means the name may name a stored column the casefold match missed, so
    the table reads UNKNOWN instead of crediting or ignoring the row.
    """
    folded = unicodedata.normalize("NFKC", name).casefold()
    for stored in stored_names:
        if unicodedata.normalize("NFKC", stored).casefold() == folded:
            return True
        if _per_char_case_match(name, stored):
            return True
    return False


class UsageMixin(SafetyMixin):
    """Usage from Unity Catalog lineage events."""

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        """Distinct lineage events per column, or UNKNOWN (``[]``)."""
        if isinstance(window_days, bool) or not isinstance(window_days, int) or window_days < 1:
            raise DatabricksAdapterError(
                f"Invalid window_days={window_days!r}: expected a positive integer.",
            )
        meta = self._table_meta(table)
        reason = self._usage_gate_reason(meta, window_days)
        if reason is not None:
            self._warn(table, reason)
            return []
        names, _types = self._columns_and_types(table)
        counts, loose = self._query_counts(meta, window_days, names)
        read_events, column_less = self._query_read_events(meta, window_days)
        if read_events == 0:
            self._warn(
                table,
                f"Databricks usage is UNKNOWN for {meta.canonical}: no read events "
                f"in the last {window_days} days; a latency gap and a never-read "
                "table look the same, so no column reads as zero. Columns are kept.",
            )
            return []
        if column_less > 0:
            self._warn(
                table,
                f"Databricks usage is UNKNOWN for {meta.canonical}: {column_less} "
                f"column-less read event(s) in the last {window_days} days carried "
                "no column rows, so some reads hid their columns; the counts "
                "cannot prove any column unread. Columns are kept.",
            )
            return []
        if loose:
            joined = ", ".join(f"`{name}`" for name in sorted(loose)[:5])
            more = f" and {len(loose) - 5} more" if len(loose) > 5 else ""
            self._warn(
                table,
                f"Databricks usage is UNKNOWN for {meta.canonical}: lineage names "
                f"{joined}{more} match stored columns only under a looser key "
                "(normalization or per-character case), so the match is ambiguous; "
                "no column reads as zero. Columns are kept.",
            )
            return []
        # No per-column creation time is recorded: created_on stays
        # unreported and age is proven by the recency checkpoint instead.
        return [
            ColumnReport(
                name=name,
                table=table,
                query_count=Known(counts.get(name, 0)),
            )
            for name in names
        ]

    def usage_review_reason(self, table: str) -> str | None:
        """The lineage counts are partial evidence: survivors go to REVIEW."""
        del table
        return USAGE_REVIEW_REASON

    def _query_counts(
        self, meta: TableMeta, window_days: int, stored: list[str]
    ) -> tuple[dict[str, int], set[str]]:
        """Per-column event counts plus loose-only lineage names.

        Counts are summed across spellings (casefold match, or the leading
        component before a dot). A lineage name matching nothing is an old
        name (dropped or renamed) and is ignored. Malformed rows raise.
        """
        rows = self._fetch(
            USAGE_READS_SQL,
            {
                "days": window_days,
                "fqn": meta.canonical,
                "scan_epoch": self._scan_epoch(),
            },
        )
        folded = {name.casefold(): name for name in stored}
        counts: dict[str, int] = {}
        loose: set[str] = set()
        for row in rows:
            if len(row) != 2:
                raise DatabricksAdapterError(
                    "Usage query returned a row outside the documented shape; refusing to scan."
                )
            name, reads_raw = row
            if not isinstance(name, str) or not name:
                raise DatabricksAdapterError(
                    "Usage query returned a NULL or empty source_column_name; refusing to scan."
                )
            reads = coerce_int(reads_raw, "reads", source="Usage query")
            if reads < 0:
                raise DatabricksAdapterError(
                    f"Usage query returned a negative count {reads}; refusing to scan."
                )
            key = name.casefold()
            if key in folded:
                counts[folded[key]] = counts.get(folded[key], 0) + reads
                continue
            head = name.split(".", 1)[0] if "." in name else None
            if head is not None and head.casefold() in folded:
                target = folded[head.casefold()]
                counts[target] = counts.get(target, 0) + reads
                continue
            if _loose_match(name, stored) or (head is not None and _loose_match(head, stored)):
                loose.add(name)
        return counts, loose

    def _query_read_events(self, meta: TableMeta, window_days: int) -> tuple[int, int]:
        """(read events, column-less reads); the aggregate returns one row."""
        rows = self._fetch(
            USAGE_READ_EVENTS_SQL,
            {
                "days": window_days,
                "fqn": meta.canonical,
                "scan_epoch": self._scan_epoch(),
            },
        )
        if len(rows) != 1:
            raise DatabricksAdapterError(
                f"Usage read-events query returned {len(rows)} rows; expected "
                "exactly one; refusing to scan."
            )
        row = rows[0]
        if len(row) != 2:
            raise DatabricksAdapterError(
                "Usage read-events query returned a row outside the documented "
                "shape; refusing to scan."
            )
        read_events = coerce_int(row[0], "read_events", source="Usage query")
        column_less = coerce_int(row[1], "column_less_reads", source="Usage query")
        if read_events < 0 or column_less < 0:
            raise DatabricksAdapterError(
                "Usage read-events query returned a negative count; refusing to scan."
            )
        return read_events, column_less

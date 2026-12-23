# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recency: prove column age from LAST_ALTERED, or refuse with one reason.

The proof is table-level: every current column is proven when the table,
its schema, and its catalog all satisfy the age rules, else no column
is proven and one reason covers all columns. The refusal reasons carry
no "age unknown" prefix: the recency guard adds it, except a "too recent: "
reason (a known age), which it renders as-is.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from dataprune.adapters.databricks.connection import DatabricksAdapterError
from dataprune.adapters.databricks.schema import SchemaMixin
from dataprune.adapters.databricks.statements import RECENCY_SQL
from dataprune.adapters.protocols import (
    ColumnAge,
    Failed,
    Known,
    RecencyCheckpoint,
    SourceValue,
    Unknown,
)
from dataprune.core.models import (
    MAX_PROVEN_AGE_DAYS,
    is_placeholder_timestamp,
    short_repr,
)

DAY_SECONDS = 86_400
# Age-proof fields, in row order, and their sane bound: the same
# 100-year cap as proven age. A larger reported age would overflow
# the timedeltas the proof builds, so the parse refuses it as
# corrupt data instead.
_AGE_FIELDS = (
    "t_age",
    "t_alt_age",
    "t_gap",
    "s_alt_age",
    "s_gap",
    "c_alt_age",
    "c_gap",
)
_MAX_AGE_SECONDS = MAX_PROVEN_AGE_DAYS * DAY_SECONDS
# Latest sane creation time: past it, the row's timestamps are corrupt,
# whatever the ages say.
_MAX_CREATED = datetime.max - timedelta(seconds=_MAX_AGE_SECONDS)
# Rename lookback: the usage window cap. A rename inside it would move
# earlier reads to the old name, so the proof requires no alteration
# inside it (unless the object was never altered after creation).
USAGE_LOOKBACK_DAYS = 30
# An alteration within this long of creation belongs to the creating
# script and predates the cutoff either way.
NEVER_ALTERED_TOLERANCE_SECONDS = 10
# Usage arrives with lag, so a just-altered table cannot prove yet.
ALTERATION_LAG_SECONDS = 3_600

_MISSING = "creation or alteration time missing"


def _refused(names: set[str], reason: str) -> RecencyCheckpoint:
    """One refusal for every column: a known young age, else unknown.

    A "too recent: " reason is a known age (the guard renders it
    as-is), so it reads ``Known(ColumnAge(False, note))``; any other
    refusal is ``Unknown``.
    """
    per_column: dict[str, SourceValue[ColumnAge]]
    if reason.startswith("too recent: "):
        per_column = {
            name: Known(ColumnAge(False, reason[len("too recent: ") :])) for name in names
        }
    else:
        per_column = {name: Unknown(reason) for name in names}
    return RecencyCheckpoint(columns=Known(per_column))


@dataclass
class _RecencyRow:
    """One parsed age-proof row: ages and gaps in seconds, display timestamps.

    Ages, gaps, and stamps may be None (a NULL in the row): the refusal
    function turns any None into the missing-time refusal, never a proof.
    """

    table_type: str | None
    t_age: int | None
    t_alt_age: int | None
    t_gap: int | None
    s_alt_age: int | None
    s_gap: int | None
    c_alt_age: int | None
    c_gap: int | None
    t_created: datetime | None
    t_last_altered: datetime | None


def _display_ts(value: datetime) -> str:
    """Timestamp for refusal reasons: whole seconds, else milliseconds.

    Stamps are UTC (parsed naive values are UTC, aware ones normalize
    to it), so a naive value carries a ``Z`` suffix; an aware value
    keeps its offset.
    """
    if value.microsecond:
        text = value.isoformat(timespec="milliseconds")
    else:
        text = value.isoformat(timespec="seconds")
    return text if value.tzinfo is not None else text + "Z"


def _parse_recency_row(rows: list[tuple[Any, ...]], canonical: str) -> _RecencyRow:
    """Strict row parse: exactly one row, integers for ages, datetimes for stamps.

    Anything else is a read failure (never a proof): the query's
    arithmetic cannot produce negative ages, over-cap ages,
    non-integer counts, non-timestamp display values, or a creation
    time too close to year 9999, so such a row is corrupt data.
    """
    if len(rows) != 1:
        raise DatabricksAdapterError(
            f"Table {canonical} returned {len(rows)} age-proof rows; refusing to scan.",
        )
    row = rows[0]
    if not isinstance(row, (tuple, list)) or len(row) != 10:
        raise DatabricksAdapterError(
            f"Table {canonical} returned an age-proof row outside the documented "
            "shape; refusing to scan.",
        )
    table_type = row[0]
    if table_type is not None and not isinstance(table_type, str):
        raise DatabricksAdapterError(
            f"Table {canonical} returned a non-string table type; refusing to scan.",
        )
    ages = row[1:8]
    if any(
        value is not None and (isinstance(value, bool) or not isinstance(value, int))
        for value in ages
    ):
        raise DatabricksAdapterError(
            f"Table {canonical} returned a non-integer age or gap; refusing to scan.",
        )
    if any(value is not None and value < 0 for value in ages):
        raise DatabricksAdapterError(
            f"Table {canonical} returned a negative age or gap; refusing to scan.",
        )
    for field, value in zip(_AGE_FIELDS, ages):
        if value is not None and value > _MAX_AGE_SECONDS:
            raise DatabricksAdapterError(
                f"Table {canonical} returned an out-of-range {field} "
                f"{short_repr(value)}; refusing to scan.",
            )
    stamps = row[8:10]
    if any(value is not None and not isinstance(value, datetime) for value in stamps):
        raise DatabricksAdapterError(
            f"Table {canonical} returned a non-timestamp creation or alteration "
            "time; refusing to scan.",
        )
    # Normalize stamps to UTC: the proof compares them against the
    # placeholder floor, so an aware stamp must be compared in UTC,
    # else a +14:00 stamp just under the bound overflows.
    normalized = tuple(
        stamp.astimezone(UTC).replace(tzinfo=None)
        if stamp is not None and stamp.tzinfo is not None
        else stamp
        for stamp in stamps
    )
    t_created = normalized[0]
    if t_created is not None and t_created > _MAX_CREATED:
        raise DatabricksAdapterError(
            f"Table {canonical} returned an out-of-range t_created "
            f"{short_repr(t_created)}; refusing to scan.",
        )
    return _RecencyRow(
        table_type=table_type,
        t_age=ages[0],
        t_alt_age=ages[1],
        t_gap=ages[2],
        s_alt_age=ages[3],
        s_gap=ages[4],
        c_alt_age=ages[5],
        c_gap=ages[6],
        t_created=normalized[0],
        t_last_altered=normalized[1],
    )


def _age_proof_refusal(
    parsed: _RecencyRow,
    *,
    min_age_days: int,
    schema_name: str,
    catalog_name: str,
    data_source_format: str | None,
    scan_now: datetime,
) -> str | None:
    """Refusal reason, or None when the table's age is proven.

    Checks run most specific first: a table created after the cutoff is
    also altered after it, but the creation reason says which.
    """
    table_type = (parsed.table_type or "").upper()
    if table_type != "MANAGED":
        if table_type == "EXTERNAL":
            return "EXTERNAL table: schema changes can bypass Unity Catalog"
        if table_type:
            return f"{table_type} table: schema changes can bypass Unity Catalog"
        return "table type unknown: age proof requires a MANAGED Delta table"
    if (data_source_format or "").upper() != "DELTA":
        return "MANAGED table is not Delta: age proof requires a Delta table"

    # A missing time is missing proof, whatever else the row says.
    if (
        parsed.t_age is None
        or parsed.t_alt_age is None
        or parsed.t_gap is None
        or parsed.s_alt_age is None
        or parsed.s_gap is None
        or parsed.c_alt_age is None
        or parsed.c_gap is None
        or parsed.t_created is None
        or parsed.t_last_altered is None
    ):
        return _MISSING
    t_age = parsed.t_age
    t_alt_age = parsed.t_alt_age
    t_gap = parsed.t_gap
    s_alt_age = parsed.s_alt_age
    s_gap = parsed.s_gap
    c_alt_age = parsed.c_alt_age
    c_gap = parsed.c_gap
    t_created = parsed.t_created
    t_last_altered = parsed.t_last_altered

    # Epoch 0 and similar sentinels read as unknown, never proof: a
    # placeholder creation or alteration time inflates the ages, so
    # the proof cannot rely on them.
    if is_placeholder_timestamp(t_created) or is_placeholder_timestamp(t_last_altered):
        return "creation or alteration time predates the 1990-01-01 floor (placeholder)"
    # Container last-altered times are not returned, but the scan
    # instant is known: implied = scan_now - alt_age. A container
    # whose implied last-altered predates the floor has both
    # timestamps at a placeholder (its gap is zero and its age is
    # inflated), so it reads as unknown too.
    for label, alt_age in (("schema", s_alt_age), ("catalog", c_alt_age)):
        implied = scan_now - timedelta(seconds=alt_age)
        if is_placeholder_timestamp(implied):
            return (
                f"{label} last-altered {_display_ts(implied)} "
                "predates the 1990-01-01 floor (placeholder)"
            )

    cutoff = min_age_days * DAY_SECONDS
    # Only reachable when the cutoff is below the 30-day cap (above it the
    # cutoff check already fired), so the lookback here is always 30 days.
    lookback = max(cutoff, USAGE_LOOKBACK_DAYS * DAY_SECONDS)
    if t_age < cutoff:
        # Known age, not unknown: the guard renders a "too recent: "
        # reason as-is instead of prefixing "age unknown: ".
        return f"too recent: table created {_display_ts(t_created)}, newer than the {min_age_days}d cutoff"
    if t_alt_age < cutoff:
        return f"table altered {_display_ts(t_last_altered)}, after the cutoff"
    if t_alt_age < lookback and t_gap > NEVER_ALTERED_TOLERANCE_SECONDS:
        return (
            f"table altered {_display_ts(t_last_altered)}, inside the "
            "30-day usage lookback; a rename would move earlier "
            "reads to the old name"
        )
    # Implied whenever min_age_days >= 1 (the cutoff check already forces
    # the alteration age past the lag), but stays explicit.
    if t_alt_age <= ALTERATION_LAG_SECONDS:
        return f"table altered {_display_ts(t_last_altered)}, inside the last hour"
    # The age row carries no container alteration timestamps, so these
    # reasons name the container and the rule, not the alteration time.
    if s_alt_age < lookback and s_gap > NEVER_ALTERED_TOLERANCE_SECONDS:
        return f"schema {schema_name} altered inside the lookback"
    if c_alt_age < lookback and c_gap > NEVER_ALTERED_TOLERANCE_SECONDS:
        return f"catalog {catalog_name} altered inside the lookback"
    return None


class RecencyMixin(SchemaMixin):
    """Recency checkpoints from alteration times."""

    age_proof: bool

    def get_recency_checkpoint_columns(self, table: str, min_age_days: int) -> RecencyCheckpoint:
        """Prove every column old enough, or refuse all with one reason.

        ``min_age_days`` <= 0 is vacuous: every current column is proven.
        Otherwise the proof runs one age query per table. A proven proof
        is ``Known`` with ``Known(ColumnAge(True))`` per column; a refused
        proof is ``Known`` with ``Unknown(<reason>)`` per column, except a
        "too recent: " reason (a known young age), which reads
        ``Known(ColumnAge(False, note))``. Only a failed read is
        ``Failed(code="checkpoint_query_failed")``.
        """
        if isinstance(min_age_days, bool) or not isinstance(min_age_days, int):
            raise DatabricksAdapterError(
                f"Invalid min_age_days={min_age_days!r}: expected an integer.",
            )
        try:
            names = {c.name for c in self.get_all_columns(table)}
        except DatabricksAdapterError as exc:
            return RecencyCheckpoint(
                columns=Failed(
                    f"Recency checkpoint unavailable — table lookup failed: {exc}",
                    code="checkpoint_query_failed",
                )
            )
        # The vacuous proof needs no age query, so it holds even with the
        # proof disabled: min_age_days <= 0 proves every current column.
        if min_age_days <= 0:
            return RecencyCheckpoint(
                columns=Known({name: Known(ColumnAge(True)) for name in names})
            )
        if not self.age_proof:
            return RecencyCheckpoint(
                columns=Known(
                    dict.fromkeys(
                        names,
                        Unknown("age proof disabled: age_proof option is off"),
                    )
                )
            )
        try:
            meta = self._table_meta(table)
            rows = self._fetch(
                RECENCY_SQL,
                {
                    "cat": meta.catalog,
                    "sch": meta.schema,
                    "tbl": meta.name,
                    "scan_epoch": self._scan_epoch(),
                },
            )
        except DatabricksAdapterError as exc:
            return RecencyCheckpoint(
                columns=Failed(
                    f"Recency checkpoint unavailable — age query failed: {exc}",
                    code="checkpoint_query_failed",
                )
            )
        try:
            parsed = _parse_recency_row(rows, meta.canonical)
        except DatabricksAdapterError as exc:
            return RecencyCheckpoint(
                columns=Failed(
                    f"Recency checkpoint unavailable — age query failed: {exc}",
                    code="checkpoint_query_failed",
                )
            )
        refusal = _age_proof_refusal(
            parsed,
            min_age_days=min_age_days,
            schema_name=meta.schema,
            catalog_name=meta.catalog,
            data_source_format=meta.data_source_format,
            scan_now=self._now(),
        )
        if refusal is None:
            return RecencyCheckpoint(
                columns=Known({name: Known(ColumnAge(True)) for name in names})
            )
        return _refused(names, refusal)

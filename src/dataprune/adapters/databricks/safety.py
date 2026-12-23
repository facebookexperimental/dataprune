# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage gates: table type, shares, lineage coverage, preflight.

Each gate failure means UNKNOWN, never zero: ``get_column_usage`` returns
``[]`` plus a warning naming the cause and the remedy. Query failures are
not gates: they raise, so a misconfigured scan exits 1 instead of
reporting every column UNKNOWN.

Gate order is table type, shares, coverage. The preflight (coverage plus
the share proof) runs once per scan before the gates, so a permission,
missing-schema or timeout failure raises even when an earlier gate would
have fired: that is a scan-configuration failure, not a per-table UNKNOWN.
The share helpers are reused by lineage, which needs the same proof and
membership answers.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Any

from dataprune.adapters.databricks.connection import DatabricksAdapterError
from dataprune.adapters.databricks.schema import SchemaMixin, TableMeta
from dataprune.adapters.databricks.statements import (
    COVERAGE_SQL,
    SHARE_MEMBERSHIP_SQL,
    USE_SHARE_PROOF_SQL,
)


@dataclass(frozen=True)
class CoverageResult:
    """One coverage verdict: whether lineage covers the window."""

    covered: bool
    first_event: _dt.datetime | _dt.date | None
    window_start: _dt.datetime | _dt.date


def _coerce_bool(value: Any, what: str) -> bool:
    """A server boolean: only the recorded bool type is accepted."""
    if isinstance(value, bool):
        return value
    raise DatabricksAdapterError(
        f"Lineage coverage query returned a non-boolean {what}={value!r}; refusing to scan."
    )


def coerce_int(value: Any, what: str, *, source: str = "Share query") -> int:
    """A server count: only the recorded int type is accepted."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatabricksAdapterError(
            f"{source} returned a non-integer {what}={value!r}; refusing to scan."
        )
    return value


def _coerce_instant(value: Any, what: str) -> _dt.datetime | _dt.date | None:
    """A server timestamp: NULL stays None, anything else must parse."""
    if value is None:
        return None
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value
    if isinstance(value, str):
        try:
            return _dt.datetime.fromisoformat(value)
        except ValueError as exc:
            raise DatabricksAdapterError(
                f"Lineage coverage query returned an unparsable {what}={value!r}; refusing to scan."
            ) from exc
    raise DatabricksAdapterError(
        f"Lineage coverage query returned a non-timestamp {what}={value!r}; refusing to scan."
    )


def _format_instant(value: _dt.datetime | _dt.date) -> str:
    """A stable instant for a gate reason."""
    if isinstance(value, _dt.datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    return value.isoformat()


def _preflight_error(exc: DatabricksAdapterError) -> DatabricksAdapterError:
    """The access-probe failure with the grant remedy for its cause."""
    text = str(exc)
    upper = text.upper()
    if "PERMISSION_DENIED" in upper or "INSUFFICIENT_PERMISSIONS" in upper:
        return DatabricksAdapterError(
            "Databricks usage preflight needs USE CATALOG on `system` and "
            "USE SCHEMA, SELECT on `system.access` for the scan principal; "
            f"grant them and re-run: {text}"
        )
    if "TABLE_OR_VIEW_NOT_FOUND" in upper:
        return DatabricksAdapterError(
            "Databricks usage preflight cannot see `system.access`; system schemas "
            "in state MANAGED are already enabled — check USE CATALOG on `system` "
            f"and USE SCHEMA, SELECT on `system.access`: {text}"
        )
    return exc


class SafetyMixin(SchemaMixin):
    """Preflight caching plus the usage gates, over ``SchemaMixin``."""

    def _cached_share_proof(self) -> bool | None:
        # One share-proof cache, shared with lineage: the preflight
        # writes it, and a standalone lineage read populates it when
        # the preflight has not run.
        return self._scope.use_share

    def _cached_coverage(self, window_days: int) -> CoverageResult | None:
        return self._scope.coverage.get(window_days)

    def _ensure_preflight(self, window_days: int) -> None:
        """Run the once-per-scan probes.

        The coverage probe runs first, so a missing ``system.access``
        grant reports its own remedy.
        """
        if self._cached_coverage(window_days) is None:
            self._scope.coverage[window_days] = self._query_coverage(window_days)
        if self._cached_share_proof() is None:
            self._scope.use_share = self._query_share_proof()

    def _query_coverage(self, window_days: int) -> CoverageResult:
        """One coverage verdict; the aggregate always returns exactly one row."""
        try:
            rows = self._fetch(
                COVERAGE_SQL, {"days": window_days, "scan_epoch": self._scan_epoch()}
            )
        except DatabricksAdapterError as exc:
            raise _preflight_error(exc) from exc
        if len(rows) != 1:
            raise DatabricksAdapterError(
                f"Lineage coverage query returned {len(rows)} rows; expected exactly "
                "one; refusing to scan."
            )
        row = rows[0]
        if len(row) != 3:
            raise DatabricksAdapterError(
                "Lineage coverage query returned a row outside the documented shape; "
                "refusing to scan."
            )
        covered_raw, first_raw, window_raw = row
        first_event = _coerce_instant(first_raw, "first_event")
        window_start = _coerce_instant(window_raw, "window_start")
        if window_start is None:
            raise DatabricksAdapterError(
                "Lineage coverage query returned a missing window start; refusing to scan."
            )
        if covered_raw is None:
            if first_event is not None:
                raise DatabricksAdapterError(
                    "Lineage coverage query returned no coverage verdict for recorded "
                    "events; refusing to scan."
                )
            covered = False
        else:
            covered = _coerce_bool(covered_raw, "covered")
        return CoverageResult(covered=covered, first_event=first_event, window_start=window_start)

    def _query_share_proof(self) -> bool:
        """True when a USE SHARE grant is visible for the scan principal."""
        rows = self._fetch(USE_SHARE_PROOF_SQL)
        if len(rows) != 1:
            raise DatabricksAdapterError(
                f"Share-proof query returned {len(rows)} rows; expected exactly one; "
                "refusing to scan."
            )
        row = rows[0]
        if len(row) != 1:
            raise DatabricksAdapterError(
                "Share-proof query returned a row outside the documented shape; refusing to scan."
            )
        count = coerce_int(row[0], "n")
        if count < 0:
            raise DatabricksAdapterError(
                f"Share-proof query returned a negative count {count}; refusing to scan."
            )
        return count > 0

    def _query_share_names(self, meta: TableMeta) -> list[str]:
        """Share names covering the table or its schema, sorted and deduped."""
        rows = self._fetch(
            SHARE_MEMBERSHIP_SQL,
            {"cat": meta.catalog, "sch": meta.schema, "tbl": meta.name},
        )
        names: list[str] = []
        for row in rows:
            if len(row) != 1:
                raise DatabricksAdapterError(
                    "Share-membership query returned a row outside the documented shape; "
                    "refusing to scan."
                )
            name = row[0]
            if not isinstance(name, str) or not name:
                raise DatabricksAdapterError(
                    f"Share-membership query returned a non-string share name {name!r}; "
                    "refusing to scan."
                )
            names.append(name)
        return sorted(set(names))

    def _usage_gate_reason(self, meta: TableMeta, window_days: int) -> str | None:
        """First firing gate's warning, or None when every gate passes."""
        self._ensure_preflight(window_days)
        fqn = meta.canonical
        # Gate 1: only MANAGED Delta tables have complete Unity Catalog
        # lineage. EXTERNAL tables can have readers outside the catalog,
        # FOREIGN tables are federated, shallow clones reference the
        # source's files, and non-Delta tables have no lineage at all.
        table_type = (meta.table_type or "").upper()
        data_format = (meta.data_source_format or "").upper()
        if table_type != "MANAGED" or data_format != "DELTA":
            return (
                f"Databricks usage is UNKNOWN for {fqn}: table type "
                f"{meta.table_type or 'unknown'} with format "
                f"{meta.data_source_format or 'unknown'} is not MANAGED Delta, so "
                "Unity Catalog lineage cannot prove reads complete; scan a MANAGED "
                "Delta table for verifiable usage. Columns are kept."
            )
        # Gate 2: without the USE SHARE proof, membership is unverifiable;
        # any membership means readers the catalog cannot see.
        if self._cached_share_proof() is not True:
            return (
                f"Databricks usage is UNKNOWN for {fqn}: no USE SHARE grant is "
                "visible for the scan principal, so share membership cannot be "
                "verified; grant USE SHARE on the metastore to the scan principal. "
                "Columns are kept."
            )
        shared = self._query_share_names(meta)
        if shared:
            joined = ", ".join(f"`{name}`" for name in shared)
            return (
                f"Databricks usage is UNKNOWN for {fqn}: the table is shared via "
                f"{joined}, so readers outside Unity Catalog are not recorded; "
                "remove the table and its schema from the share to make usage "
                "verifiable. Columns are kept."
            )
        # Gate 3: coverage must predate the window, or a never-read table
        # is indistinguishable from a latency gap.
        coverage = self._cached_coverage(window_days)
        if coverage is None:
            raise DatabricksAdapterError("Lineage coverage was not probed; refusing to scan.")
        if not coverage.covered:
            if coverage.first_event is None:
                return (
                    f"Databricks usage is UNKNOWN for {fqn}: lineage coverage has "
                    "no recorded events in the last 400 days, so it cannot cover "
                    f"the window starting at {_format_instant(coverage.window_start)}; "
                    "re-run once lineage events are recorded, with a window starting "
                    "after the first event. Columns are kept."
                )
            return (
                f"Databricks usage is UNKNOWN for {fqn}: lineage coverage starts "
                f"at {_format_instant(coverage.first_event)}, after the window "
                f"start {_format_instant(coverage.window_start)}; re-run with a "
                "shorter window starting after coverage begins. Columns are kept."
            )
        return None

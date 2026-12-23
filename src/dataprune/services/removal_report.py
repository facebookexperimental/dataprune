# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Removal report: how far each recommended column got, from proposal to removal.

Read-only, built from what the store already records: each column's newest recommendation, its
decision events, and the absence markers scans leave. DataPrune never runs a removal, so
"removed" means a scan after the emit no longer found the column.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from typing import Any

from dataprune.core.hold_resolver import decision_hold_event, decision_holds
from dataprune.core.recommendations import (
    DecisionAction,
    Recommendation,
    RecommendationState,
    original_hold_parts,
    retired_by_rekey,
)

# Report order: furthest along first.
BUCKETS: tuple[str, ...] = (
    "removed",
    "emitted_present",
    "emitted_not_rescanned",
    "approved",
    "undecided",
    "held",
    "kept",
)

RunTime = Callable[[str, str, str], "str | None"]
# (adapter, table) to the runs that saved the table's observations: run id to its attempt seq.
Refreshes = Callable[[str, str], "Mapping[str, int]"]


@dataclass(frozen=True)
class RemovalRow:
    """One column's place in the removal lifecycle.

    Args:
        adapter: Adapter holding the column.
        table: Table holding the column.
        column: Column name.
        bucket: One of ``BUCKETS``.
        state: Decision state of the column's newest recommendation.
        since: ISO time the column entered its bucket, or None when the store does not say.
        emitted_at: ISO time of the latest emit, or None when never emitted.
        absent_since_run_id: Run that first found the column missing, or None.
    """

    adapter: str
    table: str
    column: str
    bucket: str
    state: str
    since: str | None
    emitted_at: str | None
    absent_since_run_id: str | None


@dataclass(frozen=True)
class RemovalReport:
    """Removal lifecycle rows for the selected recommendations.

    Args:
        rows: One row per column, sorted by adapter, table, and column.
    """

    rows: list[RemovalRow]

    def counts(self) -> dict[str, int]:
        """Columns per bucket, every bucket present, in report order."""
        return {bucket: sum(1 for r in self.rows if r.bucket == bucket) for bucket in BUCKETS}

    def to_dict(self) -> dict[str, Any]:
        """JSON-shaped report: bucket counts plus one object per column."""
        return {"counts": self.counts(), "rows": [asdict(r) for r in self.rows]}


def _parsed(stamp: str | None) -> datetime | None:
    """A stored ISO timestamp, or None when missing or unreadable."""
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(stamp)
    except ValueError:
        return None


def _emitted_at(rec: Recommendation) -> str | None:
    """ISO time of the recommendation's latest emit, or None when never emitted.

    A carried emit dates by its original placement, not the carry.
    """
    emits = [original_hold_parts(e)[2] for e in rec.events if e.action == DecisionAction.EMIT]
    return emits[-1] if emits else None


def _hold_since_key(stamp: str | None) -> float:
    """Sort key for an original hold placement time; unparsable stamps sort last."""
    parsed = _parsed(stamp)
    if parsed is None:
        return float("inf")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _fresh(rec: Recommendation) -> bool:
    """Whether the recommendation is an untouched proposal: no decision since the scan opened it."""
    return rec.state == RecommendationState.PROPOSED and all(
        e.action == DecisionAction.PROPOSE for e in rec.events
    )


def _carried_emit(
    generations: Sequence[Recommendation], refreshes: Mapping[str, int], seqs: Sequence[int]
) -> str | None:
    """The emit still standing behind a column's fresh newest generation, or None.

    The schema fingerprint covers the whole table, so dropping one emitted column opens a fresh
    generation for every other column, and each later drop opens another. Walking back through
    those fresh generations to an EMITTED one finds the emit they stand behind. A generation
    opened by the column's own reappearance breaks the chain: a saved scan between the older
    generation's last sighting and the newer one's opening missed the column, and no decision
    carries to a re-added column. An unknown run fails the same way. ``seqs`` holds
    ``refreshes``' values, sorted.
    """
    newer = generations[-1]
    for older in reversed(generations[:-1]):
        if not _fresh(newer):
            return None
        seen = refreshes.get(older.last_seen_run_id or "")
        opened = refreshes.get(newer.run_id)
        if seen is None or opened is None:
            return None
        # No saved scan in between: the first one after the sighting opened the newer generation.
        after = bisect_right(seqs, seen)
        if after == len(seqs) or seqs[after] != opened:
            return None
        if older.state == RecommendationState.EMITTED:
            return _emitted_at(older)
        newer = older
    return None


def _classify(
    rec: Recommendation, carried_emit: str | None, run_time: RunTime
) -> RemovalRow | None:
    """Place a column's newest recommendation in its bucket, or None when it is not one.

    ``carried_emit`` is the emit a fresh newest generation stands behind (see
    ``_carried_emit``), or None. The store keeps a row for every scanned column; an undecided
    row the scan marked keep is not a removal recommendation.
    """
    last_change = rec.events[-1].recorded_at if rec.events else rec.created_at
    emitted_at = _emitted_at(rec)
    since: str | None = last_change
    if carried_emit is not None:
        emitted_at = carried_emit
        if rec.absent_since_run_id is not None:
            bucket = "removed"
            since = run_time(rec.absent_since_run_id, rec.adapter, rec.table)
        else:
            # A later scan opened the fresh generation, so it still found the column.
            bucket = "emitted_present"
            since = carried_emit
    elif (
        rec.state
        in (
            RecommendationState.PROPOSED,
            RecommendationState.APPROVED,
            RecommendationState.REJECTED,
        )
        and (hold := decision_hold_event(rec)) is not None
    ):
        bucket = "held"
        placed = [
            original_hold_parts(item.event)[2]
            for item in decision_holds(rec)
            if item.event is not None
        ]
        since = min(placed, key=_hold_since_key) if placed else hold.recorded_at
    elif rec.state == RecommendationState.REJECTED:
        bucket = "kept"
    elif rec.state == RecommendationState.PROPOSED:
        if (rec.scan_verdict or "").strip().lower() == "keep":
            return None
        bucket = "undecided"
    elif rec.state == RecommendationState.APPROVED:
        bucket = "approved"
    elif rec.absent_since_run_id is not None:
        # Approval and emit are withheld while a column is absent, so an emitted column that is
        # absent went missing after the emit.
        bucket = "removed"
        since = run_time(rec.absent_since_run_id, rec.adapter, rec.table)
    else:
        since = emitted_at or last_change
        seen = (
            run_time(rec.last_seen_run_id, rec.adapter, rec.table) if rec.last_seen_run_id else None
        )
        seen_at, emit_at = _parsed(seen), _parsed(emitted_at)
        # A dropped table never gets absence markers (its scan fails before saving), so "no scan
        # has seen it since the emit" is its own bucket, never "still present".
        if seen_at is not None and emit_at is not None and seen_at > emit_at:
            bucket = "emitted_present"
        else:
            bucket = "emitted_not_rescanned"
    return RemovalRow(
        adapter=rec.adapter,
        table=rec.table,
        column=rec.column,
        bucket=bucket,
        state=rec.state.value,
        # An empty stored time is unknown too, and reads like one.
        since=since or None,
        emitted_at=emitted_at,
        absent_since_run_id=rec.absent_since_run_id,
    )


def removal_report(
    recommendations: Sequence[Recommendation],
    run_time: RunTime,
    refreshes: Refreshes,
    *,
    since: date | None = None,
    until: date | None = None,
) -> RemovalReport:
    """Build the removal report for a set of recommendations.

    Undecided columns the latest scan marked keep are left out: they are not removal
    recommendations. Rows rekey retired as subsumed are left out too: their decision
    stands under the canonical spelling, which reports in their place. A column's
    newest generation sets its bucket: an older generation's
    decisions never stand for a re-added or changed column. The one exception is a fresh
    re-proposal after an emit (see ``_carried_emit``): emitted, and still present unless a
    later scan found the column missing.

    Args:
        recommendations: Recommendations to report on, any generations.
        run_time: ``(run_id, adapter, table)`` to the run's recorded ISO time, or None.
        refreshes: ``(adapter, table)`` to the runs that saved the table's observations, run
            id to attempt seq. Read only for columns with more than one generation.
        since: Keep columns that entered their bucket on or after this date; None keeps all.
        until: Keep columns that entered their bucket on or before this date; None keeps all.
            With either date set, a column whose bucket date is unknown is left out.

    Returns:
        The report, rows sorted by adapter, table, and column.
    """
    by_column: dict[tuple[str, str, str], list[Recommendation]] = {}
    for rec in recommendations:
        by_column.setdefault((rec.adapter, rec.table, rec.column), []).append(rec)
    cache: dict[tuple[str, str, str], str | None] = {}

    def cached_run_time(run_id: str, adapter: str, table: str) -> str | None:
        key = (run_id, adapter, table)
        if key not in cache:
            cache[key] = run_time(run_id, adapter, table)
        return cache[key]

    refresh_cache: dict[tuple[str, str], tuple[Mapping[str, int], list[int]]] = {}

    def cached_refreshes(adapter: str, table: str) -> tuple[Mapping[str, int], list[int]]:
        if (adapter, table) not in refresh_cache:
            runs = refreshes(adapter, table)
            refresh_cache[adapter, table] = (runs, sorted(runs.values()))
        return refresh_cache[adapter, table]

    rows: list[RemovalRow] = []
    for key in sorted(by_column):
        generations = sorted(by_column[key], key=lambda r: r.generation)
        if retired_by_rekey(generations[-1]):
            continue
        carried = (
            _carried_emit(generations, *cached_refreshes(key[0], key[1]))
            if len(generations) > 1 and _fresh(generations[-1])
            else None
        )
        row = _classify(generations[-1], carried, cached_run_time)
        if row is not None:
            rows.append(row)
    if since is not None or until is not None:
        kept: list[RemovalRow] = []
        for row in rows:
            entered = _parsed(row.since)
            if entered is None:
                continue
            day = entered.date()
            if (since is None or day >= since) and (until is None or day <= until):
                kept.append(row)
        rows = kept
    return RemovalReport(rows)

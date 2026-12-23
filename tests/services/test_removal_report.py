# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Removal report buckets, built from recommendation state, events, and absence markers."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace
from typing import Any

from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.services.removal_report import BUCKETS, removal_report

RUNS = {
    "scan-before-emit": "2026-11-01T00:00:00+00:00",
    "scan-after-emit": "2026-11-10T00:00:00+00:00",
}
# Runs that saved the table's observations, in attempt order.
REFRESHES = {"scan-before-emit": 1, "scan-after-emit": 2}
EMIT_AT = "2026-11-05T00:00:00+00:00"


def _event(action: DecisionAction, at: str) -> Any:
    return SimpleNamespace(
        action=action,
        recorded_at=at,
        prev_state=None,
        actor="u",
        reason=None,
        origin=None,
        carried_from_seq=None,
        expires_at=None,
        new_state=None,
    )


def _rec(column: str, state: RecommendationState, **kw: Any) -> Any:
    fields: dict[str, Any] = {
        "adapter": "duckdb",
        "table": "t",
        "column": column,
        "generation": 1,
        "run_id": "scan-before-emit",
        "state": state,
        "events": [],
        "created_at": "2026-10-01T00:00:00+00:00",
        "absent_since_run_id": None,
        "last_seen_run_id": None,
        "scan_verdict": "prune",
    }
    fields.update(kw)
    return SimpleNamespace(**fields)


def _emitted(column: str, **kw: Any) -> Any:
    events = [
        _event(DecisionAction.APPROVE, "2026-11-02T00:00:00+00:00"),
        _event(DecisionAction.EMIT, EMIT_AT),
    ]
    return _rec(column, RecommendationState.EMITTED, events=events, **kw)


def _run_time(run_id: str, adapter: str, table: str) -> str | None:
    return RUNS.get(run_id)


def _refreshes(adapter: str, table: str) -> dict[str, int]:
    return REFRESHES


def _buckets(recs: list[Any], **kw: Any) -> dict[str, str]:
    return {r.column: r.bucket for r in removal_report(recs, _run_time, _refreshes, **kw).rows}


def test_each_state_lands_in_its_bucket():
    recs = [
        _emitted("gone", absent_since_run_id="scan-after-emit"),
        _emitted("still_there", last_seen_run_id="scan-after-emit"),
        _emitted("not_rescanned", last_seen_run_id="scan-before-emit"),
        _emitted("never_seen"),
        _rec("approved", RecommendationState.APPROVED),
        _rec("undecided", RecommendationState.PROPOSED),
        _rec("kept", RecommendationState.REJECTED),
    ]
    assert _buckets(recs) == {
        "gone": "removed",
        "still_there": "emitted_present",
        "not_rescanned": "emitted_not_rescanned",
        "never_seen": "emitted_not_rescanned",
        "approved": "approved",
        "undecided": "undecided",
        "kept": "kept",
    }


def test_counts_cover_every_bucket_in_report_order():
    report = removal_report([_rec("u", RecommendationState.PROPOSED)], _run_time, _refreshes)
    assert list(report.counts()) == list(BUCKETS)
    assert report.counts()["undecided"] == 1
    assert sum(report.counts().values()) == 1


def test_removed_date_is_the_run_that_first_found_the_column_missing():
    (row,) = removal_report(
        [_emitted("gone", absent_since_run_id="scan-after-emit")], _run_time, _refreshes
    ).rows
    assert row.since == RUNS["scan-after-emit"]
    assert row.emitted_at == EMIT_AT


def test_dropped_table_whose_run_is_unknown_stays_not_rescanned():
    # A dropped table's scans fail before saving: the last run that saw the column predates
    # the emit, or is not recorded at all. Neither may read as "still present".
    recs = [_emitted("x", last_seen_run_id="missing-run")]
    assert _buckets(recs) == {"x": "emitted_not_rescanned"}


def test_the_newest_generation_sets_the_bucket_when_it_carries_a_decision():
    old = _emitted("c", generation=1, absent_since_run_id="scan-after-emit")
    new = _rec(
        "c",
        RecommendationState.REJECTED,
        generation=2,
        events=[_event(DecisionAction.REJECT, "2026-11-12T00:00:00+00:00")],
    )
    assert _buckets([new, old]) == {"c": "kept"}


def test_a_fresh_reproposal_after_an_emit_counts_as_emitted_and_present():
    # Dropping another column changes the table fingerprint and re-proposes this one.
    old = _emitted("c", generation=1, last_seen_run_id="scan-before-emit")
    new = _rec(
        "c",
        RecommendationState.PROPOSED,
        generation=2,
        run_id="scan-after-emit",
        events=[_event(DecisionAction.PROPOSE, "2026-11-10T00:00:00+00:00")],
    )
    (row,) = removal_report([new, old], _run_time, _refreshes).rows
    assert (row.bucket, row.state, row.emitted_at, row.since) == (
        "emitted_present",
        "proposed",
        EMIT_AT,
        EMIT_AT,
    )


def test_a_reproposal_whose_runs_are_unknown_does_not_carry_the_emit():
    # Without the refresh ledger the report cannot rule out a re-add, so no decision carries.
    old = _emitted("c", generation=1, last_seen_run_id="missing-run")
    new = _rec(
        "c",
        RecommendationState.PROPOSED,
        generation=2,
        run_id="scan-after-emit",
        events=[_event(DecisionAction.PROPOSE, "2026-11-10T00:00:00+00:00")],
    )
    assert _buckets([new, old]) == {"c": "undecided"}


def test_a_reopened_column_after_an_emit_is_undecided():
    old = _emitted("c", generation=1)
    new = _rec(
        "c",
        RecommendationState.PROPOSED,
        generation=2,
        events=[
            _event(DecisionAction.PROPOSE, "2026-11-10T00:00:00+00:00"),
            _event(DecisionAction.APPROVE, "2026-11-11T00:00:00+00:00"),
            _event(DecisionAction.REOPEN, "2026-11-12T00:00:00+00:00"),
        ],
    )
    assert _buckets([new, old]) == {"c": "undecided"}


def test_same_column_in_two_tables_is_two_rows():
    recs = [
        _rec("c", RecommendationState.PROPOSED),
        _rec("c", RecommendationState.PROPOSED, table="u"),
    ]
    assert [(r.table, r.column) for r in removal_report(recs, _run_time, _refreshes).rows] == [
        ("t", "c"),
        ("u", "c"),
    ]


def test_date_filters_use_the_date_a_column_entered_its_bucket():
    recs = [
        _emitted("gone", absent_since_run_id="scan-after-emit"),  # 2026-11-10
        _rec("undecided", RecommendationState.PROPOSED),  # created 2026-10-01
        _emitted("unknown_date", absent_since_run_id="missing-run"),
    ]
    assert _buckets(recs, since=date(2026, 11, 1)) == {"gone": "removed"}
    assert _buckets(recs, until=date(2026, 10, 31)) == {"undecided": "undecided"}
    assert _buckets(recs, since=date(2026, 11, 10), until=date(2026, 11, 10)) == {"gone": "removed"}
    assert set(_buckets(recs)) == {"gone", "undecided", "unknown_date"}


def test_run_lookups_are_cached():
    calls: list[str] = []

    def run_time(run_id: str, adapter: str, table: str) -> str | None:
        calls.append(run_id)
        return RUNS.get(run_id)

    recs = [_emitted(f"c{i}", last_seen_run_id="scan-after-emit") for i in range(5)]
    removal_report(recs, run_time, _refreshes)
    assert calls == ["scan-after-emit"]


def test_to_dict_is_json_shaped():
    report = removal_report(
        [_emitted("gone", absent_since_run_id="scan-after-emit")], _run_time, _refreshes
    )
    data = report.to_dict()
    assert data["counts"]["removed"] == 1
    assert data["rows"][0] == {
        "adapter": "duckdb",
        "table": "t",
        "column": "gone",
        "bucket": "removed",
        "state": "emitted",
        "since": RUNS["scan-after-emit"],
        "emitted_at": EMIT_AT,
        "absent_since_run_id": "scan-after-emit",
    }


def test_an_unknown_bucket_date_is_null_in_json():
    # The run that found each column missing is not in the store, and
    # one row carries no stored time at all: an unknown date reads
    # null, like every other unknown in the report, never "".
    recs = [
        _emitted("gone", absent_since_run_id="missing-run"),
        _emitted("carried", generation=1, last_seen_run_id="scan-before-emit"),
        _rec(
            "carried",
            RecommendationState.PROPOSED,
            generation=2,
            run_id="scan-after-emit",
            absent_since_run_id="missing-run",
            events=[_event(DecisionAction.PROPOSE, "2026-11-10T00:00:00+00:00")],
        ),
        _rec("untimed", RecommendationState.PROPOSED, created_at=""),
    ]
    rows = json.loads(json.dumps(removal_report(recs, _run_time, _refreshes).to_dict()))["rows"]
    assert {row["column"]: row["since"] for row in rows} == {
        "carried": None,
        "gone": None,
        "untimed": None,
    }


def test_undecided_columns_the_scan_keeps_are_not_removal_recommendations():
    recs = [
        _rec("keep_verdict", RecommendationState.PROPOSED, scan_verdict="keep"),
        _rec("review_verdict", RecommendationState.PROPOSED, scan_verdict="review"),
        _rec("no_verdict", RecommendationState.PROPOSED, scan_verdict=None),
        _rec("rejected_keep", RecommendationState.REJECTED, scan_verdict="keep"),
    ]
    assert _buckets(recs) == {
        "review_verdict": "undecided",
        "no_verdict": "undecided",
        "rejected_keep": "kept",
    }


def test_held_bucket():
    """Live decision holds before emit report held."""
    from dataprune.core.recommendations import DecisionEvent, Recommendation

    def rec(column, state, events, verdict="prune"):
        return Recommendation(
            id=column,
            adapter="duckdb",
            table="t",
            column=column,
            schema_fingerprint="f",
            generation=1,
            state=state,
            run_id="r",
            events=events,
            scan_verdict=verdict,
        )

    def event(action, at, state, expires=None):
        return DecisionEvent("x", "alice", at, action, state, expires_at=expires)

    keep = event(
        DecisionAction.KEEP_ALIVE,
        "2098-01-01T00:00:00+00:00",
        RecommendationState.REJECTED,
        "2099-01-01",
    )
    rows = [
        rec("held", RecommendationState.REJECTED, [keep]),
        rec(
            "forced",
            RecommendationState.APPROVED,
            [
                keep,
                event(
                    DecisionAction.APPROVE,
                    "2098-02-01T00:00:00+00:00",
                    RecommendationState.APPROVED,
                ),
            ],
        ),
        rec(
            "reopened",
            RecommendationState.PROPOSED,
            [
                keep,
                event(
                    DecisionAction.KEEP_ALIVE,
                    "2098-02-01T00:00:00+00:00",
                    RecommendationState.REJECTED,
                    "2099-02-01",
                ),
                event(
                    DecisionAction.REOPEN, "2098-03-01T00:00:00+00:00", RecommendationState.PROPOSED
                ),
            ],
        ),
        rec("keep_verdict", RecommendationState.PROPOSED, [keep], "keep"),
        rec(
            "rejected",
            RecommendationState.REJECTED,
            [
                event(
                    DecisionAction.REJECT, "2098-01-01T00:00:00+00:00", RecommendationState.REJECTED
                )
            ],
        ),
        rec(
            "lapsed",
            RecommendationState.REJECTED,
            [
                event(
                    DecisionAction.KEEP_ALIVE,
                    "2020-01-01T00:00:00+00:00",
                    RecommendationState.REJECTED,
                    "2020-02-01",
                )
            ],
        ),
        rec(
            "emitted",
            RecommendationState.EMITTED,
            [event(DecisionAction.EMIT, EMIT_AT, RecommendationState.EMITTED), keep],
        ),
    ]
    report = removal_report(rows, _run_time, _refreshes)
    assert {r.column: r.bucket for r in report.rows} == {
        "held": "held",
        "forced": "held",
        "reopened": "held",
        "keep_verdict": "held",
        "rejected": "kept",
        "lapsed": "kept",
        "emitted": "emitted_not_rescanned",
    }
    assert report.counts()["held"] == 4
    assert next(r.since for r in report.rows if r.column == "held") == keep.recorded_at
    assert _buckets(rows, since=date(2098, 1, 1))["held"] == "held"

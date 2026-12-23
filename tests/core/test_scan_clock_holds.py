# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Durable decisions are judged on the scan clock in-scan.

A hold or rejection expiring between two tables protects both
tables: the scan judges expiry at its captured instant, not the
live clock. The carry into a new generation judges at the scan
instant too, while recorded timestamps stay live.
"""

from __future__ import annotations

from datetime import UTC, timedelta
from datetime import date as real_date
from datetime import datetime as real_datetime
from pathlib import Path

from helpers import insert_lapsed_keep_alive_hold, insert_lapsed_rejection
from store_harness import SqliteStore

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.keep_alive.providers import DecisionKeepAliveProvider
from dataprune.core.models import Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    Recommendation,
    RecommendationState,
    live_keep_alive_hold,
    operative_live_rejection,
    operative_reject,
)

TABLES = ("holds_t1", "holds_t2")
COLUMN = "a"


class _SteppingClock:
    """A test clock starting at ``start``, advanced explicitly per table.

    Rebinds ``datetime``/``date`` in the modules the scan reads the
    clock through (core clock, pipeline, guards, expiry), like the
    pinned-clock fixtures do. Construction still yields exact real
    values, and isinstance checks delegate to the real types, so
    only ``now()``/``today()`` observe the stepped time.
    """

    def __init__(self, monkeypatch, start: real_datetime) -> None:
        import dataprune.core.clock as clock_mod
        import dataprune.core.expiry as expiry_mod
        import dataprune.core.guards.base as guards_base_mod
        import dataprune.core.guards.keep_alive as keep_alive_mod
        import dataprune.core.guards.recency as recency_mod
        import dataprune.core.pipeline as pipeline_mod

        self.current = start
        state = self

        class _SteppingMeta(type):
            def __instancecheck__(cls, instance):
                return isinstance(instance, cls._real)

            def __subclasscheck__(cls, subclass):
                return issubclass(subclass, cls._real)

        class _SteppingDate(real_date, metaclass=_SteppingMeta):
            _real = real_date

            def __new__(cls, *args, **kwargs):
                return real_date(*args, **kwargs)

            @classmethod
            def today(cls):
                return state.current.astimezone().date()

        class _SteppingDatetime(real_datetime, metaclass=_SteppingMeta):
            _real = real_datetime

            def __new__(cls, *args, **kwargs):
                return real_datetime(*args, **kwargs)

            @classmethod
            def now(cls, tz=None):
                if tz is None:
                    return state.current.replace(tzinfo=None)
                return state.current.astimezone(tz)

        modules = [
            clock_mod,
            pipeline_mod,
            guards_base_mod,
            keep_alive_mod,
            recency_mod,
            expiry_mod,
        ]
        for module in modules:
            if hasattr(module, "datetime"):
                monkeypatch.setattr(module, "datetime", _SteppingDatetime)
            if hasattr(module, "date"):
                monkeypatch.setattr(module, "date", _SteppingDate)

    def advance(self, step: timedelta) -> None:
        self.current = self.current + step


class _FakeProvider:
    """Three unused columns; the table name is ignored."""

    # No kind distinction, like the DuckDB adapter it stands in for.
    declared_capabilities = {"column_kind": False}

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=n) for n in ("a", "b", "c")]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=n, table=table, query_count=Known(0), created_on=Known(real_date(2020, 1, 1))
            )
            for n in ("a", "b", "c")
        ]


_OMIT = object()


def _pipeline(store, *, now=_OMIT) -> DataPrunePipeline:
    provider = _FakeProvider()
    config = DataPruneConfig(table=TABLES[0], adapter={"type": "duckdb"})
    config.circuit_breaker.enabled = False
    held = {} if now is _OMIT else {"now": now}
    return DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        keep_alive_provider=DecisionKeepAliveProvider(store, "duckdb", **held),
        config=config,
        recommendation_store=store,
    )


def _check(result, guard: str):
    (card,) = [c for c in result.evidence_cards if c.column.name == COLUMN]
    assert card.verdict == Verdict.KEEP
    check = next(c for c in card.checks if c.guard == guard)
    assert not check.passed
    return check.reason


def test_hold_expiring_mid_scan_protects_both_tables(tmp_path: Path, monkeypatch) -> None:
    """A hold expiring between tables holds both under the scan clock."""
    start = real_datetime.now(UTC).replace(microsecond=0)
    expiry = (start + timedelta(hours=1)).isoformat()
    store = SqliteStore(tmp_path / "rec.db")
    try:
        for table in TABLES:
            store.propose("duckdb", table, COLUMN, schema_fingerprint="fp1", run_id="run1")
            store.decide(
                "duckdb",
                table,
                COLUMN,
                actor="tester",
                action=DecisionAction.KEEP_ALIVE,
                reason="contract hold",
                expires_at=expiry,
            )

        def _scenario(*, stepped: bool):
            stepper = _SteppingClock(monkeypatch, start)
            clock = ScanClock.capture()
            pipeline = _pipeline(store, now=clock.now)
            out = {}
            for table in TABLES:
                if stepped and table != TABLES[0]:
                    stepper.advance(timedelta(hours=2))
                result = pipeline.run(table, clock=clock)
                out[table] = {card.column.name: card.verdict.name for card in result.evidence_cards}
            return out, clock

        stepped, _ = _scenario(stepped=True)
        pinned, _ = _scenario(stepped=False)
        assert stepped == pinned
        assert stepped[TABLES[1]][COLUMN] == Verdict.KEEP.name
    finally:
        store.close()


def test_hold_reason_names_the_protection(tmp_path: Path, monkeypatch) -> None:
    """The held column's keep-alive reason names the protection, not a failure."""
    start = real_datetime.now(UTC).replace(microsecond=0)
    expiry = (start + timedelta(hours=1)).isoformat()
    store = SqliteStore(tmp_path / "rec.db")
    try:
        for table in TABLES:
            store.propose("duckdb", table, COLUMN, schema_fingerprint="fp1", run_id="run1")
            store.decide(
                "duckdb",
                table,
                COLUMN,
                actor="tester",
                action=DecisionAction.KEEP_ALIVE,
                reason="contract hold",
                expires_at=expiry,
            )
        stepper = _SteppingClock(monkeypatch, start)
        clock = ScanClock.capture()
        pipeline = _pipeline(store, now=clock.now)
        for table in TABLES:
            if table != TABLES[0]:
                stepper.advance(timedelta(hours=2))
            result = pipeline.run(table, clock=clock)
            reason = _check(result, "keep_alive")
            assert "protected until" in reason
            assert "contract hold" in reason
    finally:
        store.close()


def test_rejection_expiring_mid_scan_rejects_both_tables(tmp_path: Path, monkeypatch) -> None:
    """A rejection expiring between tables rejects both under the scan clock."""
    start = real_datetime.now(UTC).replace(microsecond=0)
    expiry = (start + timedelta(hours=1)).isoformat()
    store = SqliteStore(tmp_path / "rec.db")
    try:
        for table in TABLES:
            store.propose("duckdb", table, COLUMN, schema_fingerprint="fp1", run_id="run1")
            store.decide(
                "duckdb",
                table,
                COLUMN,
                actor="tester",
                action=DecisionAction.REJECT,
                reason="still used",
                expires_at=expiry,
            )

        def _scenario(*, stepped: bool):
            stepper = _SteppingClock(monkeypatch, start)
            clock = ScanClock.capture()
            pipeline = _pipeline(store)
            out = {}
            for table in TABLES:
                if stepped and table != TABLES[0]:
                    stepper.advance(timedelta(hours=2))
                result = pipeline.run(table, clock=clock)
                out[table] = {card.column.name: card.verdict.name for card in result.evidence_cards}
            return out

        stepped = _scenario(stepped=True)
        pinned = _scenario(stepped=False)
        assert stepped == pinned
        assert stepped[TABLES[1]][COLUMN] == Verdict.KEEP.name
    finally:
        store.close()


def test_rejection_reason_names_the_rejecter(tmp_path: Path, monkeypatch) -> None:
    """The rejected column's reason names the rejecter on both tables."""
    start = real_datetime.now(UTC).replace(microsecond=0)
    expiry = (start + timedelta(hours=1)).isoformat()
    store = SqliteStore(tmp_path / "rec.db")
    try:
        for table in TABLES:
            store.propose("duckdb", table, COLUMN, schema_fingerprint="fp1", run_id="run1")
            store.decide(
                "duckdb",
                table,
                COLUMN,
                actor="tester",
                action=DecisionAction.REJECT,
                reason="still used",
                expires_at=expiry,
            )
        stepper = _SteppingClock(monkeypatch, start)
        clock = ScanClock.capture()
        pipeline = _pipeline(store)
        for table in TABLES:
            if table != TABLES[0]:
                stepper.advance(timedelta(hours=2))
            result = pipeline.run(table, clock=clock)
            reason = _check(result, "human_decision")
            assert "rejected by tester: still used" in reason
            stage = next(s for s in result.funnel if s.name == "human_decision_rejected")
            assert COLUMN in stage.columns
    finally:
        store.close()


def test_carry_judged_at_scan_instant_keeps_lapsed_hold(tmp_path: Path) -> None:
    """A hold that lapsed after the scan started still carries at the scan instant."""
    store = SqliteStore(tmp_path / "rec.db")
    try:
        live = real_datetime.now(UTC)
        expired = live - timedelta(days=7)
        for column in ("a", "b"):
            store.propose("duckdb", "t", column, schema_fingerprint="fp1", run_id="run1")
            insert_lapsed_keep_alive_hold(
                store, "duckdb", "t", column, expires_at=expired.isoformat()
            )
        judged = store.record_observation(
            "duckdb",
            "t",
            {"a": "INT"},
            schema_fingerprint="fp2",
            run_id="run2",
            now=expired - timedelta(hours=1),
        )[0]
        assert judged.generation == 1
        hold = live_keep_alive_hold(judged, now=expired - timedelta(hours=1))
        assert hold is not None
        assert hold.expires_at == expired.isoformat()
        # Judged live, the same hold is gone: it lapsed a week ago.
        dropped = store.record_observation(
            "duckdb",
            "t",
            {"a": "INT", "b": "INT"},
            schema_fingerprint="fp3",
            run_id="run3",
        )
        by_name = {rec.column: rec for rec in dropped}
        assert live_keep_alive_hold(by_name["b"]) is None
    finally:
        store.close()


def test_carry_judged_at_scan_instant_keeps_lapsed_rejection(tmp_path: Path) -> None:
    """A rejection that lapsed after the scan started still carries then."""
    store = SqliteStore(tmp_path / "rec.db")
    try:
        live = real_datetime.now(UTC)
        expired = live - timedelta(days=7)
        store.propose("duckdb", "t", "a", schema_fingerprint="fp1", run_id="run1")
        insert_lapsed_rejection(store, "duckdb", "t", "a", expires_at=expired.isoformat())
        judged = store.record_observation(
            "duckdb",
            "t",
            {"a": "INT"},
            schema_fingerprint="fp2",
            run_id="run2",
            now=expired - timedelta(hours=1),
        )[0]
        assert judged.generation == 1
        assert judged.state == RecommendationState.REJECTED
        assert operative_reject(judged.events, now=expired - timedelta(hours=1)) is not None
        # Recorded timestamps still read the live clock: those are when
        # it was written, not the judged instant.
        recorded = real_datetime.fromisoformat(judged.events[-1].recorded_at)
        assert abs((recorded - live).total_seconds()) < 600
    finally:
        store.close()


def _record_with(*events) -> Recommendation:
    return Recommendation(
        id="r",
        adapter="duckdb",
        table="t",
        column="a",
        schema_fingerprint="f",
        generation=0,
        state=RecommendationState.REJECTED,
        run_id="r1",
        events=list(events),
    )


def _event(action, expires_at: str | None) -> DecisionEvent:
    return DecisionEvent(
        "r",
        "tester",
        real_datetime.now(UTC).isoformat(),
        action,
        RecommendationState.REJECTED,
        reason="hold off",
        expires_at=expires_at,
    )


def test_live_keep_alive_hold_judges_at_now() -> None:
    """An explicit now either side of the expiry decides; None reads live."""
    live = real_datetime.now(UTC)
    expiry = (live + timedelta(hours=1)).isoformat()
    rec = _record_with(_event(DecisionAction.KEEP_ALIVE, expiry))
    assert live_keep_alive_hold(rec, now=live) is not None
    assert live_keep_alive_hold(rec, now=live + timedelta(hours=2)) is None
    assert live_keep_alive_hold(rec) is not None


def test_operative_reject_judges_skipped_hold_at_now() -> None:
    """A hold that lapsed before now no longer supersedes the rejection."""
    live = real_datetime.now(UTC)
    expiry = (live + timedelta(hours=1)).isoformat()
    events = [
        _event(DecisionAction.REJECT, (live + timedelta(days=30)).isoformat()),
        _event(DecisionAction.KEEP_ALIVE, expiry),
    ]
    assert operative_reject(events, now=live) is None
    assert operative_reject(events, now=live + timedelta(hours=2)) is not None
    assert operative_reject(events) is None


def test_operative_live_rejection_judges_at_now() -> None:
    """An explicit now either side of the rejection expiry decides."""
    live = real_datetime.now(UTC)
    expiry = (live + timedelta(hours=1)).isoformat()
    events = [_event(DecisionAction.REJECT, expiry)]
    assert operative_live_rejection(events, now=live) is not None
    assert operative_live_rejection(events, now=live + timedelta(hours=2)) is None
    assert operative_live_rejection(events) is not None

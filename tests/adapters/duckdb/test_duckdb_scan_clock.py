# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One clock per scan: a scan crossing midnight judges every table alike.

A DuckDB demo scan of two tables starts at 23:59:59 local and steps
past midnight between the tables. Every table's verdicts equal those
of a scan pinned at the start instant, and every table's guard
context carries the identical clock. The pipeline path never reaches
a clock fallback.
"""

from __future__ import annotations

from datetime import date as real_date
from datetime import datetime as real_datetime
from datetime import timedelta

import pytest

from dataprune.adapters import _accessors as accessors
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import ScanContext
from dataprune.core.adapter_values import KeepAliveView
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import Verdict
from dataprune.core.pipeline import DataPrunePipeline

TABLES = ("midnight_t1", "midnight_t2")
# (seeded age in days, recency threshold): each threshold has a
# column one day under it, plus the other column as a control.
BOUNDARY_CASES = [(29, 30), (89, 90)]


class _SteppingClock:
    """A test clock starting at ``start``, advanced explicitly per table.

    Rebinds ``datetime``/``date`` in the modules the scan reads the
    clock through (core clock, pipeline, guards, demo adapter), like
    the pinned-clock fixtures do. Construction still yields exact
    real dates, and isinstance checks delegate to the real types, so
    only ``now()``/``today()`` observe the stepped time.
    """

    def __init__(self, monkeypatch, start: real_datetime) -> None:
        import dataprune.adapters.duckdb_adapter as duckdb_mod
        import dataprune.core.guards.base as guards_base_mod
        import dataprune.core.guards.keep_alive as keep_alive_mod
        import dataprune.core.guards.recency as recency_mod
        import dataprune.core.pipeline as pipeline_mod

        try:
            import dataprune.core.clock as clock_mod
        except ImportError:
            clock_mod = None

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

        modules = [pipeline_mod, guards_base_mod, keep_alive_mod, recency_mod, duckdb_mod]
        if clock_mod is not None:
            modules.append(clock_mod)
        for module in modules:
            if hasattr(module, "datetime"):
                monkeypatch.setattr(module, "datetime", _SteppingDatetime)
            if hasattr(module, "date"):
                monkeypatch.setattr(module, "date", _SteppingDate)

    def advance(self, step: timedelta) -> None:
        self.current = self.current + step


def _start_of_night() -> real_datetime:
    """23:59:59 local tonight, derived from the live clock."""
    return real_datetime.now().astimezone().replace(hour=23, minute=59, second=59, microsecond=0)


def _pin_watched(adapter: DuckDBAdapter, table: str, ref_day: real_date) -> dict[str, str]:
    """Pin two watched columns to absolute ages; return name per age key."""
    state = adapter._ensure_initialized_for_table(table)
    names = state["all_columns"][:2]
    pins = {"young": 29, "old": 89}
    watched = {}
    for key, name in zip(pins, names):
        meta = state["columns_metadata"][name]
        meta.query_count = 0
        meta.created_date = (ref_day - timedelta(days=pins[key])).isoformat()
        state["downstream"][name] = []
        # Presence in the map counts as tagged: remove the key.
        state["keep_alive"].pop(name, None)
        watched[key] = name
    return watched


def _pipeline(adapter: DuckDBAdapter, min_age_days: int) -> DataPrunePipeline:
    config = DataPruneConfig(table=TABLES[0])
    config.recency_guard.min_age_days = min_age_days
    config.pii_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.lineage_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    return DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=KeepAliveView(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )


@pytest.mark.parametrize(("age_days", "min_age_days"), BOUNDARY_CASES)
def test_scan_crossing_midnight_matches_the_pinned_scan(
    monkeypatch, age_days: int, min_age_days: int
) -> None:
    """Stepped and pinned scans judge the boundary column identically."""
    start = _start_of_night()
    step = timedelta(seconds=2)
    assert (start + step).astimezone().date() != start.astimezone().date()

    def _scenario(*, stepped: bool) -> tuple[dict[str, dict[str, str]], str]:
        stepper = _SteppingClock(monkeypatch, start)
        clock = ScanClock.capture()
        adapter = DuckDBAdapter(table_name=TABLES[0], num_columns=8, seed=42)
        accessors.adapter_set_scan_context(
            adapter,
            ScanContext(
                tables=TABLES,
                usage_window_days=30,
                min_age_days=min_age_days,
                lineage_enabled=False,
                now=clock.now,
                today=clock.today,
            ),
        )
        watched: dict[str, dict[str, str]] = {}
        for table in TABLES:
            watched[table] = _pin_watched(adapter, table, clock.today)
        pipeline = _pipeline(adapter, min_age_days)
        out: dict[str, dict[str, str]] = {}
        for table in TABLES:
            if stepped and table != TABLES[0]:
                stepper.advance(step)
            result = pipeline.run(table, clock=clock)
            out[table] = {card.column.name: card.verdict.name for card in result.evidence_cards}
        boundary = watched[TABLES[1]]["young" if age_days == 29 else "old"]
        return out, boundary

    stepped_verdicts, boundary = _scenario(stepped=True)
    pinned_verdicts, _ = _scenario(stepped=False)
    assert stepped_verdicts == pinned_verdicts
    # The boundary column stays one day under its threshold: kept,
    # never pruned by the midnight crossing.
    assert stepped_verdicts[TABLES[1]][boundary] == Verdict.KEEP.name


def test_every_table_gets_the_identical_clock(monkeypatch) -> None:
    """Both tables' guard contexts carry the scan's clock, not a fresh read."""
    start = _start_of_night()
    stepper = _SteppingClock(monkeypatch, start)
    clock = ScanClock.capture()
    adapter = DuckDBAdapter(table_name=TABLES[0], num_columns=8, seed=42)
    accessors.adapter_set_scan_context(
        adapter,
        ScanContext(
            tables=TABLES,
            usage_window_days=30,
            min_age_days=30,
            lineage_enabled=False,
            now=clock.now,
            today=clock.today,
        ),
    )
    for table in TABLES:
        _pin_watched(adapter, table, clock.today)
    pipeline = _pipeline(adapter, 30)
    seen: list[tuple[object, object]] = []
    original = pipeline.build_guard_context

    def _recording(discovery, *, clock):
        result = original(discovery, clock=clock)
        seen.append((result.context.now, result.context.today))
        return result

    monkeypatch.setattr(pipeline, "build_guard_context", _recording)
    for table in TABLES:
        if table != TABLES[0]:
            stepper.advance(timedelta(seconds=2))
        pipeline.run(table, clock=clock)
    assert seen == [(clock.now, clock.today)] * 2


def test_pipeline_never_reaches_a_clock_fallback(monkeypatch) -> None:
    """Guard-module clock reads raise; a pipeline run never touches them."""

    class _RefusingMeta(type):
        def __instancecheck__(cls, instance):
            return isinstance(instance, cls._real)

    class _RefusingDate(metaclass=_RefusingMeta):
        _real = real_date

        @classmethod
        def today(cls):
            raise AssertionError("pipeline reached date.today()")

    class _RefusingDatetime(metaclass=_RefusingMeta):
        _real = real_datetime

        @classmethod
        def now(cls, tz=None):
            raise AssertionError("pipeline reached datetime.now()")

    import dataprune.core.guards.base as guards_base_mod
    import dataprune.core.guards.keep_alive as keep_alive_mod
    import dataprune.core.guards.recency as recency_mod

    monkeypatch.setattr(guards_base_mod, "date", _RefusingDate)
    monkeypatch.setattr(guards_base_mod, "datetime", _RefusingDatetime)
    monkeypatch.setattr(keep_alive_mod, "date", _RefusingDate)
    monkeypatch.setattr(keep_alive_mod, "datetime", _RefusingDatetime)
    monkeypatch.setattr(recency_mod, "date", _RefusingDate)

    clock = ScanClock.capture()
    adapter = DuckDBAdapter(table_name=TABLES[0], num_columns=8, seed=42)
    accessors.adapter_set_scan_context(
        adapter,
        ScanContext(
            tables=(TABLES[0],),
            usage_window_days=30,
            min_age_days=30,
            lineage_enabled=False,
            now=clock.now,
            today=clock.today,
        ),
    )
    result = _pipeline(adapter, 30).run(TABLES[0], clock=clock)
    assert result.evidence_cards

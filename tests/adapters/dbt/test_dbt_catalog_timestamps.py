# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt catalog timestamps prove age from the full instant.

The full timestamp and its offset are honoured; a date-only value
counts from the end of that day, the latest stat wins, and an
unreadable stat leaves the age unknown instead of overstating it.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from guard_contexts import make_guard_context

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import NOT_REPORTED, Known, ProvenAge, Unknown
from dataprune.core.adapter_values import usage_rows
from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig


def _adapter_with_stats(tmp_path: Path, stats: dict[str, Any]) -> DbtAdapter:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1 as amount",
            },
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": {
            "model.test.orders": {
                "columns": {"amount": {"type": "DECIMAL", "index": 1}},
                "stats": stats,
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, allow_nan=True))
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def _freeze_at(monkeypatch: pytest.MonkeyPatch, frozen: datetime) -> None:
    import dataprune.adapters.dbt_adapter as dbt_adapter_mod

    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            if tz is not None:
                return frozen.astimezone(tz)
            return frozen.astimezone().replace(tzinfo=None)

    monkeypatch.setattr(dbt_adapter_mod, "datetime", _Frozen)


def test_offset_timestamp_proves_from_utc_instant(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path, {"last_modified": {"value": "2024-06-01T23:00:00-08:00", "include": True}}
    )
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 6, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(29, date(2024, 6, 2)))


def test_offset_timestamp_does_not_clear_thirty_day_threshold(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path, {"last_modified": {"value": "2024-06-01T23:00:00-08:00", "include": True}}
    )
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 6, 0, tzinfo=UTC))
    mapped = usage_rows(adapter.get_column_usage("orders", 30), "dbt")
    assert mapped[0].proven_age_ge_days == 29
    result = RecencyGuard().run(
        mapped,
        RecencyGuardConfig(min_age_days=30),
        context=make_guard_context(static_lineage_review=True),
    )
    assert "threshold_proven" not in result.metadata
    assert "recency unknown" in result.reasons["amount"].lower()


def test_date_only_counts_from_end_of_day(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path, {"last_modified": {"value": "2024-06-01", "include": True}}
    )
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 0, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(29, date(2024, 6, 1)))
    _freeze_at(monkeypatch, datetime(2024, 7, 1, 23, 59, 59, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(29, date(2024, 6, 1)))


def test_naive_timestamp_counts_from_twelve_hours_later(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path, {"last_modified": {"value": "2024-06-01 08:00:00", "include": True}}
    )
    _freeze_at(monkeypatch, datetime(2024, 7, 1, 20, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(30, date(2024, 6, 1)))
    _freeze_at(monkeypatch, datetime(2024, 7, 1, 19, 59, 59, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(29, date(2024, 6, 1)))


def test_date_only_boundary_counts_from_noon_after_that_day(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path, {"last_modified": {"value": "2024-06-01", "include": True}}
    )
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 12, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(30, date(2024, 6, 1)))
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 11, 59, 59, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(29, date(2024, 6, 1)))


def test_marked_date_only_counts_from_end_of_utc_day(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path, {"last_modified": {"value": "2024-06-01 UTC", "include": True}}
    )
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 0, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(30, date(2024, 6, 1)))
    _freeze_at(monkeypatch, datetime(2024, 7, 1, 23, 59, 59, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(29, date(2024, 6, 1)))


@pytest.mark.parametrize("raw", ["not-a-date", "2024-13-45T99:00"])
def test_unreadable_timestamp_leaves_age_unknown(tmp_path, monkeypatch, raw):
    adapter = _adapter_with_stats(tmp_path, {"last_modified": {"value": raw, "include": True}})
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 6, 0, tzinfo=UTC))
    reports = adapter.get_column_usage("orders", 30)
    assert isinstance(reports[0].proven_age, Unknown)
    assert reports[0].proven_age is not NOT_REPORTED
    assert isinstance(reports[0].proven_age, Unknown) and raw in reports[0].proven_age.reason
    mapped = usage_rows(reports, "dbt")
    assert mapped[0].proven_age_ge_days is None
    result = RecencyGuard().run(
        mapped,
        RecencyGuardConfig(min_age_days=30),
        context=make_guard_context(static_lineage_review=True),
    )
    assert "threshold_proven" not in result.metadata


@pytest.mark.parametrize("raw", [True, float("nan"), float("inf")])
def test_non_timestamp_values_leave_age_unknown(tmp_path, monkeypatch, raw):
    adapter = _adapter_with_stats(tmp_path, {"last_modified": {"value": raw, "include": True}})
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 6, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert isinstance(col.proven_age, Unknown)
    assert col.proven_age is not NOT_REPORTED
    assert isinstance(col.proven_age, Unknown) and str(raw) in col.proven_age.reason


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_absent_value_stays_not_reported(tmp_path, monkeypatch, raw):
    adapter = _adapter_with_stats(tmp_path, {"last_modified": {"value": raw, "include": True}})
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 6, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age is NOT_REPORTED


def test_latest_modification_stat_sets_age(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path,
        {
            "last_modified": {"value": "2020-01-01", "include": True},
            "last_altered": {"value": "2026-12-01", "include": True},
        },
    )
    _freeze_at(monkeypatch, datetime(2026, 12, 14, 3, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(11, date(2026, 12, 1)))


def test_garbled_newer_stat_leaves_age_unknown(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path,
        {
            "last_modified": {"value": "2020-01-01", "include": True},
            "last_altered": {"value": "not-a-date", "include": True},
        },
    )
    _freeze_at(monkeypatch, datetime(2026, 12, 14, 3, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert isinstance(col.proven_age, Unknown)
    assert col.proven_age is not NOT_REPORTED


def test_known_timestamp_formats_give_same_instant():
    from dataprune.adapters.dbt_adapter import _parse_catalog_time

    expected = datetime(2024, 6, 1, 8, 0, tzinfo=UTC)
    aware: list[Any] = [
        "2024-06-01 08:00UTC",
        "2024-06-01T08:00:00Z",
        "2024-06-01T08:00:00+00:00",
        1717228800.0,
        1717228800,
    ]
    for raw in aware:
        parsed = _parse_catalog_time(raw)
        assert isinstance(parsed, Known)
        assert parsed.value.latest == expected
        assert parsed.value.day == date(2024, 6, 1)
    naive = _parse_catalog_time("2024-06-01 08:00:00")
    assert isinstance(naive, Known)
    assert naive.value.latest == expected + timedelta(hours=12)
    assert naive.value.day == date(2024, 6, 1)


def test_naive_datetime_object_matches_naive_string_bound():
    from dataprune.adapters.dbt_adapter import _parse_catalog_time

    for raw in (datetime(2024, 6, 1, 8, 0), "2024-06-01 08:00:00"):
        parsed = _parse_catalog_time(raw)
        assert isinstance(parsed, Known)
        assert parsed.value.latest == datetime(2024, 6, 1, 20, 0, tzinfo=UTC)
        assert parsed.value.day == date(2024, 6, 1)


def test_date_object_matches_date_only_string_bound():
    from dataprune.adapters.dbt_adapter import _parse_catalog_time

    for raw in (date(2024, 6, 1), "2024-06-01"):
        parsed = _parse_catalog_time(raw)
        assert isinstance(parsed, Known)
        assert parsed.value.latest == datetime(2024, 6, 2, 12, 0, tzinfo=UTC)
        assert parsed.value.day == date(2024, 6, 1)


def test_naive_stamp_past_the_datetime_limit_leaves_age_unknown():
    from dataprune.adapters.dbt_adapter import _parse_catalog_time

    for raw in (datetime(9999, 12, 31, 12, 0), "9999-12-31T12:00:00"):
        parsed = _parse_catalog_time(raw)
        assert isinstance(parsed, Unknown)
        assert parsed is not NOT_REPORTED


@pytest.mark.parametrize(
    "raw",
    [
        "0001-01-01T00:00:00+01:00",
        datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1))),
        "9999-12-31T23:00:00-05:00",
    ],
)
def test_aware_stamp_outside_utc_range_leaves_age_unknown(raw):
    from dataprune.adapters.dbt_adapter import _parse_catalog_time

    parsed = _parse_catalog_time(raw)
    assert isinstance(parsed, Unknown)
    assert parsed is not NOT_REPORTED
    assert "is not a timestamp" in parsed.reason


def test_unrepresentable_aware_stamp_leaves_scan_age_unknown(tmp_path, monkeypatch):
    adapter = _adapter_with_stats(
        tmp_path, {"last_modified": {"value": "0001-01-01T00:00:00+01:00", "include": True}}
    )
    _freeze_at(monkeypatch, datetime(2024, 7, 2, 6, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert isinstance(col.proven_age, Unknown)
    assert col.proven_age is not NOT_REPORTED


def _context(now: datetime):
    from dataprune.adapters.protocols import ScanContext

    return ScanContext(
        tables=("orders",),
        usage_window_days=30,
        min_age_days=90,
        lineage_enabled=False,
        now=now,
        today=now.astimezone().date(),
    )


def test_proven_age_uses_the_scan_instant(tmp_path, monkeypatch):
    stats = {"last_modified": {"value": "2024-06-01T12:00:00+00:00", "include": True}}
    scan_now = datetime(2024, 7, 1, 12, 0, tzinfo=UTC)
    adapter = _adapter_with_stats(tmp_path, stats)
    adapter.set_scan_context(_context(scan_now))
    _freeze_at(monkeypatch, datetime(2024, 7, 3, 12, 0, tzinfo=UTC))
    (col,) = adapter.get_column_usage("orders", 30)
    assert col.proven_age == Known(ProvenAge(30, date(2024, 6, 1)))
    # Without a context the live clock still applies.
    direct = _adapter_with_stats(tmp_path, stats)
    (direct_col,) = direct.get_column_usage("orders", 30)
    assert direct_col.proven_age == Known(ProvenAge(32, date(2024, 6, 1)))


def test_manifest_age_line_uses_the_scan_instant(tmp_path, frozen_clock):
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "generated_at": "2024-06-01T12:00:00Z",
        },
        "nodes": {},
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    scan_now = datetime(2024, 7, 1, 12, 0, tzinfo=UTC)
    adapter = DbtAdapter(manifest_path=manifest_path)
    adapter.set_scan_context(_context(scan_now))
    lines = DbtAdapter.scan_source_lines(adapter.describe())
    assert any("(30 days old)" in text for text, _ in lines)
    # Without a context the live clock still applies.
    direct = DbtAdapter(manifest_path=manifest_path)
    lines = DbtAdapter.scan_source_lines(direct.describe())
    live_days = (frozen_clock - datetime(2024, 6, 1, 12, 0, tzinfo=UTC)).days
    assert any(f"({live_days} days old)" in text for text, _ in lines)

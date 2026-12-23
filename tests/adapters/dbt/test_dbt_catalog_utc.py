# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt catalog dates are UTC, not local time.

``_parse_catalog_date`` used ``datetime.fromtimestamp`` without a tz,
so the same epoch ``last_modified`` gave a different date under
``TZ=UTC`` and ``TZ=America/Los_Angeles`` (2026-11-15 vs 2026-11-14),
flipping the recency verdict (``>=29`` vs ``>=30``). The same local-time
dependence applied to the aware-datetime branch and to ``date.today()``
in ``get_column_usage`` near midnight UTC.

FAILS on unfixed code, PASSES after the fix.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import Known, ProvenAge

# 2026-11-15T06:30:00Z, the boundary value: local midnight in
# America/Los_Angeles falls on 2026-11-14.
EPOCH = 1794724200.0
# 2020-01-01T06:30:00Z: safely in the past, so proven_age is positive
# whenever the test runs; UTC date 2020-01-01, LA date 2019-12-31.
OLD_EPOCH = 1577856600.0


def _under_tz(tz: str, fn):
    """Run fn with TZ set (Unix tzset); restores the previous TZ after."""
    if not hasattr(time, "tzset"):
        pytest.skip("tzset unavailable")
    prev = os.environ.get("TZ")
    os.environ["TZ"] = tz
    time.tzset()
    try:
        return fn()
    finally:
        if prev is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = prev
        time.tzset()


def test_parse_catalog_time_epoch_is_utc():
    from dataprune.adapters.dbt_adapter import _parse_catalog_time

    for tz in ("UTC", "America/Los_Angeles"):
        assert _under_tz(tz, lambda: _parse_catalog_time(EPOCH).value.day) == date(2026, 11, 15)
        assert _under_tz(tz, lambda: _parse_catalog_time(int(EPOCH)).value.day) == date(
            2026, 11, 15
        )


def test_parse_catalog_time_aware_datetime_is_utc():
    from dataprune.adapters.dbt_adapter import _parse_catalog_time

    # 2026-11-15 01:30 at +05:00 is 2026-11-14 20:30 UTC.
    aware = datetime(2026, 11, 15, 1, 30, tzinfo=timezone(timedelta(hours=5)))
    assert _parse_catalog_time(aware).value.day == date(2026, 11, 14)
    # A naive value's named date stands as written; its bound is computed elsewhere.
    assert _parse_catalog_time(datetime(2026, 11, 15, 6, 30)).value.day == date(2026, 11, 15)


class _FrozenDatetime(datetime):
    """Clock pinned at 2026-12-14T03:00Z: UTC date Dec 14, LA date Dec 13.

    ``now()`` honors its timezone argument: an explicit tz converts the
    frozen instant into it, and a bare call returns local naive wall
    time, so a regression to local wall-clock time fails the tests
    instead of silently reading the UTC date.
    """

    _frozen = datetime(2026, 12, 14, 3, 0, tzinfo=UTC)

    @classmethod
    def now(cls, tz=None):
        if tz is not None:
            return cls._frozen.astimezone(tz)
        return cls._frozen.astimezone().replace(tzinfo=None)


def test_frozen_clock_now_honors_timezone():
    assert _FrozenDatetime.now(UTC) == _FrozenDatetime._frozen
    assert _FrozenDatetime.now(timezone(timedelta(hours=-8))) == datetime(
        2026, 12, 13, 19, 0, tzinfo=timezone(timedelta(hours=-8))
    )
    la_wall = _under_tz("America/Los_Angeles", lambda: _FrozenDatetime.now())
    assert la_wall == datetime(2026, 12, 13, 19, 0)
    assert la_wall.tzinfo is None


def _adapter_with_epoch_catalog(tmp_path: Path, epoch: float) -> DbtAdapter:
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
                "stats": {"last_modified": {"value": epoch, "include": True}},
            },
        },
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog))
    return DbtAdapter(manifest_path=manifest_path, catalog_path=catalog_path)


def test_usage_proven_age_identical_under_both_tz(tmp_path, monkeypatch):
    import dataprune.adapters.dbt_adapter as dbt_adapter_mod

    adapter = _adapter_with_epoch_catalog(tmp_path, OLD_EPOCH)
    # Pin the clock: with the real clock this test only catches a
    # local-date regression while the local and UTC dates differ, so
    # never on UTC CI. Frozen at 03:00Z, a revert to date.today() gives
    # Dec 13 under Los Angeles instead of Dec 14.
    monkeypatch.setattr(dbt_adapter_mod, "datetime", _FrozenDatetime)

    def _usage():
        return [c.proven_age for c in adapter.get_column_usage("orders", 30)]

    utc = _under_tz("UTC", _usage)
    la = _under_tz("America/Los_Angeles", _usage)
    assert utc == la
    assert utc == [Known(ProvenAge(2538, date(2020, 1, 1)))]


def test_usage_string_date_counted_in_utc_days(tmp_path, monkeypatch):
    import dataprune.adapters.dbt_adapter as dbt_adapter_mod

    adapter = _adapter_with_epoch_catalog(tmp_path, "2026-11-14 10:00:00")
    monkeypatch.setattr(dbt_adapter_mod, "datetime", _FrozenDatetime)

    def _usage():
        return [c.proven_age for c in adapter.get_column_usage("orders", 30)]

    utc = _under_tz("UTC", _usage)
    la = _under_tz("America/Los_Angeles", _usage)
    # 29 days 5 hours have elapsed, so the proven lower bound is 29
    # under both timezones.
    assert utc == la == [Known(ProvenAge(29, date(2026, 11, 14)))]


def test_usage_instant_counted_in_utc_not_local_time(tmp_path, monkeypatch):
    import dataprune.adapters.dbt_adapter as dbt_adapter_mod

    adapter = _adapter_with_epoch_catalog(tmp_path, "2026-11-13 14:00:00")
    monkeypatch.setattr(dbt_adapter_mod, "datetime", _FrozenDatetime)

    def _usage():
        return [c.proven_age for c in adapter.get_column_usage("orders", 30)]

    utc = _under_tz("UTC", _usage)
    la = _under_tz("America/Los_Angeles", _usage)
    # The bound counts from 11-14 02:00Z, so 30 days 1 hour have
    # elapsed: 30 under both timezones. A naive local-now revert
    # reads 12-13 19:00 as UTC under Los Angeles, 29 days 17 hours
    # after the bound, so it gives 29 there.
    assert utc == la == [Known(ProvenAge(30, date(2026, 11, 13)))]

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Trailing Z/z on expiry timestamps means UTC on every Python version.

``datetime.fromisoformat`` accepts a trailing ``Z`` only on 3.11+, and
never accepts lowercase ``z``. Expiry strings flow through four parsers
(``parse_expiry_value``, ``expiry_sort_key``, ``decision_expired`` and
the SQLite store's ``_normalize_expiry``), so a ``Z`` expiry was
rejected before 3.11, never expired, and sorted as the longest hold there,
while lowercase ``z`` was rejected everywhere.

FAILS on unfixed code, PASSES after the fix, on 3.11 and 3.12.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from helpers import future_iso
from store_harness import SqliteStore

from dataprune.core.expiry import decision_expired, expiry_sort_key, parse_expiry_value
from dataprune.core.models import KeepAliveTag
from dataprune.core.recommendations import DecisionAction

UTC = UTC
INSTANT = datetime(2026, 11, 10, 0, 0, tzinfo=UTC)
BEFORE = datetime(2026, 11, 9, 23, 59, tzinfo=UTC)
AFTER = datetime(2026, 11, 10, 0, 0, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-11-10T00:00:00Z", datetime(2026, 11, 10, 0, 0, tzinfo=UTC)),
        ("2026-11-10T00:00:00z", datetime(2026, 11, 10, 0, 0, tzinfo=UTC)),
        (
            "2026-11-10T00:00:00.123Z",
            datetime(2026, 11, 10, 0, 0, 0, 123000, tzinfo=UTC),
        ),
        (
            "2026-11-10T00:00:00.123z",
            datetime(2026, 11, 10, 0, 0, 0, 123000, tzinfo=UTC),
        ),
    ],
)
def test_parse_expiry_value_accepts_z_suffix(text, expected):
    assert parse_expiry_value(text) == expected


def test_parse_expiry_value_accepts_date_only_z_suffix():
    assert parse_expiry_value("2026-11-10Z") == parse_expiry_value("2026-11-10")
    assert parse_expiry_value("2026-11-10z") == parse_expiry_value("2026-11-10")


@pytest.mark.parametrize("text", ["2026-11-10T00:00:00Z", "2026-11-10T00:00:00z"])
def test_expiry_sort_key_z_sorts_as_instant(text):
    assert expiry_sort_key(text) == expiry_sort_key("2026-11-10T00:00:00+00:00")
    assert expiry_sort_key(text) < expiry_sort_key("2026-11-11T00:00:00+00:00")
    assert expiry_sort_key(text) > expiry_sort_key("2026-11-09T00:00:00+00:00")


@pytest.mark.parametrize("text", ["2026-11-10T00:00:00Z", "2026-11-10T00:00:00z"])
def test_decision_expired_z_suffix(text):
    assert decision_expired(text, now=BEFORE) is False
    assert decision_expired(text, now=AFTER) is True


@pytest.mark.parametrize("suffix", ["Z", "z"])
def test_sqlite_backend_accepts_z_expiry(tmp_path, suffix):
    # The store rejects a past expiry, so a hard-coded expiry turns
    # into a failure once the wall clock passes it; compute it
    # relative to now instead, keeping the Z/z suffix under test.
    text = future_iso(days=30, suffix=suffix)
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose(
            adapter="duckdb",
            table="t",
            column="c1",
            schema_fingerprint="fp1",
            run_id="run1",
        )
        rec = store.decide(
            "duckdb",
            "t",
            "c1",
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold",
            expires_at=text,
        )
        parsed = parse_expiry_value(text)
        assert parsed is not None
        assert rec.events[-1].expires_at == parsed.isoformat()
        after = parse_expiry_value(text) + timedelta(seconds=1)
        assert decision_expired(rec.events[-1].expires_at, now=after) is True
    finally:
        store.close()


def test_keep_alive_tag_accepts_lowercase_z():
    tag = KeepAliveTag.from_raw({"tag": "keep", "expires_at": "2026-11-10T00:00:00z"})
    assert tag.expires_at == INSTANT

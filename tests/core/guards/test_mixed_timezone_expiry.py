# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Mixed-timezone keep-alive expiries compare safely.

A tz-less ISO timestamp is unparsable: expiry strings need an explicit
offset, so the guard never sees a naive datetime from a tag. Aware
expiries with different offsets still compare (min/max over aware
datetimes), and a naive datetime *object* still normalises to UTC in
``parse_expiry_value`` and in the ``KeepAliveTag`` field validator.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from guard_contexts import make_guard_context

from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.models import ColumnMetadata, KeepAliveTag, parse_expiry_value

# Guard verdicts read the context clocks, so pin both: the 2030
# expiries below stay future and the 2000/2001 ones stay past on
# any run date.
_TODAY = date(2026, 1, 1)
_NOW = datetime(2026, 1, 1, tzinfo=UTC)


class _StubProvider:
    def __init__(self, tags):
        self._tags = tags

    def is_keep_alive(self, table: str, column: str) -> bool:
        return True

    def get_keep_alive_tags(self, table: str, column: str) -> list:
        return self._tags


def _run_guard(tags) -> object:
    guard = KeepAliveGuard()
    cols = [ColumnMetadata(name="c1", table="t", query_count=5, created_date="")]
    return guard.run(
        cols,
        KeepAliveGuardConfig(),
        context=make_guard_context(keep_alive_provider=_StubProvider(tags), today=_TODAY, now=_NOW),
    )


def test_mixed_offset_future_expiries_do_not_raise():
    """Mixed-offset tags evaluate, earlier one reported."""
    result = _run_guard(
        [
            {"tag": "plus-five", "expires_at": "2030-06-01T12:00:00+05:00"},
            {"tag": "utc", "expires_at": "2030-07-01T12:00:00+00:00"},
        ],
    )
    assert [c.name for c in result.failed] == ["c1"]
    assert "2030-06-01" in result.reasons["c1"]


def test_expired_plus_live_still_protects():
    """Expiry decisions are unchanged: the live tag still protects.

    Two expired tags exercise the expired-tag display ``max`` while
    the live tag keeps the column protected.
    """
    result = _run_guard(
        [
            {"tag": "old-five", "expires_at": "2000-01-01T12:00:00+05:00"},
            {"tag": "old-aware", "expires_at": "2001-01-01T12:00:00+00:00"},
            {"tag": "live", "expires_at": "2030-07-01T12:00:00+00:00"},
        ],
    )
    assert [c.name for c in result.failed] == ["c1"]


def test_all_expired_pair_reenters_pipeline():
    """Both past (mixed offsets) → prunable again, no crash."""
    result = _run_guard(
        [
            {"tag": "old-five", "expires_at": "2000-01-01T12:00:00+05:00"},
            {"tag": "old-aware", "expires_at": "2001-01-01T12:00:00+00:00"},
        ],
    )
    assert [c.name for c in result.passed] == ["c1"]


def test_all_expired_pair_with_is_keep_false():
    """Third comparison site (`keep_alive.py:313-323`): provider says not
    keep-alive but returns expired tags — re-enters pipeline."""

    class _ContradictingProvider(_StubProvider):
        def is_keep_alive(self, table: str, column: str) -> bool:
            return False

    guard = KeepAliveGuard()
    cols = [ColumnMetadata(name="c1", table="t", query_count=5, created_date="")]
    result = guard.run(
        cols,
        KeepAliveGuardConfig(),
        context=make_guard_context(
            keep_alive_provider=_ContradictingProvider(
                [
                    {"tag": "old-five", "expires_at": "2000-01-01T12:00:00+05:00"},
                    {"tag": "old-aware", "expires_at": "2001-01-01T12:00:00+00:00"},
                ],
            ),
            today=_TODAY,
            now=_NOW,
        ),
    )
    assert [c.name for c in result.passed] == ["c1"]


def test_parser_rejects_tz_less_string():
    assert parse_expiry_value("2030-06-01T12:00:00") is None  # date-literal: parse-only


def test_fullwidth_digits_tag_read_as_permanent():
    """A tag with fullwidth digits is unparsable, so it holds permanently."""
    result = _run_guard(
        [{"tag": "keep", "expires_at": "２０２０-０１-０１"}],
    )
    assert [c.name for c in result.failed] == ["c1"]


def test_parser_passes_through_naive_datetime_as_utc():
    parsed = parse_expiry_value(datetime(2030, 6, 1, 12, 0, 0))  # date-literal: parse-only
    assert parsed == datetime(2030, 6, 1, 12, 0, 0, tzinfo=UTC)  # date-literal: parse-only


def test_parser_leaves_aware_and_dates_alone():
    aware = datetime(2030, 6, 1, 12, 0, 0, tzinfo=UTC)  # date-literal: parse-only
    assert parse_expiry_value(aware) == aware
    parsed_date = parse_expiry_value("2030-06-01")  # date-literal: parse-only
    assert type(parsed_date) is not datetime
    assert str(parsed_date) == "2030-06-01"  # date-literal: parse-only


def test_direct_construction_normalises_naive():
    tag = KeepAliveTag(
        tag="k", expires_at=datetime(2030, 6, 1, 12, 0, 0)
    )  # date-literal: parse-only
    assert tag.expires_at == datetime(2030, 6, 1, 12, 0, 0, tzinfo=UTC)  # date-literal: parse-only

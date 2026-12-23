# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The scan clock and the warehouse clock-skew helper: capture, tolerance, message."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dataprune.core.clock import (
    CLOCK_SKEW_TOLERANCE,
    ScanClock,
    clock_skew_refusal,
    unreadable_clock_refusal,
)

NOW = datetime(2026, 12, 14, 10, 0, 1, tzinfo=UTC)


def _refusal(server_now: datetime, started: datetime, finished: datetime) -> str | None:
    return clock_skew_refusal(
        warehouse="Snowflake",
        server_now=server_now,
        read_started=started,
        read_finished=finished,
    )


def test_refused_offset_just_past_the_tolerance_reads_above_it() -> None:
    """15:00.000001 refuses, and the message never reads as 15 min or less."""
    bracket = (NOW, NOW)
    ahead = _refusal(NOW + timedelta(minutes=15, microseconds=1), *bracket)
    assert ahead is not None and "(more than 15 min ahead)" in ahead
    behind = _refusal(NOW - timedelta(minutes=15, microseconds=1), *bracket)
    assert behind is not None and "(more than 15 min behind)" in behind
    # Past the halfway minute the rounded minutes show, above the tolerance.
    later = _refusal(NOW + timedelta(minutes=15, seconds=31), *bracket)
    assert later is not None and "(16 min ahead)" in later


def test_tolerance_is_fifteen_minutes() -> None:
    assert timedelta(minutes=15) == CLOCK_SKEW_TOLERANCE


def test_in_tolerance_proceeds_both_signs() -> None:
    bracket = (NOW, NOW + timedelta(seconds=1))
    assert _refusal(NOW + timedelta(minutes=14), *bracket) is None
    assert _refusal(NOW - timedelta(minutes=14), *bracket) is None


def test_boundary_is_inclusive() -> None:
    bracket = (NOW, NOW + timedelta(seconds=1))
    midpoint = NOW + timedelta(milliseconds=500)
    assert _refusal(midpoint + timedelta(minutes=15), *bracket) is None
    assert _refusal(midpoint - timedelta(minutes=15), *bracket) is None


def test_past_tolerance_refuses_both_signs() -> None:
    bracket = (NOW, NOW + timedelta(seconds=1))
    ahead = _refusal(NOW + timedelta(minutes=16), *bracket)
    assert ahead is not None and "16 min ahead" in ahead
    behind = _refusal(NOW - timedelta(minutes=16), *bracket)
    assert behind is not None and "16 min behind" in behind


def test_refusal_names_both_instants() -> None:
    server = datetime(2026, 12, 14, 10, 16, 3, tzinfo=UTC)
    refusal = _refusal(server, NOW, NOW + timedelta(seconds=2))
    assert refusal is not None
    assert "The Snowflake clock reads 2026-12-14T10:16:03+00:00" in refusal
    assert "this machine reads 2026-12-14T10:00:02+00:00" in refusal


def test_offset_is_measured_against_the_bracket_midpoint() -> None:
    # A 20-minute-wide bracket with the server at its midpoint
    # proceeds: a slow read is not skew.
    started = NOW - timedelta(minutes=10)
    finished = NOW + timedelta(minutes=10)
    assert _refusal(NOW, started, finished) is None
    # And the midpoint, not an endpoint, anchors the offset: 16
    # minutes past the midpoint refuses however wide the bracket.
    refusal = _refusal(NOW + timedelta(minutes=16), started, finished)
    assert refusal is not None and "16 min ahead" in refusal


def test_naive_datetime_is_a_programming_error() -> None:
    naive = datetime(2026, 12, 14, 10, 0, 1)
    with pytest.raises(ValueError, match="naive server_now"):
        _refusal(naive, NOW, NOW)
    with pytest.raises(ValueError, match="naive read_started"):
        _refusal(NOW, naive, NOW)
    with pytest.raises(ValueError, match="naive read_finished"):
        _refusal(NOW, NOW, naive)


def test_capture_reads_now_and_its_local_date() -> None:
    before = datetime.now(UTC)
    clock = ScanClock.capture()
    after = datetime.now(UTC)
    assert before <= clock.now <= after
    assert clock.today == clock.now.astimezone().date()


def test_capture_is_pinned_by_the_clock_fixtures(fixed_clock) -> None:
    clock = ScanClock.capture()
    assert clock.now == fixed_clock
    assert clock.today == fixed_clock.astimezone().date()


def test_now_is_normalized_to_utc() -> None:
    local = NOW.astimezone()
    clock = ScanClock(now=local, today=local.astimezone().date())
    assert clock.now == NOW
    assert clock.now.tzinfo == UTC


def test_naive_now_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be aware"):
        ScanClock(now=datetime(2024, 3, 15, 12, 0), today=NOW.astimezone().date())


def test_today_must_be_a_date_agreeing_with_now() -> None:
    with pytest.raises(TypeError, match="today must be a date"):
        ScanClock(now=NOW, today=NOW)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not the local date"):
        ScanClock(now=NOW, today=(NOW - timedelta(days=5)).astimezone().date())


def test_clock_is_frozen() -> None:
    clock = ScanClock(now=NOW, today=NOW.astimezone().date())
    with pytest.raises(Exception, match="cannot assign to field"):
        clock.now = NOW  # type: ignore[misc]


def test_clock_messages_use_neutral_wording() -> None:
    """Neither refusal reads as "{warehouse}'s clock" for any warehouse."""
    skew = _refusal(NOW + timedelta(minutes=16), NOW, NOW + timedelta(seconds=1))
    assert skew is not None
    unreadable = unreadable_clock_refusal(
        warehouse="Databricks", statement="SELECT unix_micros(current_timestamp())"
    )
    for message in (skew, unreadable):
        assert "'s clock" not in message

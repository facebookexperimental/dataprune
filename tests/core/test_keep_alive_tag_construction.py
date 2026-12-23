# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Directly built keep-alive tags follow the documented expiry rule.

A date-only expiry holds through the end of that day everywhere
on Earth, so a tag built with ``expires_at="2027-03-31"`` holds
all of 2027-03-31, never lapsing at midnight UTC. Values that
are not expiries at all (an integer read as an epoch, a naive
datetime string) are refused instead of being silently
misread into an early lapse. Tags read from raw provider data
keep their fail-closed reading: an unparsable stored expiry
holds permanently.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from dataprune.core.models import KeepAliveTag


def test_date_only_string_stays_a_date_and_holds_through_that_day() -> None:
    """'2027-03-31' is the date 2027-03-31, holding at noon UTC that day."""
    tag = KeepAliveTag(expires_at="2027-03-31")
    assert tag.expires_at == date(2027, 3, 31)
    assert not isinstance(tag.expires_at, datetime)
    assert tag.is_expired(now=datetime(2027, 3, 31, 12, 0, tzinfo=UTC)) is False
    assert tag.is_expired(now=datetime(2027, 4, 1, 12, 0, tzinfo=UTC)) is True


def test_integer_expiry_is_refused_not_read_as_an_epoch() -> None:
    """20270331 and other non-expiry types raise instead of lapsing in 1970."""
    with pytest.raises(ValidationError):
        KeepAliveTag(expires_at=20270331)
    with pytest.raises(ValidationError):
        KeepAliveTag(expires_at=0)
    with pytest.raises(ValidationError):
        KeepAliveTag(expires_at=True)
    with pytest.raises(ValidationError):
        KeepAliveTag(expires_at=2027.5)


def test_naive_datetime_string_is_refused() -> None:
    """A datetime string without an offset is not a documented expiry."""
    with pytest.raises(ValidationError):
        KeepAliveTag(expires_at="2027-03-31T00:00:00")  # date-literal: parse-only


def test_rfc3339_string_parses_to_its_instant() -> None:
    """An offset datetime string keeps its exact instant."""
    tag = KeepAliveTag(expires_at="2027-03-31T06:00:00+02:00")
    assert tag.expires_at == datetime(2027, 3, 31, 6, 0, tzinfo=timezone(timedelta(hours=2)))
    assert isinstance(tag.expires_at, datetime)
    assert tag.is_expired(now=datetime(2027, 3, 31, 3, 59, tzinfo=UTC)) is False
    assert tag.is_expired(now=datetime(2027, 3, 31, 4, 1, tzinfo=UTC)) is True


def test_date_and_datetime_objects_pass_through() -> None:
    """Date/datetime objects keep their meaning; a naive datetime means UTC."""
    assert KeepAliveTag(expires_at=date(2027, 3, 31)).expires_at == date(
        2027, 3, 31
    )  # date-literal: parse-only
    naive = KeepAliveTag(expires_at=datetime(2027, 3, 31, 6, 0))  # date-literal: parse-only
    assert naive.expires_at == datetime(2027, 3, 31, 6, 0, tzinfo=UTC)  # date-literal: parse-only


def test_empty_and_missing_expiry_mean_permanent() -> None:
    """No expiry, and an empty string, read as no expiry."""
    assert KeepAliveTag().expires_at is None
    assert KeepAliveTag(expires_at="").expires_at is None
    assert KeepAliveTag(expires_at=None).is_expired() is False


def test_created_at_is_audit_only_and_never_refuses() -> None:
    """created_at parses when valid; anything unparsable reads back None."""
    assert KeepAliveTag(created_at="2026-01-02").created_at == date(2026, 1, 2)
    assert KeepAliveTag(created_at=20260102).created_at is None
    assert KeepAliveTag(created_at="2026-01-02T00:00:00").created_at is None
    assert KeepAliveTag(created_at=["2026-01-02"]).created_at is None
    tag = KeepAliveTag(tag="keep")
    tag.created_at = 20260102
    assert tag.created_at is None


def test_assignment_is_validated_too() -> None:
    """Assigning an expiry after construction follows the same rule."""
    tag = KeepAliveTag(tag="keep")
    tag.expires_at = "2027-03-31"  # date-literal: parse-only
    assert tag.expires_at == date(2027, 3, 31)  # date-literal: parse-only
    with pytest.raises(ValidationError):
        tag.expires_at = 20270331


def test_raw_unparsable_expiry_still_holds_permanently() -> None:
    """Provider data with an unparsable expiry keeps its fail-closed reading."""
    tag = KeepAliveTag.from_raw({"tag": "keep", "expires_at": 20270331})
    assert tag.expires_at is None
    assert tag.is_expired(now=datetime(2999, 1, 1, tzinfo=UTC)) is False
    dated = KeepAliveTag.from_raw({"tag": "keep", "expires_at": "2027-03-31"})
    assert dated.expires_at == date(2027, 3, 31)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One expiry parser on every Python version.

The accepted shapes are matched by explicit regex and built with the
date/datetime constructors, never ``fromisoformat``: the same inputs
parse the same way on 3.11 and 3.12. Run this file on both interpreters.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from dataprune.core.expiry import (
    PastExpiryError,
    date_only_expiry_instant,
    decision_expired,
    parse_expiry_value,
    validate_expiry_value,
)

UTC = UTC


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-03-31", date(2026, 3, 31)),
        ("2026-03-31Z", date(2026, 3, 31)),
        ("2026-03-31z", date(2026, 3, 31)),
        ("2026-03-31+00:00", date(2026, 3, 31)),
        ("2026-03-31-05:00", date(2026, 3, 31)),
        (" 2026-03-31 ", date(2026, 3, 31)),
        ("2026-03-31T10:00:00Z", datetime(2026, 3, 31, 10, 0, tzinfo=UTC)),
        ("2026-03-31T10:00:00z", datetime(2026, 3, 31, 10, 0, tzinfo=UTC)),
        ("2026-03-31t10:00:00z", datetime(2026, 3, 31, 10, 0, tzinfo=UTC)),
        (
            "2026-03-31T10:00:00+05:30",
            datetime(2026, 3, 31, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        ),
        (
            "2026-03-31T10:00:00-00:00",
            datetime(2026, 3, 31, 10, 0, tzinfo=UTC),
        ),
        (
            "2026-03-31T10:00:00.5+00:00",
            datetime(2026, 3, 31, 10, 0, 0, 500000, tzinfo=UTC),
        ),
        (
            "2026-03-31T10:00:00.123456789+00:00",
            datetime(2026, 3, 31, 10, 0, 0, 123456, tzinfo=UTC),
        ),
    ],
)
def test_parse_expiry_value_accepted_shapes(text: str, expected) -> None:
    assert parse_expiry_value(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "20260331",  # basic format: fromisoformat accepts on 3.11+, never here
        "2026-W12-3",  # week date
        "2026-090",  # ordinal date
        "2026-03-31 10:00:00",  # space separator
        "2026-03-31T10:00:00",  # naive datetime, never silently UTC
        "2026-03-31T10:00:00+0000",  # non-colon offset
        "2026-03-31T10:00:00,5+00:00",  # comma fraction
        "2026-03-31T10:00+00:00",  # missing seconds
        "2026-03-31T10:00:00+00",  # short offset
        "2026-03-31T25:00:00+00:00",  # hour out of range
        "2026-03-31T10:00:60+00:00",  # leap second
        "2026-13-01",  # month out of range
        "2026-02-30",  # day out of range
        "2026-03-31-garbage",
        "next March",
        "",
        "   ",
        "2026-03-31T10:00:00+24:00",  # offset out of range
        "2026-03-31T10:00:00+00:99",  # offset minute out of range
        "2026-03-31T10:00:00.+00:00",  # empty fraction
        "2026-03-31T10:00:00Zgarbage",
        "2026-03-31+24:00",  # date-only offset out of range
        "２０２０-０１-０１",  # fullwidth digits are not RFC 3339 digits
        "٢٠٣٠-١٢-٣١",  # Arabic-Indic digits
        "2٠30-12-31",  # mixed ASCII and Arabic-Indic digits
        "２０２０-０１-０１T００:００:００Z",  # fullwidth datetime
    ],
)
def test_parse_expiry_value_rejected_shapes(text: str) -> None:
    assert parse_expiry_value(text) is None


def test_parse_expiry_value_rejects_non_ascii_digits_as_permanent() -> None:
    for text in ("２０２０-０１-０１", "٢٠３０-١２-٣１", "2٠30-12-31"):
        assert parse_expiry_value(text) is None
        assert decision_expired(text) is False


@pytest.mark.parametrize("value", [None, True, False, 0, 20260331, 1.5, ""])
def test_parse_expiry_value_non_string_values(value) -> None:
    assert parse_expiry_value(value) is None


def test_parse_expiry_value_passes_through_objects() -> None:
    assert parse_expiry_value(date(2030, 1, 1)) == date(2030, 1, 1)  # date-literal: parse-only
    aware = datetime(2030, 1, 1, 10, 0, tzinfo=UTC)  # date-literal: parse-only
    assert parse_expiry_value(aware) == aware
    assert parse_expiry_value(datetime(2030, 1, 1, 10, 0)) == aware  # date-literal: parse-only


def test_validate_expiry_value_normalizes(frozen_clock) -> None:
    assert validate_expiry_value(None) is None
    assert validate_expiry_value("") is None
    assert validate_expiry_value("   ") is None
    assert validate_expiry_value("2099-01-01") == "2099-01-01"
    assert validate_expiry_value("2099-01-01T10:00:00Z") == "2099-01-01T10:00:00+00:00"
    assert validate_expiry_value("2099-01-01t10:00:00z") == "2099-01-01T10:00:00+00:00"
    assert (
        validate_expiry_value("2099-01-01T10:00:00.5+00:00") == "2099-01-01T10:00:00.500000+00:00"
    )
    assert validate_expiry_value("2099-01-01T10:00:00+05:30") == "2099-01-01T10:00:00+05:30"
    # The pinned day: a local-clock read could lapse before the
    # validation in the last timezone still on that day.
    today = frozen_clock.date().isoformat()
    assert validate_expiry_value(today) == today


def test_validate_expiry_value_refuses_past_and_unparsable() -> None:
    with pytest.raises(PastExpiryError, match="already in the past"):
        validate_expiry_value("2000-01-01")
    with pytest.raises(PastExpiryError, match="already in the past"):
        validate_expiry_value("2000-01-01T00:00:00+00:00")
    with pytest.raises(ValueError, match="unparsable"):
        validate_expiry_value("next March")
    naive = (datetime.now(UTC) + timedelta(days=365)).strftime("%Y-%m-%dT%H:%M:%S")
    with pytest.raises(ValueError, match="unparsable"):
        validate_expiry_value(naive)
    basic = (date.today() + timedelta(days=365)).strftime("%Y%m%d")
    with pytest.raises(ValueError, match="unparsable"):
        validate_expiry_value(basic)
    with pytest.raises(ValueError, match="unparsable"):
        validate_expiry_value("２０２０-０１-０１")


def test_validate_expiry_value_accepts_maximum_date() -> None:
    assert validate_expiry_value("9999-12-31") == "9999-12-31"
    assert date_only_expiry_instant(date(9999, 12, 31)) == datetime.max.replace(tzinfo=UTC)


def test_past_expiry_error_is_a_typed_internal_error() -> None:
    """A past expiry is an internal error, never ValueError."""
    from dataprune.core.expiry import PastExpiryError
    from dataprune.errors import DataPruneError

    assert issubclass(PastExpiryError, DataPruneError)
    assert not issubclass(PastExpiryError, ValueError)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Malformed keep-alive expiry parses as real date.

Before the fix:

    '2026-03-31'          -> date(2026, 3, 31)
    '2026-03-31-garbage'  -> date(2026, 3, 31)     accepted, wrong
    'next March'          -> None                  correct: permanent
    '2026-13-99'          -> None                  correct

parse_expiry_value fail-closed posture already exists (None = permanent).
'2026-03-31-garbage' bypasses it by parsing ten-char prefix, so typo becomes
real date, protection lapses instead of never.

Fix: reject trailing content, not parse prefix. Regression rows must stay.

Fails on a behavioural difference, not a missing attribute.
"""

from __future__ import annotations

from datetime import date

from dataprune.core.models import KeepAliveTag, parse_expiry_value


def test_garbage_suffix_rejected_as_permanent():
    # Failed before the fix: returns date(2026,3,31), should be None (permanent fail-closed)
    result = parse_expiry_value("2026-03-31-garbage")
    assert result is None, f"expected None for garbage suffix, got {result!r}"


def test_next_march_still_permanent():
    # Regression: must stay None (permanent) — this makes guard safe
    result = parse_expiry_value("next March")
    assert result is None


def test_invalid_month_day_still_permanent():
    # Regression: must stay None
    result = parse_expiry_value("2026-13-99")
    assert result is None


def test_keep_alive_tag_with_garbage_expiry_is_permanent():
    # End-to-end: tag dict loaded off disk with garbage expiry should be permanent
    tag = KeepAliveTag.from_raw({"tag": "keep", "expires_at": "2026-03-31-garbage"})
    assert tag.expires_at is None
    # Permanent means not expired
    assert tag.is_expired() is False


def test_offset_suffix_still_date():
    # Neighbour: date with offset but no time should still be date inclusive
    result = parse_expiry_value("2026-03-31+00:00")
    assert result == date(2026, 3, 31)


def test_from_raw_reads_only_canonical_keys():
    from types import SimpleNamespace

    # Alias keys are not read: a dropped expiry alias never sets an expiry,
    # even when expires_at is absent or None.
    tag = KeepAliveTag.from_raw(
        {"tag": "t", "expires_at": None, "expiry": "2030-01-01"}
    )  # date-literal: parse-only
    assert tag.expires_at is None
    tag = KeepAliveTag.from_raw(
        {"tag": "t", "expiry": "2030-01-01", "expires": "2040-01-01"}
    )  # date-literal: parse-only
    assert tag.expires_at is None
    # Only the canonical key is read for tag/reason/actor.
    assert KeepAliveTag.from_raw({"tag": None, "key": "k"}).tag == ""
    assert KeepAliveTag.from_raw({"tag": "t", "justification": None, "reason": "r"}).reason == "r"
    assert KeepAliveTag.from_raw({"tag": "t", "actor": None, "created_by": "u"}).actor is None
    # Dropped aliases are not read for dicts or attribute objects alike.
    assert KeepAliveTag.from_raw({"tag": "t", "justification_reason": "hold"}).reason is None
    assert (
        KeepAliveTag.from_raw(SimpleNamespace(tag="t", justification_reason="hold")).reason is None
    )
    # Same for attribute objects: only canonical attributes are read.
    obj = SimpleNamespace(tag="t", expires_at=None, expiry="2030-01-01")  # date-literal: parse-only
    assert KeepAliveTag.from_raw(obj).expires_at is None

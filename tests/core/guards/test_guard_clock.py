# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Guard clocks: recency follows `today`, keep-alive verdicts follow `now`.

The context carries two clocks because the base code used two: recency
ages are computed against the local date, while keep-alive expiry
comparisons use the UTC instant (`now` is authoritative in
`KeepAliveTag.is_expired` when given). `today` still appears in
keep-alive metadata. A context whose `today` and `now.date()` disagree
pins down which clock each guard reads.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from dataprune.core.guards.base import GuardContext
from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
from dataprune.core.models import ColumnMetadata

TODAY = date(2026, 3, 10)
LATER_NOW = datetime(2026, 3, 12, 0, 0, tzinfo=UTC)
EARLIER_NOW = datetime(2026, 3, 11, 0, 0, tzinfo=UTC)


def _col(name: str, created_date: str) -> ColumnMetadata:
    return ColumnMetadata(name=name, table="t", query_count=0, created_date=created_date)


def test_recency_uses_today_not_now_date() -> None:
    """89 days old against `today` fails, though 91 against `now.date()`."""
    created = (TODAY - timedelta(days=89)).isoformat()
    col = _col("c", created)
    context = GuardContext(today=TODAY, now=LATER_NOW)
    result = RecencyGuard().run([col], RecencyGuardConfig(min_age_days=90), context=context)
    assert [c.name for c in result.failed] == ["c"]
    assert "89d" in result.reasons["c"]
    control = RecencyGuard().run(
        [col],
        RecencyGuardConfig(min_age_days=90),
        context=GuardContext(today=TODAY + timedelta(days=2), now=LATER_NOW),
    )
    assert [c.name for c in control.passed] == ["c"]


class _TagProvider:
    """A keep-alive provider serving one datetime tag and one date-only tag."""

    def is_keep_alive(self, table: str, column: str) -> bool:
        return True

    def get_keep_alive_tags(self, table: str, column: str) -> list[dict[str, str]]:
        return [
            {"tag": "keep", "reason": "dated", "expires_at": "2026-03-11T12:00:00+00:00"},
            {"tag": "keep", "reason": "dateless", "expires_at": "2026-03-10"},
        ]


def test_keep_alive_verdicts_follow_now_metadata_follows_today() -> None:
    """Datetime and date-only expiries are decided by `now`; metadata names `today`."""
    col = _col("c", "2020-01-01")
    later = KeepAliveGuard().run(
        [col],
        KeepAliveGuardConfig(),
        context=GuardContext(today=TODAY, now=LATER_NOW, keep_alive_provider=_TagProvider()),
    )
    assert [c.name for c in later.passed] == ["c"]
    assert len(later.metadata["expired_tags_map"]["c"]) == 2
    assert later.metadata["reference_date"] == TODAY.isoformat()
    earlier = KeepAliveGuard().run(
        [col],
        KeepAliveGuardConfig(),
        context=GuardContext(today=TODAY, now=EARLIER_NOW, keep_alive_provider=_TagProvider()),
    )
    assert [c.name for c in earlier.failed] == ["c"]
    assert earlier.metadata["reference_date"] == TODAY.isoformat()

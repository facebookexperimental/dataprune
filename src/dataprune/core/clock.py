# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One clock per scan, plus the warehouse clock-skew guard.

A scan captures a :class:`ScanClock` once and hands it to every
table's pipeline run and every adapter, so a scan that crosses
midnight judges every table against the same instant. Warehouses
bind the client scan instant in their time bounds, so a scan whose
client clock disagrees with the warehouse clock would judge ages
and windows wrongly: each warehouse adapter reads its server clock
once per scan and calls :func:`clock_skew_refusal`; a skew past
the tolerance refuses the scan instead of misjudging it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

CLOCK_SKEW_TOLERANCE = timedelta(minutes=15)
"""Largest warehouse/client clock offset a scan accepts."""


def local_date(moment: datetime) -> date:
    """Local date of an instant, built through this module's binding.

    ``datetime.date()`` returns an exact ``date``, dropping the test
    doubles that rebind this module; constructing through the binding
    keeps the double's type, so validation agrees with capture
    wherever the clock is pinned or shifted.
    """
    local = moment.astimezone()
    return date(local.year, local.month, local.day)


@dataclass(frozen=True)
class ScanClock:
    """One scan's clock: the instant it started and that instant's local date.

    The scan captures one of these and hands it to every table's
    pipeline run and every adapter context, so every verdict in the
    scan judges against the same instant. ``now`` is aware and
    normalized to UTC; ``today`` is the local date of that same
    instant. A mismatched pair is a programming error.
    """

    now: datetime
    today: date

    def __post_init__(self) -> None:
        if not isinstance(self.now, datetime):
            raise TypeError(f"ScanClock.now must be a datetime, got {type(self.now).__name__}")
        if self.now.tzinfo is None or self.now.utcoffset() is None:
            raise ValueError("ScanClock.now must be aware")
        object.__setattr__(self, "now", self.now.astimezone(UTC))
        if isinstance(self.today, datetime) or not isinstance(self.today, date):
            raise TypeError(f"ScanClock.today must be a date, got {type(self.today).__name__}")
        if self.today != local_date(self.now):
            raise ValueError(
                f"ScanClock.today {self.today.isoformat()} is not the local date of "
                f"now {self.now.isoformat()}"
            )

    @classmethod
    def capture(cls) -> ScanClock:
        """Capture the current instant and its local date, through this module's bindings."""
        now = datetime.now(UTC)
        return cls(now=now, today=local_date(now))


def clock_skew_refusal(
    *,
    warehouse: str,
    server_now: datetime,
    read_started: datetime,
    read_finished: datetime,
) -> str | None:
    """Refuse a scan whose warehouse clock disagrees, or None when it agrees.

    The offset is ``server_now`` minus the midpoint of the client
    bracket (``read_started``, ``read_finished``): the client time
    *at the read*, not the scan-start instant, so a slow sign-in
    cannot look like skew. All values are aware datetimes; a naive
    one is a programming error. An offset within the tolerance
    (inclusive) proceeds; anything past it refuses with one line
    naming both instants and the offset.
    """
    for name, value in (
        ("server_now", server_now),
        ("read_started", read_started),
        ("read_finished", read_finished),
    ):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"clock_skew_refusal needs aware datetimes, got naive {name}")
    midpoint = read_started + (read_finished - read_started) / 2
    offset = server_now - midpoint
    if abs(offset) <= CLOCK_SKEW_TOLERANCE:
        return None
    minutes = round(abs(offset).total_seconds() / 60)
    limit = round(CLOCK_SKEW_TOLERANCE.total_seconds() / 60)
    # A refused offset never reads as the tolerance or less: one that
    # rounds down to it reads as "more than" the tolerance.
    amount = f"{minutes} min" if minutes > limit else f"more than {limit} min"
    direction = "ahead" if offset > timedelta(0) else "behind"
    return (
        f"The {warehouse} clock reads {server_now.isoformat()} but this machine reads "
        f"{midpoint.isoformat()} ({amount} {direction}); ages and windows would be "
        "wrong, so the scan refuses. Fix the clock and rerun."
    )


def unreadable_clock_refusal(*, warehouse: str, statement: str) -> str:
    """Refuse a scan whose warehouse clock returned no usable timestamp.

    One wording source for every warehouse's unreadable-clock refusal.
    """
    return (
        f"The {warehouse} clock could not be read ({statement} returned no usable "
        "timestamp); ages and windows can't be trusted, so the scan refuses."
    )

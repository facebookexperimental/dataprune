# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private shared expiry helpers.

One rule governs every date-only expiry, in the decision store and in
adapter keep-alive tags alike: a date-only expiry D holds through the end of D
everywhere on Earth ("Anywhere on Earth"), i.e. it expires at
``date_only_expiry_instant(D)`` = D+1 12:00 UTC. Datetime expiries
expire exactly at their instant.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time, timedelta, timezone
from typing import Any

from dataprune.errors import DataPruneError

# Explicit shape for an RFC 3339 offset: Z/z, or ±HH:MM with minutes 00-59.
_OFFSET = r"([Zz]|[+-]\d{2}:[0-5]\d)"
# Date-only expiry: YYYY-MM-DD, with an optional Z/z or offset suffix
# that still reads as that date (inclusive). No other trailing content.
# re.ASCII: \d must match ASCII digits only — a Unicode digit (fullwidth,
# Arabic-Indic) is not an RFC 3339 digit and must not parse.
_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})" + _OFFSET + r"?", re.ASCII)
# Datetime expiry: RFC 3339 with an explicit offset. The offset is
# mandatory: a naive datetime is unparsable, never silently UTC.
_DATETIME_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?" + _OFFSET,
    re.ASCII,
)


def utc_now_iso() -> str:
    """Current UTC instant, ISO format."""
    return datetime.now(UTC).isoformat()


def _offset_tz(offset: str) -> timezone:
    """Timezone for an RFC 3339 offset designator.

    Raises:
        ValueError: Offset range the timezone cannot represent.
    """
    if offset in ("Z", "z"):
        return UTC
    sign = -1 if offset[0] == "-" else 1
    hours = int(offset[1:3])
    minutes = int(offset[4:6])
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def _parse_date_match(match: re.Match[str]) -> date | None:
    """Date for a date-shape match, or None when the calendar or offset is unreal."""
    try:
        value = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None
    offset = match.group(4)
    if offset is not None:
        try:
            _offset_tz(offset)
        except ValueError:
            return None
    return value


def _parse_datetime_match(match: re.Match[str]) -> datetime | None:
    """Datetime for a datetime-shape match, or None when any part is unreal."""
    frac = match.group(7) or ""
    micros = int(frac[:6].ljust(6, "0")) if frac else 0
    try:
        tz = _offset_tz(match.group(8))
        return datetime(
            int(match.group(1)),
            int(match.group(2)),
            int(match.group(3)),
            int(match.group(4)),
            int(match.group(5)),
            int(match.group(6)),
            micros,
            tzinfo=tz,
        )
    except ValueError:
        return None


def parse_expiry_value(v: Any) -> datetime | date | None:
    """Parse a raw expiry value into date or datetime, or None if unparsable.

    Strings match one explicit shape or nothing: ``YYYY-MM-DD`` (with an
    optional ``Z``/``z`` or offset suffix, still a date), or RFC 3339
    with an explicit offset. The shapes are matched by regex and built
    with the date/datetime constructors, never ``fromisoformat``, so
    every Python version parses the same inputs the same way: no
    basic-format dates, week dates, ordinal dates, space separators,
    naive datetimes, or non-colon offsets. Every datetime returned is
    timezone-aware. Non-string values keep their standing rules: a
    datetime or date passes through (naive datetimes mean UTC), while
    booleans and numbers are unparsable.
    """
    if v is None:
        return None
    if isinstance(v, datetime):
        return v if v.tzinfo is not None else v.replace(tzinfo=UTC)
    if isinstance(v, date):
        return v
    if isinstance(v, bool):
        # A boolean is not an expiry: False is a natural way to write
        # "never expires" in a hand-written holds file or a provider tag,
        # and True must not
        # become one second past the epoch. Unparsable (fail-closed).
        return None
    if isinstance(v, (int, float)):
        # Numeric expiries are unparsable, not epoch timestamps. A bare
        # 0, a YYYYMMDD integer such as 20270331, and a float would all
        # otherwise parse as a date in 1970 and silently stop protecting
        # the column; no provider declares epoch units, so there is no
        # numeric form that can mean a real expiry here. Returning None
        # takes the same fail-closed path as an unparsable string:
        # permanent hold plus a warning naming the value.
        return None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        match = _DATE_RE.fullmatch(s)
        if match is not None:
            return _parse_date_match(match)
        match = _DATETIME_RE.fullmatch(s)
        if match is not None:
            return _parse_datetime_match(match)
        return None
    return None


class PastExpiryError(DataPruneError):
    """Expiry already past; carries the normalized expiry.

    Callers add their own advice for a permanent hold: the way to pass
    no expiry differs by command (``--no-expiry`` for reject, omitting
    ``--expires-at`` elsewhere), so the core message carries none.
    """

    def __init__(self, normalized: str) -> None:
        self.normalized = normalized
        super().__init__(f"expiry {normalized!r} is already in the past")


def validate_expiry_value(value: str | None) -> str | None:
    """Expiry in stored (normalized) form, or None when no expiry.

    The one validator for expiry input on every path: parse with the
    strict shapes, normalize to ISO form (dates stay dates, datetimes
    carry an explicit offset), and refuse past values.

    Raises:
        ValueError: Unparsable expiry.
        PastExpiryError: Past expiry.
    """
    if value is None:
        return None
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        return None
    parsed = parse_expiry_value(text)
    if parsed is None:
        raise ValueError(
            f"unparsable expiry {value!r} — use YYYY-MM-DD or RFC 3339 with an explicit offset"
        )
    normalized = parsed.isoformat()
    if decision_expired(normalized):
        raise PastExpiryError(normalized)
    return normalized


def expiry_sort_key(expires_at: str | datetime | date | None) -> tuple[int, datetime]:
    """Sort key for hold expiries: no expiry and unparsable input sort longest.

    Date-only expiries rank by the instant they lapse (D+1 12:00 UTC),
    the same Anywhere-on-Earth rule ``decision_expired`` uses, so a
    date-only hold is never ranked below a shorter datetime hold: the
    longest hold governs the carry after a schema change, the
    'protected until' text, and the longer-tag note.
    """
    far = datetime.max.replace(tzinfo=UTC)
    if expires_at is None or (isinstance(expires_at, str) and not expires_at.strip()):
        return (1, far)
    if isinstance(expires_at, str):
        parsed = parse_expiry_value(expires_at.strip())
        if parsed is None:
            return (1, far)
    else:
        parsed = expires_at
    if isinstance(parsed, datetime):
        key = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    else:
        key = date_only_expiry_instant(parsed)
    return (0, key)


def date_only_expiry_instant(d: date) -> datetime:
    """Instant a date-only expiry D lapses: end of D everywhere on Earth.

    D+1 12:00 UTC is when the last timezone on Earth (UTC-12) leaves D,
    so the hold covers the whole of D in every timezone. The cutoff
    saturates at ``datetime.max``: D+1 overflows for the maximum date,
    and a saturated cutoff never raises and never expires.
    """
    if d >= date.max:
        return datetime.max.replace(tzinfo=UTC)
    return datetime.combine(d + timedelta(days=1), time(12, 0), tzinfo=UTC)


def decision_expired(expires_at: str | None, now: date | datetime | None = None) -> bool:
    """Whether an ISO expiry has passed.

    None/empty never expires; unparsable never expires (fail-closed:
    protection holds, and entry points validate strictly).

    A date-only expiry D expires at D+1 12:00 UTC (see
    ``date_only_expiry_instant``); a datetime expiry expires at its
    instant. A date ``now`` compares at that day's 00:00 UTC.
    """
    if not expires_at or not expires_at.strip():
        return False
    expiry = parse_expiry_value(expires_at.strip())
    if expiry is None:
        return False
    ref = now if now is not None else datetime.now(UTC)
    if isinstance(ref, datetime):
        ref_dt = ref if ref.tzinfo is not None else ref.replace(tzinfo=UTC)
    else:
        ref_dt = datetime.combine(ref, datetime.min.time(), tzinfo=UTC)
    if isinstance(expiry, datetime):
        exp = expiry if expiry.tzinfo is not None else expiry.replace(tzinfo=UTC)
        return ref_dt >= exp
    return ref_dt >= date_only_expiry_instant(expiry)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared data models for DataPrune pipeline."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import Enum
from math import isfinite
from typing import Any, TypeAlias, TypeGuard
from urllib.parse import SplitResult, parse_qsl, urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationInfo, field_validator

from dataprune.core.expiry import date_only_expiry_instant, parse_expiry_value

# The adapter-author types defined here, re-exported by
# dataprune.adapters.protocols. The remaining models stay importable
# from this module.
__all__ = [
    "JSONScalar",
    "KeepAliveTag",
]


class Verdict(str, Enum):  # noqa: UP042 - str() must stay "Verdict.PRUNE", not the value
    """Column verdict: prune, keep, review, or already scheduled."""

    PRUNE = "prune"
    KEEP = "keep"
    REVIEW = "review"
    # On the cleanup list already: removal is scheduled, so the column is
    # neither prunable nor kept — it needs no further action.
    ALREADY_SCHEDULED = "already_scheduled"


@dataclass
class ColumnMetadata:
    """Column facts a guard reads: identity, usage, age, kind, owner.

    Args:
        name: Column name.
        table: Table the column belongs to.
        query_count: Queries in the window; None means UNKNOWN, not zero.
        created_date: ISO date string; "" means unknown.
        data_type: Column data type, or None when unknown.
        owner: Owner reported by the usage source, or None.
        proven_age_ge_days: Proven lower bound on age in days, or None.
        proven_checkpoint_as_of: Checkpoint ds that proved the lower bound, or None.
        column_kind: Provider column kind (native or derived); None means UNKNOWN.
    """

    name: str
    table: str
    # queries in the window; None means UNKNOWN (source did not return it),
    # which must be treated as not prunable (fail closed). Absent from
    # the usage result is UNKNOWN, not zero.
    # Zero (0) means source explicitly says zero — genuinely prunable candidate.
    # None means source did not mention it — unknown, do not prune.
    query_count: int | None
    created_date: str  # ISO date string, "" means unknown
    data_type: str | None = None
    owner: str | None = None
    # Lower-bound provenance from an adapter checkpoint lookup.
    # If set, proves column existed at least this many days ago, without
    # providing an exact creation date. Evidence rendering must show
    # ">=N" rather than fabricating an exact age.
    proven_age_ge_days: int | None = None
    # Optional checkpoint ds that proved the lower bound, for debugging.
    proven_checkpoint_as_of: str | None = None
    # Provider column kind: native (stored) or derived (computed at query time).
    # None means source did not say — UNKNOWN, not native. Derived columns
    # are computed at query time and free no physical storage — not
    # prunable as a storage-reduction candidate. None / unrecognised must
    # fail closed (do-not-prune), matching recency (created_date missing =>
    # unknown => withheld) and lineage (unavailable => unknown => withheld).
    column_kind: str | None = None

    def age_days(self, reference: date | None = None) -> int | None:
        """Compute age in days from created_date to reference (today by default).

        Returns None when created_date is missing, empty, or unparsable — this is
        the intentional sentinel for never-queried / unknown-age columns. The
        RecencyGuard fails closed on None (do-not-prune), and evidence rendering
        shows "unknown" rather than a fabricated number.
        """
        if not self.created_date or not self.created_date.strip():
            return None
        ref = reference or date.today()
        try:
            created = date.fromisoformat(self.created_date)
        except ValueError:
            try:
                created = datetime.fromisoformat(self.created_date).date()
            except ValueError:
                return None
        return (ref - created).days


def short_repr(value: object, *, limit: int = 80) -> str:
    """``repr(value)`` truncated to ``limit`` characters plus an ellipsis.

    Boundary errors echo provider values; an unbounded repr would print
    a hostile 200k-character value in full.
    """
    text = repr(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


_SECRET_KEY_MARKERS = (
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "private_key",
    "api_key",
)


def _name_is_secret(name: str) -> bool:
    """True when a name contains a secret marker or ends with ``_key``."""
    lowered = name.lower()
    return lowered.endswith("_key") or any(marker in lowered for marker in _SECRET_KEY_MARKERS)


def option_entry_is_secret(key: str, value: Any) -> bool:
    """True when an option entry names or carries a secret.

    The name rule is one case-insensitive check: the key
    contains a secret marker or ends with ``_key``.
    ``SecretStr`` values count whatever their key. Declaring
    option specs marks secrets precisely; this rule covers
    entries no spec marks.
    """
    if isinstance(value, SecretStr):
        return True
    return _name_is_secret(key)


# One adapter-data value: a JSON scalar. A bool is itself, never
# the int it equals, and a float must be finite (JSON has neither
# infinity nor NaN).
JSONScalar: TypeAlias = str | bool | int | float | None

_ADAPTER_DATA_MAX_ENTRIES = 8
_ADAPTER_DATA_MAX_KEY_LENGTH = 64
_ADAPTER_DATA_MAX_VALUE_LENGTH = 4096
_ADAPTER_DATA_MIN_INTEGER = -(2**63)
_ADAPTER_DATA_MAX_INTEGER = 2**63 - 1


# A password in any authority, at any depth: a URL nested in scheme
# prefixes (jdbc:postgresql://user:pass@host), or one inside another
# URL's query. Userinfo holds no "/", "?", "#" or whitespace.
_AUTHORITY_USERINFO_RE = re.compile(r"//([^/?#\s]*)@")
# One scheme prefix ("jdbc:", "oracle:", "thin:").
_SCHEME_PREFIX_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")
# Userinfo at the very start of a layer, with no "//": "user:pass@host".
_LEADING_USERINFO_RE = re.compile(r"([^/?#\s@]*)@")
# Oracle's userinfo after a scheme prefix: jdbc:oracle:thin:user/pass@host.
_SLASH_USERINFO_RE = re.compile(r"[^/@\s:;?#]+/[^/@\s;?#]*@")
# A Windows drive path ("C:\\x"), whose drive letter reads as a scheme.
_WINDOWS_DRIVE_RE = re.compile(r"[A-Za-z]:[\\/]")
# Registered schemes whose path is an address, not an authority:
# "mailto:user@host" names a mailbox, not user "mailto" with a password.
_ADDRESS_SCHEMES = frozenset({"mailto", "sip", "sips", "xmpp", "im", "pres", "tel", "fax", "news"})
# Parameter names are compared exactly after normalization: lowercased,
# with "-", "_", "." and spaces removed, so "pass_word" is "password"
# and "X-API-Key" is "xapikey". Never a substring: "token_count" and
# "partition_key" are not secret names. Names ending in "signature"
# count too (X-Amz-Signature, SharedAccessSignature).
#
# Names that carry a credential wherever a URL query, a fragment or a
# connection string holds them.
_SECRET_PARAMETER_NAMES = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "pw",
        "pass",
        "passphrase",
        "sslpassword",
        "secret",
        "clientsecret",
        "secretkey",
        "privatekey",
        "accountkey",
        "sharedaccesskey",
        "accesskey",
        "apikey",
        "apitoken",
        "token",
        "accesstoken",
        "authtoken",
        "idtoken",
        "refreshtoken",
        "sessiontoken",
        "securitytoken",
        "sastoken",
        "credential",
        "credentials",
        "sas",
        "bearer",
        "jwt",
    }
)
# Names that carry a credential in a URL's query or fragment only: a
# signed URL's sig, an API key=, Firebase's auth=. In a connection
# string they name a method (Auth=Kerberos, AuthMech), and in a plain
# string they are ordinary.
_URL_SECRET_PARAMETER_NAMES = frozenset({"sig", "key", "auth", "xapikey"})
# Keywords that mark a value as a connection string: libpq keyword
# DSNs, ODBC and ADO.NET strings, JDBC driver properties, Azure
# storage, Event Hubs, Service Bus and IoT Hub strings. The unambiguous
# password names mark one too ("password=..."); the short "pass" and
# "pw" do not ("pass=true" is a plain fact), though inside a
# connection string they still count as secrets.
_CONNECTION_KEYWORDS = frozenset(
    {
        "host",
        "hostaddr",
        "port",
        "dbname",
        "database",
        "databasename",
        "server",
        "user",
        "uid",
        "username",
        "userid",
        "driver",
        "dsn",
        "datasource",
        "initialcatalog",
        "account",
        "accountname",
        "warehouse",
        "sslmode",
        "service",
        "servicename",
        "authmech",
        "transportmode",
        "httppath",
        "defaultendpointsprotocol",
        "endpointsuffix",
        "endpoint",
        "hostname",
        "sharedaccesskeyname",
        "entitypath",
        "password",
        "passwd",
        "pwd",
    }
)
# One name=value pair in a connection string: after the start, a
# space (libpq), ";" (ODBC, ADO.NET, JDBC), ":" (DB2) or a URL
# delimiter.
_CONNECTION_PAIR_RE = re.compile(r"(^|[\s;:?&#])([A-Za-z_][\w.\-]*)\s*=")


def _normalized_parameter_name(name: str) -> str:
    """A parameter name lowercased, without "-", "_", "." or spaces."""
    return re.sub(r"[-_.\s]", "", name.lower())


def _parameter_is_secret(name: str, *, in_url: bool) -> bool:
    """True when a parameter name, exactly after normalization, carries a credential."""
    normalized = _normalized_parameter_name(name)
    if normalized in _SECRET_PARAMETER_NAMES or normalized.endswith("signature"):
        return True
    return in_url and normalized in _URL_SECRET_PARAMETER_NAMES


def _query_or_fragment_carries_secret(parsed: SplitResult) -> bool:
    """True when the query or fragment holds a secret-named parameter.

    The query keeps the key rule's markers as well, as before ("signing_key",
    "TOKEN"); a value with a scheme also counts the URL-only names. Names are
    percent-decoded.
    """
    in_url = bool(parsed.scheme)
    for name, _ in parse_qsl(parsed.query, keep_blank_values=True):
        if _name_is_secret(name) or _parameter_is_secret(name, in_url=in_url):
            return True
    return any(
        _parameter_is_secret(name, in_url=in_url)
        for name, _ in parse_qsl(parsed.fragment, keep_blank_values=True)
    )


def _connection_property_is_secret(name: str) -> bool:
    """True when a normalized property name, inside a connection string, is secret.

    The secret names, plus names ending in "signature" or "token"
    (``personal_access_token``). ``key`` and ``auth`` stay URL-only:
    in a connection string they name a method (``Auth=Kerberos``).
    """
    return name in _SECRET_PARAMETER_NAMES or name.endswith(("signature", "token"))


def _connection_string_carries_secret(value: str) -> bool:
    """True when a connection string holds a secret-named property.

    Only a value shaped like a connection string counts: a
    ``name=value`` pair names a connection keyword (``host``,
    ``user``, ``server``, ``uid``, ``endpoint``, ``password``, ...),
    or a ``;`` list of at least two pairs names a secret
    (``SharedAccessKey=...;EntityPath=...``). A plain string such as
    ``partition_key=ds`` or ``pass=true`` is not scanned, so an
    innocent fact is never refused for its parameter names.
    """
    pairs = [
        (delimiter, _normalized_parameter_name(name))
        for delimiter, name in _CONNECTION_PAIR_RE.findall(value)
    ]
    names = [name for _, name in pairs]
    secret = any(_connection_property_is_secret(name) for name in names)
    if not secret:
        return False
    if any(name in _CONNECTION_KEYWORDS for name in names):
        return True
    return len(pairs) >= 2 and any(delimiter == ";" for delimiter, _ in pairs)


def _url_layers(value: str) -> list[tuple[str, str | None]]:
    """The value, then each remainder after a leading scheme prefix.

    ``jdbc:oracle:thin:u/p@h`` yields itself, ``oracle:thin:u/p@h``,
    ``thin:u/p@h`` and ``u/p@h``, each with the scheme stripped to
    reach it (None for the value itself). Unwrapping stops at ``//``:
    an authority is read where it starts.
    """
    layers: list[tuple[str, str | None]] = [(value, None)]
    rest = value
    while True:
        match = _SCHEME_PREFIX_RE.match(rest)
        if match is None or rest[match.end() :].startswith("//"):
            return layers
        scheme = rest[: match.end() - 1].lower()
        rest = rest[match.end() :]
        layers.append((rest, scheme))


def _leading_userinfo_has_password(value: str) -> bool:
    """True when a layer starts with a userinfo that holds a password.

    Covers the forms with no ``//``: a bare ``user:pass@host``, and
    Oracle's ``user/pass@host`` after a scheme prefix. Every layer is
    read, so a password holding a colon is still found one layer
    down (``user:pa:ss@host`` reads as ``pa:ss@host`` there). A
    leading ``user:password`` counts only when the password is
    non-empty and colon-free: ``jdbc:oracle:thin:@host`` is a chain
    of scheme prefixes, not a user ``jdbc`` with a password. The
    value's own address scheme (``mailto:user@host``) and a Windows
    drive path are not userinfo, though a password after either
    still counts (``sip:user:pass@host``).
    """
    for layer, stripped in _url_layers(value):
        if stripped is None:
            if _WINDOWS_DRIVE_RE.match(layer):
                continue
            match = _SCHEME_PREFIX_RE.match(layer)
            if match is not None and layer[: match.end() - 1].lower() in _ADDRESS_SCHEMES:
                continue
        leading = _LEADING_USERINFO_RE.match(layer)
        if leading is not None:
            _user, colon, password = leading.group(1).partition(":")
            if colon and password and ":" not in password:
                return True
        if stripped is not None and _SLASH_USERINFO_RE.match(layer):
            return True
    return False


def _url_carries_credentials(value: str) -> bool:
    """True when a URL or connection string carries a credential.

    A credential is a password in any userinfo (at any depth: a URL
    nested in scheme prefixes such as ``jdbc:postgresql://user:pass@host``
    or inside another URL, a bare ``user:pass@host``, Oracle's
    ``user/pass@host`` after a scheme prefix such as
    ``jdbc:oracle:thin:``), even an empty one; a secret-named parameter
    in a query or fragment; or a secret-named property in a value
    shaped like a connection string (libpq keyword DSN, ODBC, ADO.NET,
    JDBC driver properties). Only structure counts, so a plain path
    or a plain ``name=value`` string holding a secret word passes, as
    does a user with no password. An authority the parser cannot read
    fails closed: its message can echo the authority, and a refused
    value never prints.
    """
    try:
        parsed = urlsplit(value)
        if parsed.password is not None:
            return True
    except ValueError:
        return True
    if any(":" in userinfo for userinfo in _AUTHORITY_USERINFO_RE.findall(value)):
        return True
    if _leading_userinfo_has_password(value):
        return True
    if _query_or_fragment_carries_secret(parsed):
        return True
    return _connection_string_carries_secret(value)


def checked_adapter_data(data: Mapping[Any, Any]) -> dict[str, JSONScalar]:
    """Copy adapter data after checking it against the record contract.

    The hook accessor and the run-record reader share this check, so
    a stored record holds exactly what the hook may answer: string
    keys, JSON-scalar values, no secret entry, and the size caps.

    Args:
        data: Adapter facts for one run record.

    Returns:
        A copy of the mapping.

    Raises:
        ValueError: An entry is secret, a string is a URL or
            connection string carrying credentials, an integer is
            outside the signed 64-bit range, a value is nested or a
            non-finite float, or a size cap is exceeded (8 entries,
            64-character keys, 4096-character string values). The
            reason names no key or value, so a refused secret never
            prints.
    """
    if len(data) > _ADAPTER_DATA_MAX_ENTRIES:
        raise ValueError(
            f"{len(data)} entries, at most {_ADAPTER_DATA_MAX_ENTRIES} may be recorded"
        )
    checked: dict[str, JSONScalar] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise ValueError("a non-string key, expected str")
        if option_entry_is_secret(key, value):
            raise ValueError(
                "a secret-named key or a secret value; "
                "non-secret adapter facts only, never credentials"
            )
        if value is not None and not isinstance(value, (str, bool, int, float)):
            raise ValueError("a value that is not a JSON scalar (str, bool, int, float, or None)")
        if isinstance(value, float) and not isfinite(value):
            raise ValueError("a non-finite float value")
        if len(key) > _ADAPTER_DATA_MAX_KEY_LENGTH:
            raise ValueError(f"a key longer than {_ADAPTER_DATA_MAX_KEY_LENGTH} characters")
        if isinstance(value, str) and len(value) > _ADAPTER_DATA_MAX_VALUE_LENGTH:
            raise ValueError(
                f"a string value longer than {_ADAPTER_DATA_MAX_VALUE_LENGTH} characters"
            )
        if isinstance(value, str) and _url_carries_credentials(value):
            raise ValueError(
                "a URL or connection string carrying credentials; "
                "non-secret adapter facts only, never credentials"
            )
        if (
            not isinstance(value, bool)
            and isinstance(value, int)
            and not _ADAPTER_DATA_MIN_INTEGER <= value <= _ADAPTER_DATA_MAX_INTEGER
        ):
            raise ValueError("an integer outside the signed 64-bit range")
        checked[key] = value
    return checked


# Proven-age cap: 100 years in days. No real table is older, so a
# value above the cap (say 10**100) is not a real table age either:
# invalid, not proven.
MAX_PROVEN_AGE_DAYS = 36500


# Timestamps before this floor are placeholders (epoch 0 and similar
# sentinels), never proof: no real table predates it.
AGE_FLOOR = date(1990, 1, 1)


def is_placeholder_timestamp(value: date | datetime | None) -> bool:
    """True when a timestamp predates the plausible-age floor.

    Epoch 0 and similar sentinels mean "unknown", never proof: a
    created or last-altered timestamp before 1990-01-01 reads as
    unknown age, fail-closed.
    """
    if not isinstance(value, date):
        return False
    if isinstance(value, datetime):
        day = value.astimezone(UTC).date() if value.tzinfo is not None else value.date()
    else:
        day = value
    return day < AGE_FLOOR


def is_valid_proven_age(value: Any) -> TypeGuard[int | None]:
    """True when a proven-age value is usable: None or a capped non-negative int.

    A bool is never a usable proven age: ``True`` is an ``int`` in
    Python, so a bare ``isinstance`` check would read it as one day of
    proven age and let unknown age prove a column old.

    Args:
        value: Candidate proven-age lower bound.

    Returns:
        True when ``value`` is None or a non-negative int that is not a bool
        and is at most ``MAX_PROVEN_AGE_DAYS``.
    """
    if value is None:
        return True
    return (
        isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_PROVEN_AGE_DAYS
    )


def effective_age(col: ColumnMetadata) -> int | None:
    """Exact age, else proven lower bound, else None."""
    exact = col.age_days()
    if exact is not None:
        return exact
    proven = getattr(col, "proven_age_ge_days", None)
    if is_valid_proven_age(proven) and proven is not None:
        return proven
    return None


def age_display(col: ColumnMetadata, *, prefer_proven: bool = False, suffix: str = "") -> str:
    """Render age honestly — exact, lower-bound, or unknown."""
    if prefer_proven:
        proven_first = getattr(col, "proven_age_ge_days", None)
        if is_valid_proven_age(proven_first) and proven_first is not None:
            return f">={proven_first}{suffix}"
    exact = col.age_days()
    if exact is not None:
        return f"{exact}{suffix}"
    proven = getattr(col, "proven_age_ge_days", None)
    if is_valid_proven_age(proven) and proven is not None:
        return f">={proven}{suffix}"
    return "unknown"


@dataclass
class GuardCheckDetail:
    """One guard's result for one column.

    Args:
        guard: Guard name.
        passed: Whether the guard passed for this column.
        reason: Guard reason text.
        metadata: Structural per-check metadata (evaluated, applicable, skip reason).
    """

    guard: str
    passed: bool
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceCard:
    """Per-column evidence: verdict, guard checks, lineage, and owner team.

    Args:
        column: Column the card describes.
        verdict: Column verdict.
        checks: One check per guard.
        downstream_consumers: Lineage consumers of the column.
        owner_team: Owning team, or None when unknown.
        usage_as_of: Newest usage partition the counts came from, or None.
        checkpoint_max_as_of: Newest usage partition the recency checkpoint observed, or None.
    """

    column: ColumnMetadata
    verdict: Verdict
    checks: list[GuardCheckDetail] = field(default_factory=list)
    downstream_consumers: list[str] = field(default_factory=list)
    # Owner team artifact (rotation / team / group / org), never an
    # individual user name. A live-resolved person must never be stored
    # here; resolve at render time only.
    owner_team: str | None = None
    # Newest usage partition (ds) the usage counts came from, and the newest
    # usage partition the recency checkpoint observed. Recorded so a card
    # can be audited for staleness; None for adapters without a usage
    # partition (e.g. DuckDB).
    usage_as_of: str | None = None
    checkpoint_max_as_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the card to a dict.

        Returns:
            Serialized card.
        """
        # age_days() returns None for unknown — keep None in dict, rendering sites
        # show "unknown" rather than a fabricated sentinel. For threshold-proven
        # recency (checkpoint ds = latest - min_age), age_days is None but
        # proven_age_ge_days holds lower bound, rendered as ">=90" not exact.
        d: dict[str, Any] = {
            "column": self.column.name,
            "table": self.column.table,
            "verdict": self.verdict.value,
            "query_count": self.column.query_count,
            "created_date": self.column.created_date,
            "age_days": self.column.age_days(),
            "data_type": self.column.data_type,
            # No column.owner fallback: ColumnMetadata.owner rides usage rows
            # (row.get("owner")), which prefer the person-shaped field. If the
            # team is unset the honest value is the existing unknown
            # (renderers show "unknown"), not whatever the row called owner.
            "owner_team": self.owner_team,
            "downstream_consumers": self.downstream_consumers,
            "checks": [
                {
                    "guard": c.guard,
                    "passed": c.passed,
                    "reason": c.reason,
                    "metadata": c.metadata,
                }
                for c in self.checks
            ],
        }
        if self.usage_as_of is not None:
            d["usage_as_of"] = self.usage_as_of
        if self.checkpoint_max_as_of is not None:
            d["checkpoint_max_as_of"] = self.checkpoint_max_as_of
        # Include threshold provenance when present for machine-readable honesty
        if (
            is_valid_proven_age(self.column.proven_age_ge_days)
            and self.column.proven_age_ge_days is not None
        ):
            d["proven_age_ge_days"] = self.column.proven_age_ge_days
            d["age_display"] = age_display(self.column, prefer_proven=True)
            if self.column.proven_checkpoint_as_of:
                d["proven_checkpoint_as_of"] = self.column.proven_checkpoint_as_of
        else:
            d["age_display"] = age_display(self.column, prefer_proven=True)
        return d


MAX_DATA_SOURCE_FAILURE_CAUSE_LENGTH = 200
# Bounded per-group sample: a failure covering a whole table names a
# few columns, not all of them, in the record and the summary.
DATA_SOURCE_FAILURE_SAMPLE_SIZE = 10


@dataclass
class DataSourceFailure:
    """One check that could not run because its data source failed.

    A data source failed when the scan actually called a source it is
    configured to use and that call errored or timed out: a provider
    exception, a permission denial, a timeout, or a store that stayed
    busy past its wait. The affected columns stay kept / not evaluated;
    the failure is recorded
    here so the scan's outcome names the check that could not run,
    instead of silently treating it as not evaluated.

    Not a failure: a capability the adapter declares absent (NOT
    APPLICABLE), evidence that is unknown by design (e.g. a source that
    ran and returned no rows), and a provider that was never wired —
    no call was made, so nothing failed.

    Grouping: the pipeline result carries one entry per failed
    column (full detail, so recommendation writes can exempt every failure
    column). The run record and the CLI summary carry one entry
    per (check, table) — see ``group_data_source_failures`` — with
    ``columns`` a bounded sample, ``column_count`` the total distinct
    columns, ``cause`` the first cause, and ``cause_count`` the
    distinct causes. ``column_count`` / ``cause_count`` default to the
    single-entry values when omitted.
    """

    check: str
    table: str
    columns: list[str] = field(default_factory=list)
    cause: str = ""
    column_count: int | None = None
    cause_count: int | None = None

    def __post_init__(self) -> None:
        if len(self.cause) > MAX_DATA_SOURCE_FAILURE_CAUSE_LENGTH:
            self.cause = self.cause[: MAX_DATA_SOURCE_FAILURE_CAUSE_LENGTH - 1] + "…"
        if self.column_count is None:
            self.column_count = len(self.columns)
        if self.cause_count is None:
            self.cause_count = 1 if self.cause else 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the failure to a dict.

        Returns:
            Serialized failure.
        """
        return {
            "check": self.check,
            "table": self.table,
            "columns": list(self.columns),
            "cause": self.cause,
            "column_count": self.column_count,
            "cause_count": self.cause_count,
        }

    @classmethod
    def from_dict(cls, data: Any) -> DataSourceFailure:
        """Rebuild from a decoded dict; malformed data raises.

        The stored-data decoder: ``RunRecord.from_dict`` runs every
        stored entry through here. (``from_metadata`` also uses it
        per dict entry, for in-memory guard metadata only.)
        """
        if not isinstance(data, dict):
            raise TypeError(f"data source failure must be an object, got {type(data).__name__}")
        for key in ("check", "table"):
            if not isinstance(data.get(key), str):
                raise TypeError(f"data source failure {key} must be a string")
        columns = data.get("columns")
        if columns is None:
            columns = []
        if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
            raise TypeError("data source failure columns must be an array of strings")
        cause = data.get("cause")
        if cause is not None and not isinstance(cause, str):
            raise TypeError("data source failure cause must be a string")
        column_count = data.get("column_count")
        if column_count is not None and (
            not isinstance(column_count, int) or isinstance(column_count, bool)
        ):
            raise TypeError("data source failure column_count must be an integer")
        cause_count = data.get("cause_count")
        if cause_count is not None and (
            not isinstance(cause_count, int) or isinstance(cause_count, bool)
        ):
            raise TypeError("data source failure cause_count must be an integer")
        return cls(
            check=data["check"],
            table=data["table"],
            columns=list(columns),
            cause=cause or "",
            column_count=column_count,
            cause_count=cause_count,
        )

    @classmethod
    def from_metadata(cls, value: Any) -> list[DataSourceFailure]:
        """Collect failures from a guard metadata value, leniently.

        In-memory guard metadata only — never stored blobs, which
        decode strictly per entry through ``from_dict``. Entries may
        already be DataSourceFailure objects (the guards'
        convention) or plain dicts (test doubles, older metadata);
        anything else is skipped, never a crash.
        """
        if value is None:
            return []
        if not isinstance(value, list):
            return []
        failures: list[DataSourceFailure] = []
        for item in value:
            if isinstance(item, DataSourceFailure):
                failures.append(item)
            elif isinstance(item, dict):
                try:
                    failures.append(cls.from_dict(item))
                except (TypeError, ValueError):
                    continue
        return failures


def failure_cause(exc: BaseException) -> str:
    """Short cause for a provider failure: exception type + message."""
    return f"{type(exc).__name__}: {exc}"


def group_data_source_failures(
    failures: list[DataSourceFailure],
) -> list[DataSourceFailure]:
    """Group ungrouped failures by (check, table).

    One entry per check+table, with ``columns`` a bounded sample of the
    distinct columns (first ``DATA_SOURCE_FAILURE_SAMPLE_SIZE`` in
    encounter order), ``column_count`` the total distinct columns,
    ``cause`` the first cause, and ``cause_count`` the distinct
    causes. Used where the full per-column list would flood: the
    run record and the CLI summary. Call exactly once, on
    ungrouped input — grouping an already-grouped list would count
    only the sample. The pipeline result stays ungrouped so recommendation
    writes can exempt every failure column.
    """
    order: list[tuple[str, str]] = []
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for failure in failures:
        key = (failure.check, failure.table)
        bucket = grouped.get(key)
        if bucket is None:
            bucket = {"sample": [], "seen_columns": set(), "causes": [], "seen_causes": set()}
            grouped[key] = bucket
            order.append(key)
        for column in failure.columns:
            if column not in bucket["seen_columns"]:
                bucket["seen_columns"].add(column)
                if len(bucket["sample"]) < DATA_SOURCE_FAILURE_SAMPLE_SIZE:
                    bucket["sample"].append(column)
        if failure.cause not in bucket["seen_causes"]:
            bucket["seen_causes"].add(failure.cause)
            bucket["causes"].append(failure.cause)
    result: list[DataSourceFailure] = []
    for check, table in order:
        bucket = grouped[(check, table)]
        causes: list[str] = bucket["causes"]
        result.append(
            DataSourceFailure(
                check=check,
                table=table,
                columns=list(bucket["sample"]),
                cause=causes[0] if causes else "",
                column_count=len(bucket["seen_columns"]),
                cause_count=len(causes),
            )
        )
    return result


@dataclass
class FunnelStage:
    """One funnel stage: a name, a column count, and a column sample.

    Args:
        name: Stage name.
        count: Columns that reached this stage.
        columns: Sample of column names in this stage.
    """

    name: str
    count: int
    columns: list[str] = field(default_factory=list)


@dataclass
class KeptOnRequestColumn:
    """A column kept on request by a rejection or keep-alive, with its expiry."""

    name: str
    source: str
    expires_at: str | None = None


@dataclass
class PipelineResult:
    """One scan's outcome: funnel, cards, verdicts, and guard metadata.

    Args:
        table: Table that was scanned.
        total_columns: Columns discovered.
        funnel: Funnel stages in pipeline order.
        evidence_cards: Per-column evidence cards.
        prunable: Prunable columns.
        kept: Kept columns.
        needs_review: Columns routed to human review.
        already_scheduled: Columns already scheduled for removal.
        already_scheduled_sources: Scheduled source per column.
        halted: Whether the run halted on the circuit breaker.
        halt_reason: Halt reason, or None.
        warnings: Guard warnings keyed by guard.
        guard_metadata: Structural evaluation status per guard.
        relation_name: Warehouse relation resolved by the adapter, or None.
        kept_on_request: Columns kept on request.
        usage_as_of: Newest usage partition, or None.
        checkpoint_max_as_of: Newest checkpoint partition, or None.
        data_source_failures: Checks that could not run because their data source failed.
    """

    table: str
    total_columns: int
    funnel: list[FunnelStage] = field(default_factory=list)
    evidence_cards: list[EvidenceCard] = field(default_factory=list)
    prunable: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    needs_review: list[str] = field(default_factory=list)
    already_scheduled: list[str] = field(default_factory=list)
    already_scheduled_sources: dict[str, str] = field(default_factory=dict)
    halted: bool = False
    halt_reason: str | None = None
    warnings: dict[str, str] = field(default_factory=dict)
    # Structural evaluation status per guard — explicit, not inferred from warning prose.
    guard_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Warehouse relation resolved by the adapter, if any; None when unknown.
    relation_name: str | None = None
    kept_on_request: list[KeptOnRequestColumn] = field(default_factory=list)
    # Newest usage partition and checkpoint max ds for this scan (None when
    # the provider could not determine them). Carried to the run record
    # and each evidence card.
    usage_as_of: str | None = None
    checkpoint_max_as_of: str | None = None
    # Checks that could not run because their data source failed: the scan
    # still finished and the affected columns stay kept / not evaluated.
    data_source_failures: list[DataSourceFailure] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Summary counts and funnel for a result.

        Returns:
            Summary dict.
        """
        return {
            "table": self.table,
            "total_columns": self.total_columns,
            "prunable_count": len(self.prunable),
            "kept_count": len(self.kept),
            "review_count": len(self.needs_review),
            "scheduled_count": len(self.already_scheduled),
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "warnings": self.warnings,
            "funnel": [
                {"stage": f.name, "count": f.count, "columns_sample": f.columns[:20]}
                for f in self.funnel
            ],
        }


# ---------------------------------------------------------------------------
# Keep-Alive tag model — plain pydantic model with no guard logic.
# Moved from guards/keep_alive.py to models.py so adapters can depend on
# the model without depending on a guard.
# ---------------------------------------------------------------------------

EXPIRY_KEYS = ("expires_at",)

_TAG_KEYS = ("tag",)
# "owner" is deliberately NOT a reason alias: a provider's
# {"owner": "alice"} must not render a person's username into reports as
# the reason.
_REASON_KEYS = ("reason",)
_ACTOR_KEYS = ("actor",)
_CREATED_KEYS = ("created_at",)

# Keys from_raw deliberately never reads and never surfaces (see the
# `_REASON_KEYS` comment: `owner` must not reach reasons or logs).
_TAG_IGNORED_KEYS = ("owner",)

# Names the key a rekey copy came from; never read for hold semantics or as a reason.
_TAG_PROVENANCE_KEYS = ("copied_from",)

# Names the adapter that wrote the key; never read for holds.
_TAG_ADAPTER_KEYS = ("adapter",)

# Every key that is not unknown: everything from_raw reads, plus the
# deliberately-ignored keys. Anything else on a dict tag is unknown:
# never read, never silent — the caller warns naming the keys.
_TAG_KNOWN_KEYS = frozenset(
    _TAG_KEYS
    + _REASON_KEYS
    + EXPIRY_KEYS
    + _ACTOR_KEYS
    + _CREATED_KEYS
    + _TAG_IGNORED_KEYS
    + _TAG_PROVENANCE_KEYS
    + _TAG_ADAPTER_KEYS
)


def unknown_tag_keys(raw: Any) -> list[str]:
    """Unknown keys on a raw dict tag, sorted.

    A key is unknown when it is neither read nor deliberately
    ignored; [] otherwise. The tag itself still parses and still
    holds; the caller warns naming the keys, so a renamed key
    or a typo can never silently stop providing its reason.
    """
    if not isinstance(raw, dict):
        return []
    return sorted(set(raw) - _TAG_KNOWN_KEYS)


_MISSING = object()


def _lookup(raw: Any, key: str) -> Any:
    """Value of key on a dict or attribute object, or _MISSING when absent."""
    if isinstance(raw, dict):
        return raw.get(key, _MISSING)
    return getattr(raw, key, _MISSING)


def _first_key(raw: Any, keys: tuple[str, ...]) -> Any:
    """First present key value (None counts as present), or _MISSING."""
    for key in keys:
        value = _lookup(raw, key)
        if value is not _MISSING:
            return value
    return _MISSING


def _first_key_str(raw: Any, keys: tuple[str, ...]) -> str | None:
    """First non-None key value as a string, or None."""
    for key in keys:
        value = _lookup(raw, key)
        if value is not None and value is not _MISSING:
            return value if isinstance(value, str) else str(value)
    return None


def keep_alive_column_key(name: str) -> str:
    """The column spelling holds compare: stripped and lowercased.

    A hold recorded from documentation matches the warehouse column
    even when the two differ only in case or edge whitespace.
    """
    return name.strip().lower()


def extract_raw_expiry_value(raw: Any) -> tuple[bool, Any]:
    """Return (found, raw_value) for expiry if a known expiry key is present.

    Distinguishes "no expiry given" (found=False) from "expiry given but maybe
    unparsable" (found=True). Empty-string values are treated as not provided
    to keep backward compat; they are not considered invalid.
    """
    # KeepAliveTag instances already have parsed expiry; if they were built via
    # from_raw with an unparsable value, the raw is lost. Treat them as not having
    # a raw invalid expiry here – the invalid detection happens at the dict/object
    # level above. For a KeepAliveTag that was constructed directly with a bad value,
    # pydantic would have raised, so this is safe.
    if isinstance(raw, BaseModel):
        # Avoid treating the model's default None as "found"
        # Check if expiry was explicitly set in model_fields_set and is not None?
        # For KeepAliveTag, we treat only non-None as found, but since from_raw
        # already maps invalid to None, we can't detect invalid here.
        return False, None

    value = _first_key(raw, EXPIRY_KEYS)
    # None means no expiry given for our purposes
    if value is _MISSING or value is None:
        return False, None
    if isinstance(value, str) and value.strip() == "":
        return False, None
    return True, value


class KeepAliveTag(BaseModel):
    """Structured keep-alive tag carrying a reason and optional expiry.

    Backwards-compatible with legacy string tags (treated as permanent unless
    an expiry is supplied) and with dicts lacking audit fields (actor and
    created_at read back None). ``expires_at`` and ``created_at`` accept a
    date, a datetime, or an expiry string (``YYYY-MM-DD``, holding through
    that day, or an RFC 3339 datetime with an explicit offset); other
    ``expires_at`` values are refused, while an unparsable
    ``created_at`` — audit data only, never read by any expiry
    check — reads back None. Providers may return:
    - str  -> permanent tag
    - dict with keys tag, reason, expires_at, actor, created_at
    - KeepAliveTag instance
    - any object with attributes tag, reason, expires_at, actor, created_at
    """

    tag: str = Field(default="")
    reason: str | None = Field(default=None)
    # Invariant: a datetime here is always timezone-aware. Naive input
    # means UTC — enforced by _assume_utc_for_naive below, so comparison sites
    # (guard latest-expiry max, is_expired) never see a naive/aware mix.
    expires_at: datetime | date | None = Field(default=None)
    # Audit: who placed the tag and when. Old tags without these
    # keys read back None (old-tag compatible).
    actor: str | None = Field(default=None)
    created_at: datetime | date | None = Field(default=None)

    model_config = ConfigDict(extra="allow", populate_by_name=True, validate_assignment=True)

    @field_validator("expires_at", "created_at", mode="before")
    @classmethod
    def _parse_expiry_strictly(cls, v: Any, info: ValidationInfo) -> datetime | date | None:
        """One expiry rule for construction and assignment.

        Every value routes through ``parse_expiry_value``, the
        rule the file reader uses: a date stays a date (holding
        through that day), a datetime keeps its instant, an
        ``YYYY-MM-DD`` or offset-datetime string parses to
        those, and empty means no expiry. Anything else is
        refused for ``expires_at``: an integer must never read
        as an epoch, and a naive datetime string must never
        read as midnight UTC. ``created_at`` is audit data no
        expiry check reads, so an unparsable value there reads
        back None instead of refusing the tag. Raw provider
        data keeps its fail-closed reading through
        ``from_raw``, which maps unparsable values to no expiry
        before construction.
        """
        if info.field_name == "created_at":
            if v is None or (isinstance(v, str) and not v.strip()):
                return None
            if isinstance(v, (datetime, date)):
                return parse_expiry_value(v)
            if isinstance(v, str):
                return parse_expiry_value(v)
            return None
        if v is None:
            return None
        if isinstance(v, (datetime, date)):
            return parse_expiry_value(v)
        if isinstance(v, str):
            if not v.strip():
                return None
            parsed = parse_expiry_value(v)
            if parsed is None:
                raise ValueError(
                    f"{info.field_name} {v!r} is not an expiry: use YYYY-MM-DD or an "
                    "RFC 3339 datetime with an explicit offset"
                )
            return parsed
        raise ValueError(
            f"{info.field_name} must be a date, a datetime, or an expiry string, "
            f"not {type(v).__name__}"
        )

    @field_validator("expires_at", "created_at")
    @classmethod
    def _assume_utc_for_naive(
        cls,
        v: datetime | date | None,
    ) -> datetime | date | None:
        if isinstance(v, datetime) and v.tzinfo is None:
            return v.replace(tzinfo=UTC)
        return v

    @classmethod
    def from_raw(cls, raw: Any) -> KeepAliveTag:
        """Build a tag from raw input: a tag, dict, or attribute object.

        Args:
            raw: Raw tag input.

        Returns:
            Parsed tag.
        """
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str):
            return cls(tag=raw)

        # One path for dicts and attribute objects: _lookup reads dict
        # keys or attributes. Each field reads its single key:
        # tag/reason/actor when non-None; expiry/created when present
        # (a None expiry is present-but-empty, not absent).
        tag_val = _first_key_str(raw, _TAG_KEYS) or ""
        reason_val = _first_key_str(raw, _REASON_KEYS)
        expiry_raw = _first_key(raw, EXPIRY_KEYS)
        expires_at = parse_expiry_value(expiry_raw if expiry_raw is not _MISSING else None)
        actor_val = _first_key_str(raw, _ACTOR_KEYS)
        created_raw = _first_key(raw, _CREATED_KEYS)
        created_at = parse_expiry_value(created_raw if created_raw is not _MISSING else None)
        return cls(
            tag=tag_val,
            reason=reason_val,
            expires_at=expires_at,
            actor=actor_val,
            created_at=created_at,
        )

    def is_expired(self, reference_date: date | None = None, now: datetime | None = None) -> bool:
        """Return True if the tag has an expiry that is in the past.

        - If expires_at is None → never expires.
        - If expires_at is a datetime → expired when now > expires_at.
        - If expires_at is a date D → expired when now >= D+1 12:00 UTC
          (``date_only_expiry_instant``), the shared Anywhere-on-Earth
          rule also used by ``decision_expired``. ``now`` is authoritative
          when given; with neither ``now`` nor ``reference_date``, real
          UTC now is used. With only a ``reference_date`` R, the tag is
          expired when R > D (the calendar-day reading).
        """
        if self.expires_at is None:
            return False

        if isinstance(self.expires_at, datetime):
            exp = self.expires_at
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=UTC)
            n = now if now is not None else datetime.now(UTC)
            if isinstance(n, datetime):
                cmp_now = n if n.tzinfo is not None else n.replace(tzinfo=UTC)
            else:
                cmp_now = datetime.combine(n, datetime.min.time(), tzinfo=UTC)
            return cmp_now > exp
        # date-only: shared Anywhere-on-Earth rule, compared on a UTC instant.
        deadline = date_only_expiry_instant(self.expires_at)
        if now is not None:
            if isinstance(now, datetime):
                cmp_now = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
            else:
                cmp_now = datetime.combine(now, datetime.min.time(), tzinfo=UTC)
            return cmp_now >= deadline
        if reference_date is not None:
            if isinstance(reference_date, datetime):
                ref_now = (
                    reference_date
                    if reference_date.tzinfo is not None
                    else reference_date.replace(tzinfo=UTC)
                )
                return ref_now >= deadline
            return reference_date > self.expires_at
        return datetime.now(UTC) >= deadline

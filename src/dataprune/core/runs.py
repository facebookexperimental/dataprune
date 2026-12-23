# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run records: one record per scanned table, persisted by the single store.

The record carries the scan's verdicts, counts, fingerprint, and
resume inputs; cards live in the store's evidence row, not in the
record.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import logging
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import dataprune
from dataprune import __version__ as _DATAPRUNE_VERSION
from dataprune.adapters._registry import lookup_adapter_class
from dataprune.core.expiry import utc_now_iso
from dataprune.core.models import (
    ColumnMetadata,
    DataSourceFailure,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    JSONScalar,
    KeptOnRequestColumn,
    PipelineResult,
    Verdict,
    checked_adapter_data,
    group_data_source_failures,
    is_valid_proven_age,
)
from dataprune.core.recommendations import normalize_adapter_name
from dataprune.core.text import escape_comment_text
from dataprune.errors import DataPruneError

logger = logging.getLogger(__name__)

#: Run-record version. 4 = the current record shape.
#: ``from_dict`` requires the field; evidence reuse and scan
#: retry compare it, so a record of another shape never resumes.
RUN_RECORD_VERSION = 4

#: Config sections that cannot change verdicts, excluded from the
#: evidence fingerprint. Everything else in the config dump (guard
#: sections, breaker) can change a verdict, so it is fingerprinted.
#: ``adapter`` and ``table`` are fingerprinted separately. The store
#: block is excluded: a store-path change must not invalidate
#: evidence reuse.
_EVIDENCE_FINGERPRINT_EXCLUDED_CONFIG_KEYS = frozenset(
    {
        "version",
        "adapter",
        "tables",
        "table",
        "notification",
        "store",
    }
)


def evidence_config_values(config_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Config sections that can change verdicts, for the evidence fingerprint.

    Guard sections and the circuit breaker stay; notification, store,
    and the table/adapter selectors go (the adapter and table are
    fingerprinted separately, the rest cannot change a verdict).
    """
    return {
        key: value
        for key, value in config_dict.items()
        if key not in _EVIDENCE_FINGERPRINT_EXCLUDED_CONFIG_KEYS
    }


#: Adapter code id for a built-in adapter: a module under
#: ``dataprune.`` is already covered by the code build id, so every
#: built-in shares this fixed marker (the adapter name stays in the
#: payload beside it).
_BUILTIN_ADAPTER_CODE_ID = "builtin"

#: Adapter code id for an adapter name with no registered class:
#: this process holds no adapter code under that name, so there is
#: no code to identify; the name itself (already in the payload)
#: distinguishes it. Only a registered adapter whose code cannot
#: be identified refuses reuse.
_UNREGISTERED_ADAPTER_CODE_ID = "unregistered"


def adapter_code_id(adapter: str) -> str | None:
    """Identify the adapter code behind ``adapter``, for the fingerprint.

    Resolves the registered adapter class, then its top-level
    package, then that package's files. A built-in adapter (a
    module under ``dataprune.``) shares the fixed builtin marker —
    the code build id already covers it. An unregistered name
    shares the unregistered marker. Anything else hashes the
    plugin's code (see ``_plugin_code_id``), or None when it
    cannot be identified: reuse refuses then, like an unknown
    build.
    """
    cls = lookup_adapter_class(adapter)
    if cls is None:
        return _UNREGISTERED_ADAPTER_CODE_ID
    module = getattr(cls, "__module__", None) or ""
    if module == "dataprune" or module.startswith("dataprune."):
        return _BUILTIN_ADAPTER_CODE_ID
    top = module.split(".", 1)[0]
    if not top:
        return None
    return _plugin_code_id(top)


@functools.cache
def _plugin_code_id(top: str) -> str | None:
    """Code id for a plugin's top-level package, or None when unidentifiable.

    Cached on the package name, never the class: plugin classes
    may be unhashable (a custom metaclass), while the name is
    always a string. Two adapters in one package share an id,
    which is correct — it identifies the package's code. Always
    hashed from the package's files the same way ``build_id``
    hashes its tree, never from installed metadata: an in-place
    edit of the installed files changes the id. A single-file
    plugin module hashes its one file. None when the package
    cannot be located or read.
    """
    return _directory_code_id(top)


def _directory_code_id(top: str) -> str | None:
    """Plugin code id from the package's files, or None when unreadable."""
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    locations = sorted(set(spec.submodule_search_locations or ()))
    if locations:
        if len(locations) == 1:
            return dataprune.build_id(root=locations[0])
        ids = []
        for location in locations:
            location_id = dataprune.build_id(root=location)
            if location_id is None:
                return None
            ids.append(location_id)
        digest = hashlib.sha256()
        for location_id in sorted(ids):
            encoded = location_id.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        return digest.hexdigest()
    origin = spec.origin
    if not origin:
        return None
    try:
        data = Path(origin).read_bytes()
    except OSError:
        return None
    digest = hashlib.sha256()
    rel = Path(origin).name.encode("utf-8")
    digest.update(len(rel).to_bytes(8, "big"))
    digest.update(rel)
    digest.update(len(data).to_bytes(8, "big"))
    digest.update(data)
    return digest.hexdigest()


def compute_evidence_fingerprint(
    *,
    adapter: str,
    table: str,
    adapter_options: Mapping[str, str],
    config_values: Mapping[str, Any],
) -> str:
    """Hash identifying the inputs that determine a scan's verdicts.

    Covers the code build, the adapter's code, the DataPrune
    version, the adapter, the table, the verdict-affecting config
    values (see ``evidence_config_values``), and every non-secret
    adapter option. No option value is stored: secrets are never
    hashed — the caller passes only non-secret values — so a
    changed password still reuses the stored evidence. List order
    is significant: reordering a list whose order matters (or might
    matter) to a guard is a fresh scan, not a silent reuse. The
    build matters because guard logic changes between builds:
    stored verdicts from other code must never match.
    """
    payload = {
        "dataprune_version": _DATAPRUNE_VERSION,
        "build_id": dataprune.build_id() or "unknown",
        "adapter_code_id": adapter_code_id(adapter) or "unknown",
        "adapter": adapter.strip().lower(),
        "table": table,
        "adapter_options": dict(adapter_options),
        "config": dict(config_values),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


#: Evidence-payload schema version. The stored run record carries only a hash
#: pointer; the cards live in the payload. A reader that does not know
#: this version must fall back, never guess the shape.
EVIDENCE_VERSION = 2

#: Per-step save statuses on a stored run row. Each save step flips its
#: own status inside its own transaction, so status and data never
#: disagree: ``pending`` (not attempted yet), ``saved`` (data landed),
#: ``skipped`` (not attempted by design — a crash run, a usage-source
#: failure, an empty evidence payload), ``failed`` (attempted, the
#: transaction rolled back), ``superseded`` (a newer run of the same
#: table already saved this step). A later step is never attempted
#: after a failed step; earlier steps stay saved.
RUN_STEP_STATUSES: frozenset[str] = frozenset(
    {"pending", "saved", "skipped", "failed", "superseded"}
)

#: Individual step statuses, for the writer (the store) to flip.
RUN_STEP_PENDING: Literal["pending"] = "pending"
RUN_STEP_SAVED: Literal["saved"] = "saved"
RUN_STEP_SKIPPED: Literal["skipped"] = "skipped"
RUN_STEP_FAILED: Literal["failed"] = "failed"
RUN_STEP_SUPERSEDED: Literal["superseded"] = "superseded"

#: One save step's status value.
RunStepStatus = Literal["pending", "saved", "skipped", "failed", "superseded"]


class StoredRunError(DataPruneError):
    """A stored run row is corrupt or its lookup is ambiguous.

    Neutral (an internal error, not a SQLite error): readers fail
    closed with one clean line instead of a traceback or a raw
    SQLite error.
    """


class RecordInvalidError(DataPruneError):
    """A run record or evidence payload its strict reader rejects.

    Raised at encode time, before anything is written, so the store
    can never hold what its reader refuses. ``field`` names the
    top-level field that failed the round-trip, or ``"record"`` when
    no single field reproduces it.
    """

    def __init__(self, field: str, detail: str) -> None:
        self.field = field
        super().__init__(f"field {field!r} is invalid: {detail}")


# Minimal valid envelopes for attributing a decode failure to one
# top-level field: each trial re-decodes the envelope plus one real
# value, so only the value that reproduces the failure is named.
_RUN_RECORD_DECODE_PROBE = {
    "run_id": "probe",
    "recorded_at": "2020-01-01T00:00:00+00:00",
    "table": "probe",
    "adapter": "duckdb",
    "record_version": RUN_RECORD_VERSION,
}
_EVIDENCE_PAYLOAD_DECODE_PROBE = {
    "evidence_version": EVIDENCE_VERSION,
    "run_id": "probe",
    "table": "probe",
    "adapter": "duckdb",
    "evidence_cards": [],
    "funnel_stages": [],
}


def _dump_culprit(data: dict[str, Any]) -> Any:
    """Top-level key whose value alone reproduces a dump failure."""
    for key, value in data.items():
        try:
            json.dumps(value, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return key
    # The whole dict failed but no single value did (mixed key types
    # at the top level): blame the record, never an innocent field.
    # Unreachable from to_dict, whose keys are all strings.
    return "record"


def _decode_culprit(
    decode: Callable[[dict[str, Any]], Any],
    probe: dict[str, Any],
    obj: dict[str, Any],
    exc: BaseException,
) -> Any:
    """Top-level key whose value alone reproduces a decode failure.

    The readers check each field independently, so exactly the value
    behind the reported failure reproduces its (type, message).
    """
    original = (type(exc).__name__, str(exc))
    for key, value in obj.items():
        try:
            decode({**probe, key: value})
        except (TypeError, ValueError, KeyError, AttributeError) as trial_exc:
            if (type(trial_exc).__name__, str(trial_exc)) == original:
                return key
    # No single value reproduces it (a missing key): blame the
    # record, never an innocent field. Unreachable from to_dict,
    # which writes every key.
    return "record"


def _decoded_field_matches(key: str, written: Any, reread: Any) -> bool:
    """Whether a re-encoded field matches what was written.

    The reader normalizes adapter names while record payloads keep
    the adapter as the scan wrote it, so an adapter diff that
    normalizes equal is not a mismatch.
    """
    if written == reread:
        return True
    return (
        key == "adapter"
        and isinstance(written, str)
        and isinstance(reread, str)
        and normalize_adapter_name(written) == normalize_adapter_name(reread)
    )


def _checked_store_json(
    data: dict[str, Any],
    decode: Callable[[dict[str, Any]], Any],
    probe: dict[str, Any],
) -> bytes:
    """Canonical JSON bytes for a stored dict, validated by its reader.

    Dump, load, strict-decode, re-encode: the JSON must be a fixed
    point modulo the reader's adapter normalization, else
    ``RecordInvalidError`` naming the top-level field. A dump
    failure names its field the same way. A newer-version record is
    not this build's to validate: it passes through byte-identical
    for the readers to refuse with the upgrade line, exactly as
    before.
    """
    try:
        text = json.dumps(data, sort_keys=True, default=str)
    except (TypeError, ValueError) as exc:
        raise RecordInvalidError(_dump_culprit(data), str(exc)) from exc
    obj = json.loads(text)
    try:
        decoded = decode(obj)
    except (RunRecordTooNewError, EvidenceTooNewError):
        return text.encode("utf-8")
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise RecordInvalidError(_decode_culprit(decode, probe, obj, exc), str(exc)) from exc
    again = json.dumps(decoded.to_dict(), sort_keys=True, default=str)
    if again != text:
        obj2 = json.loads(again)
        for key in obj:
            if key not in obj2 or not _decoded_field_matches(key, obj[key], obj2[key]):
                raise RecordInvalidError(key, "re-encoded JSON differs")
        for key in obj2:
            if key not in obj:
                raise RecordInvalidError(key, "re-encoded JSON differs")
        # Only the reader's adapter normalization differs.
    return text.encode("utf-8")


def encode_run_record_json(rec: RunRecord) -> bytes:
    """Validated canonical JSON bytes for a run record to store.

    The record round-trips through the strict reader; anything it
    rejects raises ``RecordInvalidError`` naming the field. A
    newer-version record passes through for the readers to refuse
    with the upgrade line.
    """
    return _checked_store_json(rec.to_dict(), RunRecord.from_dict, _RUN_RECORD_DECODE_PROBE)


def encode_evidence_payload_json(payload: EvidencePayload) -> bytes:
    """Validated canonical JSON bytes for an evidence payload to store.

    The payload round-trips through the strict reader; anything it
    rejects raises ``RecordInvalidError`` naming the field.
    """
    return _checked_store_json(
        payload.to_dict(), EvidencePayload.from_dict, _EVIDENCE_PAYLOAD_DECODE_PROBE
    )


class RunRecordTooNewError(Exception):
    """A run record was written by a newer DataPrune.

    Deliberately outside ``StoredRunError`` and ``ValueError``, so
    no corrupt-row handler, ``except ValueError`` site or fallback
    can absorb it: every reader refuses with an upgrade line, and
    the store is never called corrupt for it.
    """

    def __init__(self, run_id: Any, table: Any, version: int) -> None:
        if isinstance(run_id, str) and isinstance(table, str):
            head = f"run {escape_comment_text(run_id)} for table {escape_comment_text(table)}"
        else:
            head = "a stored run"
        super().__init__(
            f"{head} was written by a newer DataPrune "
            f"(run record version {version}; this DataPrune reads version "
            f"{RUN_RECORD_VERSION}): upgrade DataPrune to read it; "
            "the store is not corrupt"
        )


class EvidenceUndecodableError(DataPruneError):
    """A payload that is missing, corrupt, or bound to another record."""


class EvidenceTooNewError(EvidenceUndecodableError):
    """A payload written by a newer DataPrune: exactly a cache miss."""

    def __init__(self, message: str, *, version: int) -> None:
        super().__init__(message)
        self.version = version


_CRASH_RECORD_FAILURE_ATTR = "_dataprune_crash_record_failure"


def attach_crash_record_failure(exc: BaseException, record_error: BaseException) -> None:
    """Attach a failed crash-record write to the crash being raised.

    The crash path re-raises its original exception unchanged; the
    attachment carries the record failure alongside it so the scan
    can report both. The note also lands in ``__notes__`` for
    tracebacks that do print.

    Best-effort: the original must stay the error raised. An
    original that refuses new attributes (a frozen dataclass) or
    whose ``__notes__`` is not a list keeps its identity and
    message; the part that cannot attach is logged at debug level
    and skipped, so the scan warns from what did attach or not at
    all.

    Args:
        exc: Original exception, re-raised unchanged after the attach.
        record_error: Record-write failure, stored as ``"Type: message"``.
    """
    try:
        formatted = f"{type(record_error).__name__}: {record_error}"
    except Exception:  # noqa: BLE001 - a failure whose str() raises is named by its type alone
        formatted = type(record_error).__name__
    try:
        setattr(exc, _CRASH_RECORD_FAILURE_ATTR, formatted)
    except Exception as attach_exc:  # noqa: BLE001 - the original must stay the error raised
        logger.debug(
            "Could not attach the crash-record failure to %s: %s",
            type(exc).__name__,
            attach_exc,
        )
    try:
        exc.add_note(f"crash record not saved: {formatted}")
    except Exception as note_exc:  # noqa: BLE001 - the original must stay the error raised
        logger.debug(
            "Could not add the crash-record note to %s: %s",
            type(exc).__name__,
            note_exc,
        )


def crash_record_failure(exc: BaseException) -> str | None:
    """Read an attached crash-record failure, or None when absent.

    Args:
        exc: Exception that may carry an attached record failure.

    Returns:
        The attached ``"Type: message"`` failure, or None.
    """
    # String literal, not _CRASH_RECORD_FAILURE_ATTR: the attribute
    # name must stay statically visible.
    value = getattr(exc, "_dataprune_crash_record_failure", None)
    return value if isinstance(value, str) else None


# Every top-level key EvidencePayload.to_dict writes. Anything else is
# unknown — refused, never silently ignored — so a renamed key
# can never read as empty.
_EVIDENCE_PAYLOAD_KNOWN_KEYS = frozenset(
    {
        "adapter",
        "evidence_cards",
        "evidence_version",
        "funnel_stages",
        "kept",
        "run_id",
        "table",
    }
)


@dataclass
class EvidencePayload:
    """Latest cards for one (adapter, table), stored in the single store.

    One row per (adapter, table), replaced on every scan, so
    evidence storage stays bounded however many runs accumulate, and
    ``emit`` / ``checklist`` never pay to read cards: they read the
    run record, which carries no cards.
    """

    run_id: str
    table: str
    adapter: str
    evidence_cards: list[EvidenceCard] = field(default_factory=list)
    funnel_stages: list[FunnelStage] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the stored payload dict."""
        return {
            "evidence_version": EVIDENCE_VERSION,
            "run_id": self.run_id,
            "table": self.table,
            "adapter": self.adapter,
            "evidence_cards": [_card_to_dict(c) for c in self.evidence_cards],
            "funnel_stages": [_funnel_stage_to_dict(s) for s in self.funnel_stages],
            "kept": list(self.kept),
        }

    @classmethod
    def from_dict(cls, data: Any) -> EvidencePayload:
        """Strict parse: any malformed field raises; the caller falls back."""
        if not isinstance(data, dict):
            raise TypeError("evidence payload must be an object")
        version = data.get("evidence_version")
        if (
            isinstance(version, int)
            and not isinstance(version, bool)
            and version > EVIDENCE_VERSION
        ):
            raise EvidenceTooNewError(
                f"evidence payload was written by a newer DataPrune "
                f"(evidence version {version}; this DataPrune reads version "
                f"{EVIDENCE_VERSION})",
                version=version,
            )
        if version != EVIDENCE_VERSION:
            raise ValueError(f"unsupported evidence payload version: {version!r}")
        unknown = sorted(set(data) - _EVIDENCE_PAYLOAD_KNOWN_KEYS)
        if unknown:
            raise ValueError(f"unknown key(s): {', '.join(unknown)}")
        for key in ("run_id", "table", "adapter"):
            if not isinstance(data.get(key), str):
                raise TypeError(f"evidence payload {key} must be a string")
        table = data["table"]
        cards_raw = data.get("evidence_cards")
        if not isinstance(cards_raw, list):
            raise TypeError("evidence payload evidence_cards must be an array")
        stages_raw = data.get("funnel_stages")
        if not isinstance(stages_raw, list):
            raise TypeError("evidence payload funnel_stages must be an array")
        return cls(
            run_id=data["run_id"],
            table=table,
            adapter=data["adapter"],
            evidence_cards=[_card_from_dict(item, table=table) for item in cards_raw],
            funnel_stages=[_funnel_stage_from_dict(item) for item in stages_raw],
            kept=_as_str_list(data, "kept"),
        )


def new_run_id() -> str:
    """Return an id identifying one scan invocation (may span several tables)."""
    return uuid.uuid4().hex


def _as_str_list(data: dict[str, Any], key: str) -> list[str]:
    """Validate a str-list field: None -> [], else list of str."""
    val = data.get(key)
    if val is None:
        return []
    if not isinstance(val, list):
        raise TypeError(f"{key} must be an array")
    for item in val:
        if not isinstance(item, str):
            raise TypeError(f"{key} items must be strings")
    return val


def _as_str_dict(data: dict[str, Any], key: str) -> dict[str, str]:
    """Validate a str->str dict field: None -> {}, else dict of str to str."""
    val = data.get(key)
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise TypeError(f"{key} must be an object")
    for dict_key, dict_val in val.items():
        if not isinstance(dict_key, str):
            raise TypeError(f"{key} keys must be strings")
        if not isinstance(dict_val, str):
            raise TypeError(f"{key} values must be strings")
    return val


def _as_adapter_data(data: dict[str, Any]) -> dict[str, JSONScalar]:
    """Validate adapter data: None -> {}, else the shape the hook may answer."""
    val = data.get("adapter_data")
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise TypeError("adapter_data must be an object")
    try:
        return checked_adapter_data(val)
    except ValueError as exc:
        raise TypeError(f"adapter_data has {exc}") from None


def _as_opt_str(data: dict[str, Any], key: str) -> str | None:
    """Validate an optional str field: None stays None, else must be str."""
    val = data.get(key)
    if val is not None and not isinstance(val, str):
        raise TypeError(f"{key} must be a string")
    return val


def _copy_evidence_card(card: EvidenceCard) -> EvidenceCard:
    """Copy a card so later mutation of the scan result cannot rewrite the record."""
    return EvidenceCard(
        column=replace(card.column),
        verdict=card.verdict,
        checks=[replace(check, metadata=dict(check.metadata)) for check in card.checks],
        downstream_consumers=list(card.downstream_consumers),
        owner_team=card.owner_team,
        usage_as_of=card.usage_as_of,
        checkpoint_max_as_of=card.checkpoint_max_as_of,
    )


def _column_to_dict(col: ColumnMetadata) -> dict[str, Any]:
    """Compact column shape: None fields omitted (they read back as None).

    The table is not stored per card: the payload carries one table for
    all its cards. ``owner`` is deliberately not persisted: it rides
    usage rows and can be person-shaped, while renderers show the
    owning team, never the person. Age is derived from ``created_date``
    at render time, so it is not stored either.
    """
    data: dict[str, Any] = {
        "name": col.name,
        # None is meaningful here (unknown, not zero), so it always writes.
        "query_count": col.query_count,
        "created_date": col.created_date,
    }
    if col.data_type is not None:
        data["data_type"] = col.data_type
    # An invalid proven age is never written: it reads back as unknown.
    if is_valid_proven_age(col.proven_age_ge_days) and col.proven_age_ge_days is not None:
        data["proven_age_ge_days"] = col.proven_age_ge_days
    if col.proven_checkpoint_as_of is not None:
        data["proven_checkpoint_as_of"] = col.proven_checkpoint_as_of
    if col.column_kind is not None:
        data["column_kind"] = col.column_kind
    return data


def _card_to_dict(card: EvidenceCard) -> dict[str, Any]:
    """Compact card shape: per-card usage partitions ride the record, not the card."""
    data: dict[str, Any] = {
        "column": _column_to_dict(card.column),
        "verdict": card.verdict.value,
        "checks": [
            {
                "guard": check.guard,
                "passed": check.passed,
                "reason": check.reason,
                "metadata": dict(check.metadata),
            }
            for check in card.checks
        ],
    }
    if card.downstream_consumers:
        data["downstream_consumers"] = list(card.downstream_consumers)
    if card.owner_team is not None:
        data["owner_team"] = card.owner_team
    return data


def _column_from_dict(data: Any, *, table: str) -> ColumnMetadata:
    if not isinstance(data, dict):
        raise TypeError("evidence card column must be an object")
    for key in ("name", "created_date"):
        if not isinstance(data.get(key), str):
            raise TypeError(f"evidence card column {key} must be a string")
    query_count = data.get("query_count")
    if query_count is not None and (
        not isinstance(query_count, int) or isinstance(query_count, bool)
    ):
        raise TypeError("evidence card column query_count must be an integer or null")
    data_type = _as_opt_str(data, "data_type")
    # An invalid stored proven age refuses the evidence as corrupt:
    # reading it as unknown would let a stale bogus proof survive a
    # resume, and the verdict computed from it would stand. Callers
    # fall back (fresh scan / undecodable evidence) on this raise.
    proven = data.get("proven_age_ge_days")
    if not is_valid_proven_age(proven):
        raise TypeError(
            "evidence card column proven_age_ge_days must be None or "
            "a non-negative integer of at most 36500 days"
        )
    return ColumnMetadata(
        name=data["name"],
        table=table,
        query_count=query_count,
        created_date=data["created_date"],
        data_type=data_type,
        proven_age_ge_days=proven,
        proven_checkpoint_as_of=_as_opt_str(data, "proven_checkpoint_as_of"),
        column_kind=_as_opt_str(data, "column_kind"),
    )


def _card_from_dict(data: Any, *, table: str) -> EvidenceCard:
    if not isinstance(data, dict):
        raise TypeError("evidence card must be an object")
    verdict_raw = data.get("verdict")
    if not isinstance(verdict_raw, str) or verdict_raw not in {v.value for v in Verdict}:
        raise TypeError("evidence card verdict must be a known verdict")
    checks_raw = data.get("checks")
    if not isinstance(checks_raw, list):
        raise TypeError("evidence card checks must be an array")
    checks: list[GuardCheckDetail] = []
    for item in checks_raw:
        if not isinstance(item, dict):
            raise TypeError("evidence card check must be an object")
        if not isinstance(item.get("guard"), str):
            raise TypeError("evidence card check guard must be a string")
        if not isinstance(item.get("passed"), bool):
            raise TypeError("evidence card check passed must be a boolean")
        if not isinstance(item.get("reason"), str):
            raise TypeError("evidence card check reason must be a string")
        metadata = item.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError("evidence card check metadata must be an object")
        checks.append(
            GuardCheckDetail(
                guard=item["guard"],
                passed=item["passed"],
                reason=item["reason"],
                metadata=dict(metadata),
            )
        )
    return EvidenceCard(
        column=_column_from_dict(data.get("column"), table=table),
        verdict=Verdict(verdict_raw),
        checks=checks,
        downstream_consumers=_as_str_list(data, "downstream_consumers"),
        owner_team=_as_opt_str(data, "owner_team"),
    )


def _funnel_stage_to_dict(stage: FunnelStage) -> dict[str, Any]:
    # Renderers show the first 20 columns and the stage count; storing
    # the full per-stage column list would repeat every column per guard.
    return {"name": stage.name, "count": stage.count, "columns": list(stage.columns[:20])}


def _funnel_stage_from_dict(data: Any) -> FunnelStage:
    if not isinstance(data, dict):
        raise TypeError("funnel stage must be an object")
    if not isinstance(data.get("name"), str):
        raise TypeError("funnel stage name must be a string")
    count = data.get("count")
    if not isinstance(count, int) or isinstance(count, bool):
        raise TypeError("funnel stage count must be an integer")
    return FunnelStage(name=data["name"], count=count, columns=_as_str_list(data, "columns"))


def _kept_on_request_to_dict(kept: KeptOnRequestColumn) -> dict[str, Any]:
    data: dict[str, Any] = {"name": kept.name, "source": kept.source}
    if kept.expires_at is not None:
        data["expires_at"] = kept.expires_at
    return data


def _kept_on_request_from_dict(data: Any) -> KeptOnRequestColumn:
    if not isinstance(data, dict):
        raise TypeError("kept-on-request column must be an object")
    if not isinstance(data.get("name"), str):
        raise TypeError("kept-on-request column name must be a string")
    if not isinstance(data.get("source"), str):
        raise TypeError("kept-on-request column source must be a string")
    return KeptOnRequestColumn(
        name=data["name"], source=data["source"], expires_at=_as_opt_str(data, "expires_at")
    )


def no_refresh_columns_for_result(result: PipelineResult) -> list[str]:
    """Columns whose evidence this scan did not prove, for the recommendations step.

    The step never refreshes these columns' stored verdicts and
    never revokes their approvals: see ``decision_policy``.
    """
    # Imported here: the policy reads the guards' declared routes,
    # and the guards import the store contracts, which import this
    # module.
    from dataprune.core.decision_policy import unproven_columns

    return unproven_columns(result)


# Runs export adds the run's latest notify outcome under these keys; a
# stored record never carries them.
_EXPORT_ONLY_KEYS = frozenset({"notify_error", "notify_undelivered"})


# Every top-level key RunRecord.to_dict writes, plus the export-only
# keys. Anything else is unknown — refused, never silently ignored —
# so a renamed key can never read as empty. Retired keys from run
# records written before version 4 stay listed: read, validated and
# dropped, so older records still load.
_RUN_RECORD_KNOWN_KEYS = frozenset(
    {
        "adapter",
        "adapter_data",
        "already_scheduled",
        "already_scheduled_sources",
        "candidate_commit",
        "checkpoint_max_as_of",
        "cleanup_list_path",
        "data_source_failures",
        "dataprune_version",
        "error",
        "evaluated_per_column",
        "evidence_fingerprint",
        "failed_stage",
        "funnel",
        "halt_reason",
        "halted",
        "keep_alive_file",
        "keep_alive_file_existed",
        "keep_alive_fingerprint",
        "keep_alive_location_digest",
        "keep_alive_repo_type",
        "kept_on_request",
        "matcher_context_digest",
        "needs_review",
        "no_refresh_columns",
        "not_applicable",
        "not_evaluated",
        "prunable",
        "record_version",
        "recorded_at",
        "relation_name",
        "run_id",
        "source_digest",
        "synthetic_data",
        "table",
        "total_columns",
        "usage_as_of",
        "warnings",
    }
    | _EXPORT_ONLY_KEYS
)


def _guard_evaluation_status(
    guard_meta: dict[str, dict[str, Any]],
) -> tuple[set[str], set[str], dict[str, dict[str, bool]]]:
    """Not-evaluated and not-applicable guard sets, plus the per-column map."""
    not_evaluated_set: set[str] = set()
    not_applicable_set: set[str] = set()
    evaluated_per_column_map: dict[str, dict[str, bool]] = {}
    for gname, meta in guard_meta.items():
        # applicable=False wins: the guard had nothing to check, so it is
        # neither evaluated nor not-evaluated.
        if meta.get("applicable") is False:
            not_applicable_set.add(gname)
            continue
        # A missing or non-True evaluated flag means not evaluated (fail closed).
        if meta.get("evaluated") is not True:
            if gname == "circuit_breaker" and meta.get("enabled") is False:
                # Disabled in config: the operator switched the halt
                # check off, so it checks nothing by choice. Record
                # not applicable; emit proceeds with a warning. An
                # enabled breaker that did not evaluate stays below.
                not_applicable_set.add(gname)
            else:
                not_evaluated_set.add(gname)

        epc = meta.get("evaluated_per_column")
        if isinstance(epc, dict):
            cleaned: dict[str, bool] = {}
            for col_name, val in epc.items():
                if isinstance(col_name, str) and isinstance(val, bool):
                    cleaned[col_name] = val
            if cleaned:
                evaluated_per_column_map[gname] = cleaned
                # Any unevaluated column keeps the guard unevaluated.
                if not all(cleaned.values()):
                    not_evaluated_set.add(gname)
    return not_evaluated_set, not_applicable_set, evaluated_per_column_map


def _cleanup_list_path_for_result(
    cleanup_list_path: str | None,
    guard_meta: dict[str, dict[str, Any]],
) -> str | None:
    """Cleanup-list path for a result, or None when the guard did not evaluate."""
    # Record the path only when the guard actually evaluated: an
    # explicit not-evaluated/not-applicable result means no list
    # covered this table, so naming a path would mislead emit.
    cfg_meta = guard_meta.get("cleanup_list")
    if (
        cleanup_list_path is not None
        and isinstance(cfg_meta, dict)
        and (cfg_meta.get("applicable") is False or cfg_meta.get("evaluated") is not True)
    ):
        return None
    return cleanup_list_path


def _scheduled_sources_for_result(result: PipelineResult) -> dict[str, str]:
    """Per-column scheduled sources, cleaned to str-to-str."""
    # The pipeline joins sources to columns (keyed by each column's own
    # table); the record builder takes the joined map as-is instead of rejoining
    # by the result table.
    raw_scheduled_sources = getattr(result, "already_scheduled_sources", None)
    return (
        {
            name: source
            for name, source in raw_scheduled_sources.items()
            if isinstance(name, str) and isinstance(source, str)
        }
        if isinstance(raw_scheduled_sources, dict)
        else {}
    )


def _grouped_failures_for_result(result: PipelineResult) -> list[DataSourceFailure]:
    """Grouped data-source failures from a result's metadata."""
    return group_data_source_failures(
        DataSourceFailure.from_metadata(getattr(result, "data_source_failures", []))
    )


def _validate_record_shell(data: Any) -> dict[str, Any]:
    """Record dict after shape, required-key, and unknown-key checks."""
    if not isinstance(data, dict):
        raise TypeError(f"expected a JSON object, got {type(data).__name__}")
    missing = [k for k in ("run_id", "recorded_at", "table", "adapter") if k not in data]
    if missing:
        raise ValueError(f"missing required key(s): {', '.join(missing)}")
    unknown = sorted(set(data) - _RUN_RECORD_KNOWN_KEYS)
    if unknown:
        raise ValueError(f"unknown key(s): {', '.join(unknown)}")
    return data


def _record_funnel_and_prunable(data: dict[str, Any]) -> tuple[dict[str, int], list[str]]:
    """Validated funnel and prunable list; absent or null reads as empty."""
    # Default only on absent/null — `or` would let a falsy wrong type
    # (funnel: [], prunable: {}) slip past the checks below.
    funnel = data.get("funnel")
    prunable = data.get("prunable")
    funnel = {} if funnel is None else funnel
    prunable = [] if prunable is None else prunable
    if not isinstance(funnel, dict):
        raise TypeError("funnel must be an object")
    if not isinstance(prunable, list):
        raise TypeError("prunable must be an array")
    for fk, fv in funnel.items():
        if not isinstance(fk, str):
            raise TypeError("funnel keys must be strings")
        if not isinstance(fv, int) or isinstance(fv, bool):
            raise TypeError("funnel values must be integers")
    for item in prunable:
        if not isinstance(item, str):
            raise TypeError("prunable items must be strings")
    return funnel, prunable


def _record_evaluated_per_column(data: dict[str, Any]) -> dict[str, dict[str, bool]]:
    """Cleaned per-column evaluated map; absent reads as empty."""
    epc_val = data.get("evaluated_per_column")
    if epc_val is None:
        epc_val = {}
    if not isinstance(epc_val, dict):
        raise TypeError("evaluated_per_column must be an object")
    cleaned_epc: dict[str, dict[str, bool]] = {}
    for gname, col_map in epc_val.items():
        if not isinstance(gname, str):
            raise TypeError("evaluated_per_column guard keys must be strings")
        if not isinstance(col_map, dict):
            raise TypeError("evaluated_per_column column map must be an object")
        inner: dict[str, bool] = {}
        for col_name, bool_val in col_map.items():
            if not isinstance(col_name, str):
                raise TypeError("evaluated_per_column column keys must be strings")
            if not isinstance(bool_val, bool):
                raise TypeError("evaluated_per_column values must be booleans")
            inner[col_name] = bool_val
        if inner:
            cleaned_epc[gname] = inner
    return cleaned_epc


def _record_kept_on_request(data: dict[str, Any]) -> list[KeptOnRequestColumn]:
    """Kept-on-request columns; absent reads as empty."""
    # Evidence-only keys (evidence_cards, funnel_stages, kept) are
    # not parsed here — they are refused above as unknown keys.
    # Cards live in the store's evidence row; only evidence loads
    # the evidence, strictly.
    # Per-card usage partitions ride the record, not the card; the
    # evidence loader restores them onto the cards it parses.
    held_raw = data.get("kept_on_request")
    if held_raw is None:
        return []
    if isinstance(held_raw, list):
        return [_kept_on_request_from_dict(item) for item in held_raw]
    raise TypeError("kept_on_request must be an array")


def _record_version(data: dict[str, Any]) -> int:
    """Schema version; required, and a non-integer is malformed, not a version."""
    version_raw = data.get("record_version")
    if version_raw is None:
        raise TypeError("record_version is required")
    if isinstance(version_raw, int) and not isinstance(version_raw, bool):
        return version_raw
    raise TypeError("record_version must be an integer")


def encodable_error_text(error: str) -> str:
    """Crash text sqlite can bind: lone surrogates become backslash escapes.

    The error column binds the raw text, and a lone surrogate raises
    UnicodeEncodeError, losing the crash record (the JSON blob would
    escape it fine). ``backslashreplace`` leaves every encodable byte
    unchanged and escapes only what utf-8 cannot encode.
    """
    return error.encode("utf-8", "backslashreplace").decode("utf-8")


@dataclass
class RunRecord:
    """One table's outcome within one run.

    Guard-evaluation status is structural (per-guard evaluated flags),
    never parsed from warning prose; absent optional fields read back
    as empty.
    """

    run_id: str
    recorded_at: str
    table: str
    adapter: str
    funnel: dict[str, int] = field(default_factory=dict)
    prunable: list[str] = field(default_factory=list)
    halted: bool = False
    halt_reason: str | None = None
    warnings: dict[str, str] = field(default_factory=dict)
    # Guards with evaluated=False; advisory warnings excluded; emit refuses these.
    not_evaluated: list[str] = field(default_factory=list)
    # Guards with applicable=False (capability absent: nothing to check, not a
    # skipped check); emit allows these but warns visibly on every output.
    not_applicable: list[str] = field(default_factory=list)
    evaluated_per_column: dict[str, dict[str, bool]] = field(default_factory=dict)
    # Crash record: distinguishes "ran and found 0" from "died partway".
    error: str | None = None
    failed_stage: str | None = None
    # Columns routed to human review; emit considers only approved ones.
    needs_review: list[str] = field(default_factory=list)
    # Warehouse relation (database.schema.table) when the adapter knows it;
    # None for adapters and records that never resolved one.
    relation_name: str | None = None
    # Digest of the warehouse source the scan read (``sha256:<hex>``,
    # from the adapter's source-identifying options, never raw values).
    # None when the adapter declares no source identity. Together with
    # the relation, it is the physical place the approval binds to.
    source_digest: str | None = None
    # Non-secret facts the adapter attached at scan time, opaque
    # to core: core stores them unchanged and never reads their
    # keys, and the adapter's offline hooks read them back from
    # the record. Empty when the adapter records none.
    adapter_data: dict[str, JSONScalar] = field(default_factory=dict)
    # Cleanup-list path the scan was configured with; emit names it in
    # the cleanup-list header. None when the scan configured no path
    # or the cleanup guard did not evaluate.
    cleanup_list_path: str | None = None
    # Columns already on the cleanup list (ALREADY_SCHEDULED verdict): never
    # emitted, listed as comments. Empty when no column was already scheduled.
    already_scheduled: list[str] = field(default_factory=list)
    # Per-column scheduled source (list path or "manual list"), naming the
    # list each scheduled column was found on.
    already_scheduled_sources: dict[str, str] = field(default_factory=dict)
    # Newest usage partition (ds) the usage counts came from, and the
    # newest usage partition the recency checkpoint observed. None for
    # scans that never determined a ds (e.g. a crashed discover).
    usage_as_of: str | None = None
    checkpoint_max_as_of: str | None = None
    # Checks that could not run because their data source failed: the
    # scan still finished, the affected columns stay kept / not
    # evaluated. Grouped by (check, table) — one entry per check+table,
    # with a bounded column sample and a total column count — so a
    # table-wide outage stays one small entry, not one per column.
    # Empty for scans where every check ran.
    data_source_failures: list[DataSourceFailure] = field(default_factory=list)
    # Record version: ``from_result`` writes the current one and
    # ``from_failure`` leaves the default (a crashed run has no
    # cards, but its record is still a current-shape record).
    record_version: int = RUN_RECORD_VERSION
    # Per-column evidence cards for every column of the table, in the
    # scan's sort order. The cards carry
    # verdict, reasons, usage, recency, lineage consumers, keep-alive,
    # and owning team — everything the card renderers read.
    evidence_cards: list[EvidenceCard] = field(default_factory=list)
    # Funnel stages with the first 20 column names each (renderers show
    # at most 20 plus the stage count); the ``funnel`` dict keeps the
    # plain name -> count shape existing readers use.
    funnel_stages: list[FunnelStage] = field(default_factory=list)
    # Columns that did not prune (the kept side of the funnel); needed
    # for the evidence summary alongside ``prunable`` / ``needs_review``.
    kept: list[str] = field(default_factory=list)
    # Total columns discovered, for the evidence summary.
    total_columns: int | None = None
    # Columns kept on request by keep-alive or rejection, with hold source/expiry.
    kept_on_request: list[KeptOnRequestColumn] = field(default_factory=list)
    # Fingerprint of the verdict-determining inputs (adapter, table,
    # verdict-affecting config, adapter options hashed). None for
    # failure records and for records built without one.
    evidence_fingerprint: str | None = None
    # DataPrune version that wrote the record. The fingerprint covers
    # it, so a record from an older build never matches; the field
    # itself lets reuse name both versions in the fallback note.
    # None for failure records and records built without one.
    dataprune_version: str | None = None
    # Whether the adapter declared synthetic (generated) data; the
    # evidence renderers label synthetic output. False unless the
    # adapter declared synthetic data.
    synthetic_data: bool = False
    # Commit the scan proposed against (from the working tree at scan
    # time). The recommendations step needs it, and a run row plus its stored
    # evidence must hold everything the recommendations step consumes, so a
    # later resume can finish the recommendations without re-reading the
    # warehouse. None when the scan ran without a store for recommendations.
    candidate_commit: str | None = None
    # Full no-refresh set for the recommendations step: every column whose
    # data-source check failed, plus every column whose keep-alive
    # check did not complete. The grouped ``data_source_failures``
    # above keep only a bounded sample per check, which would let a
    # resumed recommendation write revoke approvals for the unsampled
    # columns; this ungrouped set is what keeps that from happening.
    # Empty when every check completed.
    no_refresh_columns: list[str] = field(default_factory=list)

    @classmethod
    def from_failure(
        cls,
        table: str,
        adapter: str,
        run_id: str,
        error: str,
        failed_stage: str | None = None,
        funnel: dict[str, int] | None = None,
        warnings: dict[str, str] | None = None,
        not_evaluated: list[str] | None = None,
        not_applicable: list[str] | None = None,
        evaluated_per_column: dict[str, dict[str, bool]] | None = None,
        recorded_at: str | None = None,
    ) -> RunRecord:
        """Record for a crashed run: no prunable list, carries error + failed_stage."""
        return cls(
            run_id=run_id,
            recorded_at=recorded_at if recorded_at is not None else utc_now_iso(),
            table=table,
            adapter=adapter,
            funnel=dict(funnel) if funnel is not None else {},
            prunable=[],
            halted=False,
            halt_reason=None,
            warnings=dict(warnings) if warnings is not None else {},
            not_evaluated=sorted(not_evaluated) if not_evaluated is not None else [],
            not_applicable=sorted(not_applicable) if not_applicable is not None else [],
            evaluated_per_column=dict(evaluated_per_column)
            if evaluated_per_column is not None
            else {},
            error=encodable_error_text(error),
            failed_stage=failed_stage,
        )

    @classmethod
    def from_result(
        cls,
        result: PipelineResult,
        *,
        run_id: str,
        adapter: str,
        recorded_at: str | None = None,
        cleanup_list_path: str | None = None,
        evidence_fingerprint: str | None = None,
        synthetic_data: bool = False,
        candidate_commit: str | None = None,
        source_digest: str | None = None,
        adapter_data: Mapping[str, JSONScalar] | None = None,
    ) -> RunRecord:
        """Record built from a pipeline result, with structural guard status."""
        # Structural flags, not warning prose.
        warnings_dict = dict(getattr(result, "warnings", {}) or {})
        guard_meta = dict(getattr(result, "guard_metadata", {}) or {})
        not_evaluated_set, not_applicable_set, evaluated_per_column_map = _guard_evaluation_status(
            guard_meta
        )
        cleanup_list_path = _cleanup_list_path_for_result(cleanup_list_path, guard_meta)
        scheduled = list(getattr(result, "already_scheduled", []) or [])
        scheduled_sources = _scheduled_sources_for_result(result)

        # A check with a data-source failure did not evaluate: it joins
        # not_evaluated (so emit refuses the record) even when the
        # guard's own metadata says evaluated — the guard evaluated
        # the column as unknown, but the check itself never ran. A
        # failed check is never NOT APPLICABLE: it had something to
        # check, and the check failed.
        grouped_failures = _grouped_failures_for_result(result)
        for failure in grouped_failures:
            not_evaluated_set.add(failure.check)
            not_applicable_set.discard(failure.check)

        return cls(
            run_id=run_id,
            recorded_at=recorded_at if recorded_at is not None else utc_now_iso(),
            table=result.table,
            adapter=adapter,
            funnel={stage.name: stage.count for stage in result.funnel},
            funnel_stages=[
                FunnelStage(
                    name=stage.name,
                    count=stage.count,
                    columns=list(stage.columns[:20]),
                )
                for stage in result.funnel
            ],
            prunable=list(result.prunable),
            kept=list(getattr(result, "kept", []) or []),
            total_columns=getattr(result, "total_columns", None),
            kept_on_request=[
                KeptOnRequestColumn(name=h.name, source=h.source, expires_at=h.expires_at)
                for h in (getattr(result, "kept_on_request", []) or [])
            ],
            record_version=RUN_RECORD_VERSION,
            evidence_cards=[_copy_evidence_card(card) for card in (result.evidence_cards or [])],
            evidence_fingerprint=evidence_fingerprint,
            dataprune_version=_DATAPRUNE_VERSION,
            synthetic_data=bool(synthetic_data),
            halted=result.halted,
            halt_reason=result.halt_reason,
            warnings=warnings_dict,
            not_evaluated=sorted(not_evaluated_set),
            not_applicable=sorted(not_applicable_set),
            evaluated_per_column=evaluated_per_column_map,
            needs_review=list(getattr(result, "needs_review", []) or []),
            relation_name=getattr(result, "relation_name", None),
            source_digest=source_digest,
            adapter_data=dict(adapter_data) if adapter_data is not None else {},
            cleanup_list_path=cleanup_list_path,
            already_scheduled=scheduled,
            already_scheduled_sources=scheduled_sources,
            usage_as_of=getattr(result, "usage_as_of", None)
            if isinstance(getattr(result, "usage_as_of", None), str)
            else None,
            checkpoint_max_as_of=getattr(result, "checkpoint_max_as_of", None)
            if isinstance(getattr(result, "checkpoint_max_as_of", None), str)
            else None,
            data_source_failures=grouped_failures,
            candidate_commit=candidate_commit,
            no_refresh_columns=no_refresh_columns_for_result(result),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record; payload-only fields live in the payload."""
        return {
            "run_id": self.run_id,
            "recorded_at": self.recorded_at,
            "table": self.table,
            "adapter": self.adapter,
            "record_version": self.record_version,
            "funnel": self.funnel,
            # Payload-only fields (cards, funnel stages, kept) are NOT
            # serialized here: they live in the payload the store
            # writes, so the stored run record stays small and emit/checklist
            # never parse cards.
            "prunable": self.prunable,
            "total_columns": self.total_columns,
            "kept_on_request": [_kept_on_request_to_dict(h) for h in self.kept_on_request],
            "evidence_fingerprint": self.evidence_fingerprint,
            "dataprune_version": self.dataprune_version,
            "synthetic_data": self.synthetic_data,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "warnings": self.warnings,
            "not_evaluated": self.not_evaluated,
            "not_applicable": self.not_applicable,
            "evaluated_per_column": self.evaluated_per_column,
            "error": self.error,
            "failed_stage": self.failed_stage,
            "needs_review": self.needs_review,
            "relation_name": self.relation_name,
            "source_digest": self.source_digest,
            "adapter_data": self.adapter_data,
            "cleanup_list_path": self.cleanup_list_path,
            "already_scheduled": self.already_scheduled,
            "already_scheduled_sources": self.already_scheduled_sources,
            "usage_as_of": self.usage_as_of,
            "checkpoint_max_as_of": self.checkpoint_max_as_of,
            "data_source_failures": [f.to_dict() for f in self.data_source_failures],
            "candidate_commit": self.candidate_commit,
            "no_refresh_columns": list(self.no_refresh_columns),
        }

    @classmethod
    def from_dict(cls, data: Any) -> RunRecord:
        """Rebuild from decoded JSON; absent optional fields default, malformed raises."""
        if isinstance(data, dict):
            version_raw = data.get("record_version")
            if (
                isinstance(version_raw, int)
                and not isinstance(version_raw, bool)
                and version_raw > RUN_RECORD_VERSION
            ):
                raise RunRecordTooNewError(data.get("run_id"), data.get("table"), version_raw)
        data = _validate_record_shell(data)
        funnel, prunable = _record_funnel_and_prunable(data)

        # Optional fields: absent reads as empty/unknown.
        needs_review_val = _as_str_list(data, "needs_review")
        relation_val = _as_opt_str(data, "relation_name")
        source_digest_val = _as_opt_str(data, "source_digest")
        adapter_data_val = _as_adapter_data(data)
        cleanup_path_val = _as_opt_str(data, "cleanup_list_path")

        # Optional fields: absent reads as empty. Values must be strings (reason text).
        warnings_val = _as_str_dict(data, "warnings")
        not_evaluated_val = _as_str_list(data, "not_evaluated")
        not_applicable_val = _as_str_list(data, "not_applicable")

        cleaned_epc = _record_evaluated_per_column(data)

        # Crash fields: absent reads as empty.
        error_val = _as_opt_str(data, "error")
        failed_stage_val = _as_opt_str(data, "failed_stage")
        # Export-only keys: type-checked like other fields, then
        # dropped — the record has no such fields.
        _as_opt_str(data, "notify_error")
        _as_str_list(data, "notify_undelivered")

        # Validated string fields.
        for field_name in ("run_id", "table", "adapter", "recorded_at"):
            val = data[field_name]
            if not isinstance(val, str):
                raise TypeError(f"{field_name} must be a string")

        # Reject malformed booleans (bool("false") is True).
        halted_raw = data.get("halted", False)
        if not isinstance(halted_raw, bool):
            raise TypeError("halted must be a boolean")
        halted_val = halted_raw

        halt_reason_raw = _as_opt_str(data, "halt_reason")

        # Scheduled verdict: absent reads as empty.
        scheduled_val = _as_str_list(data, "already_scheduled")
        scheduled_sources_val = _as_str_dict(data, "already_scheduled_sources")
        usage_as_of_val = _as_opt_str(data, "usage_as_of")
        checkpoint_max_as_of_val = _as_opt_str(data, "checkpoint_max_as_of")
        # Retired keys from run records written before version 4:
        # read, validated and dropped, so older records still load.
        _as_opt_str(data, "keep_alive_file")
        existed_raw = data.get("keep_alive_file_existed")
        if existed_raw is not None and not isinstance(existed_raw, bool):
            raise TypeError("keep_alive_file_existed must be a boolean")

        # Data-source failures: stored data decodes strictly; absent
        # reads as empty.
        failures_raw = data.get("data_source_failures")
        if failures_raw is None:
            failures_val = []
        elif not isinstance(failures_raw, list):
            raise TypeError("data_source_failures must be an array")
        else:
            failures_val = [DataSourceFailure.from_dict(item) for item in failures_raw]

        version_val = _record_version(data)

        held_val = _record_kept_on_request(data)

        total_raw = data.get("total_columns")
        if total_raw is not None and (
            not isinstance(total_raw, int) or isinstance(total_raw, bool)
        ):
            raise TypeError("total_columns must be an integer or null")
        candidate_commit_val = _as_opt_str(data, "candidate_commit")
        no_refresh_val = _as_str_list(data, "no_refresh_columns")
        fingerprint_val = _as_opt_str(data, "evidence_fingerprint")
        version_str_val = _as_opt_str(data, "dataprune_version")
        _as_opt_str(data, "keep_alive_fingerprint")
        _as_opt_str(data, "keep_alive_repo_type")
        _as_opt_str(data, "keep_alive_location_digest")
        _as_opt_str(data, "matcher_context_digest")
        synthetic_raw = data.get("synthetic_data")
        if synthetic_raw is None:
            synthetic_val = False
        elif isinstance(synthetic_raw, bool):
            synthetic_val = synthetic_raw
        else:
            raise TypeError("synthetic_data must be a boolean")

        return cls(
            run_id=data["run_id"],
            recorded_at=data["recorded_at"],
            table=data["table"],
            # Runs recorded before normalization may carry a mixed-case
            # adapter name; normalize on read so the record matches the
            # normalized store keys.
            adapter=normalize_adapter_name(data["adapter"]),
            funnel=funnel,
            prunable=prunable,
            halted=halted_val,
            halt_reason=halt_reason_raw,
            warnings=warnings_val,
            not_evaluated=not_evaluated_val,
            not_applicable=not_applicable_val,
            evaluated_per_column=cleaned_epc,
            error=error_val,
            failed_stage=failed_stage_val,
            needs_review=needs_review_val,
            relation_name=relation_val,
            source_digest=source_digest_val,
            adapter_data=adapter_data_val,
            cleanup_list_path=cleanup_path_val,
            already_scheduled=scheduled_val,
            already_scheduled_sources=scheduled_sources_val,
            usage_as_of=usage_as_of_val,
            checkpoint_max_as_of=checkpoint_max_as_of_val,
            data_source_failures=failures_val,
            record_version=version_val,
            total_columns=total_raw,
            kept_on_request=held_val,
            evidence_fingerprint=fingerprint_val,
            dataprune_version=version_str_val,
            synthetic_data=synthetic_val,
            candidate_commit=candidate_commit_val,
            no_refresh_columns=no_refresh_val,
        )


@dataclass(frozen=True)
class StoredRun:
    """One stored run: the record, its attempt, and its step statuses.

    Each step's status is the newest ``run_steps`` row for that run
    and step; no row means ``pending``. Readers use them to tell a
    finished run from an unfinished one without re-reading the
    warehouse. ``attempt`` numbers rescans under one run key.
    """

    seq: int
    record: RunRecord
    attempt: int
    evidence_status: RunStepStatus
    # The stored step is named ``recommendations``; this field keeps
    # this name until the commands read the recommendations step
    # through the services.
    proposals_status: RunStepStatus
    # Newest notify step: its status, error, and still-owed columns.
    # No notify row means ``pending`` with no error and nothing owed.
    notify_status: RunStepStatus = "pending"
    notify_error: str | None = None
    notify_owed: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StoredEvidence:
    """Latest stored evidence for one (adapter, table), bound to its run.

    ``run_seq`` names the ``scan_runs`` row that wrote it; the payload
    carries the same run id, so a row bound to another run is
    corruption, not stale evidence.
    """

    run_seq: int
    payload: EvidencePayload


@runtime_checkable
class RunRecorder(Protocol):
    """Sink for run records. The pipeline depends on this and nothing else."""

    def record(self, rec: RunRecord) -> None:
        """Persist a single run record."""
        ...


def proposal_inputs_from_cards(
    cards: Sequence[EvidenceCard],
) -> tuple[dict[str, str | None], dict[str, str], dict[str, list[str]]]:
    """Recommendation inputs from a run's evidence cards: inventory, verdicts, blockers.

    Shared by the pipeline's recommendations stage and the store's
    recommendations step, so the two derivations cannot drift: the full
    column inventory (schema), per-column verdicts, and per-column
    verdict blockers (failed checks that actually ran, excluding
    ones skipped because an earlier guard decided and review-routed
    ones, which send a column to review rather than block it).
    """
    # Imported here for the same cycle as no_refresh_columns_for_result.
    from dataprune.core.decision_policy import verdict_blockers as card_verdict_blockers

    schema: dict[str, str | None] = {}
    verdicts: dict[str, str] = {}
    verdict_blockers: dict[str, list[str]] = {}
    for card in cards:
        schema[card.column.name] = card.column.data_type
        verdicts[card.column.name] = card.verdict.value
        verdict_blockers[card.column.name] = card_verdict_blockers(card)
    return schema, verdicts, verdict_blockers

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private contract implementation for the adapter boundary.

The public module re-exports the adapter-author protocols, hook
types and errors; the hook specifications and contract checks stay
here, for core.
"""

from __future__ import annotations

import functools
import inspect
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any, Protocol, TypeGuard, cast, runtime_checkable

from dataprune.adapters._registry import _T
from dataprune.adapters._values import NOT_REPORTED, Failed, Known, SourceValue, Unknown
from dataprune.adapters.options import AdapterOptionsError, OptionSpec, validate_option_specs
from dataprune.core.models import ColumnMetadata, is_valid_proven_age, short_repr
from dataprune.errors import DataPruneError


@dataclass
class SchemaColumn:
    """One schema column: its name, storage kind and data type.

    Providers may distinguish physically stored (``native``) columns from
    computed (``derived``) columns. The default means the source did not
    report a kind, so callers must treat it as unknown rather than native.
    ``data_type`` is the column's type as the schema reports it; it is
    the only type the schema fingerprint reads. A blank ``Known`` type
    reads as unknown, and ``Failed`` records a schema-types failure.
    """

    name: str
    kind: SourceValue[str] = NOT_REPORTED
    data_type: SourceValue[str] = NOT_REPORTED


@dataclass(frozen=True, slots=True)
class ProvenAge:
    """A proven age lower bound and the date that proved it.

    Args:
        ge_days: Proven age in days, at least this many.
        as_of: Date of the proof.
    """

    ge_days: int
    as_of: date


@dataclass(frozen=True, slots=True)
class ColumnReport:
    """One column's reported usage evidence.

    Args:
        name: Column name.
        table: Table holding the column.
        query_count: Queries in the window.
        created_on: Creation date.
        data_type: Deprecated and unused; report the type on SchemaColumn.
        proven_age: Proven age lower bound.
    """

    name: str
    table: str
    query_count: SourceValue[int]
    created_on: SourceValue[date] = NOT_REPORTED
    data_type: SourceValue[str] = NOT_REPORTED
    proven_age: SourceValue[ProvenAge] = NOT_REPORTED


@dataclass(frozen=True, slots=True)
class ColumnAge:
    """A checkpoint's age answer for one column.

    A column that is too recent is ``Known(ColumnAge(False, note))``;
    an ``Unknown`` or ``Failed`` text may not start with ``too recent: ``.

    Args:
        old_enough: Whether the column meets the age threshold.
        note: Why it does not, when the source says.
    """

    old_enough: bool
    note: str | None = None


@dataclass(frozen=True, slots=True)
class RecencyCheckpoint:
    """A recency checkpoint: its outcome sits on ``columns``.

    Args:
        columns: Per-column age answers, or why the checkpoint has none.
        checkpoint_as_of: Date the checkpoint read.
        max_as_of: Newest date the checkpoint observed.
    """

    columns: SourceValue[Mapping[str, SourceValue[ColumnAge]]]
    checkpoint_as_of: SourceValue[date] = NOT_REPORTED
    max_as_of: SourceValue[date] = NOT_REPORTED


def typed_value_error(adapter_name: str, method: str, field: str, value: Any, expected: str) -> str:
    """Contract-violation text for one malformed typed value."""
    return (
        f"adapter {adapter_name}: {method} returned {type(value).__name__} "
        f"for {field}; expected {expected}"
    )


def source_text_error(
    adapter_name: str, method: str, field: str, value: Unknown | Failed
) -> str | None:
    """Why an Unknown/Failed envelope is malformed, or None when it is sound."""
    text = value.reason if isinstance(value, Unknown) else value.error
    if not isinstance(text, str) or not text.strip():
        return typed_value_error(adapter_name, method, field, text, "a non-empty str")
    if (
        isinstance(value, Failed)
        and value.code is not None
        and (
            not isinstance(value.code, str)
            or not value.code.strip()
            or value.code in ("ok", "not applicable")
        )
    ):
        return typed_value_error(
            adapter_name,
            method,
            f"{field}.code",
            value.code,
            "None or a non-blank str other than 'ok' and 'not applicable'",
        )
    return None


@dataclass(frozen=True)
class ScanContext:
    """Resolved scan facts core hands an adapter before the first per-table call.

    Core builds this once per scan from the resolved config, so the values
    are the ones the scan actually uses. An adapter that declares
    ``set_scan_context(context)`` receives exactly one call per scan.

    ``tables`` holds the raw config spellings, not canonicalized: an
    adapter comparing its per-call (canonical) table against ``tables``
    must canonicalize with its own rules first.

    ``now`` and ``today`` are the scan's clock: the instant the scan
    started and the local date of that same instant. Adapters must
    use it and must not read their own.
    """

    tables: tuple[str, ...]
    usage_window_days: int
    min_age_days: int
    lineage_enabled: bool
    now: datetime = field(kw_only=True)
    today: date = field(kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.tables, tuple) or not all(
            isinstance(table, str) for table in self.tables
        ):
            raise TypeError("ScanContext.tables must be a tuple of str")
        if type(self.usage_window_days) is not int:
            raise TypeError("ScanContext.usage_window_days must be an int")
        if type(self.min_age_days) is not int:
            raise TypeError("ScanContext.min_age_days must be an int")
        if type(self.lineage_enabled) is not bool:
            raise TypeError("ScanContext.lineage_enabled must be a bool")
        if not isinstance(self.now, datetime):
            raise TypeError("ScanContext.now must be a datetime")
        if self.now.tzinfo is None or self.now.utcoffset() is None:
            raise ValueError("ScanContext.now must be aware")
        if isinstance(self.today, datetime) or not isinstance(self.today, date):
            raise TypeError("ScanContext.today must be a date")
        # Built through this module's binding, as in
        # ``dataprune.core.clock.local_date``: ``datetime.date()``
        # returns an exact ``date``, dropping the test doubles that
        # rebind this module.
        local = self.now.astimezone()
        if self.today != date(local.year, local.month, local.day):
            raise ValueError("ScanContext.today must be the local date of now")


@dataclass(frozen=True, slots=True)
class DdlTarget:
    """DDL emit target an adapter resolves for a run record (experimental).

    The ``ddl_target`` hook answers with this, a refusal string, or
    None for core's default. The accessor validates the answer: the
    dialect must be one sqlglot knows, and the relation a non-empty
    name of at most 3 dotted parts. Anything else is a contract
    error.

    Args:
        dialect: SQL dialect for quoting, normalized to lowercase.
        relation: Warehouse relation to alter, in the dotted form the
            table-parts splitter decodes (a part holding a dot is
            double-quoted, with embedded quotes doubled).
    """

    dialect: str
    relation: str


ADAPTER_API_VERSION: int = 1
"""Contract version. Bump on breaking changes; optional hooks never bump it."""


SYNTHETIC_DATA_NOTE = (
    "SYNTHETIC demo data — generated in memory, not read from any database; "
    "do not apply it to a real table."
)
"""One shared wording for adapters whose data is synthetic, not observed.

Every surface that acts on a synthetic scan (scan header, evidence card,
emitted output) carries this note, so invented evidence is never mistaken
for a real table's evidence."""


# Attribute names the protocol-member collection skips, mirroring
# typing's exclusion set: without it, dunders would read as members.
_PROTOCOL_EXCLUDED_ATTRS = frozenset(
    {
        "__parameters__",
        "__orig_bases__",
        "__orig_class__",
        "_is_protocol",
        "_is_runtime_protocol",
        "__protocol_attrs__",
        "__non_callable_proto_members__",
        "__type_params__",
        "__abstractmethods__",
        "__annotations__",
        "__dict__",
        "__doc__",
        "__init__",
        "__module__",
        "__new__",
        "__slots__",
        "__subclasshook__",
        "__weakref__",
        "__class_getitem__",
        "_MutableMapping__marker",
        "__firstlineno__",
        "__static_attributes__",
        "__annotate_func__",
        "__annotations_cache__",
    }
)


def _collect_protocol_members(protocol: Any) -> set[str]:
    """Member names from the MRO namespaces, ``__dict__`` reads only.

    Mirrors the stdlib helper, except it reads each MRO namespace
    through ``__dict__`` only: the stdlib helper reads
    ``__annotations__`` through ``getattr``, which lazily creates an
    empty dict on a class that defines none.
    """
    collected: set[str] = set()
    for base in protocol.__mro__[:-1]:  # without object
        if base.__name__ in {"Protocol", "Generic"}:
            continue
        namespace = base.__dict__
        annotations = namespace.get("__annotations__", {})
        for attr in (*namespace, *annotations):
            if not attr.startswith("_abc_") and attr not in _PROTOCOL_EXCLUDED_ATTRS:
                collected.add(attr)
    return collected


def _protocol_members(protocol: Any) -> Any:
    """The protocol's member names: ``__protocol_attrs__`` on 3.12+, else collected here."""
    attrs = getattr(protocol, "__protocol_attrs__", None)
    if attrs is not None:
        return attrs
    if not getattr(protocol, "_is_protocol", False):
        return None
    try:
        return _collect_protocol_members(protocol)
    except Exception:  # noqa: BLE001
        return None


_MISSING = object()


def _static_member(obj: object, attr: str) -> Any:
    """Member value from the instance dict or the MRO namespaces, without invoking it.

    Mirrors the stdlib protocol check's static lookup: no properties
    run, no ``__getattr__``. For a class, the MRO walked is the
    class's own; members on the metaclass do not count. For an
    instance, its type's MRO. Returns ``_MISSING`` when absent.
    """
    try:
        inst_dict = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        inst_dict = {}
    if attr in inst_dict:
        return inst_dict[attr]
    target = obj if isinstance(obj, type) else type(obj)
    for klass in type.__getattribute__(target, "__mro__"):
        namespace = type.__getattribute__(klass, "__dict__")
        if attr in namespace:
            return namespace[attr]
    return _MISSING


def _member_present(obj: object, attr: str, *, none_counts_absent: bool = True) -> bool:
    """Whether a static member counts as present on a class or an instance.

    The object's own dict reads first, then the MRO namespaces, so
    a method set on the instance counts, ``None`` counts as absent
    for a callable member, and a metaclass-only member does not count.
    A lookup that raises reads as absent. This is the one presence
    rule for protocol detection and the pair checks, so a check and
    the guard that calls the methods cannot disagree.
    """
    try:
        value = _static_member(obj, attr)
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001 - hostile object
        return False
    return value is not _MISSING and not (value is None and none_counts_absent)


def provides_protocol(obj: object, protocol: Any) -> TypeGuard[Any]:
    """Whether ``obj`` provides a runtime-checkable protocol, read fresh on each call.

    The check is a static lookup through the instance dict and the
    MRO namespaces, mirroring the stdlib check exactly: a ``None``
    member counts as absent for callable members. A member counts
    only when present in the instance dict or the class MRO:
    ``Protocol.register`` virtual subclasses, metaclass-provided
    members, and ``__getattr__``-only members do not count. It never
    goes through the protocol ``isinstance`` check, whose per-class
    cache keeps a class marked as a provider after its method is
    gone, and it never hashes the object, so an unhashable class or
    a ``__hash__`` that exits still gets an answer. KeyboardInterrupt
    propagates. ``Any`` signatures are deliberate: mypy rejects
    abstract protocols in ``type[T]`` positions.
    """
    try:
        members = _protocol_members(protocol)
        if members is None:
            return False
        non_callable = getattr(protocol, "__non_callable_proto_members__", None)
        if non_callable is None:
            # Python < 3.12: the stdlib decides per check with callable() on the protocol.
            non_callable = frozenset(a for a in members if not callable(getattr(protocol, a, None)))
        for attr in members:
            if not _member_present(obj, attr, none_counts_absent=attr not in non_callable):
                return False
        return True
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001 - hostile object
        return False


# Hook specs for registration-time validation (see discovery.check_adapter_contract):
# name -> ("method", documented positional args) or ("attr", expected type)
# or ("instance_method", documented positional args).
# Method hooks must be classmethods or staticmethods with a signature that
# binds the documented call. Attribute hooks must be plain class attributes
# of the expected type (a missing attribute means the default).
# Instance-method hooks must be plain functions (they set instance state,
# so they cannot be classmethods); core probes them on the instance and
# calls them once per scan (once per table for per-table hooks).
HOOK_SPECS: dict[str, tuple[str, Any]] = {
    "canonical_table_offline": ("method", ("table", "options")),
    "canonical_table": ("instance_method", ("table",)),
    "table_aliases_offline": ("method", ("table", "options")),
    "table_aliases": ("instance_method", ("table",)),
    "keep_alive_tag_matcher": ("method", ("options", "for_removal")),
    "quoted_identifier_refusal": ("method", ("table",)),
    "scan_warning_key": ("method", ("warning",)),
    "emit_header_notes": ("method", ("record",)),
    "offline_context_evident": ("method", ()),
    "emit_refusal": ("method", ("record", "fmt", "context")),
    "ddl_target": ("method", ("record", "dialect")),
    "relation_absent": ("method", ("record",)),
    "stale_table_replacement": ("method", ("table", "options")),
    "scan_stale_table_replacement": ("instance_method", ("table",)),
    "stale_match_name": ("method", ("table",)),
    "offline_source_note": ("method", ("options",)),
    "source_generated_at": ("method", ("options",)),
    "cleanup_snippet_data": ("method", ("record", "columns")),
    "scan_source_lines": ("method", ("described",)),
    "option_specs": ("attr", tuple),
    "read_connection_profile": ("method", ("name",)),
    "driver_available": ("method", ()),
    "driver_extra": ("attr", str),
    "emit_dialect": ("attr", str),
    "display_name": ("attr", str),
    "lineage_guard_default": ("attr", tuple),
    "lineage_consumer_label": ("attr", str),
    "synthetic_data": ("attr", bool),
    "default_tables": ("attr", tuple),
    "set_scan_context": ("instance_method", ("context",)),
    "usage_review_reason": ("instance_method", ("table",)),
    "get_artifact_warnings": ("instance_method", ("table",)),
    "describe_connection": ("instance_method", ()),
    "run_record_data": ("instance_method", ("table",)),
    "get_relation_name": ("instance_method", ("table",)),
    "get_non_blocking_consumers": ("instance_method", ("table", "column")),
    "usage_as_of": ("instance_method", ("table",)),
    "resolve_owner_contact": ("instance_method", ("table", "column")),
    "covers_table": ("instance_method", ("table",)),
    "coverage_warning": ("instance_method", ("table",)),
}


# Hooks whose shape may change or disappear in a 0.x minor release
# without an ADAPTER_API_VERSION bump (see "Experimental" in
# docs/adapter-protocol.md). Each name is a HOOK_SPECS key or an
# exported capability Protocol. This is a module-level set, never a
# Protocol class attribute: an attribute there becomes a protocol
# member every adapter would have to provide.
EXPERIMENTAL_HOOKS: frozenset[str] = frozenset(
    {
        # Capability protocols, scan, and record hooks.
        "UsageAsOfProvider",
        "OwnerContactProvider",
        "CleanupListCoverageProvider",
        "OwnerWarningsProvider",
        "run_record_data",
        "get_relation_name",
        "get_non_blocking_consumers",
        "usage_as_of",
        "resolve_owner_contact",
        "covers_table",
        "coverage_warning",
        # Table identity.
        "canonical_table",
        "canonical_table_offline",
        "table_aliases",
        "table_aliases_offline",
        "keep_alive_tag_matcher",
        "quoted_identifier_refusal",
        "stale_table_replacement",
        "scan_stale_table_replacement",
        "stale_match_name",
        "offline_context_evident",
        # Emit.
        "emit_refusal",
        "ddl_target",
        "emit_header_notes",
        "cleanup_snippet_data",
        "emit_dialect",
        # Source.
        "relation_absent",
        "offline_source_note",
        "source_generated_at",
        # Scan defaults, display, lifecycle, and installation.
        "lineage_guard_default",
        "default_tables",
        "scan_warning_key",
        "scan_source_lines",
        "get_artifact_warnings",
        "usage_review_reason",
        "set_scan_context",
        "lineage_consumer_label",
        "synthetic_data",
        "describe_connection",
        "driver_available",
        "driver_extra",
    }
)


def _validate_emit_dialect(adapter_name: str, dialect: Any) -> None:
    """Reject an ``emit_dialect`` sqlglot does not know (emit would raise at DDL time)."""
    import sqlglot

    if not isinstance(dialect, str):
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'emit_dialect' must be a str, "
            f"got {type(dialect).__name__}",
        )
    if not dialect.strip():
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'emit_dialect' must be a non-empty dialect name",
        )
    try:
        sqlglot.Dialect.get_or_raise(dialect.strip().lower())
    except ValueError as exc:
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'emit_dialect' is not a known dialect: {dialect!r}",
        ) from exc


def _check_lineage_default(adapter_name: str, raw: Any) -> None:
    if not (
        isinstance(raw, tuple)
        and len(raw) == 2
        and type(raw[0]) is bool
        and (raw[1] is None or isinstance(raw[1], str))
    ):
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'lineage_guard_default' must be (bool, str | None)",
        )


def _check_consumer_label(adapter_name: str, raw: Any) -> None:
    if not (isinstance(raw, str) and raw.strip()):
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'lineage_consumer_label' must be a non-empty str",
        )


_ATTR_VALUE_CHECKS: dict[str, Callable[[str, Any], None]] = {
    "lineage_guard_default": _check_lineage_default,
    "lineage_consumer_label": _check_consumer_label,
    "emit_dialect": lambda name, raw: _validate_emit_dialect(name, raw),
    "option_specs": lambda name, raw: _check_option_specs(name, raw),
    "default_tables": lambda name, raw: _check_default_tables(name, raw),
}


def _check_default_tables(adapter_name: str, raw: Any) -> None:
    """Default tables: a tuple of non-empty table names; empty means no default."""
    if not (isinstance(raw, tuple) and all(isinstance(name, str) and name.strip() for name in raw)):
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'default_tables' must be "
            "a tuple of non-empty table names",
        )


def _check_option_specs(adapter_name: str, raw: Any) -> None:
    """Option specs: each an OptionSpec with a valid key, env names, and secret rules."""
    try:
        # The reader requirement is a cross-hook check in
        # validate_adapter_hooks: this check sees only this attribute.
        validate_option_specs(raw)
    except AdapterOptionsError as exc:
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'option_specs' {exc}",
        ) from exc


def missing_keep_alive_method(adapter: object) -> str | None:
    """The missing keep-alive method when exactly one is defined, else None.

    A half adapter defines exactly one of `is_keep_alive` /
    `get_keep_alive_tags`. Either direction is refused: the single
    method's output would be silently ignored (a lone `is_keep_alive`
    holds nothing; a lone `get_keep_alive_tags` is never read).
    Presence reads the way the guard reads it: defined on the class
    or set on the instance, with ``None`` counting as absent and a
    metaclass-only method not counting.
    """
    has_is = _member_present(adapter, "is_keep_alive")
    has_tags = _member_present(adapter, "get_keep_alive_tags")
    if has_is == has_tags:
        return None
    return "get_keep_alive_tags" if has_is else "is_keep_alive"


def check_keep_alive_pair(adapter_name: str, adapter: object) -> None:
    """Raise unless an adapter defines both keep-alive methods or neither."""
    missing = missing_keep_alive_method(adapter)
    if missing is not None:
        present = "is_keep_alive" if missing == "get_keep_alive_tags" else "get_keep_alive_tags"
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: implements '{present}' without "
            f"'{missing}' — a half keep-alive adapter is refused; "
            "implement both keep-alive methods, or neither",
        )


def check_coverage_pair(adapter_name: str, adapter: object) -> None:
    """Raise unless an adapter defines both cleanup-list coverage methods or neither.

    The cleanup-list guard reads coverage only from a provider that
    defines both `covers_table` and `coverage_warning`, so either
    method alone would never be called. Presence reads the way the
    guard reads it: defined on the class or set on the instance,
    with ``None`` counting as absent and a metaclass-only method
    not counting.
    """
    has_covers = _member_present(adapter, "covers_table")
    has_warning = _member_present(adapter, "coverage_warning")
    if has_covers == has_warning:
        return
    present, missing = (
        ("covers_table", "coverage_warning") if has_covers else ("coverage_warning", "covers_table")
    )
    raise AdapterContractError(
        f"Adapter {adapter_name!r}: implements '{present}' without "
        f"'{missing}' — a half cleanup-list coverage adapter is refused; "
        "implement both cleanup-list coverage methods, or neither",
    )


def normalized_adapter_api_version(cls: type) -> int | None:
    """Strict-int API version for display, else None.

    Registration rejects non-ints, but doubles injected straight into the
    registry bypass it — rendering must not print (api vTrue).
    """
    declared = getattr(cls, "adapter_api_version", None)
    if isinstance(declared, bool) or not isinstance(declared, int):
        return None
    return declared


def validate_adapter_hooks(adapter_name: str, cls: type) -> None:
    """Reject a declared hook with the wrong kind, shape, or value (absence = default)."""
    # A half keep-alive or cleanup-list coverage adapter is refused
    # outright: no wrapper, no fail-closed fallback. Implement both
    # methods of a pair, or neither.
    check_keep_alive_pair(adapter_name, cls)
    check_coverage_pair(adapter_name, cls)
    for hook_name, (kind, spec) in HOOK_SPECS.items():
        raw = inspect.getattr_static(cls, hook_name, None)
        if raw is None:
            continue
        if kind == "instance_method":
            if not isinstance(raw, types.FunctionType):
                raise AdapterContractError(
                    f"Adapter {adapter_name!r}: hook {hook_name!r} must be a plain instance method",
                )
            if inspect.iscoroutinefunction(raw):
                raise AdapterContractError(
                    f"Adapter {adapter_name!r}: hook {hook_name!r} must be a plain instance method, "
                    "not async (its coroutine would never be awaited)",
                )
            check_method_signature(adapter_name, cls, hook_name, spec)
            continue
        if kind == "method":
            if not isinstance(raw, (classmethod, staticmethod)):
                raise AdapterContractError(
                    f"Adapter {adapter_name!r}: hook {hook_name!r} must be a classmethod or staticmethod",
                )
            check_method_signature(adapter_name, cls, hook_name, spec)
            continue
        if isinstance(raw, (classmethod, staticmethod, property, types.FunctionType)):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: hook {hook_name!r} must be a plain class attribute",
            )
        # The plain type check runs first: a value check must never see a
        # value of the wrong type (e.g. an int dialect reaching .strip()).
        if not isinstance(raw, spec):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: hook {hook_name!r} must be "
                f"{spec.__name__}, got {type(raw).__name__}",
            )
        check = _ATTR_VALUE_CHECKS.get(hook_name)
        if check is not None:
            check(adapter_name, raw)
    # A `connection` spec names profiles, so the adapter must provide the
    # reader. The per-hook checks above already rejected malformed specs,
    # so reaching here means `option_specs` is a tuple of OptionSpec.
    specs = inspect.getattr_static(cls, "option_specs", None)
    if (
        specs is not None
        and any(isinstance(spec, OptionSpec) and spec.key == "connection" for spec in specs)
        and inspect.getattr_static(cls, "read_connection_profile", None) is None
    ):
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'option_specs' declares a 'connection' "
            "option, so the adapter must also define 'read_connection_profile'",
        )


class AdapterError(RuntimeError):
    """Expected adapter failure with a user-facing message (no traceback)."""


class AmbiguousTableError(AdapterError):
    """A table name matches more than one table: the caller must ask for the full one.

    The message lists the candidate canonical names. Entry
    points refuse with it instead of guessing which table the
    name means. ``candidates`` carries the same names for
    callers that need them without parsing the message.
    """

    def __init__(self, message: str, candidates: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.candidates = candidates


class ManifestRequiredError(AdapterError):
    """A manifest is required to resolve a non-canonical table spelling.

    The canonical form needs the manifest: an alias input
    cannot be canonicalized without one. A canonical (node
    ID) input needs none, so callers that only need the
    spelling set treat this as "no set, use the
    unclassifiable fallback", not as a refusal.
    """


class AdapterApiVersionError(DataPruneError):
    """Raised when an adapter declares a missing or incompatible API version."""


class AdapterContractError(AdapterApiVersionError):
    """Raised when an adapter lacks a required provider method.

    Also raised for a bad signature or a wrong return shape.
    Subclasses AdapterApiVersionError so the registration/discovery
    rejection path catches both with one handler.
    """


class LineageUnavailableError(RuntimeError):
    """Raised when downstream lineage could not be determined.

    This is deliberately distinct from "the query ran and found nothing".
    An empty consumer list means a column is genuinely unreferenced and is
    therefore safe to prune; an unavailable lineage backend means we simply
    do not know. Collapsing the two would let a provider outage present live,
    consumed columns as prunable. Providers raise this instead of returning
    an empty list, and the lineage guard fails such columns closed.
    """


class LineageUndeterminableError(LineageUnavailableError):
    """Raised when lineage cannot be determined from the configured artifacts.

    A by-design gap, not a failure: the provider's configured artifacts
    (a dbt manifest without compiled SQL, a catalog missing an unbuilt
    child, a read log that does not cover the table) cannot answer the
    question, and NO call failed. The lineage guard keeps the column
    exactly as for an unavailable backend, but records NO data-source
    failure, so the scan still exits 0. Plain
    ``LineageUnavailableError`` — a backend that errored or timed out —
    stays a failure. Failure is the default: third-party providers
    that raise the plain error stay loud, and only a positive marker
    (this subclass) opts a gap out of the failure signal.
    """


# Shared by registration (signatures) and the pipeline (return shapes).

# Required method -> (label used in errors, documented positional args
# after self). The documented call must bind: extra parameters need
# defaults, and *args/**kwargs are accepted.
REQUIRED_METHODS: dict[str, tuple[str, tuple[str, ...]]] = {
    "get_all_columns": ("SchemaProvider.get_all_columns", ("table",)),
    "get_column_usage": ("UsageProvider.get_column_usage", ("table", "window_days")),
}


def _raw_attribute(cls: type, method: str) -> Any:
    for base in cls.__mro__:
        if method in base.__dict__:
            return base.__dict__[method]
    return getattr(cls, method, None)


_LRU_CACHE_WRAPPER = getattr(functools, "_lru_cache_wrapper", None)


# Descriptor types whose __get__ only binds and never runs user code, so
# resolving against a dummy receiver is side-effect free. Any other
# descriptor is never resolved: its __get__ could connect, cache, or
# refuse a non-instance receiver.
_STDLIB_DESCRIPTORS: tuple[type, ...] = (
    types.FunctionType,
    staticmethod,
    classmethod,
    functools.partialmethod,
    functools.singledispatchmethod,
)


def _is_stdlib_descriptor(raw: Any) -> bool:
    if isinstance(raw, _STDLIB_DESCRIPTORS):
        return True
    return _LRU_CACHE_WRAPPER is not None and isinstance(raw, _LRU_CACHE_WRAPPER)


def _is_descriptor_instance(attr: Any) -> bool:
    """True if ``attr`` is an instance of a non-data descriptor.

    Mirrors ``inspect.ismethoddescriptor``: a type with ``__get__`` and
    no ``__set__``. Plain functions and bound methods also have
    ``__get__`` but are handled by their own branches, so they are
    excluded here.
    """
    if isinstance(attr, (types.FunctionType, types.MethodType)):
        return False
    attr_type = type(attr)
    return hasattr(attr_type, "__get__") and not hasattr(attr_type, "__set__")


def _is_plain_callable_instance(attr: Any) -> bool:
    """True when ``attr`` is a plain callable object.

    Not a function, method, builtin, partial, class, or cached wrapper:
    the remaining callables are classes with ``__call__`` but no
    ``__get__``. Anything else keeps the class-view signature check,
    which already handles it.
    """
    if isinstance(
        attr,
        (
            types.FunctionType,
            types.MethodType,
            types.BuiltinFunctionType,
            types.BuiltinMethodType,
            functools.partial,
            functools.partialmethod,
            type,
        ),
    ):
        return False
    if _LRU_CACHE_WRAPPER is not None and isinstance(attr, _LRU_CACHE_WRAPPER):
        return False
    return callable(attr)


def _callable_bindings(
    attr: Any,
    receiver: Any,
    args: tuple[str, ...],
) -> tuple[inspect.Signature, tuple[tuple[Any, ...], ...]] | None:
    """Signature plus bindings for ``attr``'s ``__call__``, or None to accept.

    ``__call__`` is read with ``getattr_static`` and resolved only
    when it is a standard-library descriptor, so a custom ``__call__``
    descriptor is never resolved. Resolving instead of calling
    ``inspect.signature`` on the instance also keeps ``__call__`` =
    staticmethod/classmethod binding identically on 3.10 and 3.12:
    there ``inspect.signature`` drops the first parameter. The bound
    ``__call__`` may still expect the bound instance (method-like
    ``__call__(self, inst, table)``) or not, so both bindings are
    tried. None means the shape cannot be checked safely.
    """
    try:
        raw_call = inspect.getattr_static(attr, "__call__")
    except AttributeError:
        return None
    if not _is_stdlib_descriptor(raw_call):
        return None
    try:
        bound_call = raw_call.__get__(attr, type(attr))
    except Exception:
        # Binding is best-effort: an unbindable descriptor stays unchecked.
        return None
    try:
        sig = inspect.signature(bound_call)
    except (AttributeError, TypeError, ValueError):
        return None
    return sig, (args, (receiver, *args))


def check_method_signature(
    adapter_name: str,
    cls: type,
    method: str,
    args: tuple[str, ...],
) -> None:
    """Reject a required method that is not callable or has the wrong arity.

    Binding is checked against the instance view, resolving
    standard-library descriptors against a dummy receiver, so the
    signature is the one the call actually binds to.
    ``singledispatchmethod`` keeps ``self`` in its wrapped signature, so
    its generic function is checked with a dummy receiver instead. Any
    other descriptor is never resolved: the class-view signature must
    bind the documented call with or without a receiver. A method whose
    signature cannot be introspected passes on callability alone. The
    dummy is a bare object, never an instance, so no ``__init__`` or
    ``__new__`` runs.
    """
    attr = getattr(cls, method)
    if not callable(attr):
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: {method} is not callable, got {type(attr).__name__}",
        )
    raw = _raw_attribute(cls, method)
    receiver = object()
    try:
        if isinstance(raw, functools.singledispatchmethod):
            sig = inspect.signature(raw.func)
            bindings: tuple[tuple[Any, ...], ...] = ((receiver, *args),)
        elif _is_stdlib_descriptor(raw):
            try:
                bound = raw.__get__(receiver, cls)
            except Exception:
                # Fall back to the class-view signature when binding fails.
                bound = attr
            sig = inspect.signature(bound)
            bindings = (args,)
        elif _is_descriptor_instance(attr) or _is_plain_callable_instance(attr):
            # inspect.signature() treats any non-data descriptor as a
            # builtin and fails, and on 3.10 it drops the first
            result = _callable_bindings(attr, receiver, args)
            if result is None:
                return
            sig, bindings = result
        else:
            sig = inspect.signature(attr)
            bindings = (args, (receiver, *args))
    except (AttributeError, TypeError, ValueError):
        return
    for to_bind in bindings:
        try:
            sig.bind(*to_bind)
            return
        except TypeError:
            continue
    raise AdapterContractError(
        f"Adapter {adapter_name!r}: {method} cannot be called as {method}({', '.join(args)})",
    ) from None


@runtime_checkable
class UsageProvider(Protocol):
    """Provider of per-column usage metadata."""

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        """Return usage metadata for columns in a table within the window."""
        ...


@runtime_checkable
class SchemaProvider(Protocol):
    """Provider of the authoritative column list."""

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        """Return every column with its typed storage kind.

        An unknown kind means the source did not say — fail closed.
        An adapter with no native/derived distinction declares the
        ``column_kind`` capability false instead.
        """
        ...


@runtime_checkable
class LineageProvider(Protocol):
    """Provider of downstream consumers."""

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        """Return list of downstream consumer identifiers for a column."""
        ...


@runtime_checkable
class OwnerProvider(Protocol):
    """Provider of the owning team for a column."""

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        """Return the owning team for a column if available.

        Team artifact (rotation / team / group / org), never an individual
        user name. Method name keeps the provider role; the value is a team.
        """
        ...


@runtime_checkable
class KeepAliveCheckProvider(Protocol):
    """Provider of the keep-alive boolean check."""

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        """Return ``Known(True)`` for an explicit tag, ``Known(False)`` for none.

        ``Unknown`` or ``Failed`` when the source can't say: the guard
        records a provider error, keeps the column and marks the check
        not evaluated. A raw value is refused the same way.

        Minimal keep-alive capability. Adapters with only this method
        are refused at registration: implement both keep-alive
        methods, or neither.
        """
        ...


@runtime_checkable
class KeepAliveProvider(KeepAliveCheckProvider, Protocol):
    """Provider of keep-alive checks and tags.

    Both methods are required together: an adapter defining only
    one is refused at registration, and an unregistered instance is
    refused when its keep-alive fallback is wired. A method counts
    the way the guard reads it: defined on the class or set on the
    instance, with ``None`` counting as absent.
    """

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        """Return ``Known(True)`` for an explicit tag, ``Known(False)`` for none.

        ``Unknown`` or ``Failed`` when the source can't say: the guard
        records a provider error, keeps the column and marks the check
        not evaluated. A raw value is refused the same way.

        Note: even after ``Known(True)``, the guard still reads expiry
        from ``get_keep_alive_tags`` and allows pruning when every tag
        has expired.
        """
        ...

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[Any]]:
        """Return ``Known(tags)``: the column's keep-alive tags, as a list.

        ``Unknown`` or ``Failed`` when the source can't say: the guard
        records a provider error, keeps the column and marks the check
        not evaluated. A raw value is refused the same way.

        Inside ``Known``, each tag may be a plain string (legacy) or a
        structured tag that carries a reason and expiry, e.g.:
        - dict: {"tag": "keep", "reason": "need until March", "expires_at": "2026-03-31"}
        - KeepAliveTag objects (from dataprune.adapters.protocols)
        - objects with attributes tag/reason/expires_at

        The guard treats tags without an expiry as permanent, and tags whose
        expires_at is in the past as expired (no longer protecting).
        """
        ...


@runtime_checkable
class CleanupListProvider(Protocol):
    """Provider of cleanup-list membership."""

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        """Return True if column is already on the cleanup list."""
        ...


@runtime_checkable
class CleanupListVersionProvider(Protocol):
    """Provider of the cleanup-list version."""

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        """Return the cleanup-list version for a column, if the provider tracks one.

        Optional: the guard calls it only when implemented. It decides
        nothing today.
        """
        ...


@runtime_checkable
class CleanupListCoverageProvider(Protocol):
    """Provider of per-table cleanup-list coverage (experimental).

    Both methods are required together: an adapter defining only
    one is refused at registration, and an unregistered instance is
    refused when a pipeline is built. A method counts the way the
    guard reads it: defined on the class or set on the instance,
    with ``None`` counting as absent. Both absent leaves coverage
    not verified. Experimental: this capability may change in a
    0.x release.
    """

    def covers_table(self, table: str) -> SourceValue[bool]:
        """Return whether the cleanup list has entries for a table.

        ``Known(False)`` makes the cleanup-list check NOT APPLICABLE
        for that table, rather than reading every column as not on
        the list. ``Unknown``, ``Failed``, a raise, a raw value or a
        non-bool ``Known`` is a provider failure: coverage reads as
        not verified, and membership is still checked.

        Args:
            table: Table whose coverage is wanted.

        Returns:
            ``Known(True)`` when the list has entries for the table.
        """
        ...

    def coverage_warning(self, table: str) -> str | None:
        """Return the warning for a table the list does not cover.

        None, an empty string, or a non-string answer gives the
        guard's default text. A raise gives an explicit
        coverage-not-verified warning naming the failure.

        Args:
            table: Uncovered table the warning names.

        Returns:
            The warning text, or None for the default text.
        """
        ...


@runtime_checkable
class AdapterProtocol(
    UsageProvider,
    SchemaProvider,
    Protocol,
):
    """The required contract: every adapter must implement these.

    Registration enforces this (see ``check_adapter_contract`` in
    ``discovery.py``). All other providers are optional capabilities,
    probed per use; an adapter need not implement them.
    """

    ...


def _validate_list_result(
    adapter_name: str,
    method: str,
    table: str,
    result: Any,
    item_type: type[_T],
    expected: str,
) -> list[_T]:
    """``result`` as a list of ``item_type``, else a contract error (never coerce)."""
    if not isinstance(result, list):
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: {method} for table {table!r} "
            f"must return {expected}, got {type(result).__name__}",
        )
    for index, item in enumerate(result):
        if not isinstance(item, item_type):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: {method} for table {table!r} "
                f"must return {expected}, element {index} is "
                f"{type(item).__name__}",
            )
    return cast("list[_T]", result)


def _check_schema_value(adapter_name: str, field: str, value: Any) -> None:
    """Require one ``SchemaColumn`` field to be a source value over ``str``."""
    if isinstance(value, Known):
        if not isinstance(value.value, str):
            raise AdapterContractError(
                typed_value_error(adapter_name, "get_all_columns", field, value.value, "str")
            )
    elif isinstance(value, (Unknown, Failed)):
        error = source_text_error(adapter_name, "get_all_columns", field, value)
        if error is not None:
            raise AdapterContractError(error)
    else:
        raise AdapterContractError(
            typed_value_error(adapter_name, "get_all_columns", field, value, "a source value")
        )


def validate_columns_result(
    adapter_name: str,
    table: str,
    result: Any,
) -> list[SchemaColumn]:
    """Require ``get_all_columns`` to return ``list[SchemaColumn]``; never coerce.

    Column names must be unique by exact match. Names that differ only
    by case are distinct: quoted identifiers can differ only by case,
    so folding case would reject a legitimate schema.
    """
    checked = _validate_list_result(
        adapter_name, "get_all_columns", table, result, SchemaColumn, "list[SchemaColumn]"
    )
    seen: set[str] = set()
    for index, item in enumerate(checked):
        if not isinstance(item.name, str):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_all_columns for table {table!r} "
                f"must return list[SchemaColumn], element {index} has a "
                f"non-string name {short_repr(item.name)}",
            )
        _check_schema_value(adapter_name, "kind", item.kind)
        _check_schema_value(adapter_name, "data_type", item.data_type)
        if item.name in seen:
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_all_columns for table {table!r} "
                f"returned duplicate column name {short_repr(item.name)} at element {index}; "
                "duplicate names are ambiguous and fail the table",
            )
        seen.add(item.name)
    return checked


def validate_usage_result(
    adapter_name: str,
    table: str,
    result: Any,
) -> list[ColumnMetadata]:
    """Require ``get_column_usage`` to return ``list[ColumnMetadata]``.

    Each row must name the scanned table, carry a query count that is
    ``None`` (unknown) or a non-negative integer, and name a column no
    earlier row named. A later duplicate row must never silently
    overwrite an earlier one, and a count of ``True`` or ``-1`` must
    never read as low usage. Names are compared by exact match, as in
    ``validate_columns_result``. A ``None`` ``created_date`` normalizes
    to ``""`` (unknown), so a plugin ``None`` means the same as the
    built-ins' empty string; any other non-string is a contract error.
    A proven-age lower bound must be ``None`` or a non-negative
    integer up to ``MAX_PROVEN_AGE_DAYS`` — a bool is a contract error,
    since ``True`` would otherwise read as one day of proven age — and
    the checkpoint id that proved it must be a string or ``None``.
    Echoed provider values are truncated: a hostile 200k-character
    value never prints in full.
    """
    checked = _validate_list_result(
        adapter_name, "get_column_usage", table, result, ColumnMetadata, "list[ColumnMetadata]"
    )
    seen_names: set[str] = set()
    for index, item in enumerate(checked):
        if item.table != table:
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned a row for table {short_repr(item.table)} at element {index} "
                f"(column {short_repr(item.name)}); rows must name the scanned table",
            )
        count = item.query_count
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 0
        ):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned query_count {short_repr(count)} for column {short_repr(item.name)} at "
                f"element {index}; query_count must be None or a "
                "non-negative integer",
            )
        if not isinstance(item.name, str):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned a non-string column name {short_repr(item.name)} at element {index}; "
                "column names must be strings",
            )
        if item.created_date is not None and not isinstance(item.created_date, str):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned a non-string created_date {short_repr(item.created_date)} for column "
                f"{short_repr(item.name)} at element {index}; created_date must be a string or None",
            )
        if item.data_type is not None and not isinstance(item.data_type, str):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned a non-string data_type {short_repr(item.data_type)} for column "
                f"{short_repr(item.name)} at element {index}; data_type must be a string or None",
            )
        if item.owner is not None and not isinstance(item.owner, str):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned a non-string owner {short_repr(item.owner)} for column "
                f"{short_repr(item.name)} at element {index}; owner must be a string or None",
            )
        if not is_valid_proven_age(item.proven_age_ge_days):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned proven_age_ge_days {short_repr(item.proven_age_ge_days)} for column "
                f"{short_repr(item.name)} at element {index}; proven_age_ge_days must be None "
                "or a non-negative integer of at most 36500 days",
            )
        if item.proven_checkpoint_as_of is not None and not isinstance(
            item.proven_checkpoint_as_of, str
        ):
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned a non-string proven_checkpoint_as_of "
                f"{short_repr(item.proven_checkpoint_as_of)} for column {short_repr(item.name)} at element "
                f"{index}; proven_checkpoint_as_of must be a string or None",
            )
        if item.name in seen_names:
            raise AdapterContractError(
                f"Adapter {adapter_name!r}: get_column_usage for table {table!r} "
                f"returned duplicate column name {short_repr(item.name)} at element {index}; "
                "duplicate rows are ambiguous and fail the table",
            )
        seen_names.add(item.name)
    # Normalize a None created_date to "" on a copy: the provider's row
    # is never mutated, and downstream code reads "" for unknown age.
    # The common case returns the same list untouched.
    if not any(item.created_date is None for item in checked):
        return checked
    return [
        replace(item, created_date="") if item.created_date is None else item for item in checked
    ]


# ---------------------------------------------------------------------------
# Optional capabilities. Core probes these with provides_protocol (never
# isinstance, hasattr strings or private attributes) and degrades
# gracefully when absent.
# Each declares exactly one return shape; adapters must match it.
# ---------------------------------------------------------------------------


@runtime_checkable
class RecencyCheckpointProvider(Protocol):
    """Provider of recency-checkpoint columns."""

    def get_recency_checkpoint_columns(
        self,
        table: str,
        min_age_days: int,
    ) -> RecencyCheckpoint:
        """Return columns proven present at (latest - min_age_days).

        The outcome sits on ``columns``: a known per-column map, an
        unknown checkpoint, or a failed one carrying its code.
        """
        ...


@runtime_checkable
class UsageAsOfProvider(Protocol):
    """Provider of the newest date usage counts include (experimental).

    Experimental: this capability may change in a 0.x release.
    """

    def usage_as_of(self, table: str) -> SourceValue[date]:
        """Return the newest date the usage counts for a table include.

        Core calls this after the table's usage lookup and uses the
        answer only for display and the run record, never for a
        verdict. An unknown, failed, or malformed answer reads unknown.

        Args:
            table: Table whose usage counts were read.

        Returns:
            The newest date those counts include, as a source value.
        """
        ...


@runtime_checkable
class OwnerContactProvider(Protocol):
    """Provider of the current owner contact for display (experimental).

    Experimental: this capability may change in a 0.x release.
    """

    def resolve_owner_contact(self, table: str, column: str) -> SourceValue[str]:
        """Return who to reach now for a column's owner team.

        The contact is shown on the console only: it never reaches
        evidence cards, markdown, notifications, or the run record.
        A failing lookup shows the team alone.

        Args:
            table: Table holding the column.
            column: Column whose owner contact is wanted.

        Returns:
            The current contact as a source value.
        """
        ...


@runtime_checkable
class SchemaWarningsProvider(Protocol):
    """Provider of warnings gathered during column resolution."""

    def get_schema_warnings(self) -> dict[str, str]:
        """Return warnings gathered during column resolution, keyed by table."""
        ...


@runtime_checkable
class DescribedAdapter(Protocol):
    """Adapter with a JSON-shaped source summary."""

    def describe(self) -> dict[str, Any]:
        """Return a JSON-shaped summary of what the adapter is reading."""
        ...


@runtime_checkable
class KeepAliveLockState(Protocol):
    """A keep-alive provider that can report the health of its cross-process lock."""

    def get_lock_state(self) -> tuple[bool, str | None]:
        """Return lock health as (degraded, reason).

        Providers without cross-process locking do not implement this;
        absence means no lock warning, never an error.
        """
        ...


@runtime_checkable
class OwnerWarningsProvider(Protocol):
    """Provider of owner-config health warnings (experimental).

    Experimental: this capability may change in a 0.x release.
    """

    def get_owner_warnings(self) -> dict[str, str]:
        """Return owner-config health warnings (load failure, duplicates).

        Keys land verbatim in the pipeline ``warnings`` map. Providers
        without owner health to report do not implement this at all.
        """
        ...


@runtime_checkable
class CliConstructible(Protocol):
    """Adapter constructible with production defaults."""

    @classmethod
    def from_cli(cls, table_name: str = "") -> Any:
        """Build an adapter with production defaults, warning on degradation."""
        ...


@runtime_checkable
class OptionsConstructible(Protocol):
    """Adapter constructible from option pairs."""

    @classmethod
    def from_options(cls, options: Mapping[str, str], table_name: str = "") -> Any:
        """Build an adapter from ``--adapter-option key=value`` pairs."""
        ...

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private adapter accessors for the adapter boundary.

Core calls these ``adapter_*`` accessors; each one probes a single
optional hook and applies its contract check.
"""

from __future__ import annotations

import atexit
import logging
import threading
import weakref
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, cast

from dataprune.adapters._contract import (
    AdapterApiVersionError,
    AdapterContractError,
    AdapterError,
    DdlTarget,
    LineageUnavailableError,
    ScanContext,
)
from dataprune.adapters._registry import _T, lookup_adapter_class
from dataprune.adapters.options import (
    AdapterOptionsError,
    ConnectionProfile,
    ConnectionReport,
    OptionSpec,
    validate_option_specs,
)
from dataprune.core.models import JSONScalar, checked_adapter_data

logger = logging.getLogger(__name__)


def _adapter_label(adapter: Any, adapter_name: str | None) -> str | None:
    """Name a hook error carries: the given name, else the adapter's type name."""
    if adapter_name is not None:
        return adapter_name
    if isinstance(adapter, type):
        return adapter.__name__
    return type(adapter).__name__


def _is_typed_hook_error(exc: BaseException) -> bool:
    """True when ``exc`` is a typed error a hook raises on purpose.

    Adapter errors, options and lineage errors, and every error
    type dataprune itself defines (core and storage typed errors a
    hook may surface) pass through a hook call unchanged.
    """
    if isinstance(
        exc,
        (AdapterError, AdapterApiVersionError, AdapterOptionsError, LineageUnavailableError),
    ):
        return True
    return type(exc).__module__.startswith("dataprune.")


def _invoke_hook(
    adapter_name: str | None,
    hook_name: str,
    hook: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    error_type: type[Exception] | None,
    passthrough: tuple[type[Exception], ...] = (),
) -> Any:
    """Invoke one resolved hook, wrapping a foreign raise into ``error_type``.

    Typed errors pass through unchanged, as do ``passthrough``
    types a hook raises as an expected signal. ``error_type=None``
    re-raises a foreign error unchanged for call sites whose
    handler owns the mapping. Interrupts and exits are never
    caught.
    """
    try:
        return hook(*args, **kwargs)
    except Exception as exc:
        if error_type is None or _is_typed_hook_error(exc) or isinstance(exc, passthrough):
            raise
        label = f"Adapter {adapter_name!r}: " if adapter_name is not None else ""
        raise error_type(f"{label}hook {hook_name!r} raised {type(exc).__name__}: {exc}") from exc


def _resolve_hook(
    adapter: Any,
    hook_name: str,
    adapter_name: str | None,
    error_type: type[Exception] | None,
) -> Callable[..., Any] | None:
    """Callable hook ``hook_name`` on ``adapter``, or None when absent.

    A raise while reading the hook (a descriptor or metaclass
    failure) wraps like a raise inside the hook.
    """
    attr = _invoke_hook(
        adapter_name,
        hook_name,
        lambda: getattr(adapter, hook_name, None),
        (),
        {},
        error_type,
    )
    return attr if callable(attr) else None


def call_hook(
    adapter: Any,
    hook_name: str,
    *args: Any,
    adapter_name: str | None = None,
    error_type: type[Exception] | None = AdapterContractError,
    passthrough: tuple[type[Exception], ...] = (),
    **kwargs: Any,
) -> Any:
    """Call hook ``hook_name`` on ``adapter`` (an instance or a class).

    Every call into an adapter or plugin hook goes through here,
    so a raising hook refuses cleanly instead of printing a
    traceback. Typed errors pass through unchanged; a foreign
    raise wraps into ``error_type``, naming the adapter, the
    hook, and the original failure, chained from it.
    ``error_type=None`` re-raises foreign errors unchanged for
    call sites whose existing handler owns the mapping.

    Args:
        adapter: Adapter instance or class holding the hook.
        hook_name: Hook to call.
        *args: Positional arguments for the hook.
        adapter_name: Name the wrapped error carries, or None for the type name.
        error_type: Type a foreign raise wraps into, or None to re-raise.
        passthrough: Types the hook raises as an expected signal, passed unchanged.
        **kwargs: Keyword arguments for the hook.

    Returns:
        The hook's result.

    Raises:
        AdapterContractError: The hook is missing or not callable.
    """
    label = _adapter_label(adapter, adapter_name)
    hook = _resolve_hook(adapter, hook_name, label, error_type)
    if hook is None:
        raise _contract_error(label, hook_name, "is missing or not callable")
    return _invoke_hook(label, hook_name, hook, args, kwargs, error_type, passthrough)


def adapter_defines_hook(adapter_name: str | None, hook: str) -> bool:
    """True when the named adapter class defines ``hook`` (absent = default)."""
    cls = lookup_adapter_class(adapter_name)
    if cls is None:
        return False
    return (
        _invoke_hook(adapter_name, hook, lambda: getattr(cls, hook, None), (), {}, AdapterError)
        is not None
    )


def _attr_hook(
    adapter_name: str | None,
    hook_name: str,
    default: _T,
    coerce: Callable[[str | None, Any], _T] | None = None,
) -> _T:
    """Class-attribute hook value, or ``default`` when unresolvable/absent.

    ``None`` reads as absent.
    """
    cls = lookup_adapter_class(adapter_name)
    if cls is None:
        return default
    value = _invoke_hook(
        adapter_name,
        hook_name,
        lambda: getattr(cls, hook_name, None),
        (),
        {},
        AdapterContractError,
    )
    if value is None:
        return default
    return coerce(adapter_name, value) if coerce is not None else value


def _call_hook(
    adapter_name: str | None,
    hook_name: str,
    args: tuple[Any, ...],
    unregistered: _T,
    absent: _T,
    coerce: Callable[[str | None, Any], _T] | None = None,
    *,
    error_type: type[Exception] | None = AdapterContractError,
    passthrough: tuple[type[Exception], ...] = (),
) -> _T:
    """Call a method hook, or return the default when unresolvable/absent.

    ``unregistered`` is the value for an adapter class that cannot be
    resolved (callers must have refused already; this is the last line,
    never a permissive path). ``coerce(adapter_name, result)`` validates
    the hook's result; it may raise ``AdapterContractError``. A hook
    raise wraps into ``error_type`` through `call_hook`; typed
    errors pass through unchanged.
    """
    cls = lookup_adapter_class(adapter_name)
    if cls is None:
        return unregistered
    hook = _resolve_hook(cls, hook_name, adapter_name, error_type)
    if hook is None:
        return absent
    result = _invoke_hook(adapter_name, hook_name, hook, args, {}, error_type, passthrough)
    return coerce(adapter_name, result) if coerce is not None else result


def _contract_error(adapter_name: str | None, hook_name: str, detail: str) -> AdapterContractError:
    return AdapterContractError(
        f"Adapter {adapter_name!r}: hook {hook_name!r} {detail}",
    )


def _identity_hook_result(adapter_name: str | None, hook_name: str, call: Callable[[], _T]) -> _T:
    """Call an identity hook, turning a foreign raise into a contract error.

    Typed errors (contract errors, ambiguity, manifest-required)
    propagate as-is: callers branch on them. Any other raise is a
    malformed hook: commands refuse cleanly with the contract
    error naming the original failure, instead of printing a
    traceback. Keyboard interrupts and exits are never caught.
    """
    return cast(_T, _invoke_hook(adapter_name, hook_name, call, (), {}, AdapterContractError))


def _checked(
    adapter_name: str | None,
    hook_name: str,
    result: _T,
    predicate: Callable[[Any], bool],
    expected: str,
) -> _T:
    """``result`` when ``predicate`` holds, else a contract error naming ``expected``."""
    if predicate(result):
        return result
    raise _contract_error(
        adapter_name, hook_name, f"returned {type(result).__name__}, expected {expected}"
    )


def _str_hook_result(adapter_name: str | None, hook_name: str, result: Any) -> str | None:
    """Refusal result: None, a string, or a refusal about itself (never "no refusal")."""
    if result is None:
        return None
    if isinstance(result, str):
        return result
    return (
        f"Adapter {adapter_name!r}: hook {hook_name!r} returned "
        f"{type(result).__name__}, expected str or None; refusing"
    )


def _coerce_snippet(adapter_name: str | None, result: Any) -> dict[str, Any]:
    """Snippet payload: a non-dict is a contract error, never the flat fallback."""
    return _checked(
        adapter_name, "cleanup_snippet_data", result, lambda v: isinstance(v, dict), "dict"
    )


def _coerce_canonical(adapter_name: str | None, result: Any) -> str:
    """Canonical table: a non-str, empty or blank result is a contract error, never the input.

    An empty canonical would record runs under ``''`` and let
    dedupe merge two tables into one.
    """
    _checked(
        adapter_name,
        "canonical_table_offline",
        result,
        lambda v: isinstance(v, str) and v.strip() != "",
        "a non-empty str",
    )
    assert isinstance(result, str)  # _checked raises otherwise
    return result


def _coerce_aliases(adapter_name: str | None, hook_name: str, result: Any) -> list[str]:
    """Alias spellings: a non-list, or a non-str entry, is a contract error.

    Never coerced: a string answer would split into characters and
    pollute the spelling set, and a tuple is not the documented shape.
    """
    if not isinstance(result, list):
        raise _contract_error(
            adapter_name, hook_name, f"returned {type(result).__name__}, expected list[str]"
        )
    for index, alias in enumerate(result):
        if not isinstance(alias, str):
            raise _contract_error(
                adapter_name,
                hook_name,
                f"element {index} is {type(alias).__name__}, expected str",
            )
    return result


def _coerce_stale_table_replacement(
    adapter_name: str | None, result: Any, hook_name: str = "stale_table_replacement"
) -> tuple[bool, str | None, tuple[str, ...]]:
    """Stale replacement: (bool, str|None, candidates), else a contract error.

    A two-tuple (bool, str|None) from an older hook coerces with no
    candidates.
    """
    _checked(
        adapter_name,
        hook_name,
        result,
        lambda v: (
            isinstance(v, tuple)
            and len(v) in (2, 3)
            and isinstance(v[0], bool)
            and (v[1] is None or isinstance(v[1], str))
            and (len(v) == 2 or isinstance(v[2], (tuple, list)))
            and (len(v) == 2 or all(isinstance(c, str) for c in v[2]))
        ),
        "(bool, str | None, tuple[str, ...])",
    )
    assert isinstance(result, tuple)
    if len(result) == 2:
        return (result[0], result[1], ())
    return (result[0], result[1], tuple(result[2]))


def _coerce_matcher(adapter_name: str | None, result: Any) -> Any | None:
    """Tag matcher: non-callable, non-None fails loudly (exact matching would drop holds)."""
    return _checked(
        adapter_name,
        "keep_alive_tag_matcher",
        result,
        lambda v: v is None or callable(v),
        "callable or None",
    )


def _coerce_notes(adapter_name: str | None, result: Any) -> list[str]:
    """Header notes: None reads as no notes; anything else must be list[str]."""
    if result is None:
        return []
    return _checked(
        adapter_name,
        "emit_header_notes",
        result,
        lambda v: isinstance(v, list) and all(isinstance(note, str) for note in v),
        "list[str] or None",
    )


def _coerce_warning_key(adapter_name: str | None, result: Any) -> str | None:
    """Warning key: a malformed result must never become a bogus warnings key."""
    _checked(
        adapter_name,
        "scan_warning_key",
        result,
        lambda v: v is None or isinstance(v, str),
        "str or None",
    )
    assert result is None or isinstance(result, str)  # _checked raises otherwise
    return result


def _coerce_quoted_identifier_refusal(adapter_name: str | None, result: Any) -> str | None:
    """Grammar refusal: a malformed result is a contract error, never no refusal."""
    _checked(
        adapter_name,
        "quoted_identifier_refusal",
        result,
        lambda v: v is None or (isinstance(v, str) and v.strip() != ""),
        "a non-empty str or None",
    )
    assert result is None or isinstance(result, str)  # _checked raises otherwise
    return result


def _coerce_tag_table(adapter_name: str | None, result: Any) -> str | None:
    """Canonical tag table: a non-str result reads as no canonical spelling."""
    return result if isinstance(result, str) else None


def _coerce_source_lines(adapter_name: str | None, result: Any) -> list[tuple[str, str]]:
    """Source lines: a non-list result reads as no lines; malformed entries are ignored."""
    if not isinstance(result, list):
        return []
    lines: list[tuple[str, str]] = []
    for entry in result:
        # Display-only hook: a malformed entry is ignored, never a crash.
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            text, style = entry
            if isinstance(text, str) and isinstance(style, str):
                lines.append((text, style))
    return lines


def _coerce_dialect(adapter_name: str | None, value: Any) -> str | None:
    """Declared dialect, normalized; a non-str or blank value reads as absent."""
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().lower()


def _coerce_synthetic_data(adapter_name: str | None, value: Any) -> bool:
    """Synthetic-data flag: a non-bool value is a contract error, never a default."""
    if type(value) is not bool:
        raise _contract_error(
            adapter_name, "synthetic_data", f"returned {type(value).__name__}, expected bool"
        )
    return value


# Product default adapter (the demo/default adapter used when no adapter is
# configured and the one the example config is tuned for). This is a
# product default, not a branch: core compares against this constant, never
# a string literal, and new adapters never need to touch it.
DEFAULT_ADAPTER_NAME = "duckdb"


def adapter_display_name(adapter_name: str | None) -> str:
    """Human-facing name for an adapter: its ``display_name`` or the name."""
    fallback = (adapter_name or "").strip() or DEFAULT_ADAPTER_NAME
    return _attr_hook(
        adapter_name,
        "display_name",
        fallback,
        lambda _n, v: v if isinstance(v, str) and v else fallback,
    )


def _coerce_lineage_default(adapter_name: str | None, value: Any) -> tuple[bool, str | None]:
    """Lineage default: a malformed attribute reads as the default (False, None)."""
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and type(value[0]) is bool
        and (value[1] is None or isinstance(value[1], str))
    ):
        return value
    return (False, None)


def adapter_lineage_guard_default(adapter_name: str | None) -> tuple[bool, str | None]:
    """Lineage-guard default ``(enabled, reason)``; default ``(False, None)``."""
    default: tuple[bool, str | None] = (False, None)
    return _attr_hook(adapter_name, "lineage_guard_default", default, _coerce_lineage_default)


def adapter_offline_context_evident(adapter_name: str | None) -> bool:
    """True when the adapter's offline context (env, credentials) is set; default False."""
    return _call_hook(
        adapter_name, "offline_context_evident", (), False, False, lambda _n, result: bool(result)
    )


def adapter_emit_refusal(
    adapter_name: str | None,
    record: Any,
    fmt: str,
    context: Mapping[str, Any] | None = None,
) -> str | None:
    """Refusal for emitting ``record`` in format ``fmt``, else None.

    See docs/adapter-protocol.md.
    """
    return _call_hook(
        adapter_name,
        "emit_refusal",
        (record, fmt, context or {}),
        None,
        None,
        lambda n, result: _str_hook_result(n, "emit_refusal", result),
    )


def _ddl_relation_part_count(relation: str) -> int:
    """Dotted parts of a DDL relation; dots inside double quotes stay in the part.

    Count-only mirror of the core table-parts decode: the boundary
    cannot import core.emit, so the quote walk is repeated here.
    Core re-checks the full decode before rendering.
    """
    parts = 1
    in_quotes = False
    index = 0
    while index < len(relation):
        char = relation[index]
        if char == '"':
            if in_quotes and index + 1 < len(relation) and relation[index + 1] == '"':
                index += 2
                continue
            in_quotes = not in_quotes
        elif char == "." and not in_quotes:
            parts += 1
        index += 1
    return parts


def _coerce_ddl_target(adapter_name: str | None, result: Any) -> DdlTarget | str | None:
    """``ddl_target`` result: None, a refusal string, or a validated target.

    A target needs a dialect sqlglot knows (normalized to lowercase)
    and a non-empty relation of at most 3 dotted parts. Anything else
    is a contract error, never a silent default.
    """
    if result is None or isinstance(result, str):
        return result
    if not isinstance(result, DdlTarget):
        raise _contract_error(
            adapter_name,
            "ddl_target",
            f"returned {type(result).__name__}, expected DdlTarget, str or None",
        )
    dialect = result.dialect
    if not isinstance(dialect, str) or not dialect.strip():
        raise _contract_error(
            adapter_name,
            "ddl_target",
            "returned a DdlTarget with a blank or non-string dialect; "
            "expected a dialect name sqlglot knows",
        )
    normalized = dialect.strip().lower()
    import sqlglot

    try:
        sqlglot.Dialect.get_or_raise(normalized)
    except ValueError as exc:
        raise _contract_error(
            adapter_name,
            "ddl_target",
            f"returned a DdlTarget with an unknown dialect: {dialect!r}",
        ) from exc
    relation = result.relation
    if not isinstance(relation, str) or not relation.strip():
        raise _contract_error(
            adapter_name,
            "ddl_target",
            "returned a DdlTarget with a blank or non-string relation; "
            "expected a non-empty relation of at most 3 dotted parts",
        )
    if _ddl_relation_part_count(relation) > 3:
        raise _contract_error(
            adapter_name,
            "ddl_target",
            "returned a DdlTarget whose relation has more than 3 dotted parts; "
            "at most 3 are supported (catalog, database, table)",
        )
    return result if dialect == normalized else replace(result, dialect=normalized)


def adapter_ddl_target(
    adapter_name: str | None,
    record: Any,
    dialect: str | None,
) -> DdlTarget | str | None:
    """DDL target for ``record``, a refusal, or None for core's default.

    Class hook: ``ddl_target(record, dialect)``. ``dialect`` is the
    explicit ``--dialect``, or None. A ``DdlTarget`` names the
    dialect and relation the DROP lines render with; a string
    refuses with that text; None (or an absent hook) keeps core's
    default of the record's relation with the ``emit_dialect``
    attribute. A malformed answer is a contract error.

    See docs/adapter-protocol.md.
    """
    return _call_hook(
        adapter_name,
        "ddl_target",
        (record, dialect),
        None,
        None,
        _coerce_ddl_target,
    )


def adapter_cleanup_snippet_data(
    adapter_name: str | None,
    record: Any,
    columns: Any,
) -> dict[str, Any] | None:
    """Cleanup-snippet payload, or None when the adapter has no hook (a non-dict raises)."""
    # A foreign raise wraps into AdapterError, not a contract
    # error: the snippet plan turns a contract error into a
    # refusal, while a raising hook fails the emit, as before.
    return _call_hook(
        adapter_name,
        "cleanup_snippet_data",
        (record, columns),
        None,
        None,
        _coerce_snippet,
        error_type=AdapterError,
    )


# Optional adapter-declared hooks (contracts in docs/adapter-protocol.md).
# Hook names are reserved and validated at registration. An unresolvable
# adapter gets no hook defaults: callers must refuse, never fall back.

# Default DDL dialect for a registered adapter that does not declare
# ``emit_dialect``. This is a dialect default, not an adapter mapping:
# unregistered adapters get no dialect — callers refuse.
DEFAULT_DIALECT = "duckdb"


def adapter_emit_dialect(adapter_name: str | None) -> str | None:
    """SQL dialect for DDL quoting (normalized); None means unresolved or undeclared."""
    return _attr_hook(adapter_name, "emit_dialect", None, _coerce_dialect)


def adapter_synthetic_data(adapter_name: str | None) -> bool:
    """True when the adapter's data is generated, not read from a real source; default False."""
    return _attr_hook(adapter_name, "synthetic_data", False, _coerce_synthetic_data)


def adapter_emit_header_notes(adapter_name: str | None, record: Any) -> list[str]:
    """Header notes atop emitted DDL; a malformed result raises (never a ``TypeError``)."""
    return _call_hook(adapter_name, "emit_header_notes", (record,), [], [], _coerce_notes)


def adapter_canonical_table_offline(
    adapter_name: str | None,
    table: str,
    options: Mapping[str, str | None] | None = None,
) -> str:
    """Canonical stored-name form for offline commands; a non-str or empty result raises."""
    # A ValueError from the hook is its expected "not this
    # adapter's spelling" signal and passes through for
    # canonical_table_or_none to turn into None. Any other
    # foreign raise is a hook failure and wraps into a contract
    # error: identity callers read it as "cannot place" or
    # "not claimed", and repair commands refuse on it. Malformed
    # returns raise a contract error through _coerce_canonical.
    return _call_hook(
        adapter_name,
        "canonical_table_offline",
        (table, options),
        table,
        table,
        _coerce_canonical,
        passthrough=(ValueError,),
    )


def adapter_keep_alive_tag_matcher(
    adapter_name: str | None,
    options: Mapping[str, str | None] | None = None,
    for_removal: bool = False,
) -> Any | None:
    """Tag matcher, or None for exact key matching (a non-callable result raises)."""
    return _call_hook(
        adapter_name,
        "keep_alive_tag_matcher",
        (options, for_removal),
        None,
        None,
        _coerce_matcher,
    )


def wrap_tag_matcher(
    matcher: Any | None, adapter_name: str | None, hook_name: str = "keep_alive_tag_matcher"
) -> Any | None:
    """Tag matcher with foreign raises wrapped as contract errors.

    Applied where a matcher is built from an adapter hook, so
    every later invocation refuses cleanly. The storage layer
    still propagates a matcher's error as-is: wrapping belongs
    to the hook boundary, not the repository.
    """
    if matcher is None:
        return None

    def _wrapped(stored_table: str, stored_column: str, table: str, column: str) -> Any:
        return call_tag_matcher(
            matcher,
            stored_table,
            stored_column,
            table,
            column,
            adapter_name=adapter_name,
            hook_name=hook_name,
        )

    return _wrapped


def call_tag_matcher(
    matcher: Any,
    stored_table: str,
    stored_column: str,
    table: str,
    column: str,
    *,
    adapter_name: str | None = None,
    hook_name: str = "keep_alive_tag_matcher",
) -> Any:
    """Call a tag matcher, wrapping a foreign raise as a contract error.

    The matcher callable itself stays the adapter's own; every
    invocation goes through here so a raising matcher refuses
    cleanly instead of escaping as a traceback.

    Args:
        matcher: Tag matcher returned by the adapter's matcher hook.
        stored_table: Stored table spelling to match.
        stored_column: Stored column spelling to match.
        table: Queried table.
        column: Queried column.
        adapter_name: Adapter the matcher came from, or None.
        hook_name: Hook that produced the matcher.

    Returns:
        The matcher's result.
    """
    return _invoke_hook(
        adapter_name,
        hook_name,
        matcher,
        (stored_table, stored_column, table, column),
        {},
        AdapterContractError,
    )


def adapter_scan_warning_key(adapter_name: str | None, warning: str) -> str | None:
    """Result-warnings key for a schema warning, or None to not record it."""
    return _call_hook(
        adapter_name,
        "scan_warning_key",
        (warning,),
        None,
        None,
        _coerce_warning_key,
        error_type=AdapterError,
    )


def adapter_quoted_identifier_refusal(adapter_name: str | None, table: str) -> str | None:
    """Why the adapter's quoted-identifier grammar refuses a spelling, or None.

    See docs/adapter-protocol.md.
    """
    return _call_hook(
        adapter_name,
        "quoted_identifier_refusal",
        (table,),
        None,
        None,
        _coerce_quoted_identifier_refusal,
    )


def adapter_scan_source_lines(
    adapter_name: str | None, described: Mapping[str, Any]
) -> list[tuple[str, str]]:
    """Scan-source summary lines from ``describe()``: ``(text, style)``; default []."""
    # The caller owns a raise as an instantiation error with the
    # original message; wrapping would only rename it there.
    return _call_hook(
        adapter_name,
        "scan_source_lines",
        (described,),
        [],
        [],
        _coerce_source_lines,
        error_type=None,
    )


def _coerce_option_specs(adapter_name: str | None, value: Any) -> tuple[OptionSpec, ...]:
    """Declared option specs: a non-tuple or malformed spec is a contract error."""
    if not isinstance(value, tuple):
        raise _contract_error(
            adapter_name, "option_specs", f"returned {type(value).__name__}, expected tuple"
        )
    try:
        validate_option_specs(value)
    except AdapterOptionsError as exc:
        raise AdapterContractError(
            f"Adapter {adapter_name!r}: hook 'option_specs' {exc}",
        ) from exc
    return value


def adapter_option_specs(adapter_name: str | None) -> tuple[OptionSpec, ...]:
    """Declared option specs; ``()`` for an adapter without the hook."""
    return _attr_hook(adapter_name, "option_specs", (), _coerce_option_specs)


def _coerce_connection_profile(adapter_name: str | None, result: Any) -> ConnectionProfile:
    """Profile reader result: anything but a ``ConnectionProfile`` is a contract error."""
    checked = _checked(
        adapter_name,
        "read_connection_profile",
        result,
        lambda v: isinstance(v, ConnectionProfile),
        "ConnectionProfile",
    )
    assert isinstance(checked, ConnectionProfile)
    return checked


def adapter_read_connection_profile(
    adapter_name: str | None, profile_name: str
) -> ConnectionProfile | None:
    """The named connection profile, or None when the adapter has no reader."""
    # A foreign raise wraps into AdapterError, like a typed
    # profile failure: offline callers exit 2 on it.
    return _call_hook(
        adapter_name,
        "read_connection_profile",
        (profile_name,),
        None,
        None,
        _coerce_connection_profile,
        error_type=AdapterError,
    )


def adapter_describe_connection(instance: Any) -> ConnectionReport | None:
    """The adapter's connection report, or None when it has no hook or declines.

    None means "no connection line", with no warning. A malformed
    result (anything but a report or None) is a contract error:
    display only, so the caller prints one warning and no line.
    """
    hook = _probed_callable(instance, "describe_connection")
    if hook is None:
        return None
    result = _invoke_hook(
        type(instance).__name__, "describe_connection", hook, (), {}, AdapterContractError
    )
    if result is None:
        return None
    if not isinstance(result, ConnectionReport):
        raise _contract_error(
            type(instance).__name__,
            "describe_connection",
            f"returned {type(result).__name__}, expected ConnectionReport",
        )
    return result


# Probed names: optional adapter/provider members core and the CLI read
# with getattr. Each accessor below is the one place that probe lives.
# Value accessors fall back to the documented default on a provider
# error; lifecycle hooks and tag/artifact reads propagate them.


def _probed_callable(instance: Any, name: str) -> Callable[..., Any] | None:
    """Callable attribute ``name`` on ``instance``, or None when absent."""
    attr = _invoke_hook(
        _adapter_label(instance, None),
        name,
        lambda: getattr(instance, name, None),
        (),
        {},
        AdapterError,
    )
    return attr if callable(attr) else None


def adapter_driver_available(cls: type) -> bool | None:
    """Driver presence for an adapter class: True/False, None when unprobed.

    Args:
        cls: Adapter class to probe.

    Returns:
        None when the class declares no probe; False when the probe
        raises (the driver reads as missing); the probe's result otherwise.
    """
    try:
        hook = _probed_callable(cls, "driver_available")
        if hook is None:
            return None
        return bool(call_hook(cls, "driver_available", error_type=None))
    except Exception:
        return False


def adapter_driver_extra(cls: type) -> str | None:
    """Install extra naming the driver package, or None when undeclared.

    Args:
        cls: Adapter class to probe.

    Returns:
        The non-empty string, else None.
    """
    extra = _invoke_hook(
        cls.__name__,
        "driver_extra",
        lambda: getattr(cls, "driver_extra", None),
        (),
        {},
        AdapterError,
    )
    return extra if isinstance(extra, str) and extra else None


def adapter_artifact_warnings(provider: Any, table: str | None) -> dict[str, str] | None:
    """Artifact-derived warnings for a table, or None when absent.

    Args:
        provider: Adapter to probe.
        table: Table the warnings cover.

    Returns:
        The provider's warnings, or None when the hook is absent.

    Raises:
        AdapterContractError: The hook returns anything but a ``dict[str, str]``.
            Its ``(table)`` signature is checked at registration (``HOOK_SPECS``).
        Exception: Propagates errors raised inside the hook.
    """
    hook = _probed_callable(provider, "get_artifact_warnings")
    if hook is None:
        return None
    # The caller records a raise as a warning with the original
    # message; wrapping would rename that recorded warning.
    warnings = _invoke_hook(
        type(provider).__name__, "get_artifact_warnings", hook, (table,), {}, None
    )
    return cast(
        "dict[str, str]",
        _checked(
            type(provider).__name__,
            "get_artifact_warnings",
            warnings,
            lambda v: (
                isinstance(v, dict)
                and all(isinstance(k, str) and isinstance(m, str) for k, m in v.items())
            ),
            "dict[str, str]",
        ),
    )


def adapter_run_record_data(instance: Any, table: str) -> dict[str, JSONScalar]:
    """The non-secret adapter facts to record for a table, or {}.

    The hook answers with the facts the adapter needs back when it
    reads the record offline (a manifest path, for example). Core
    stores them unchanged and never reads their keys. An absent
    hook, or a hook answering None, records nothing.

    Args:
        instance: Adapter to probe.
        table: The record's table, so facts may differ per table.

    Returns:
        A copy of the hook's mapping, or {} when it records none.

    Raises:
        AdapterContractError: The answer is not a mapping of str
            to a JSON scalar, an entry names or carries a secret,
            a string is a URL or connection string carrying
            credentials, an integer is outside the signed 64-bit
            range, a value is nested or a non-finite float, or a
            size cap is exceeded (8 entries, 64-character keys,
            4096-character string values). The error names no key
            or value, so a refused secret never prints. A foreign
            error raised inside the hook wraps the same way; typed
            errors pass through unchanged.
    """
    hook = _probed_callable(instance, "run_record_data")
    if hook is None:
        return {}
    result = _invoke_hook(
        type(instance).__name__, "run_record_data", hook, (table,), {}, AdapterContractError
    )
    if result is None:
        return {}
    name = type(instance).__name__
    if not isinstance(result, Mapping):
        raise _contract_error(
            name,
            "run_record_data",
            f"returned {type(result).__name__}, expected a mapping of str to a JSON scalar or None",
        )
    try:
        return checked_adapter_data(result)
    except ValueError as exc:
        raise _contract_error(name, "run_record_data", f"returned {exc}") from None


def adapter_set_scan_context(instance: Any, context: ScanContext) -> None:
    """Hand the resolved scan facts to an adapter, when it takes them.

    Args:
        instance: Adapter to probe.
        context: Resolved scan facts for the scan.

    Raises:
        Exception: Propagates hook errors; the caller refuses the scan.
    """
    hook = _probed_callable(instance, "set_scan_context")
    if hook is None:
        return
    call_hook(instance, "set_scan_context", context, error_type=None)


def adapter_has_canonical_table(instance: Any) -> bool:
    """True when the adapter defines a ``canonical_table`` hook.

    Args:
        instance: Adapter to probe.

    Returns:
        False when the hook is absent or non-callable.
    """
    return _probed_callable(instance, "canonical_table") is not None


def adapter_canonical_table(instance: Any, table: str) -> str | None:
    """Canonical stored-name form of ``table``, or None.

    Args:
        instance: Adapter to probe.
        table: Table to canonicalize.

    Returns:
        The hook's result; None when the hook is absent or returns None.
        Callers must not fall back to the helper on None: None reads as
        fail-closed. Use `adapter_has_canonical_table` to tell an absent
        hook (helper fallback) from a None result (fail closed).

    Raises:
        AdapterContractError: The hook returned neither a
            non-empty string nor None, or the hook raised. An
            empty or blank answer would record runs under
            ``''`` and let dedupe merge two tables into one.
    """
    hook = _probed_callable(instance, "canonical_table")
    if hook is None:
        return None
    result = _identity_hook_result(type(instance).__name__, "canonical_table", lambda: hook(table))
    if result is None:
        return None
    if isinstance(result, str) and result.strip() != "":
        return result
    raise _contract_error(
        type(instance).__name__,
        "canonical_table",
        f"returned {result!r}, expected a non-empty str or None",
    )


def adapter_table_aliases(instance: Any, table: str) -> list[str]:
    """Alternate spellings of a canonical table, or [].

    Probed instance hook: adapters without it have no alternate
    spellings. Callers checking stored decisions must look under
    each spelling, so a decision recorded under an alias is never
    silently ignored.

    Args:
        instance: Adapter to probe.
        table: Canonical table to find aliases for.

    Returns:
        Alternate spellings, without the canonical table itself.

    Raises:
        AdapterContractError: The hook returned anything but a
            list of strings, or the hook raised.
    """
    hook = _probed_callable(instance, "table_aliases")
    if hook is None:
        return []
    result = _identity_hook_result(type(instance).__name__, "table_aliases", lambda: hook(table))
    return _coerce_aliases(type(instance).__name__, "table_aliases", result)


def adapter_table_aliases_offline(
    adapter_name: str | None,
    table: str,
    options: Mapping[str, str | None] | None = None,
) -> list[str]:
    """Alternate spellings of a canonical table, from the manifest in options, or [].

    Class hook: adapters without it have no alternate
    spellings. A hook that needs a manifest raises when
    none is given, so the caller refuses instead of
    assuming there are no old spellings.

    Args:
        adapter_name: Adapter name, or None.
        table: Canonical table to find aliases for.
        options: Adapter options, or None.

    Returns:
        Alternate spellings, without the canonical table itself.

    Raises:
        AdapterContractError: The hook returned anything but a list of strings.
    """
    return _call_hook(
        adapter_name,
        "table_aliases_offline",
        (table, options),
        [],
        [],
        lambda name, result: _coerce_aliases(name, "table_aliases_offline", result),
    )


def _coerce_relation_absent(adapter_name: str | None, result: Any) -> bool:
    """Relation absent flag: a non-bool answer is a contract error."""
    return cast(
        bool, _checked(adapter_name, "relation_absent", result, lambda v: type(v) is bool, "bool")
    )


def _coerce_offline_source_note(adapter_name: str | None, result: Any) -> str | None:
    """Offline source note: anything but a string or None is a contract error."""
    return cast(
        "str | None",
        _checked(
            adapter_name,
            "offline_source_note",
            result,
            lambda v: v is None or isinstance(v, str),
            "str or None",
        ),
    )


def adapter_offline_source_note(
    adapter_name: str | None, options: Mapping[str, str | None] | None = None
) -> str | None:
    """Note naming the offline source an adapter used, or None.

    Class hook: ``offline_source_note(options)``. An adapter
    whose offline hooks fall back to a default source (the dbt
    ``target/manifest.json``) names it, so a refusal caused by
    that source says which source was used. Callers consult it
    only on a refusal path.

    Args:
        adapter_name: Adapter name, or None.
        options: Offline hook options the refusal used.

    Returns:
        The note, or None when the hook is absent or no default
        source was used.

    Raises:
        AdapterContractError: The hook returned neither a
            string nor None, or the hook raised.
    """
    return _call_hook(
        adapter_name,
        "offline_source_note",
        (options,),
        None,
        None,
        _coerce_offline_source_note,
    )


def _coerce_source_generated_at(adapter_name: str | None, result: Any) -> str | None:
    """Source generation time: anything but a string or None is a contract error."""
    return cast(
        "str | None",
        _checked(
            adapter_name,
            "source_generated_at",
            result,
            lambda v: v is None or isinstance(v, str),
            "str or None",
        ),
    )


def adapter_source_generated_at(
    adapter_name: str | None, options: Mapping[str, str | None] | None = None
) -> str | None:
    """Generation time of the adapter source the options resolve to, or None.

    Class hook: ``source_generated_at(options)``. An adapter
    whose offline hooks read a generated source (the dbt
    manifest) reports when it was generated, so a stale table
    the store recorded later can be told from one the source
    already knew about.

    Args:
        adapter_name: Adapter name, or None.
        options: Offline hook options the read used.

    Returns:
        The generation time, or None when the hook is absent or
        the time is unknown.

    Raises:
        AdapterContractError: The hook returned neither a
            string nor None, or the hook raised.
    """
    return _call_hook(
        adapter_name,
        "source_generated_at",
        (options,),
        None,
        None,
        _coerce_source_generated_at,
    )


def adapter_relation_absent(adapter_name: str | None, record: Any) -> bool:
    """True when the run's table has no warehouse relation by design.

    Class hook: ``relation_absent(record)``. An adapter whose
    tables can legitimately have no relation (an ephemeral dbt
    model) reports the lookup as answered, so a run may open a
    new generation instead of skipping on an unanswered lookup.

    Args:
        adapter_name: Adapter name, or None.
        record: Stored run record to judge.

    Returns:
        False when the hook is absent.

    Raises:
        AdapterContractError: The hook returned a non-bool, or
            the hook raised.
    """
    return _call_hook(
        adapter_name,
        "relation_absent",
        (record,),
        False,
        False,
        _coerce_relation_absent,
    )


def adapter_stale_table_replacement(
    adapter_name: str | None,
    table: str,
    options: Mapping[str, str | None] | None = None,
) -> tuple[bool, str | None, tuple[str, ...]]:
    """(is_stale, replacement, candidates) for a table spelling.

    Class hook: ``stale_table_replacement(table, options)``. A
    spelling is stale when it names a table the current manifest
    (or catalog) no longer contains — renamed or deleted, whatever
    its project. The replacement is the current canonical
    spelling for the same table, when the adapter can identify
    exactly one; None when there is none or several, with the
    candidates listed so the caller can ask for an explicit
    mapping instead of guessing. A hook that needs a manifest
    raises when none is given. Adapters without the hook never
    report stale.

    Args:
        adapter_name: Adapter name, or None.
        table: Table spelling to check.
        options: Adapter options, or None.

    Returns:
        (is_stale, replacement or None, candidate canonical spellings).
    """
    empty: tuple[bool, str | None, tuple[str, ...]] = (False, None, ())
    result = _call_hook(
        adapter_name,
        "stale_table_replacement",
        (table, options),
        empty,
        empty,
        _coerce_stale_table_replacement,
    )
    if isinstance(result, tuple) and len(result) == 3:
        return (
            bool(result[0]),
            result[1] if isinstance(result[1], str) else None,
            tuple(c for c in result[2] if isinstance(c, str)),
        )
    return (False, None, ())


def _coerce_stale_match_name(adapter_name: str | None, result: Any) -> str:
    """Stale match name: a non-string answer is a contract error."""
    return cast(
        str, _checked(adapter_name, "stale_match_name", result, lambda v: isinstance(v, str), "str")
    )


def adapter_stale_match_name(adapter_name: str | None, table: str) -> str | None:
    """Name stale relevance compares by, or None when the hook is absent.

    Class hook: ``stale_match_name(table)``. Adapters whose table
    spellings carry more than a name (a versioned dbt model ID)
    name the part relevance should compare; callers fall back to
    the last dotted part when this returns None.

    Args:
        adapter_name: Adapter name, or None.
        table: Table spelling to name.

    Returns:
        The match name, or None when the hook is absent.

    Raises:
        AdapterContractError: The hook returned a non-string, or
            the hook raised.
    """
    return _call_hook(
        adapter_name,
        "stale_match_name",
        (table,),
        None,
        None,
        _coerce_stale_match_name,
    )


def adapter_scan_stale_table_replacement(
    instance: Any,
    table: str,
) -> tuple[bool, str | None, tuple[str, ...]] | None:
    """Stale replacement from the adapter's loaded state, or None.

    Probed instance hook: ``scan_stale_table_replacement(table)``.
    The answer comes from state the adapter already loaded (for
    dbt, the manifest), so scan stale checks keep working when
    the run options name no manifest. Adapters without the hook
    return None and the caller uses the class-level hook.

    Args:
        instance: Adapter to probe.
        table: Table spelling to check.

    Returns:
        (is_stale, replacement or None, candidate canonical
        spellings), or None when the hook is absent.

    Raises:
        AdapterContractError: The hook returned a malformed
            answer, or the hook raised.
    """
    hook = _probed_callable(instance, "scan_stale_table_replacement")
    if hook is None:
        return None
    result = _identity_hook_result(
        type(instance).__name__, "scan_stale_table_replacement", lambda: hook(table)
    )
    return _coerce_stale_table_replacement(
        type(instance).__name__, result, "scan_stale_table_replacement"
    )


def adapter_usage_latency_note(instance: Any) -> str | None:
    """Usage-latency note of an adapter, or None when undeclared.

    Args:
        instance: Adapter to probe.

    Returns:
        The stripped note, else None.
    """
    value = getattr(instance, "usage_latency_note", None)
    return value.strip() if isinstance(value, str) and value.strip() else None


def adapter_has_close(instance: Any) -> bool:
    """True when the adapter defines a ``close`` method.

    Args:
        instance: Adapter to probe.

    Returns:
        False when the hook is absent or non-callable.
    """
    return _probed_callable(instance, "close") is not None


# Strongly held entries per close table. A process closing adapters
# without end keeps at most this many of each kind; weakly held
# entries expire with their instance and need no bound.
_CLOSE_RETENTION_LIMIT = 1024


# Adapters already closed, by identity: a dict keyed by id()
# holding a weakref with a removal callback, so a collected
# instance's entry vanishes and a new instance reusing the id is
# not mistaken for closed. Identity, not equality: two equal
# instances close separately, and an unhashable adapter tracks.
# An instance that rejects weak references (a __slots__ adapter
# without __weakref__) is held strongly instead, so its id stays
# unique, up to the retention bound: past it the least recently
# closed strong entry drops, and closing that instance again runs
# its close again.
_closed_adapters: dict[int, Any] = {}


# Adapters whose close raised, by identity: held strongly, so the
# at-exit backstop can retry them after the weakly held adapter is
# collected. A close that returns removes its instance here. Past
# the retention bound the oldest entry is retried once and dropped,
# with the drain warning when it still fails.
_failed_close_adapters: dict[int, Any] = {}


# Adapters already attempted by a drain, by identity: a drain
# attempts each instance once, so a later drain (another hook at
# shutdown) must not attempt it again. Strong entries share the
# retention bound, so the leak never moves here.
_drain_attempted: dict[int, Any] = {}


# Adapters registered with the exit backstop, by identity: weakly
# held, expiring with the adapter. An instance that rejects weak
# references (a __slots__ adapter without __weakref__) is held
# strongly instead, up to the retention bound: past it the oldest
# strong entry leaves the backstop unclosed, with a debug line. A
# close that returns removes its instance here, so a normally
# closed adapter is then no longer held by the backstop.
_pending_exit_close: dict[int, Any] = {}


# The one process-wide exit hook, registered lazily on the first
# registration, under a lock so concurrent builds register once.
_exit_backstop_lock = threading.Lock()
_exit_backstop_hook_registered = False


def _expiring_weakref(table: dict[int, Any], key: int, instance: Any) -> weakref.ReferenceType[Any]:
    """Weakref that drops ``key`` from ``table`` when collected."""

    def _drop(_ref: weakref.ReferenceType[Any]) -> None:
        table.pop(key, None)

    return weakref.ref(instance, _drop)


def _bound_strong_entries(table: dict[int, Any]) -> None:
    """Drop the oldest strongly held entries past the retention bound."""
    strong = [key for key, entry in table.items() if not isinstance(entry, weakref.ReferenceType)]
    for key in strong[: max(0, len(strong) - _CLOSE_RETENTION_LIMIT)]:
        del table[key]


def _track(table: dict[int, Any], instance: Any) -> None:
    """Record ``instance`` in ``table`` by identity."""
    key = id(instance)
    try:
        table[key] = _expiring_weakref(table, key, instance)
    except TypeError:
        # Not weak-referenceable: hold strongly, up to the bound.
        table[key] = instance
        _bound_strong_entries(table)


def _bound_pending_exits() -> None:
    """Drop the oldest strongly held pending entries past the retention bound.

    An evicted entry leaves the backstop: it is never closed
    early, and the exit hook never sees it. The caller holds the
    backstop lock.
    """
    # Snapshot first: iterating the live table allocates a tuple
    # per entry, which can trigger GC, and a weakref callback
    # popping the same table mid-iteration would raise. dict.copy()
    # is a single C-level copy a callback cannot interrupt.
    strong = [
        key
        for key, entry in _pending_exit_close.copy().items()
        if not isinstance(entry, weakref.ReferenceType)
    ]
    for key in strong[: max(0, len(strong) - _CLOSE_RETENTION_LIMIT)]:
        _pending_exit_close.pop(key, None)
        logger.debug(
            "Exit backstop full: dropped a pending adapter past the retention bound; "
            "it is not closed early."
        )


def register_exit_close(instance: Any) -> None:
    """Register ``instance`` with the process-wide exit backstop.

    The backstop holds the adapter weakly, so registration cannot
    keep it alive; an adapter that rejects weak references (a
    ``__slots__`` adapter without ``__weakref__``) is held
    strongly up to the retention bound, past which the oldest
    strong entry leaves the backstop unclosed. One atexit hook
    per process drains every pending adapter once at exit; a
    close that returns removes its instance here. Internal: not
    part of the stable adapter exports.
    """
    global _exit_backstop_hook_registered
    key = id(instance)
    # One locked block: the assignment, the strong-entry bound,
    # and the lazy hook registration. Hosts may build adapters
    # on several threads.
    with _exit_backstop_lock:
        try:
            _pending_exit_close[key] = _expiring_weakref(_pending_exit_close, key, instance)
        except TypeError:
            # Not weak-referenceable: hold strongly, up to the bound.
            _pending_exit_close[key] = instance
            _bound_pending_exits()
        if not _exit_backstop_hook_registered:
            atexit.register(_drain_exit_backstop)
            _exit_backstop_hook_registered = True


def _is_tracked(table: dict[int, Any], instance: Any) -> bool:
    """True when ``table`` holds ``instance``, weakly or strongly."""
    key = id(instance)
    entry = table.get(key)
    if entry is None:
        return False
    if entry is instance:
        # A strong entry in use is the newest, so an active adapter
        # stays tracked while idle entries drop past the bound.
        table[key] = table.pop(key)
        return True
    if isinstance(entry, weakref.ReferenceType) and entry() is instance:
        return True
    # Stale entry: the referent was collected; drop it.
    table.pop(key, None)
    return False


def _close_adapter(instance: Any, *, record_failure: bool) -> None:
    """Close one untracked adapter; a raise records only when asked."""
    if _probed_callable(instance, "close") is None:
        return
    if _is_tracked(_closed_adapters, instance):
        return
    try:
        call_hook(instance, "close", error_type=None)
    except BaseException:
        if record_failure:
            _record_failed_close(instance)
        raise
    _failed_close_adapters.pop(id(instance), None)
    _pending_exit_close.pop(id(instance), None)
    _track(_closed_adapters, instance)


def _attempt_drain_close(candidate: Any) -> None:
    """Attempt one drain candidate once, warning when its close fails."""
    if _is_tracked(_drain_attempted, candidate):
        # Already attempted by an earlier drain; drop without retrying.
        _failed_close_adapters.pop(id(candidate), None)
        return
    _track(_drain_attempted, candidate)
    try:
        _close_adapter(candidate, record_failure=False)
    except Exception as exc:
        logger.warning("Failed to close adapter connection: %s", exc)
    _failed_close_adapters.pop(id(candidate), None)


def _record_failed_close(instance: Any) -> None:
    """Record a failed close, retrying the oldest once past the bound."""
    key = id(instance)
    _failed_close_adapters.pop(key, None)
    _failed_close_adapters[key] = instance
    while len(_failed_close_adapters) > _CLOSE_RETENTION_LIMIT:
        oldest = next(iter(_failed_close_adapters.values()))
        del _failed_close_adapters[id(oldest)]
        _attempt_drain_close(oldest)


def adapter_close(instance: Any) -> None:
    """Close an adapter's connection, once per tracked instance.

    A second call on the same instance is a no-op while it stays
    tracked. Weakly held entries expire with their instance; an
    adapter that cannot be weak-referenced is held strongly up to
    a bound, past which the least recently closed entry drops and
    its close can run again, so such a close must be idempotent. Only a
    close that returns counts: an interrupted or failing close
    stays open and is recorded for the exit backstop to retry, up
    to the same bound, past which the oldest failed close is
    retried once and dropped with a warning when it still fails.

    Args:
        instance: Adapter to probe.

    Raises:
        Exception: Propagates close errors; the caller logs them.
    """
    _close_adapter(instance, record_failure=True)


def _live_pending_exit_closes() -> list[Any]:
    """Live pending adapters, oldest first, consuming the pending table."""
    # Copy and clear under the lock, then resolve weakrefs outside
    # it: resolving allocates and can trigger GC callbacks.
    with _exit_backstop_lock:
        snapshot = _pending_exit_close.copy()
        _pending_exit_close.clear()
    instances: list[Any] = []
    for _key, entry in snapshot.items():
        if isinstance(entry, weakref.ReferenceType):
            referent = entry()
            if referent is None:
                continue
        else:
            referent = entry
        instances.append(referent)
    return instances


def _drain_close_candidates(instances: list[Any]) -> None:
    """Attempt the failed closes plus ``instances`` once each, deduplicated by identity.

    One interrupting close never stops the others: a BaseException
    from a candidate is remembered and the drain carries on; the
    first one re-raises after the loop. A plain close failure keeps
    today's warning inside ``_attempt_drain_close`` and never
    reaches the handler — only non-``Exception`` interrupts
    (KeyboardInterrupt, SystemExit) do.
    """
    pending = list(_failed_close_adapters.values())
    _failed_close_adapters.clear()
    for instance in instances:
        if not any(candidate is instance for candidate in pending):
            pending.append(instance)
    first_error: BaseException | None = None
    for candidate in pending:
        try:
            _attempt_drain_close(candidate)
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _drain_exit_backstop() -> None:
    """Process exit backstop: close every pending adapter and failed close once."""
    _drain_close_candidates(_live_pending_exit_closes())


def drain_failed_closes(instance: Any | None = None) -> None:
    """Retry failed closes once, and close a pending instance.

    A close that raised is retried here, so it is not lost when the
    adapter is collected, and a close never attempted runs here.
    Each candidate is attempted once while its attempt stays
    tracked; a retry that fails logs the one-line close warning
    and is dropped, and the attempt is recorded up to the
    retention bound, so a later drain does not re-attempt it. An
    interrupting close (KeyboardInterrupt, SystemExit) never stops
    the others: the first one re-raises after every candidate is
    attempted.

    Args:
        instance: Pending adapter to close, or None.
    """
    _drain_close_candidates([] if instance is None else [instance])

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The only reader of retyped adapter values.

Typed values become today's internal encodings here, so guards,
verdicts, stored data and evidence keep their shapes. A raw value
is a contract error at its site, handled like a malformed typed
value there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import date
from typing import Any, ClassVar

from dataprune.adapters._accessors import _checked, call_hook
from dataprune.adapters._contract import (
    AdapterContractError,
    LineageUnavailableError,
    LineageUndeterminableError,
    source_text_error,
    typed_value_error,
)
from dataprune.adapters.protocols import (
    ColumnAge,
    ColumnReport,
    Failed,
    Known,
    ProvenAge,
    RecencyCheckpoint,
    Unknown,
)
from dataprune.core.models import ColumnMetadata, DataSourceFailure, failure_cause

_TYPED = (Known, Unknown, Failed)


class AdapterValueError(RuntimeError):
    """A typed adapter value arrived through today's failure channel."""


def _check_envelope(
    value: Any,
    adapter_name: str,
    method: str,
    name: str,
    error_type: type[Exception] = AdapterValueError,
) -> None:
    if isinstance(value, (Unknown, Failed)):
        error = source_text_error(adapter_name, method, name, value)
        if error is not None:
            raise error_type(error)


def _require_typed(
    value: Any,
    adapter_name: str,
    method: str,
    name: str,
    error_type: type[Exception] = AdapterContractError,
) -> Any:
    if not isinstance(value, _TYPED):
        raise error_type(typed_value_error(adapter_name, method, name, value, "a source value"))
    _check_envelope(value, adapter_name, method, name, error_type)
    return value


def schema_kind(value: Any) -> str | None:
    """Today's normalized column kind, or None when unknown."""
    if not isinstance(value, Known) or not isinstance(value.value, str):
        return None
    return value.value.strip().lower() or None


def schema_type(value: Any) -> str | None:
    """The reported schema type, verbatim, or None when unknown (blank included)."""
    if not isinstance(value, Known) or not isinstance(value.value, str):
        return None
    return value.value if value.value.strip() else None


def schema_type_failure(value: Any) -> str | None:
    """The error of a failed schema-type lookup, or None."""
    return value.error if isinstance(value, Failed) else None


def _known_date(
    value: Known[Any],
    adapter_name: str,
    method: str,
    name: str,
    error_type: type[Exception] = AdapterContractError,
) -> str:
    if type(value.value) is not date:
        raise error_type(typed_value_error(adapter_name, method, name, value.value, "date"))
    return value.value.isoformat()


def usage_rows(rows: Any, adapter_name: str) -> Any:
    """Internal rows for a usage answer; legacy rows pass through.

    The caller still runs today's usage validation on the result, so
    every existing bound and malformed-inner message survives.
    """
    if not isinstance(rows, list):
        return rows
    mapped: list[ColumnMetadata] = []
    for row in rows:
        if not isinstance(row, ColumnReport):
            raise AdapterContractError(
                typed_value_error(adapter_name, "get_column_usage", "row", row, "a source value")
            )
        count = _require_typed(row.query_count, adapter_name, "get_column_usage", "query_count")
        created = _require_typed(row.created_on, adapter_name, "get_column_usage", "created_on")
        data_type = _require_typed(row.data_type, adapter_name, "get_column_usage", "data_type")
        proven = _require_typed(row.proven_age, adapter_name, "get_column_usage", "proven_age")
        proven_days: Any = None
        proven_as_of: str | None = None
        if isinstance(proven, Known):
            if not isinstance(proven.value, ProvenAge):
                raise AdapterContractError(
                    typed_value_error(
                        adapter_name, "get_column_usage", "proven_age", proven.value, "ProvenAge"
                    )
                )
            if isinstance(proven.value.ge_days, bool) or not isinstance(proven.value.ge_days, int):
                raise AdapterContractError(
                    typed_value_error(
                        adapter_name,
                        "get_column_usage",
                        "proven_age.ge_days",
                        proven.value.ge_days,
                        "a non-bool int",
                    )
                )
            proven_days = proven.value.ge_days
            proven_as_of = _known_date(
                Known(proven.value.as_of), adapter_name, "get_column_usage", "proven_age.as_of"
            )
        mapped.append(
            ColumnMetadata(
                name=row.name,
                table=row.table,
                query_count=count.value if isinstance(count, Known) else None,
                created_date=(
                    _known_date(created, adapter_name, "get_column_usage", "created_on")
                    if isinstance(created, Known)
                    else ""
                ),
                data_type=data_type.value if isinstance(data_type, Known) else None,
                proven_age_ge_days=proven_days,
                proven_checkpoint_as_of=proven_as_of,
            )
        )
    return mapped


@dataclass
class _CheckpointResult:
    """Legacy-shaped checkpoint the pipeline and guard already read."""

    columns: set[str] = field(default_factory=set)
    checkpoint_as_of: str | None = None
    warning: str | None = None
    status: str | None = None
    max_as_of: str | None = None
    unproven_reasons: dict[str, str] = field(default_factory=dict)
    value_failures: list[DataSourceFailure] = field(default_factory=list)


def _checkpoint_date(
    value: Any, adapter_name: str, name: str, error_type: type[Exception]
) -> str | None:
    typed = _require_typed(value, adapter_name, "get_recency_checkpoint_columns", name, error_type)
    if not isinstance(typed, Known):
        return None
    return _known_date(typed, adapter_name, "get_recency_checkpoint_columns", name, error_type)


def checkpoint(result: Any, adapter_name: str, table: str = "") -> Any:
    """Internal checkpoint from a typed result."""
    method = "get_recency_checkpoint_columns"
    if not isinstance(result, RecencyCheckpoint):
        raise TypeError(
            typed_value_error(adapter_name, method, "checkpoint", result, "a source value")
        )
    # A malformed checkpoint date fails the table, as a non-string
    # legacy date does; every other malformed part is a recency
    # data-source failure through the pipeline's checkpoint handler.
    checkpoint_as_of = _checkpoint_date(
        result.checkpoint_as_of, adapter_name, "checkpoint_as_of", AdapterContractError
    )
    max_as_of = _checkpoint_date(result.max_as_of, adapter_name, "max_as_of", TypeError)
    columns = _require_typed(result.columns, adapter_name, method, "columns", TypeError)
    internal = _CheckpointResult(checkpoint_as_of=checkpoint_as_of, max_as_of=max_as_of)
    if isinstance(columns, Unknown):
        internal.status = "not applicable"
        return internal
    if isinstance(columns, Failed):
        internal.status = columns.code
        internal.warning = columns.error
        return internal
    if not isinstance(columns.value, Mapping):
        raise TypeError(
            typed_value_error(adapter_name, method, "columns", columns.value, "a mapping")
        )
    internal.status = "ok"
    for name, entry in columns.value.items():
        if not isinstance(name, str):
            raise TypeError(typed_value_error(adapter_name, method, "columns key", name, "str"))
        typed = _require_typed(entry, adapter_name, method, f"columns[{name!r}]", TypeError)
        text = (
            typed.reason
            if isinstance(typed, Unknown)
            else typed.error
            if isinstance(typed, Failed)
            else ""
        )
        if text.startswith("too recent: "):
            raise TypeError(
                typed_value_error(
                    adapter_name,
                    method,
                    f"columns[{name!r}]",
                    text,
                    "a reason that does not start with 'too recent: ' "
                    "(a column that is too recent is Known(ColumnAge(False, note)))",
                )
            )
        if isinstance(typed, Unknown):
            internal.unproven_reasons[name] = typed.reason
        elif isinstance(typed, Failed):
            internal.unproven_reasons[name] = typed.error
            internal.value_failures.append(
                DataSourceFailure(check="recency", table=table, columns=[name], cause=typed.error)
            )
        else:
            age = typed.value
            if not isinstance(age, ColumnAge):
                raise TypeError(
                    typed_value_error(adapter_name, method, f"columns[{name!r}]", age, "ColumnAge")
                )
            if type(age.old_enough) is not bool:
                raise TypeError(
                    typed_value_error(
                        adapter_name, method, "ColumnAge.old_enough", age.old_enough, "bool"
                    )
                )
            if age.note is not None and not isinstance(age.note, str):
                raise TypeError(
                    typed_value_error(
                        adapter_name, method, "ColumnAge.note", age.note, "str or None"
                    )
                )
            if age.old_enough:
                internal.columns.add(name)
            elif age.note is not None:
                internal.unproven_reasons[name] = "too recent: " + age.note
    return internal


def relation(value: Any, adapter_name: str = "adapter") -> Any:
    """Relation in today's encoding; Failed raises its text."""
    value = _require_typed(value, adapter_name, "get_relation_name", "relation", AdapterValueError)
    if isinstance(value, Known):
        return value.value
    if isinstance(value, Unknown):
        return None
    raise AdapterValueError(value.error)


def usage_as_of(value: Any, adapter_name: str = "adapter") -> Any:
    """Usage date in today's encoding; malformed typed dates read unknown."""
    if not isinstance(value, _TYPED):
        return None
    try:
        _check_envelope(value, adapter_name, "usage_as_of", "usage_as_of")
        if isinstance(value, Known):
            return _known_date(value, adapter_name, "usage_as_of", "usage_as_of", AdapterValueError)
    except AdapterValueError:
        return None
    return None


def fetch_schema_columns(provider: Any, table: str) -> Any:
    """The schema provider's column list, unvalidated."""
    return provider.get_all_columns(table)


def fetch_usage_rows(provider: Any, table: str, window_days: int) -> Any:
    """The usage provider's rows, unmapped."""
    return provider.get_column_usage(table, window_days)


def fetch_checkpoint(provider: Any, table: str, min_age: int, adapter_name: str) -> Any:
    """The recency checkpoint in today's internal shape."""
    return checkpoint(provider.get_recency_checkpoint_columns(table, min_age), adapter_name, table)


@dataclass(frozen=True)
class RelationAnswer:
    """One relation lookup: presence, today's value, and any failure."""

    present: bool
    value: Any = None
    failure: str | None = None
    exception: Exception | None = None


def relation_answer(provider: Any, table: str, adapter_name: str) -> RelationAnswer:
    """Pipeline relation lookup, preserving raise and malformed channels."""
    if not callable(getattr(provider, "get_relation_name", None)):
        return RelationAnswer(False)
    try:
        raw = call_hook(provider, "get_relation_name", table, error_type=None)
    except Exception as exc:
        return RelationAnswer(
            True, failure=f"relation unknown: {failure_cause(exc)}", exception=exc
        )
    try:
        return RelationAnswer(True, value=relation(raw, adapter_name))
    except AdapterValueError as exc:
        return RelationAnswer(True, failure=f"relation unknown: {exc}", exception=exc)


def probe_relation(adapter: Any, table: str, adapter_name: str = "adapter") -> str | None:
    """Current relation for a spelling check, or None when unknown."""
    relation_fn = getattr(adapter, "get_relation_name", None)
    if not callable(relation_fn):
        return None
    try:
        value = relation(relation_fn(table), adapter_name)
    except Exception:
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def fetch_usage_as_of(provider: Any, table: str, adapter_name: str) -> Any:
    """The usage date in today's encoding; a raise stays a raise."""
    return usage_as_of(call_hook(provider, "usage_as_of", table, error_type=None), adapter_name)


def _static_names(adapter: Any) -> dict[str, Any]:
    names: dict[str, Any] = {}
    for klass in reversed(type(adapter).__mro__):
        names.update(vars(klass))
    with suppress(TypeError):
        names.update(vars(adapter))
    return names


def _own_declared_capabilities(adapter: Any) -> tuple[bool, Any]:
    """Declaration as the pipeline reads it: instance, then own class only."""
    try:
        namespace = vars(adapter)
    except TypeError:
        namespace = {}
    if "declared_capabilities" in namespace:
        return True, namespace["declared_capabilities"]
    namespace = vars(type(adapter))
    if "declared_capabilities" in namespace:
        return True, namespace["declared_capabilities"]
    return False, None


def _delegate(name: str) -> Callable[[Any], Any]:
    return lambda self: getattr(self._adapter, name)


class _AdapterView:
    """A provider view defining only present retyped methods.

    Protocol presence is a static lookup, so the view's class carries
    a delegating property for each other public static member and a
    handler only for each present retyped method. Everything else
    delegates live, so attributes keep today's values and failures.
    """

    _retyped: ClassVar[dict[str, Callable[..., Any]]] = {}

    def __new__(cls, adapter: Any, adapter_name: str | None = None) -> Any:
        namespace: dict[str, Any] = {}
        static = _static_names(adapter)
        for name, raw in static.items():
            if name.startswith("_") or raw is None:
                continue
            if name in cls._retyped:
                namespace[name] = cls._retyped[name]
            elif name == "declared_capabilities":
                continue
            else:
                namespace[name] = property(_delegate(name))
        present, declared = _own_declared_capabilities(adapter)
        if present:
            # Read through vars(), never getattr: a subclass does not
            # inherit a parent declaration.
            namespace["declared_capabilities"] = declared
        view_type = type(cls.__name__, (cls,), namespace)
        return object.__new__(view_type)

    def __init__(self, adapter: Any, adapter_name: str | None = None) -> None:
        self._adapter = adapter
        self._adapter_name = adapter_name or type(adapter).__name__

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name == "declared_capabilities":
            raise AttributeError(name)
        return getattr(self._adapter, name)

    def _call(self, name: str, *args: Any) -> Any:
        return getattr(self._adapter, name)(*args)

    def _typed(self, name: str, value: Any) -> Any:
        field = {
            "get_downstream_consumers": "consumers",
            "get_non_blocking_consumers": "consumers",
            "is_on_cleanup_list": "membership",
            "get_cleanup_list_version": "version",
            "covers_table": "coverage",
            "is_keep_alive": "hold",
            "get_keep_alive_tags": "tags",
            "resolve_owner": "team",
            "resolve_owner_contact": "contact",
        }[name]
        return _require_typed(value, self._adapter_name, name, field, AdapterValueError)

    def _raise_text(self, value: Unknown | Failed) -> Any:
        raise AdapterValueError(value.reason if isinstance(value, Unknown) else value.error)


class LineageView(_AdapterView):
    """Lineage provider in today's shapes."""

    def _downstream(self, table: str, column: str) -> Any:
        value = self._typed(
            "get_downstream_consumers", self._call("get_downstream_consumers", table, column)
        )
        if isinstance(value, Unknown):
            raise LineageUndeterminableError(value.reason)
        if isinstance(value, Failed):
            raise LineageUnavailableError(value.error)
        return value.value if isinstance(value, Known) else value

    def _non_blocking(self, table: str, column: str) -> Any:
        value = self._typed(
            "get_non_blocking_consumers",
            self._call("get_non_blocking_consumers", table, column),
        )
        if isinstance(value, (Unknown, Failed)):
            return self._raise_text(value)
        return value.value if isinstance(value, Known) else value

    _retyped = {
        "get_downstream_consumers": _downstream,
        "get_non_blocking_consumers": _non_blocking,
    }


class OwnerView(_AdapterView):
    """Team provider in today's shape: unknown is None, failure raises."""

    def _resolve(self, table: str, column: str) -> Any:
        value = self._typed("resolve_owner", self._call("resolve_owner", table, column))
        if isinstance(value, Unknown):
            return None
        if isinstance(value, Failed):
            return self._raise_text(value)
        return value.value if isinstance(value, Known) else value

    def _warnings(self) -> dict[str, str]:
        return _checked(
            self._adapter_name,
            "get_owner_warnings",
            self._call("get_owner_warnings"),
            lambda v: (
                isinstance(v, dict)
                and all(isinstance(k, str) and isinstance(m, str) for k, m in v.items())
            ),
            "dict[str, str]",
        )

    _retyped = {"resolve_owner": _resolve, "get_owner_warnings": _warnings}


class OwnerContactView(_AdapterView):
    """Contact provider in today's shape: unknown and failure are None."""

    def _resolve(self, table: str, column: str) -> Any:
        raw = self._call("resolve_owner_contact", table, column)
        try:
            value = self._typed("resolve_owner_contact", raw)
        except AdapterValueError:
            return None
        if isinstance(value, (Unknown, Failed)):
            return None
        return value.value if isinstance(value, Known) else value

    _retyped = {"resolve_owner_contact": _resolve}


class KeepAliveView(_AdapterView):
    """Adapter keep-alive fallback in today's shapes."""

    def _is_keep_alive(self, table: str, column: str) -> Any:
        value = self._typed("is_keep_alive", self._call("is_keep_alive", table, column))
        if isinstance(value, (Unknown, Failed)):
            return self._raise_text(value)
        return value.value if isinstance(value, Known) else value

    def _tags(self, table: str, column: str) -> Any:
        value = self._typed("get_keep_alive_tags", self._call("get_keep_alive_tags", table, column))
        if isinstance(value, (Unknown, Failed)):
            return self._raise_text(value)
        return value.value if isinstance(value, Known) else value

    _retyped = {"is_keep_alive": _is_keep_alive, "get_keep_alive_tags": _tags}


class CleanupView(_AdapterView):
    """Cleanup-list provider in today's shapes."""

    def _membership(self, table: str, column: str) -> Any:
        value = self._typed("is_on_cleanup_list", self._call("is_on_cleanup_list", table, column))
        if isinstance(value, (Unknown, Failed)):
            return self._raise_text(value)
        return value.value if isinstance(value, Known) else value

    def _version(self, table: str, column: str) -> Any:
        value = self._typed(
            "get_cleanup_list_version",
            self._call("get_cleanup_list_version", table, column),
        )
        if isinstance(value, Unknown):
            return None
        if isinstance(value, Failed):
            return self._raise_text(value)
        return value.value if isinstance(value, Known) else value

    def _covers(self, table: str) -> Any:
        value = self._typed("covers_table", self._call("covers_table", table))
        if isinstance(value, (Unknown, Failed)):
            return self._raise_text(value)
        return value.value if isinstance(value, Known) else value

    _retyped = {
        "is_on_cleanup_list": _membership,
        "get_cleanup_list_version": _version,
        "covers_table": _covers,
    }


def downstream_consumers(provider: Any, table: str, column: str, adapter_name: str) -> Any:
    """Downstream consumers through the lineage view."""
    view = provider if isinstance(provider, LineageView) else LineageView(provider, adapter_name)
    return view.get_downstream_consumers(table, column)


def owner_team(provider: Any, table: str, column: str, adapter_name: str) -> Any:
    """Team through the team view."""
    view = provider if isinstance(provider, OwnerView) else OwnerView(provider, adapter_name)
    return view.resolve_owner(table, column)


def owner_contact_resolver(adapter: Any, table: str, adapter_name: str) -> Callable[[str], Any]:
    """Column-to-contact resolver through one contact view."""
    view = OwnerContactView(adapter, adapter_name)
    return lambda column: view.resolve_owner_contact(table, column)

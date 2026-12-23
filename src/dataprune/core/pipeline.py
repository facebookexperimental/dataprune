# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Core 5-stage pipeline: discover → validate → evidence → notify → record."""

from __future__ import annotations

import logging

# Protocol only — the concrete stores are chosen by the caller (see cli/app.py).
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, NamedTuple

from dataprune.adapters._accessors import call_hook
from dataprune.adapters._contract import (
    AdapterContractError,
    check_coverage_pair,
    provides_protocol,
    validate_columns_result,
    validate_usage_result,
)
from dataprune.adapters.protocols import (
    AdapterError,
    CleanupListProvider,
    LineageProvider,
    OwnerProvider,
    OwnerWarningsProvider,
    RecencyCheckpointProvider,
    SchemaProvider,
    UsageAsOfProvider,
    UsageProvider,
)
from dataprune.core import adapter_values
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.expiry import date_only_expiry_instant, parse_expiry_value
from dataprune.core.guards import (
    CircuitBreakerGuard,
    CleanupListGuard,
    ColumnKindGuard,
    CriticalGuard,
    KeepAliveGuard,
    LineageGuard,
    PIIGuard,
    RecencyGuard,
    UsageGuard,
    scheduled_source_key,
)
from dataprune.core.guards.base import (
    GuardContext,
    GuardResult,
    coerce_string_list,
    is_checkpoint_ok,
)
from dataprune.core.models import (
    ColumnMetadata,
    DataSourceFailure,
    EvidenceCard,
    FunnelStage,
    JSONScalar,
    KeptOnRequestColumn,
    PipelineResult,
    failure_cause,
    short_repr,
)
from dataprune.core.recommendations import (
    RecommendationGetter,
    RecommendationState,
    live_rejection_reason,
    operative_live_rejection,
)
from dataprune.core.runs import (
    RunRecord,
    RunRecorder,
    attach_crash_record_failure,
    encodable_error_text,
    new_run_id,
)
from dataprune.core.text import summarize_causes
from dataprune.storage.contracts import StorageError
from dataprune.storage.keep_alive.contract import KeepAliveReader

logger = logging.getLogger(__name__)


def keep_alive_kept_on_request_from_guard_result(result: GuardResult) -> list[KeptOnRequestColumn]:
    """Columns the keep-alive guard held, with each latest tag expiry.

    A dateless hold never lapses, so any tag without an expiry (or with
    an unparsable one, treated as permanent) reports no expiry,
    whatever dated holds sit next to it. Shared by the pipeline,
    which records them as the scan's kept-on-request columns.
    """
    kept_names = {c.name for c in result.failed}
    tags_map = result.metadata.get("valid_tags_map") or {}
    kept_on_request: list[KeptOnRequestColumn] = []
    for name in sorted(kept_names):
        latest: str | None = None
        latest_key: datetime | None = None
        permanent = False
        for tag in tags_map.get(name, []):
            if not isinstance(tag, dict):
                continue
            raw = tag.get("expires_at")
            if raw is None:
                permanent = True
                continue
            parsed = parse_expiry_value(raw)
            if parsed is None:
                permanent = True
                continue
            key = parsed
            if not isinstance(key, datetime):
                # Date-only expiries rank by the instant they lapse
                # (D+1 12:00 UTC), like expiry_sort_key.
                key = date_only_expiry_instant(key)
            if latest_key is None or key > latest_key:
                latest_key = key
                latest = str(raw)
        kept_on_request.append(
            KeptOnRequestColumn(
                name=name, source="keep-alive", expires_at=None if permanent else latest
            )
        )
    return kept_on_request


def _declared_attr(provider: Any, name: str) -> Any:
    """Explicitly assigned attribute, instance or class __dict__; None when absent.

    Reads only explicitly assigned attributes, never via getattr: test
    doubles auto-create any attribute on access, and that artifact must
    not read as a declaration. Own class only: a subclass does not
    inherit a declaration from its parent class.
    """
    try:
        namespace = vars(provider)
    except TypeError:
        namespace = None
    if namespace is not None and name in namespace:
        return namespace[name]
    cls_namespace = vars(type(provider))
    if name in cls_namespace:
        return cls_namespace[name]
    return None


def validate_usage_window(config: DataPruneConfig, usage_provider: Any) -> None:
    """Refuse a usage window the adapter does not support.

    An adapter may declare `supported_usage_windows` (a class
    attribute, inherited through the MRO); absent means core's
    old {1, 7, 30}. A malformed declaration refuses too,
    fail-closed. The refusal message matches the previous config
    error for the {1, 7, 30} declaration.

    Args:
        config: Scan config carrying the usage window.
        usage_provider: Usage provider whose declaration is checked.

    Raises:
        AdapterContractError: The window is outside the declared
            set, or the declaration is malformed.
    """
    window = config.usage_guard.window_days
    declared = _declared_attr_inherited(usage_provider, "supported_usage_windows")
    if declared is None:
        declared = {1, 7, 30}
    if not isinstance(declared, (set, frozenset, list, tuple)) or not all(
        isinstance(d, int) and not isinstance(d, bool) for d in declared
    ):
        raise AdapterContractError(
            f"supported_usage_windows must be a set of ints, got {declared!r}"
        )
    if window not in declared:
        days = "/".join(f"{d}d" for d in sorted(declared))
        raise AdapterContractError(
            f"window_days must be one of {sorted(declared)} (adapter supports {days}); got {window}"
        )


def _declared_attr_inherited(provider: Any, name: str) -> Any:
    """Explicitly assigned attribute, instance or MRO __dict__; None when absent.

    Like `_declared_attr`, but walks the MRO so a subclass inherits a
    declaration from its parent class. Only `supported_usage_windows`
    reads this way; `declared_capabilities` stays own-class only.
    """
    try:
        namespace = vars(provider)
    except TypeError:
        namespace = None
    if namespace is not None and name in namespace:
        return namespace[name]
    for cls in type(provider).__mro__:
        cls_namespace = vars(cls)
        if name in cls_namespace:
            return cls_namespace[name]
    return None


def _declared_capabilities_of(provider: Any) -> Any:
    """Adapter-declared capability narrowing, or None when undeclared.

    An explicitly assigned non-dict still fails closed in the caller.
    """
    return _declared_attr(provider, "declared_capabilities")


def _owner_failure_cause(exc: BaseException) -> str:
    """Cause text for a failed owner call, capped at 200 characters."""
    cause = str(exc) or type(exc).__name__
    if len(cause) > 200:
        cause = cause[:200] + "…"
    return cause


@dataclass
class _FailedRecencyCheckpoint:
    """Checkpoint result for a failed checkpoint fetch: no proof, failure named.

    Not frozen: a frozen dataclass's read-only attributes do not satisfy
    the read-write members of the legacy checkpoint protocol.
    """

    columns: set[str] = field(default_factory=set)
    checkpoint_as_of: str | None = None
    warning: str | None = None
    status: str = "max_query_failed"
    max_as_of: str | None = None
    unproven_reasons: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Discovery:
    """Everything `discover()` learned about one table.

    The pipeline carries no per-table state: `validate()` and `run()`
    read discovery facts from here, never from the pipeline instance.

    Args:
        table: The table as requested.
        all_columns: Schema column names, in provider order.
        columns: One metadata record per schema column.
        relation_name: Warehouse relation, if the adapter resolved one.
        adapter_name: Adapter label, for warnings.
        usage_as_of: Newest usage partition, if the provider reported one.
        recency_checkpoint: Checkpoint result, if the provider ran one.
        checkpoint_max_as_of: Newest ds the checkpoint saw.
        unknown_usage_count: Schema columns absent from usage data.
        unknown_usage_columns: Sample of the unknown-usage columns.
        data_source_failures: Discover-time data-source failures.
    """

    table: str
    all_columns: tuple[str, ...]
    columns: tuple[ColumnMetadata, ...]
    relation_name: str | None = None
    adapter_name: str | None = None
    usage_as_of: str | None = None
    recency_checkpoint: Any = None
    checkpoint_max_as_of: str | None = None
    unknown_usage_count: int = 0
    unknown_usage_columns: tuple[str, ...] = ()
    data_source_failures: tuple[DataSourceFailure, ...] = ()


@dataclass(frozen=True)
class Validation:
    """Everything `validate()` decided about one table.

    Args:
        funnel: Funnel stages, in order.
        prunable: Columns that passed every guard.
        kept: Columns withheld by a guard, routing, hold, or breaker.
        needs_review: Columns routed to human review.
        already_scheduled: Columns already on the cleanup list.
        already_scheduled_sources: Scheduling source per scheduled column.
        guard_results: Guard result per guard name.
        guard_metadata: Guard metadata per guard name.
        downstream_map: Downstream consumers per column.
        owner_team_map: Owner team per column.
        halted: Whether the circuit breaker halted the run.
        halt_reason: Why the breaker halted, if it did.
        warnings: Warning text per warning key.
        kept_on_request: Columns held by keep-alive or rejection.
        data_source_failures: Data-source failures for this table.
    """

    funnel: tuple[FunnelStage, ...]
    prunable: tuple[ColumnMetadata, ...]
    kept: tuple[ColumnMetadata, ...]
    needs_review: tuple[ColumnMetadata, ...]
    already_scheduled: tuple[ColumnMetadata, ...]
    already_scheduled_sources: Mapping[str, str]
    guard_results: Mapping[str, GuardResult]
    guard_metadata: Mapping[str, dict[str, Any]]
    downstream_map: Mapping[str, tuple[str, ...]]
    owner_team_map: Mapping[str, str | None]
    halted: bool
    halt_reason: str | None
    warnings: Mapping[str, str]
    kept_on_request: tuple[KeptOnRequestColumn, ...]
    data_source_failures: tuple[DataSourceFailure, ...]


class GuardContextResult(NamedTuple):
    """Guard context plus the hook failures returned beside it.

    The failures are not guard input, so they ride beside the context
    in named fields rather than a bare tuple: `validate()` takes them
    as parameters and merges them into the data-source failures.
    """

    context: GuardContext
    usage_review_failure: DataSourceFailure | None
    static_failure: DataSourceFailure | None


@dataclass
class _ValidationState:
    """Mutable working state threaded through the `validate()` steps."""

    discovery: Discovery
    context: GuardContext
    usage_review_failure: DataSourceFailure | None = None
    static_failure: DataSourceFailure | None = None
    decision_failure: DataSourceFailure | None = None
    candidates: list[ColumnMetadata] = field(default_factory=list)
    funnel: list[FunnelStage] = field(default_factory=list)
    current: list[ColumnMetadata] = field(default_factory=list)
    all_kept: list[ColumnMetadata] = field(default_factory=list)
    needs_review: list[ColumnMetadata] = field(default_factory=list)
    already_scheduled: list[ColumnMetadata] = field(default_factory=list)
    scheduled_sources: dict[str, str] = field(default_factory=dict)
    downstream_map: dict[str, list[str]] = field(default_factory=dict)
    owner_team_map: dict[str, str | None] = field(default_factory=dict)
    guard_results: dict[str, GuardResult] = field(default_factory=dict)
    guard_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    halted: bool = False
    halt_reason: str | None = None
    warnings: dict[str, str] = field(default_factory=dict)
    kept_on_request: list[KeptOnRequestColumn] = field(default_factory=list)
    decision_warning: str | None = None
    rejected_expiries: dict[str, str | None] = field(default_factory=dict)
    routed_to_review: bool = False
    breaker_prunable: int = 0
    breaker_tripped: bool = False
    breaker_withheld: list[str] = field(default_factory=list)
    data_source_failures: list[DataSourceFailure] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.candidates = list(self.discovery.columns)
        self.current = self.candidates
        self.funnel.append(
            FunnelStage(
                name="discovered",
                count=len(self.candidates),
                columns=[c.name for c in self.candidates],
            )
        )


@dataclass
class _Discovery:
    """Mutable working state threaded through the `discover()` steps."""

    schema_provider: Any
    usage_provider: Any
    config: DataPruneConfig
    table: str
    adapter_name: str
    min_age: int
    failures: list[DataSourceFailure] = field(default_factory=list)
    all_columns: list[str] = field(default_factory=list)
    relation_name: str | None = None
    kind_by_name: dict[str, str | None] = field(default_factory=dict)
    type_by_name: dict[str, str | None] = field(default_factory=dict)
    usage_by_name: dict[str, ColumnMetadata] = field(default_factory=dict)
    usage_as_of: str | None = None
    checkpoint_cols: set[str] = field(default_factory=set)
    checkpoint_as_of: str | None = None
    checkpoint_max_as_of: str | None = None
    recency_checkpoint: Any = None


def _schema_type_failures(table: str, schema_columns: Sequence[Any]) -> list[DataSourceFailure]:
    """Schema-types failures for a column list, one per distinct error.

    A failed type lookup leaves this scan's types unknown, not changed:
    the failure skips the recommendations step, so the gap never reads
    as a schema change. Like a usage failure, a listing that failed for
    every column names its cause once, not once per column.
    """
    by_error: dict[str, list[str]] = {}
    for item in schema_columns:
        type_error = adapter_values.schema_type_failure(item.data_type)
        if type_error is not None:
            by_error.setdefault(type_error, []).append(item.name)
    return [
        DataSourceFailure(check="schema_types", table=table, columns=names, cause=type_error)
        for type_error, names in by_error.items()
    ]


def _discover_schema_and_usage(work: _Discovery) -> None:
    """Discover schema columns, the relation, and usage for one table."""
    try:
        schema_result = adapter_values.fetch_schema_columns(work.schema_provider, work.table)
    except Exception as exc:  # noqa: BLE001 - provider boundary: any provider failure reads as an adapter error
        # A schema provider failure is a plugin failure: it reads
        # as an adapter error, never a traceback and never a
        # store-busy verdict. Already-clean failures pass through
        # unchanged, so store-busy and unreadable keeps classify
        # as they did.
        if isinstance(
            exc,
            (
                AdapterError,
                AdapterContractError,
                StorageError,
            ),
        ):
            raise
        # The wrapped message keeps the original failure's type:
        # without it, a typeless message reads as an adapter
        # failure of no particular kind, and the crash record
        # would name the wrapper instead of the failure. An
        # empty message reads as the type alone, never a
        # dangling colon.
        message = str(exc)
        wrapped = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
        raise AdapterError(wrapped) from exc
    schema_columns = validate_columns_result(
        type(work.schema_provider).__name__,
        work.table,
        schema_result,
    )
    # Column kind rides the column list itself: each SchemaColumn
    # carries native/derived/None. A None kind keeps its column
    # fail-closed, per column, so mixed tables work. Only an
    # explicit `column_kind` capability-false declaration makes
    # the guard not applicable; an all-None list without one
    # keeps every column, with one warning.
    work.all_columns = [item.name for item in schema_columns]
    # Warehouse relation, when the adapter resolves one; unknown stays
    # None so emit can refuse rather than guess from the scan name.
    # A declared hook that raises, or answers with anything but a
    # non-empty string or None, is a data-source failure, like a
    # usage or checkpoint failure; the failure carries every column.
    relation_lookup = adapter_values.relation_answer(
        work.schema_provider, work.table, work.adapter_name
    )
    if relation_lookup.present:
        relation = relation_lookup.value
        if relation_lookup.failure is not None:
            work.failures.append(
                DataSourceFailure(
                    check="relation",
                    table=work.table,
                    columns=list(work.all_columns),
                    cause=relation_lookup.failure,
                )
            )
            logger.warning(
                "Relation lookup failed for '%s': %s", work.table, relation_lookup.exception
            )
            relation = None
        if relation is None:
            pass
        elif isinstance(relation, str) and relation.strip():
            work.relation_name = relation.strip()
        else:
            # A declared hook that answers with the wrong type, or
            # a blank string, is a data-source failure like a raise:
            # the relation is unknown, and the survivors stay kept.
            # Only None means the hook has no answer to give.
            work.failures.append(
                DataSourceFailure(
                    check="relation",
                    table=work.table,
                    columns=list(work.all_columns),
                    cause=(
                        "relation unknown: get_relation_name returned "
                        f"{type(relation).__name__}, expected a non-empty "
                        "string or None"
                    ),
                )
            )
            logger.warning(
                "Relation lookup returned a malformed answer for '%s': %s",
                work.table,
                type(relation).__name__,
            )
    work.kind_by_name = {}
    work.type_by_name = {}
    for item in schema_columns:
        work.kind_by_name[item.name] = adapter_values.schema_kind(item.kind)
        work.type_by_name[item.name] = adapter_values.schema_type(item.data_type)
    work.failures.extend(_schema_type_failures(work.table, schema_columns))

    try:
        raw_usage = adapter_values.fetch_usage_rows(
            work.usage_provider, work.table, work.config.usage_guard.window_days
        )
    except Exception as exc:
        # A usage backend failure does not fail the table: the
        # scan finishes with usage unknown for every column (the
        # usage guard keeps them), and the failure is recorded so
        # the scan exits 1 with an explanation. A provider that ran
        # and returned no rows is not a failure — only a raise is.
        work.failures.append(
            DataSourceFailure(
                check="usage",
                table=work.table,
                columns=list(work.all_columns),
                cause=failure_cause(exc),
            )
        )
        logger.warning("Usage lookup failed for '%s': %s", work.table, exc)
        raw_usage = []
    usage = validate_usage_result(
        type(work.usage_provider).__name__,
        work.table,
        adapter_values.usage_rows(raw_usage, work.adapter_name),
    )
    if provides_protocol(work.usage_provider, UsageAsOfProvider):
        try:
            reported_usage_as_of = adapter_values.fetch_usage_as_of(
                work.usage_provider, work.table, work.adapter_name
            )
        except Exception:  # noqa: BLE001 - provider boundary: the date is display and record only
            reported_usage_as_of = None
        if isinstance(reported_usage_as_of, str) and reported_usage_as_of.strip():
            work.usage_as_of = reported_usage_as_of.strip()

    work.usage_by_name = {u.name: u for u in usage}


def _discover_checkpoint(work: _Discovery) -> None:
    """Fetch the recency checkpoint and fall back the usage partition from it."""
    # Fetch a checkpoint column set once per scan if the provider supports it.
    # Reuses the provider's existing client; does not add a second query path.
    # A path with no checkpoint method stays an empty set: no
    # proven age, exact ages remain.
    if provides_protocol(work.usage_provider, RecencyCheckpointProvider):
        try:
            result = adapter_values.fetch_checkpoint(
                work.usage_provider, work.table, work.min_age, work.adapter_name
            )
            # Declared shape is the RecencyCheckpoint struct; anything else
            # fails closed below instead of being unpacked.
            if hasattr(result, "columns"):
                # Validate the checkpoint shape before membership: a
                # string or dict would pass `in` checks (substring /
                # keys) and manufacture proof. Anything but a
                # container of strings is a data-source failure.
                raw_columns = result.columns
                if not isinstance(raw_columns, (set, frozenset, list, tuple)) or not all(
                    isinstance(col, str) for col in raw_columns
                ):
                    raise TypeError(
                        "get_recency_checkpoint_columns returned an undeclared shape; "
                        "expected columns to be a set, frozenset, list, or tuple of str, "
                        f"got {type(raw_columns).__name__}"
                    )
                work.checkpoint_cols = set(raw_columns)
                work.checkpoint_as_of = result.checkpoint_as_of
                # The checkpoint id is a boundary value like the usage
                # rows: it must be a string or None, never an int or a date.
                if work.checkpoint_as_of is not None and not isinstance(work.checkpoint_as_of, str):
                    raise AdapterContractError(
                        f"Adapter {work.adapter_name!r}: get_recency_checkpoint_columns "
                        f"for table {work.table!r} returned a non-string checkpoint_as_of "
                        f"{short_repr(work.checkpoint_as_of)}; checkpoint_as_of must be a string or None",
                    )
                work.recency_checkpoint = result
                max_as_of = getattr(result, "max_as_of", None)
                if isinstance(max_as_of, str) and max_as_of.strip():
                    work.checkpoint_max_as_of = max_as_of.strip()
                # A returned failed status is a data-source failure,
                # like a raise: the check could not run. Every
                # non-"ok", non-"not applicable" status fails; the
                # protocol defines no vocabulary, and every such
                # status the adapters return names an unavailability.
                # A warning without a status fails too, under the
                # same rule as the shared predicate: any warning
                # attribute present and not None, blank or
                # non-string included, is a failure.
                checkpoint_status = getattr(result, "status", None)
                checkpoint_warning = getattr(result, "warning", None)
                warning_text = (
                    checkpoint_warning
                    if isinstance(checkpoint_warning, str) and checkpoint_warning.strip()
                    else None
                )
                status_failed = isinstance(checkpoint_status, str) and checkpoint_status not in (
                    "ok",
                    "not applicable",
                )
                warning_without_status = (
                    checkpoint_status is None and checkpoint_warning is not None
                )
                if status_failed or warning_without_status:
                    # The cause names the warning when it is present
                    # but unusable (blank or non-string): the status
                    # alone ("None") would not say why it failed.
                    if warning_text is not None:
                        cause = warning_text
                    elif warning_without_status:
                        warning_repr = repr(checkpoint_warning)
                        if len(warning_repr) > 200:
                            warning_repr = warning_repr[:200] + "…"
                        cause = f"recency checkpoint warning without status: {warning_repr}"
                    else:
                        cause = f"recency checkpoint status: {checkpoint_status}"
                    work.failures.append(
                        DataSourceFailure(
                            check="recency",
                            table=work.table,
                            columns=list(work.all_columns),
                            cause=cause,
                        )
                    )
                work.failures.extend(getattr(result, "value_failures", []))
            else:
                raise TypeError(
                    "get_recency_checkpoint_columns returned an undeclared shape; "
                    "expected columns/checkpoint_as_of/warning/status/max_as_of",
                )
        except AdapterContractError:
            raise
        except Exception as exc:
            # Unexpected failure in checkpoint fetch itself => unknown, withhold
            work.checkpoint_cols = set()
            work.checkpoint_as_of = None
            work.failures.append(
                DataSourceFailure(
                    check="recency",
                    table=work.table,
                    columns=list(work.all_columns),
                    cause=failure_cause(exc),
                )
            )
            work.recency_checkpoint = _FailedRecencyCheckpoint(
                warning=(
                    f"recency checkpoint unavailable — get_recency_checkpoint_columns raised for "
                    f"table '{work.table}': {exc}; recency unknown — not prunable"
                ),
                status="max_query_failed",
                columns=set(),
                checkpoint_as_of=None,
                max_as_of=None,
            )

    # The checkpoint reads the latest value from the same usage
    # table, so when the usage call itself did not record one,
    # the checkpoint's value is the usage value.
    if work.usage_as_of is None and work.checkpoint_max_as_of is not None:
        work.usage_as_of = work.checkpoint_max_as_of


def _discover_enrich(work: _Discovery) -> Discovery:
    """Merge usage, kind and checkpoint proof into the discovery."""
    columns_meta: list[ColumnMetadata] = []
    # Count columns absent from usage result — UNKNOWN, not zero.
    unknown_usage_count = 0
    for col_name in work.all_columns:
        if col_name in work.usage_by_name:
            # Copy before enrichment: the provider may reuse its rows
            # across scans, so enrichment must never mutate them.
            meta = replace(work.usage_by_name[col_name])
            # Known: source explicitly returned row (could be 0 = genuinely never-queried)
        else:
            # Absent means UNKNOWN, not zero: leave query_count=None
            # rather than 0, which would assert "never queried".
            # Distinguish "source says zero" (candidate) from
            # "source didn't mention it" (unknown, not prunable).
            # Changes funnel shape: only explicit zeros are
            # candidates. A usage provider may not emit zeros for
            # never-queried columns; those remain unknown and
            # withheld (conservative).
            # DuckDB emits explicit zeros, so true dead cols remain
            # prunable.
            unknown_usage_count += 1
            meta = ColumnMetadata(
                name=col_name,
                table=work.table,
                query_count=None,  # UNKNOWN — source did not return it
                created_date="",  # unknown age as well
                data_type=None,  # unknown too — never an invented type
                owner=None,
            )
        # If present at checkpoint, prove age >= min_age_days without exact date.
        # Honest rendering shows ">=90", not an invented exact age of 90.
        # Only when checkpoint status is ok (non-empty set) do we mark proven; empty set
        # could be checkpoint_empty (missing) which should stay unknown.
        # Proven age comes from the shared predicate: a warning
        # without a status proves nothing, and the recency guard
        # reads the same predicate, so the two cannot disagree.
        status_ok = is_checkpoint_ok(
            getattr(work.recency_checkpoint, "status", None),
            getattr(work.recency_checkpoint, "warning", None),
        )
        if col_name in work.checkpoint_cols and status_ok:
            meta.proven_age_ge_days = work.min_age
            if work.checkpoint_as_of:
                meta.proven_checkpoint_as_of = work.checkpoint_as_of
        # Carry column kind from the column list. None means source
        # did not say — UNKNOWN, not native — and fails closed.
        meta.column_kind = work.kind_by_name.get(col_name)
        # The type comes from the schema only: a usage row's type is
        # ignored, so a column missing from usage keeps its type.
        meta.data_type = work.type_by_name.get(col_name)
        columns_meta.append(meta)

    unknown_usage_columns = [m.name for m in columns_meta if m.query_count is None][:20]

    return Discovery(
        table=work.table,
        all_columns=tuple(work.all_columns),
        columns=tuple(columns_meta),
        relation_name=work.relation_name,
        adapter_name=work.adapter_name,
        usage_as_of=work.usage_as_of,
        recency_checkpoint=work.recency_checkpoint,
        checkpoint_max_as_of=work.checkpoint_max_as_of,
        unknown_usage_count=unknown_usage_count,
        unknown_usage_columns=tuple(unknown_usage_columns),
        data_source_failures=tuple(work.failures),
    )


def _crash_record_landed(run_store: RunRecorder, rec: RunRecord) -> bool:
    """Whether the crash row already landed, via the store's narrow read.

    The save appends the run row before its later steps, so a crash
    ``record()`` that raised may still have committed the row; the
    retry must not append a second crash attempt then. Reads back
    through ``RunQuery.run_by_id`` — the narrowest existing run
    read — when the store offers it. A store without the read, or
    a re-check that itself fails, reads as not landed: the retry
    proceeds as before, and the re-check never masks the original.
    """
    read = getattr(run_store, "run_by_id", None)
    if not callable(read):
        return False
    try:
        stored = read(rec.run_id, adapter=rec.adapter, table=rec.table)
    except Exception:  # noqa: BLE001 - a failed re-check must not mask the original crash
        return False
    return stored is not None and stored.record.error is not None


class DataPrunePipeline:
    """Orchestrates the pruning lifecycle.

    Stages:
    1. discover — get all columns + usage metadata via providers
    2. validate — run composable guards sequentially (funnel)
    3. evidence — build evidence cards + funnel report
    4. notify   — pluggable notification

    NOTIFY and RECORD are sequenced by the caller (the scan service,
    ``services/scan.py``), which records via ``build_run_record``
    plus ``save_table_scan``. That keeps the documented order — a
    scan with --no-notify skips notification but is still recorded.
    ``run`` itself writes nothing on success; only its crash path
    writes, through ``run_store``.
    """

    def __init__(
        self,
        usage_provider: UsageProvider,
        schema_provider: SchemaProvider,
        config: DataPruneConfig,
        lineage_provider: LineageProvider | None = None,
        owner_provider: OwnerProvider | None = None,
        keep_alive_provider: KeepAliveReader | None = None,
        cleanup_list_provider: CleanupListProvider | None = None,
        run_store: RunRecorder | None = None,
        recommendation_store: RecommendationGetter | None = None,
        run_id: str | None = None,
        *,
        table_spellings: Mapping[str, frozenset[str]] | None = None,
    ):
        """Build the pipeline.

        ``table_spellings`` maps each scanned (canonical) table to
        the folded configured spellings naming it, so qualified
        cleanup-list entries written with a listed spelling match.
        Callers who pass nothing get the scanned name only.

        ``run_store`` is the record sink for the crash path:
        ``run()`` writes a crash record through it (success
        records are written by the caller via
        ``build_run_record`` plus ``save_table_scan``). When it
        is None, the pipeline defaults to the recommendation
        store, but only when that object actually implements the
        record-only ``RunRecorder`` protocol (a runtime ``isinstance``
        check): a recommendation-only store without ``record()``
        is not silently treated as a record sink, and crash
        recording stays off. Pass an explicit ``run_store`` to
        record crashes to a different store.

        ``config`` is required and names the adapter:
        ``config.adapter.type`` is the registry name that labels
        the adapter in warnings, routes guard hook lookups, and
        keys store reads and records, so one identity serves the
        whole scan. It must be non-empty.

        A wired provider defining exactly one cleanup-list coverage
        method raises ``AdapterContractError`` here, before any
        table is scanned: the pair is implemented together or not
        at all.
        """
        self.config = config
        if not config.adapter.type.strip():
            raise ValueError("config.adapter.type must be a non-empty string")
        self.adapter_name = config.adapter.type
        # Every wired provider, not only the cleanup slot: a scan
        # leaves that slot empty when the adapter has no membership
        # method, and a direct caller may pass the adapter only as
        # usage/schema. Registration normally refuses a half pair;
        # this is the backstop for an unregistered instance.
        checked: set[int] = set()
        for provider in (
            usage_provider,
            schema_provider,
            lineage_provider,
            owner_provider,
            keep_alive_provider,
            cleanup_list_provider,
        ):
            if provider is not None and id(provider) not in checked:
                checked.add(id(provider))
                check_coverage_pair(self.adapter_name, provider)
        self.usage_provider = usage_provider
        self.schema_provider = schema_provider
        # The single wrap point for guard-path adapter providers:
        # guards always read views, however the pipeline was built.
        # Keep-alive stays unwrapped here because it is usually a
        # core repo; its adapter fallback wraps where it is wired.
        self.lineage_provider = (
            lineage_provider
            if lineage_provider is None or isinstance(lineage_provider, adapter_values.LineageView)
            else adapter_values.LineageView(lineage_provider, self.adapter_name)
        )
        self.owner_provider = (
            owner_provider
            if owner_provider is None or isinstance(owner_provider, adapter_values.OwnerView)
            else adapter_values.OwnerView(owner_provider, self.adapter_name)
        )
        self.keep_alive_provider = keep_alive_provider
        self.cleanup_list_provider = (
            cleanup_list_provider
            if cleanup_list_provider is None
            or isinstance(cleanup_list_provider, adapter_values.CleanupView)
            else adapter_values.CleanupView(cleanup_list_provider, self.adapter_name)
        )
        # Config-style validation at construction: an unsupported usage
        # window refuses here, before any table and before any record
        # is written, so the scan fails once instead of once per table.
        self._check_usage_window()
        # None => the crash path writes nothing. Crash recording is opt-in.
        # A store with no explicit run store doubles
        # as the record sink, but only when it implements RunRecorder:
        # one store serves both roles, so a pipeline built with only a
        # (record-capable) store still records crashes
        # instead of silently dropping them. The scan passes an explicit
        # run store.
        self.run_store: RunRecorder | None = (
            run_store
            if run_store is not None
            else (recommendation_store if isinstance(recommendation_store, RunRecorder) else None)
        )
        # None => no recommendations are proposed. Approvals are opt-in, same as recording.
        self.recommendation_store = recommendation_store
        # One pipeline instance is one scan, so every table it scans shares a
        # run id and a multi-table scan stays groupable after the fact.
        self.run_id = run_id or new_run_id()
        self.table_spellings: Mapping[str, frozenset[str]] = table_spellings or {}
        # Order: keep_alive (explicit intent) → cleanup_list → column_kind
        # (derived vs native) → usage → recency → lineage → critical → pii
        # usage must run before recency before lineage (trap). column_kind
        # filters derived early because they free no storage. Guard order
        # is safety-relevant, keep flat list.
        self.guards: list[tuple[str, Any, Any]] = [
            ("keep_alive", KeepAliveGuard(), self.config.keep_alive_guard),
            ("cleanup_list", CleanupListGuard(), self.config.cleanup_list_guard),
            ("column_kind", ColumnKindGuard(), self.config.column_kind_guard),
            ("usage", UsageGuard(), self.config.usage_guard),
            ("recency", RecencyGuard(), self.config.recency_guard),
            ("lineage", LineageGuard(), self.config.lineage_guard),
            ("critical", CriticalGuard(), self.config.critical_guard),
            ("pii", PIIGuard(), self.config.pii_guard),
        ]

    def discover(self, table: str) -> Discovery:
        """Discover columns grounded in true schema, not query log.

        The schema provider is authoritative. Usage-only names are excluded,
        while schema columns absent from usage data are retained with
        unknown usage and unknown age so the recency guard can fail closed.

        Providers may expose a checkpoint lookup that proves a lower age bound.
        That lookup runs once per scan; a missing or failed checkpoint remains
        unknown and is surfaced through guard warnings rather than fabricated.

        Args:
            table: The table to discover.

        Returns:
            The discovery for this table.

        Raises:
            AdapterError: If the schema provider fails; the provider's
                type and message are preserved in the wrapped message,
                and its failure is the cause.
            AdapterContractError: If the schema or usage result is malformed.
        """
        work = _Discovery(
            schema_provider=self.schema_provider,
            usage_provider=self.usage_provider,
            config=self.config,
            table=table,
            adapter_name=self.adapter_name,
            min_age=self.config.recency_guard.min_age_days,
        )
        _discover_schema_and_usage(work)
        _discover_checkpoint(work)
        return _discover_enrich(work)

    def _wired_providers(self) -> tuple[Any, ...]:
        """Providers wired into this pipeline, in fixed order."""
        return (
            self.usage_provider,
            self.schema_provider,
            self.lineage_provider,
            self.owner_provider,
            self.keep_alive_provider,
            self.cleanup_list_provider,
        )

    def _declared_capabilities(self) -> dict[str, bool]:
        """Merged explicit adapter declarations (only what adapters stated).

        Guards consult this — never the probe — for NOT APPLICABLE: a probed
        False (no provider wired) still reads NOT EVALUATED unless the adapter
        explicitly declares the capability false.
        """
        from dataprune.core.guards.base import validate_capability_declarations

        merged: dict[str, bool] = {}
        for provider in self._wired_providers():
            declared = _declared_capabilities_of(provider)
            if declared is None:
                continue
            if not isinstance(declared, dict):
                raise ValueError(
                    f"declared_capabilities on {type(provider).__name__} must be a "
                    f"dict of capability name to bool, got {type(declared).__name__}",
                )
            merged.update(validate_capability_declarations(declared))
        return merged

    def build_guard_context(
        self,
        discovery: Discovery,
        *,
        clock: ScanClock,
    ) -> GuardContextResult:
        """Build the guard context for one discovery, plus the hook failures.

        The context carries only what guards read. The failures are not
        guard input, so they are returned beside the context in the
        result's named fields; `validate()` takes them as parameters
        and merges them into the data-source failures in their usual
        positions. A missing clock is a bug, not a silent fresh read:
        the caller always passes the scan's clock.

        Args:
            discovery: The discovery to build the context for.
            clock: The scan's clock.

        Returns:
            The guard context and the hook failures, if any.
        """
        now = clock.now
        today = clock.today
        # Static-lineage REVIEW mode (dbt): the usage provider declares usage
        # unknown by construction, so usage-unknown columns defer to
        # lineage/recency for REVIEW routing instead of auto-keeping. Absence
        # of the capability means classic fail-closed usage handling.
        static_lineage_review = False
        static_failure: DataSourceFailure | None = None
        capability = getattr(self.usage_provider, "usage_is_static_lineage_only", None)
        if callable(capability):
            try:
                answer = call_hook(
                    self.usage_provider, "usage_is_static_lineage_only", error_type=None
                )
            except Exception as exc:
                # A declared but broken hook fails closed: classic
                # handling applies, and the failure is recorded.
                static_lineage_review = False
                static_failure = DataSourceFailure(
                    check="static_lineage",
                    table=discovery.table,
                    columns=[c.name for c in discovery.columns],
                    cause=failure_cause(exc),
                )
                logger.warning(
                    "usage_is_static_lineage_only failed for table '%s' (%s); "
                    "classic fail-closed handling",
                    discovery.table,
                    failure_cause(exc),
                )
            else:
                # Validate before coercing: a non-bool answer is a
                # provider failure, not "not static". A falsy non-bool
                # would otherwise apply classic handling with no
                # failure recorded.
                if not isinstance(answer, bool):
                    static_lineage_review = False
                    static_failure = DataSourceFailure(
                        check="static_lineage",
                        table=discovery.table,
                        columns=[c.name for c in discovery.columns],
                        cause=(
                            "usage_is_static_lineage_only returned "
                            f"{type(answer).__name__}, expected bool"
                        ),
                    )
                    logger.warning(
                        "usage_is_static_lineage_only returned a non-bool for table '%s' (%s); "
                        "classic fail-closed handling",
                        discovery.table,
                        type(answer).__name__,
                    )
                else:
                    static_lineage_review = answer
        # Partial-usage REVIEW mode: the usage provider declares that its
        # recorded counts are only partial evidence for this table (see
        # usage_review_reason). Survivors route to REVIEW like the static
        # mode above, never to PRUNE; UNKNOWN columns still stay kept.
        # A declared but broken hook fails closed instead: survivors go
        # to KEEP and a usage data-source failure is recorded below.
        usage_review_reason: str | None = None
        usage_review_failure: DataSourceFailure | None = None
        if discovery.columns:
            usage_review_reason, failure_cause_text = self._usage_review_probe(discovery.table)
            if failure_cause_text is not None:
                usage_review_failure = DataSourceFailure(
                    check="usage",
                    table=discovery.table,
                    columns=[c.name for c in discovery.columns],
                    cause=failure_cause_text,
                )
                logger.warning(
                    "usage_review_reason failed for table '%s' (%s); survivors kept",
                    discovery.table,
                    failure_cause_text,
                )
        context = GuardContext(
            lineage_provider=self.lineage_provider,
            keep_alive_provider=self.keep_alive_provider,
            cleanup_list_provider=self.cleanup_list_provider,
            table_spellings=self.table_spellings.get(discovery.table, frozenset()),
            declared_capabilities=self._declared_capabilities(),
            adapter_name=self.adapter_name,
            total_columns=len(discovery.all_columns),
            usage_as_of=discovery.usage_as_of,
            unknown_usage_count=discovery.unknown_usage_count,
            unknown_usage_columns=discovery.unknown_usage_columns,
            static_lineage_review=static_lineage_review,
            usage_review_reason=usage_review_reason,
            lineage_enabled=bool(self.config.lineage_guard.enabled),
            recency_checkpoint=discovery.recency_checkpoint,
            today=today,
            now=now,
        )
        return GuardContextResult(
            context=context,
            usage_review_failure=usage_review_failure,
            static_failure=static_failure,
        )

    def _check_usage_window(self) -> None:
        """Refuse a usage window the adapter does not support.

        Runs once, at construction, before any table and before any
        record is written: a refusal is a config-style error, so the
        scan fails with one error and exit 1 and nothing is written.
        The scan command also calls the shared validator before
        opening the store, so a refusal never writes a store file.
        """
        validate_usage_window(self.config, self.usage_provider)

    def _usage_review_probe(self, table: str) -> tuple[str | None, str | None]:
        """Per-table REVIEW reason plus a failure cause, or (None, None).

        Probed by name (``usage_review_reason(table)``):
        - hook absent, or hook returns None -> (None, None).
        - non-blank str -> (reason, None): survivors route to REVIEW.
        - anything else (not callable, raises, non-str non-None, blank)
          -> the provider declared the hook but it failed: (None,
          cause). The caller keeps the survivors and records a usage
          data-source failure. Never PRUNE or REVIEW on a broken hook:
          the provider returns real counts, so a silent fallback
          would prune.
        """
        try:
            hook = getattr(self.usage_provider, "usage_review_reason", None)
        except Exception as exc:
            return None, failure_cause(exc)
        if hook is None:
            return None, None
        if not callable(hook):
            return None, failure_cause(
                TypeError(
                    "usage_review_reason must be a method returning str | None, "
                    f"got {type(hook).__name__}",
                )
            )
        try:
            reason = call_hook(self.usage_provider, "usage_review_reason", table, error_type=None)
        except Exception as exc:
            logger.warning("usage_review_reason failed for '%s': %s", table, exc)
            return None, failure_cause(exc)
        if reason is None:
            return None, None
        if not isinstance(reason, str):
            return None, failure_cause(
                TypeError(
                    f"usage_review_reason must return str | None, got {type(reason).__name__}",
                )
            )
        stripped = reason.strip()
        if not stripped:
            return None, failure_cause(
                ValueError(
                    "usage_review_reason returned a blank string; expected a non-blank str | None",
                )
            )
        return stripped, None

    def _live_rejections(
        self,
        current: list[ColumnMetadata],
        needs_review: list[ColumnMetadata],
        *,
        now: datetime | None = None,
    ) -> tuple[list[ColumnMetadata], dict[str, str], dict[str, str | None]]:
        """Live (unexpired) REJECT decisions among the guard survivors.

        Only the operative reject counts: a REJECTED state whose newest
        non-lift action is KEEP_ALIVE is the keep-alive guard's job, and
        a REJECTED state with an expired operative REJECT re-enters
        review. The store is read-only here; the CLI appends the expiry
        re-entry event after the scan.
        """
        rejected: list[ColumnMetadata] = []
        reasons: dict[str, str] = {}
        expiries: dict[str, str | None] = {}
        seen: set[str] = set()
        for col in list(current) + list(needs_review):
            if col.name in seen or self.recommendation_store is None:
                continue
            seen.add(col.name)
            rec = self.recommendation_store.get(self.adapter_name, col.table, col.name)
            if rec is None or rec.state != RecommendationState.REJECTED:
                continue
            if not rec.events:
                continue
            rej = operative_live_rejection(rec.events, now=now)
            if rej is None:
                continue
            rejected.append(col)
            reasons[col.name] = live_rejection_reason(rej)
            expiries[col.name] = rej.expires_at
        return rejected, reasons, expiries

    def _keep_alive_kept_on_request(
        self, guard_results: dict[str, GuardResult]
    ) -> list[KeptOnRequestColumn]:
        """Columns the keep-alive guard kept on request, with each latest tag expiry."""
        result = guard_results.get("keep_alive")
        if result is None:
            return []
        return keep_alive_kept_on_request_from_guard_result(result)

    def _run_guards(self, state: _ValidationState) -> None:
        """Run the guard funnel, then enrich downstream for the survivors."""
        for guard_name, guard_impl, guard_config in self.guards:
            result = guard_impl.run(state.current, guard_config, context=state.context)
            state.guard_results[guard_name] = result
            # The route is the guard's own declaration, read here and
            # carried in the result metadata so evidence, which only
            # sees results, routes the same way. Guards without a
            # declared route read as "standard".
            route = getattr(guard_impl, "route", "standard")
            if isinstance(getattr(result, "metadata", None), dict):
                result.metadata["route"] = route

            if route == "downstream" and hasattr(result, "metadata"):
                dm = result.metadata.get("downstream_map", {})
                state.downstream_map.update(dm)

            # Funnel labels never read as a pass: applicable=False renders
            # <guard>_not_applicable, evaluated=False renders
            # <guard>_not_evaluated. Both come from the guard's own metadata.
            stage_name = f"{guard_name}_passed"
            if hasattr(result, "metadata") and isinstance(result.metadata, dict):
                if result.metadata.get("applicable") is False:
                    stage_name = f"{guard_name}_not_applicable"
                elif result.metadata.get("evaluated") is not True:
                    stage_name = f"{guard_name}_not_evaluated"
            state.funnel.append(
                FunnelStage(
                    name=stage_name,
                    count=len(result.passed),
                    columns=[c.name for c in result.passed],
                ),
            )
            # Review-routed guards send flagged columns to manual
            # review, not auto-kept
            if route == "review":
                state.needs_review.extend(result.failed)
            elif route == "scheduled":
                # Columns the guard found on a covering list are scheduled
                # for removal already — their own verdict, never KEEP.
                # Columns without a source (uncovered-table manual hits,
                # provider errors) stay kept.
                source_map = {}
                if hasattr(result, "metadata") and isinstance(result.metadata, dict):
                    raw_map = result.metadata.get("already_cleaned_source")
                    if isinstance(raw_map, dict):
                        source_map = raw_map
                # Keyed on table and column: the same name on a covered
                # and an uncovered table must not share a decision.
                scheduled_here = [
                    c for c in result.failed if scheduled_source_key(c.table, c.name) in source_map
                ]
                state.already_scheduled.extend(scheduled_here)
                for col in scheduled_here:
                    source = source_map.get(scheduled_source_key(col.table, col.name))
                    if isinstance(source, str) and source.strip():
                        state.scheduled_sources[col.name] = source
                state.all_kept.extend(
                    c
                    for c in result.failed
                    if scheduled_source_key(c.table, c.name) not in source_map
                )
                if scheduled_here:
                    state.funnel.append(
                        FunnelStage(
                            name="already_scheduled",
                            count=len(scheduled_here),
                            columns=[c.name for c in scheduled_here],
                        ),
                    )
            else:
                state.all_kept.extend(result.failed)
            state.current = result.passed

        # Only enrich downstream when lineage guard is actually enabled.
        # When disabled because no validated lineage source is configured,
        # we must not query the provider nor record [] which would assert "no consumers".
        if self.lineage_provider and self.config.lineage_guard.enabled:
            for col in state.current:
                if col.name not in state.downstream_map:
                    try:
                        # Validate as list[str] or tuple[str], like the
                        # guard: a malformed second answer must not poison
                        # the downstream map.
                        downstream = coerce_string_list(
                            adapter_values.downstream_consumers(
                                self.lineage_provider, col.table, col.name, self.adapter_name
                            ),
                            want="get_downstream_consumers",
                        )
                        state.downstream_map[col.name] = downstream
                    except Exception as exc:
                        # Check did not happen — lineage lookup failed for this column.
                        # Leave entry absent (unknown) rather than [] (no consumers);
                        # evidence treats missing as unknown and lineage guard already
                        # failed closed for this table. Log warning.
                        logger.warning(
                            "Lineage lookup failed for %s.%s: %s",
                            col.table,
                            col.name,
                            exc,
                        )
                        continue

    def _keep_hook_failure_survivors(
        self, state: _ValidationState, failure: DataSourceFailure, result_key: str
    ) -> None:
        """Move a hook failure's survivors to KEEP, with the cause on their evidence.

        A failed usage classification leaves the usage behind every
        survivor unproven: fail closed to KEEP, never PRUNE or REVIEW.
        Columns already kept stay kept; PII columns sitting in review
        move to KEEP with the rest. The failure reason rides on each
        moved column's evidence check below, and is recorded as a
        data-source failure.
        """
        # The failure's column list is advisory, not a scope limit: a
        # partial or empty list still keeps every survivor, because a
        # hook failure poisons the whole stage's classification.
        survivors = list(state.current) + list(state.needs_review)
        if not survivors:
            return
        affected = survivors
        kept_names = {col.name for col in affected}
        state.all_kept.extend(affected)
        state.current = [col for col in state.current if col.name not in kept_names]
        state.needs_review = [col for col in state.needs_review if col.name not in kept_names]
        state.guard_results[result_key] = GuardResult(
            passed=[],
            failed=affected,
            reasons={col.name: failure.cause for col in affected},
            metadata={"enabled": True, "evaluated": False},
        )

    def _route_to_review(self, state: _ValidationState) -> None:
        """Route guard survivors to KEEP or REVIEW on usage evidence."""
        # "Final" stages are appended after the human-decision stage
        # below, not here: a rejected column routed to review must not
        # appear in final_needs_review, and the stage must list the
        # full final needs-review set (including columns other guards
        # sent to review), matching the Summary and the Needs Review
        # table. The routing itself still happens here, before the
        # circuit breaker, which by contract halts only when columns
        # would be pruned — here none ever are.
        # Discover-time relation failures come first: the warehouse
        # relation is unknown, so no survivor's verdict is actionable.
        for failure in state.discovery.data_source_failures:
            if failure.check == "relation":
                self._keep_hook_failure_survivors(state, failure, "relation")
        if state.static_failure is not None:
            self._keep_hook_failure_survivors(state, state.static_failure, "static_lineage")
        if state.usage_review_failure is not None:
            # Declared but broken hook: fail closed to KEEP, never PRUNE
            # or REVIEW. The failure is recorded below; the scan exits 1.
            self._keep_hook_failure_survivors(state, state.usage_review_failure, "usage_review")
        elif (
            state.context.static_lineage_review or state.context.usage_review_reason is not None
        ) and state.current:
            # REVIEW-not-KEEP: survivors passed every guard, but usage was
            # never observed (static mode) or is only partial evidence
            # (usage-review mode), so nothing is prunable. Route to human
            # review only when lineage was explicitly evaluated; an
            # unevaluated lineage source fails closed to kept.
            lineage_result = state.guard_results.get("lineage")
            evaluated = (
                lineage_result is not None
                and isinstance(lineage_result.metadata, dict)
                and lineage_result.metadata.get("evaluated") is True
            )
            if evaluated:
                state.needs_review.extend(state.current)
                state.routed_to_review = True
            else:
                state.all_kept.extend(state.current)
            state.current = []

    def _apply_human_holds(self, state: _ValidationState) -> None:
        """Hold live-rejected columns out of the prunable/review lists."""
        # Human decisions: a live rejection holds the column out of the
        # scan's prunable/review lists, so a rescan stops re-asking about it.
        # This runs before the breaker so rejected columns never count toward
        # it. Approved/emitted stay prunable; emit remains the approval gate.
        if self.recommendation_store is not None and (state.current or state.needs_review):
            try:
                rejected, rejected_reasons, rejected_expiries = self._live_rejections(
                    state.current,
                    state.needs_review,
                    now=state.context.now,
                )
            except Exception as exc:
                # A failed prior-decision read is a data-source failure:
                # the scan exits 1 with the cause. The affected survivors
                # cannot stay prunable or in review: a previously
                # rejected column would reappear as PRUNE, and a human
                # might act on it by hand. Hold them as KEEP instead,
                # with the unreadable-decisions reason, so the scan
                # output and notifications never list them as prunable.
                state.decision_warning = (
                    "could not read prior decisions — affected columns kept "
                    f"as prior decisions unreadable: {exc}"
                )
                state.decision_failure = DataSourceFailure(
                    check="decision",
                    table=state.discovery.table,
                    columns=[c.name for c in list(state.current) + list(state.needs_review)],
                    cause=failure_cause(exc),
                )
                logger.warning("Prior-decision lookup failed: %s", exc)
                affected = list(state.current) + list(state.needs_review)
                affected_names = {c.name for c in affected}
                state.current = []
                state.needs_review = []
                state.all_kept.extend(affected)
                state.funnel.append(
                    FunnelStage(
                        name="human_decision_unreadable",
                        count=len(affected),
                        columns=[c.name for c in affected],
                    ),
                )
                state.guard_results["human_decision"] = GuardResult(
                    passed=[],
                    failed=affected,
                    reasons={c.name: "prior decisions unreadable" for c in affected},
                    metadata={
                        "enabled": True,
                        "evaluated": False,
                        "unreadable": sorted(affected_names),
                    },
                )
                rejected, rejected_reasons, rejected_expiries = [], {}, {}
            state.rejected_expiries = rejected_expiries
            if rejected:
                rejected_names = {c.name for c in rejected}
                state.current = [c for c in state.current if c.name not in rejected_names]
                state.needs_review = [c for c in state.needs_review if c.name not in rejected_names]
                state.all_kept.extend(rejected)
                state.funnel.append(
                    FunnelStage(
                        name="human_decision_rejected",
                        count=len(rejected),
                        columns=[c.name for c in rejected],
                    ),
                )
                state.guard_results["human_decision"] = GuardResult(
                    passed=list(state.current) + list(state.needs_review),
                    failed=list(rejected),
                    reasons={
                        **rejected_reasons,
                        **{
                            c.name: "no live rejection"
                            for c in list(state.current) + list(state.needs_review)
                        },
                    },
                    metadata={
                        "enabled": True,
                        "evaluated": True,
                        "rejected": sorted(rejected_names),
                    },
                )

        if state.routed_to_review:
            # Final needs-review, after human decisions: the stage
            # lists the whole final needs-review set, rejected columns
            # excluded, so it agrees with the Summary and the table.
            state.funnel.append(
                FunnelStage(
                    name="final_needs_review",
                    count=len(state.needs_review),
                    columns=[c.name for c in state.needs_review],
                ),
            )

    def _apply_circuit_breaker(self, state: _ValidationState) -> None:
        """Halt when the prunable share exceeds the configured threshold."""
        cb_config = self.config.circuit_breaker
        breaker_prunable = len(state.current)
        should_halt, reason = CircuitBreakerGuard.should_halt(
            breaker_prunable,
            state.context.total_columns,
            cb_config,
        )
        state.breaker_prunable = breaker_prunable
        state.breaker_tripped = should_halt
        if should_halt:
            state.halted = True
            state.halt_reason = reason
            state.breaker_withheld = [c.name for c in state.current]
            state.all_kept.extend(state.current)
            state.current = []
            state.funnel.append(FunnelStage(name="circuit_breaker_tripped", count=0, columns=[]))
        else:
            state.funnel.append(
                FunnelStage(
                    name="final_prunable",
                    count=len(state.current),
                    columns=[c.name for c in state.current],
                ),
            )

    def _collect_warnings_and_failures(self, state: _ValidationState) -> None:
        """Collect warnings, guard metadata, kept-on-request, and failures."""
        # Collect warnings from guard metadata (no hasattr, no redundant truthiness)
        # Also collect structural evaluated flag per guard — explicit, not inferred from prose
        if state.decision_warning:
            state.warnings["human_decision"] = state.decision_warning
        if state.usage_review_failure is not None:
            state.warnings["usage_review_reason"] = (
                f"usage_review_reason failed for table '{state.usage_review_failure.table}' "
                f"({state.usage_review_failure.cause}); survivors kept, never pruned"
            )
        if state.static_failure is not None:
            state.warnings["static_lineage"] = (
                f"static-lineage classification failed for table '{state.static_failure.table}' "
                f"({state.static_failure.cause}); affected columns kept, never pruned"
            )
        for failure in state.discovery.data_source_failures:
            if failure.check == "relation":
                state.warnings["relation"] = (
                    f"relation lookup failed for table '{failure.table}' "
                    f"({failure.cause}); affected columns kept, never pruned"
                )
        for gname, gresult in state.guard_results.items():
            meta = gresult.metadata
            state.guard_metadata[gname] = dict(meta)
            if meta.get("warning"):
                state.warnings[gname] = meta["warning"]
            if errs := meta.get("provider_errors"):
                state.warnings[f"{gname}_provider_errors"] = (
                    f"{len(errs)} provider error(s): {next(iter(errs.values()))[:100]}"
                )

        # The breaker runs outside guard_results (should_halt above, not
        # the guard loop), so without this entry the audit record cannot state
        # its evaluated/disabled state: disabled means evaluated False.
        cb_config = self.config.circuit_breaker
        state.guard_metadata["circuit_breaker"] = {
            "enabled": cb_config.enabled,
            "evaluated": cb_config.enabled,
            "tripped": state.breaker_tripped,
            "prunable_count": state.breaker_prunable,
            "total_columns": state.context.total_columns,
            "threshold": cb_config.max_prune_fraction,
            **({"withheld": list(state.breaker_withheld)} if state.breaker_withheld else {}),
        }

        kept_on_request_by_name = {
            h.name: h for h in self._keep_alive_kept_on_request(state.guard_results)
        }
        for name, expiry in state.rejected_expiries.items():
            kept_on_request_by_name[name] = KeptOnRequestColumn(
                name=name,
                source="rejection",
                expires_at=expiry,
            )
        state.kept_on_request = [
            kept_on_request_by_name[name] for name in sorted(kept_on_request_by_name)
        ]
        # The scan's data-source failures: discover()'s (usage, column kind,
        # recency checkpoint) plus each guard's provider errors. One entry
        # per failure; the scan still finished, the affected columns stay
        # kept / not evaluated.
        data_source_failures = list(state.discovery.data_source_failures)
        if state.usage_review_failure is not None:
            data_source_failures.append(state.usage_review_failure)
        if state.static_failure is not None:
            data_source_failures.append(state.static_failure)
        if state.decision_failure is not None:
            data_source_failures.append(state.decision_failure)
        for gresult in state.guard_results.values():
            data_source_failures.extend(
                DataSourceFailure.from_metadata(gresult.metadata.get("data_source_failures"))
            )
        state.data_source_failures = data_source_failures

    def _resolve_owner_teams(self, state: _ValidationState) -> None:
        """Resolve owner teams, then merge owner warnings last."""
        # Owning-team values (team artifacts, never individuals). The provider
        # returns sentinels ("unknown (not in config)" / "unknown (owner lookup
        # failed)") rather than None, so the card can tell absence from failure.
        # A "not in config" sentinel is absence: the configured owner is
        # the fallback. A "lookup failed" sentinel is a failure: the
        # config never masks it. A table's configured owner team is the
        # fallback when the adapter reports no owner for a column; the
        # adapter's value always wins. The fallback carries its source,
        # so the card shows where it came from.
        # Two entries for one table with different owner teams are ambiguous:
        # the fallback is unset, never a guess.
        config_owners: dict[str, str | None] = {}
        for entry in self.config.tables:
            if not entry.owner_team or not entry.owner_team.strip():
                continue
            team = entry.owner_team.strip()
            if entry.name in config_owners and config_owners[entry.name] != team:
                config_owners[entry.name] = None
            else:
                config_owners[entry.name] = team

        def _config_owner(table: str) -> str | None:
            """Configured owner team for a table, with its source."""
            team = config_owners.get(table)
            return f"{team} (config)" if team is not None else None

        # Owner data feeds no verdict, so a failing lookup warns with
        # the cause instead of failing the scan. Warning parts gather
        # here and merge into one "owner" warning below.
        owner_warning_parts: list[str] = []
        if self.owner_provider:
            resolve_errors: dict[str, list[str]] = {}
            for col in state.candidates:
                try:
                    resolved = adapter_values.owner_team(
                        self.owner_provider, col.table, col.name, self.adapter_name
                    )
                    # A non-string answer is malformed, treated like a
                    # raising lookup: lookup-failed, never the value itself.
                    if resolved is not None and not isinstance(resolved, str):
                        raise TypeError(
                            f"resolve_owner returned {type(resolved).__name__}, expected str | None"
                        )
                except Exception as exc:
                    # Provider failed for this column: resolution did not
                    # happen, so the honest value is lookup-failed carrying
                    # the cause — never the column's row-carried owner, which
                    # would convert "could not resolve" into a confident
                    # wrong answer.
                    cause = _owner_failure_cause(exc)
                    state.owner_team_map[col.name] = f"unknown (owner lookup failed: {cause})"
                    resolve_errors.setdefault(cause, []).append(col.name)
                    continue
                if resolved is None or not resolved.strip():
                    # Absence (including the provider's "not in config"
                    # sentinel, which providers return instead of None):
                    # the configured owner is the fallback.
                    state.owner_team_map[col.name] = (
                        _config_owner(col.table) or "unknown (not in config)"
                    )
                else:
                    state.owner_team_map[col.name] = resolved
            summary = summarize_causes(resolve_errors)
            for error, shown in summary.shown:
                owner_warning_parts.append(f"resolve_owner failed for {', '.join(shown)}: {error}")
            if summary.overflow is not None:
                owner_warning_parts.append(summary.overflow)
        else:
            for col in state.candidates:
                # No provider configured: the configured owner team is the
                # fallback; otherwise genuine absence — never the column's
                # row-carried owner.
                state.owner_team_map[col.name] = (
                    _config_owner(col.table) or "unknown (not in config)"
                )

        # Owner provider load failures and duplicate columnName entries
        # must surface as Guard Warning (same defect as column_kind and
        # pii: correct behaviour recorded somewhere nobody reads).
        # The provider reports these itself via the declared OwnerWarningsProvider
        # capability; providers without it are skipped (safe fallback: no
        # warnings, scan continues). See docs/adapter-protocol.md
        # (OwnerProvider) for the unknown owner distinction.
        # Note: the persisted path resolves no oncall individuals, so there
        # is no oncall-failure warning here; live person resolution fails soft
        # (returns None) at render time and never affects the persisted team.
        # Merged here, after the other warnings, to preserve warning order.
        if provides_protocol(self.owner_provider, OwnerWarningsProvider):
            try:
                state.warnings.update(self.owner_provider.get_owner_warnings())
            except Exception as exc:
                # Warning collection failed — check did not happen. Never fail
                # the pipeline: owner data feeds no verdict, so the failure
                # warns with the cause instead of failing the scan.
                logger.warning("Owner warning collection failed: %s", exc)
                owner_warning_parts.append(
                    f"get_owner_warnings failed: {_owner_failure_cause(exc)}"
                )
        if owner_warning_parts:
            # Append to a provider's own owner warning instead of
            # overwriting it.
            detail = "; ".join(owner_warning_parts)
            if "owner" in state.warnings:
                state.warnings["owner"] = f"{state.warnings['owner']}; {detail}"
            else:
                state.warnings["owner"] = detail

    def validate(
        self,
        discovery: Discovery,
        context: GuardContext,
        usage_review_failure: DataSourceFailure | None = None,
        static_failure: DataSourceFailure | None = None,
    ) -> Validation:
        """Validate one discovery: run the guards and decide every column.

        The breaker denominator is `context.total_columns`;
        `build_guard_context()` sets it from the discovery, so in a
        `run()` it always equals the discovered schema size. Direct
        callers may override it on the context to test a denominator
        that differs from the candidate list.

        Args:
            discovery: The discovery to validate.
            context: The guard context built for this discovery.
            usage_review_failure: The usage-review-hook failure, if any.
            static_failure: The static-lineage-hook failure, if any.

        Returns:
            The validation for this table.
        """
        state = _ValidationState(
            discovery=discovery,
            context=context,
            usage_review_failure=usage_review_failure,
            static_failure=static_failure,
        )
        self._run_guards(state)

        self._route_to_review(state)

        self._apply_human_holds(state)

        self._apply_circuit_breaker(state)

        self._collect_warnings_and_failures(state)
        self._resolve_owner_teams(state)
        return Validation(
            funnel=tuple(state.funnel),
            prunable=tuple(state.current),
            kept=tuple(state.all_kept),
            needs_review=tuple(state.needs_review),
            already_scheduled=tuple(state.already_scheduled),
            already_scheduled_sources=dict(state.scheduled_sources),
            guard_results=dict(state.guard_results),
            guard_metadata={name: dict(meta) for name, meta in state.guard_metadata.items()},
            downstream_map={name: tuple(values) for name, values in state.downstream_map.items()},
            owner_team_map=dict(state.owner_team_map),
            halted=state.halted,
            halt_reason=state.halt_reason,
            warnings=dict(state.warnings),
            kept_on_request=tuple(state.kept_on_request),
            data_source_failures=tuple(state.data_source_failures),
        )

    def build_evidence(
        self,
        prunable: list[ColumnMetadata],
        kept: list[ColumnMetadata],
        needs_review: list[ColumnMetadata],
        guard_results: dict[str, GuardResult],
        downstream_map: dict[str, list[str]],
        owner_team_map: dict[str, str | None],
        halted: bool = False,
        already_scheduled: list[ColumnMetadata] | None = None,
        usage_as_of: str | None = None,
        checkpoint_max_as_of: str | None = None,
    ) -> list[EvidenceCard]:
        """Build evidence cards for a validation.

        Args:
            prunable: Columns that passed every guard.
            kept: Columns withheld by a guard, routing, hold, or breaker.
            needs_review: Columns routed to human review.
            guard_results: Guard result per guard name.
            downstream_map: Downstream consumers per column.
            owner_team_map: Owner team per column.
            halted: Whether the circuit breaker halted the run.
            already_scheduled: Columns already on the cleanup list.
            usage_as_of: Newest usage partition, if known.
            checkpoint_max_as_of: Newest ds the checkpoint saw, if known.

        Returns:
            The evidence cards.
        """
        from dataprune.core.evidence import build_evidence_cards

        return build_evidence_cards(
            prunable,
            kept,
            guard_results,
            downstream_map,
            owner_team_map,
            needs_review=needs_review,
            halted=halted,
            already_scheduled=already_scheduled,
            usage_as_of=usage_as_of,
            checkpoint_max_as_of=checkpoint_max_as_of,
        )

    def run(self, table: str, *, clock: ScanClock | None = None) -> PipelineResult:
        """Run the pipeline for one table.

        Args:
            table: Table to run, as configured.
            clock: The scan's clock. The service always passes it;
                None means this call is a one-table scan of its own
                and captures one clock.

        Recording ownership is asymmetric by design (decision, not accident):

        * Success (including halted/circuit-breaker): returns PipelineResult
          but does NOT write a run record itself. The caller records it
          via ``build_run_record`` plus ``save_table_scan``. This
          preserves NOTIFY-before-RECORD ordering and lets a no-notify
          scan still record. If run() also recorded success, the
          record would be written twice (pipeline + caller) and the
          no-notify branching would duplicate.

          Consequence: a library caller using run() without recording
          the result gets no success records — only failures. That is
          intentional; success needs an explicit save, same as notify.

        * Failure (provider raises mid-scan): there is no PipelineResult to hand
          to the caller, so the caller cannot save it. The runs most worth
          keeping are the crashed ones, otherwise "ran and found 0" (empty
          prunable, funnel present, error=None) and "died partway" are
          indistinguishable — neither leaves a record. So on exception,
          if run_store is set, run() attempts to
          write a failure record via RunRecord.from_failure (table,
          adapter, run_id, error=ExcType: msg, failed_stage in
          {discover,validate,evidence}, partial funnel if available) then
          re-raises original exception. CLI still exits non-zero and reports
          the failure.

          If the record write itself fails while handling the crash, original
          exception must survive — inner try/except around the store write ensures no
          masking.

        Successful records have error=None, failed_stage=None and a full funnel;
        failed records have error set, prunable=[], and may have empty/partial
        funnel — byte-distinct by design so a reader not present can tell them
        apart.
        """
        failed_stage = "discover"
        discovered_count: int | None = None
        try:
            discovery = self.discover(table)
            discovered_count = len(discovery.all_columns)
            failed_stage = "validate"
            total = discovered_count
            if clock is None:
                clock = ScanClock.capture()
            guard_context = self.build_guard_context(discovery, clock=clock)
            validation = self.validate(
                discovery,
                guard_context.context,
                guard_context.usage_review_failure,
                guard_context.static_failure,
            )

            prunable = list(validation.prunable)
            kept = list(validation.kept)
            needs_review_meta = list(validation.needs_review)
            already_scheduled_meta = list(validation.already_scheduled)
            guard_results = dict(validation.guard_results)
            guard_metadata = {name: dict(meta) for name, meta in validation.guard_metadata.items()}
            downstream_map = {
                name: list(values) for name, values in validation.downstream_map.items()
            }
            owner_team_map = dict(validation.owner_team_map)
            halted = validation.halted
            halt_reason = validation.halt_reason
            funnel = list(validation.funnel)
            warnings = dict(validation.warnings)
            kept_on_request = list(validation.kept_on_request)

            failed_stage = "evidence"
            evidence_cards = self.build_evidence(
                prunable,
                kept,
                needs_review_meta,
                guard_results,
                downstream_map,
                owner_team_map,
                halted=halted,
                already_scheduled=already_scheduled_meta,
                usage_as_of=discovery.usage_as_of,
                checkpoint_max_as_of=discovery.checkpoint_max_as_of,
            )

            return PipelineResult(
                table=table,
                total_columns=total,
                funnel=funnel,
                evidence_cards=evidence_cards,
                prunable=[c.name for c in prunable],
                kept=[c.name for c in kept],
                needs_review=[c.name for c in needs_review_meta],
                already_scheduled=[c.name for c in already_scheduled_meta],
                already_scheduled_sources=dict(validation.already_scheduled_sources),
                halted=halted,
                halt_reason=halt_reason,
                warnings=warnings,
                guard_metadata=guard_metadata,
                data_source_failures=list(validation.data_source_failures),
                relation_name=discovery.relation_name,
                kept_on_request=kept_on_request,
                usage_as_of=discovery.usage_as_of,
                checkpoint_max_as_of=discovery.checkpoint_max_as_of,
            )
        except Exception as exc:
            # The record step records failed runs too. The runs most worth
            # keeping are the ones that crashed. Record then re-raise — do not
            # swallow, so CLI still exits non-zero and reports the failure.
            # If a record write itself fails, original exception must survive.
            from dataprune.core.runs import RunRecord

            funnel_partial: dict[str, int] = {}
            if discovered_count is not None:
                funnel_partial = {"discovered": discovered_count}

            # Keep error message concise but informative; the caller
            # (cli/app.py) prints the failure, without a traceback for
            # expected dbt errors. A wrapped schema-provider failure
            # already carries its original type in its message, so
            # prefixing the wrapper's type would double it; every
            # other failure keeps the type prefix.
            if type(exc) is AdapterError and exc.__cause__ is not None:
                error_msg = str(exc)
            else:
                error_msg = f"{exc.__class__.__name__}: {exc}"

            rec = RunRecord.from_failure(
                table=table,
                adapter=self.adapter_name,
                run_id=self.run_id,
                error=error_msg,
                failed_stage=failed_stage,
                funnel=funnel_partial,
            )
            if self.run_store is not None:
                try:
                    self.run_store.record(rec)
                except Exception as record_exc:
                    # A lost crash record fails open: emit would work
                    # from the previous clean run. Log it loudly and
                    # retry once, so the latest run is still a crash
                    # and emit refuses.
                    logger.warning(
                        "Failed to record crash run record for '%s': %s",
                        table,
                        record_exc,
                    )
                    if _crash_record_landed(self.run_store, rec):
                        # The row committed and a later save step
                        # raised: retrying would append a second crash
                        # attempt for the same run. The crash is
                        # recorded; skip the retry.
                        logger.info(
                            "Crash run record for '%s' is already stored; skipping retry",
                            table,
                        )
                    else:
                        try:
                            if isinstance(record_exc, UnicodeEncodeError):
                                # The text could not be stored: keep
                                # the first record's error, ASCII-safe.
                                retry_rec = replace(
                                    rec, error=encodable_error_text(rec.error or "")
                                )
                            else:
                                # The text was fine; the store was
                                # only busy (or broken): retry the
                                # identical record, so the stored
                                # error is the original crash.
                                retry_rec = rec
                            self.run_store.record(retry_rec)
                        except Exception as retry_exc:
                            # The store cannot be written at all: the crash
                            # stays unrecorded. The final failure travels
                            # with the original, so the scan reports it in
                            # its one warning line naming the run emit will
                            # use; the trailing raise still raises the
                            # original, unchanged.
                            attach_crash_record_failure(exc, retry_exc)
                            logger.debug(
                                "Failed to record crash run record retry for '%s': %s",
                                table,
                                retry_exc,
                            )
            raise

    def build_run_record(
        self,
        result: PipelineResult,
        evidence_fingerprint: str | None = None,
        synthetic_data: bool = False,
        candidate_commit: str | None = None,
        source_digest: str | None = None,
        adapter_data: Mapping[str, JSONScalar] | None = None,
    ) -> RunRecord:
        """Build the run record for a result, without writing it anywhere.

        The caller saves the one record through the services bundle
        (``save_table_scan``); JSONL is an export format (``runs
        export``), not a second record. Pure: no store writes.
        """
        return RunRecord.from_result(
            result,
            run_id=self.run_id,
            adapter=self.adapter_name,
            cleanup_list_path=self._cleanup_list_path(),
            evidence_fingerprint=evidence_fingerprint,
            synthetic_data=synthetic_data,
            candidate_commit=candidate_commit,
            source_digest=source_digest,
            adapter_data=adapter_data,
        )

    def _cleanup_list_path(self) -> str | None:
        """Cleanup-config path from the provider, or None when unknown."""
        cleanup_path = getattr(self.cleanup_list_provider, "cleanup_list_path", None)
        if not isinstance(cleanup_path, str) or not cleanup_path.strip():
            return None
        return cleanup_path

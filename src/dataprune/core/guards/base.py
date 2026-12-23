# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Base Guard protocol."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Protocol

from dataprune.adapters.protocols import (
    CleanupListProvider,
    LineageProvider,
)
from dataprune.core.busy import is_busy_error
from dataprune.core.models import ColumnMetadata, DataSourceFailure
from dataprune.storage.keep_alive.contract import KeepAliveReader

# Adapter capabilities a guard's subject matter can require. Names mirror the
# provider roles in src/dataprune/adapters/protocols.py. Guards read explicit
# declarations from the context's declared capabilities; NOT APPLICABLE
# fires only when the adapter explicitly declares that capability false — an
# undeclared or merely unwired capability still reads NOT EVALUATED, so emit
# can tell "nothing to check" from "check skipped" without guessing.
KNOWN_ADAPTER_CAPABILITIES: frozenset[str] = frozenset(
    {
        "usage",
        "schema",
        "column_kind",
        "lineage",
        "owner",
        "keep_alive",
        "cleanup_list",
    },
)


def validate_capability_declarations(declared: Mapping[str, bool]) -> dict[str, bool]:
    """Narrow a probed capability map with adapter-declared values; unknown names fail closed."""
    unknown = sorted(k for k in declared if k not in KNOWN_ADAPTER_CAPABILITIES)
    if unknown:
        raise ValueError(
            f"unknown adapter capabilities: {unknown} — known: {sorted(KNOWN_ADAPTER_CAPABILITIES)}",
        )
    return dict(declared)


def disabled_result(
    candidates: list[ColumnMetadata],
    reason: str,
    metadata: dict[str, Any] | None = None,
) -> GuardResult:
    """GuardResult for a disabled guard: everything passes, nothing evaluated."""
    return GuardResult(
        passed=candidates,
        failed=[],
        reasons={c.name: reason for c in candidates},
        metadata={"enabled": False, "evaluated": False, **(metadata or {})},
    )


@dataclass(frozen=True)
class ProviderCall:
    """Outcome of one fail-closed provider call."""

    value: Any = None
    error: str | None = None
    exception: BaseException | None = None
    busy: bool = False


def call_provider(fn: Callable[[], Any], *, want: str) -> ProviderCall:
    """Run one provider call, fail-closed.

    Returns the value on success. On exception, returns the formatted
    error (``f"{want}: {exc}"``), the exception, and whether it is a
    busy error. The caller records the error, keeps the column, and
    marks it not evaluated.

    Args:
        fn: The provider call, with arguments bound.
        want: What the call was for, naming the error.

    Returns:
        The call outcome.
    """
    try:
        return ProviderCall(value=fn())
    except Exception as exc:
        return ProviderCall(
            error=f"{want}: {exc}",
            exception=exc,
            busy=is_busy_error(exc),
        )


def data_source_failures_from_provider_errors(
    check: str,
    provider_errors: dict[str, str],
    candidates: list[ColumnMetadata],
) -> list[DataSourceFailure]:
    """One data-source failure per provider-errors entry.

    Guard convention: any entry in a guard's ``provider_errors`` is a
    data-source failure — the guard called a source it is configured to
    use and that call errored or timed out. NOT APPLICABLE, unknown-by-
    design evidence, and no provider wired never reach ``provider_errors``,
    so they record nothing. The pipeline collects these entries from
    guard metadata into the scan result.
    """
    table_by_column = {c.name: c.table for c in candidates}
    return [
        DataSourceFailure(
            check=check,
            table=table_by_column.get(name, ""),
            columns=[name],
            cause=message,
        )
        for name, message in provider_errors.items()
    ]


def is_checkpoint_ok(status: object, warning: object) -> bool:
    """Whether a recency checkpoint result proves age.

    A result proves age when its status is ``"ok"``, or when it carries
    no status and no warning attribute (``None`` or absent). Any other
    warning value — blank, whitespace-only, or non-string — proves
    nothing: the checkpoint is unavailable. The pipeline and the
    recency guard both use this predicate, so a checkpoint cannot read
    as ok in one and unavailable in the other.

    Args:
        status: The checkpoint result's ``status`` attribute, or ``None``.
        warning: The checkpoint result's ``warning`` attribute, or ``None``.

    Returns:
        Whether the checkpoint proves age.
    """
    if status is not None:
        return status == "ok"
    return warning is None


def validate_regex_list(values: list[str], *, field: str) -> list[str]:
    """Validate every pattern compiles, raising on an invalid one.

    Args:
        values: Patterns to validate.
        field: Config field name, named in the error.

    Returns:
        The patterns, unchanged.

    Raises:
        ValueError: A pattern does not compile, naming the field and pattern.
    """
    for pattern in values:
        try:
            re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid regex in {field}: {pattern!r} ({exc})") from exc
    return values


def coerce_string_list(value: Any, *, want: str) -> list[str]:
    """Coerce a list or tuple of strings to a list.

    A tuple is accepted, converted to a list, matching the checkpoint
    rule. Anything else — str, bytes, dict, set, a generator, or a
    container with a non-string entry — is a malformed answer.

    Args:
        value: The provider answer to check.
        want: What the call was for, naming the error.

    Returns:
        The strings as a list.

    Raises:
        TypeError: The answer is not a list or tuple of strings.
    """
    if isinstance(value, tuple) and all(isinstance(c, str) for c in value):
        return list(value)
    if isinstance(value, list) and all(isinstance(c, str) for c in value):
        return value
    raise TypeError(f"{want} returned {type(value).__name__}, expected list[str] or tuple[str]")


def compile_patterns(
    patterns: Iterable[str],
    *,
    on_invalid: Callable[[str], None],
) -> tuple[list[tuple[str, re.Pattern[str]]], list[str]]:
    """Compile patterns case-insensitively; invalid ones go to ``on_invalid``."""
    valid: list[tuple[str, re.Pattern[str]]] = []
    invalid: list[str] = []
    for pat in patterns:
        try:
            valid.append((pat, re.compile(pat, re.IGNORECASE)))
        except re.error:
            invalid.append(pat)
            on_invalid(pat)
    return valid, invalid


@dataclass
class GuardResult:
    """Result of a guard evaluation over a set of candidate columns."""

    passed: list[ColumnMetadata] = field(default_factory=list)
    failed: list[ColumnMetadata] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)  # column name -> reason
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        """Candidates evaluated, passed plus failed."""
        return len(self.passed) + len(self.failed)


def _today() -> date:
    """Today, read through this module's ``date`` binding at construction.

    The binding is read when a context is built, so a clock patched
    into this module reaches new contexts; the bound ``date.today``
    captured at class definition would not.
    """
    return date.today()


@dataclass(frozen=True)
class GuardContext:
    """Per-table inputs to the guards, built once by the pipeline.

    Only what guards read: the three providers guards call, the
    adapter's declared capabilities, the adapter label, the breaker
    denominator, the discovery facts the usage and recency guards
    need, the review-routing flags, and the two clocks. The
    usage-review-hook failure is not guard input either; the builder
    returns it beside this context.

    Args:
        lineage_provider: Provider for downstream-consumer lookups.
        keep_alive_provider: Provider for keep-alive tag checks.
        cleanup_list_provider: Provider for cleanup-list checks.
        table_spellings: Folded configured spellings naming this table.
        declared_capabilities: Adapter-declared capability narrowing.
        adapter_name: Adapter label, for warnings.
        total_columns: Discovered schema size; breaker denominator.
        usage_as_of: Newest usage partition, if the provider reported one.
        unknown_usage_count: Schema columns absent from usage data.
        unknown_usage_columns: Sample of the unknown-usage columns.
        static_lineage_review: True when usage is static-lineage-only.
        usage_review_reason: Why recorded usage is partial evidence.
        lineage_enabled: Whether the lineage guard is enabled.
        recency_checkpoint: Checkpoint result, if the provider ran one.
        today: Local date, captured once per scan.
        now: Aware UTC instant, captured once per scan.

    The ``today``/``now`` field defaults stay for direct API
    construction only: the pipeline always builds the context with
    the scan's clock, and never relies on the defaults.
    """

    lineage_provider: LineageProvider | None = None
    keep_alive_provider: KeepAliveReader | None = None
    cleanup_list_provider: CleanupListProvider | None = None
    table_spellings: frozenset[str] = frozenset()
    declared_capabilities: Mapping[str, bool] = field(default_factory=dict)
    adapter_name: str | None = None
    total_columns: int = 0
    usage_as_of: str | None = None
    unknown_usage_count: int = 0
    unknown_usage_columns: tuple[str, ...] = ()
    static_lineage_review: bool = False
    usage_review_reason: str | None = None
    lineage_enabled: bool = True
    recency_checkpoint: Any = None
    today: date = field(default_factory=_today)
    now: datetime = field(default_factory=lambda: datetime.now(UTC))


class Guard(Protocol):
    """Protocol that all guards must implement.

    ``route`` declares how the pipeline and evidence handle the
    guard's results: "standard" (failed columns are kept),
    "downstream" (the guard's downstream map merges into the scan),
    "review" (failed columns go to manual review), or "scheduled"
    (failed columns with a recorded source are already scheduled).
    Guards without a special routing read as "standard".
    """

    name: str
    route: str

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: Any,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed."""
        ...

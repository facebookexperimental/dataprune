# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Lineage guard: no downstream consumers allowed."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ConfigDict, Field, StrictBool

from dataprune.adapters._accessors import call_hook
from dataprune.adapters._contract import LineageUnavailableError, LineageUndeterminableError
from dataprune.adapters.protocols import LineageProvider
from dataprune.core.guards.base import (
    GuardContext,
    GuardResult,
    call_provider,
    coerce_string_list,
    data_source_failures_from_provider_errors,
    disabled_result,
)
from dataprune.core.models import ColumnMetadata
from dataprune.core.types import StrictModel


class LineageGuardConfig(StrictModel):
    """Lineage guard configuration.

    Defaults off until a validated source is wired. Disabled reports not
    evaluated; an unavailable provider fails closed. See
    ``docs/adapter-protocol.md`` § ``LineageProvider``.

    Args:
        enabled: Whether the lineage check runs.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = Field(
        default=False,
        description=(
            "Enable lineage check. It defaults off until a validated provider is "
            "configured, fails closed when enabled but unavailable, and emits a "
            "warning when disabled. Adapters that declare it default it on unless explicitly set; "
            "explicit false keeps lineage-unknown columns instead of review."
        ),
    )


@dataclass(frozen=True)
class _LineageVerdict:
    """One column's lineage outcome."""

    verdict: str
    reason: str
    downstream: list[str] | None
    provider_error: str | None = None
    unavailable: bool = False


def _not_applicable_result(candidates: list[ColumnMetadata]) -> GuardResult:
    """Disabled result when the adapter declares no lineage capability."""
    na_reason = (
        "lineage guard disabled and adapter declares no lineage capability"
        " — NOT APPLICABLE: no downstream data exists to check; "
        "see docs/adapter-protocol.md (LineageProvider)"
    )
    return disabled_result(
        candidates,
        "lineage NOT APPLICABLE — no capability",
        metadata={
            "applicable": False,
            "not_applicable_reason": na_reason,
            "evaluated_per_column": {c.name: False for c in candidates},
            "warning": na_reason,
            "downstream_map": {},
            "unavailable": [],
        },
    )


def _not_evaluated_result(candidates: list[ColumnMetadata]) -> GuardResult:
    """Disabled result without a declared no-lineage capability."""
    warning_msg = (
        "lineage guard disabled without a declared no-lineage capability; "
        "lineage NOT EVALUATED, not safe; see docs/configuration.md (lineage_guard)"
    )
    return disabled_result(
        candidates,
        "lineage NOT EVALUATED — guard disabled",
        metadata={
            "warning": warning_msg,
            "not_evaluated": True,
            "downstream_map": {},
            "unavailable": [],
        },
    )


def _no_provider_result(candidates: list[ColumnMetadata]) -> GuardResult:
    """Fail-closed result when enabled but no provider is wired."""
    reason = "lineage unavailable (no provider) — not prunable"
    return GuardResult(
        passed=[],
        failed=list(candidates),
        reasons={c.name: reason for c in candidates},
        metadata={
            "enabled": True,
            "evaluated": False,
            "downstream_map": {},
            "unavailable": [c.name for c in candidates],
        },
    )


def _consumer_label(provider: LineageProvider) -> str:
    """Consumer kind for the static-lineage reason: the provider's label, else neutral."""
    label = getattr(provider, "lineage_consumer_label", None)
    if isinstance(label, str) and label.strip():
        return label.strip()
    return "downstream consumer"


def _classify_column(
    col: ColumnMetadata,
    provider: LineageProvider,
    static_review: bool,
) -> _LineageVerdict:
    """Classify one column by its downstream consumers, fail-closed."""
    # Lambda, not partial: the attribute lookup must happen inside
    # call_provider's try, so a provider without the method fails
    # closed instead of raising.
    call = call_provider(
        lambda: provider.get_downstream_consumers(col.table, col.name),
        want="lineage unavailable",
    )
    if call.error is not None:
        exc = call.exception
        # Undeterminable first: the subclass is also an Unavailable error.
        # By-design gap, not a provider error: no data-source failure.
        if isinstance(exc, LineageUndeterminableError):
            return _LineageVerdict(
                verdict="failed",
                reason=f"lineage unavailable — not prunable ({exc})",
                downstream=None,
                unavailable=True,
            )
        if isinstance(exc, LineageUnavailableError):
            return _LineageVerdict(
                verdict="failed",
                reason=f"lineage unavailable — not prunable ({exc})",
                downstream=None,
                provider_error=f"lineage unavailable ({exc})",
                unavailable=True,
            )
        return _LineageVerdict(
            verdict="failed",
            reason=f"lineage check errored — not prunable ({exc})",
            downstream=None,
            provider_error=f"lineage check errored ({exc})",
            unavailable=True,
        )
    # Validate as list[str] or tuple[str]: a malformed answer is a
    # provider error, like a raise — the column is kept and the failure
    # recorded.
    try:
        consumers = coerce_string_list(call.value, want="get_downstream_consumers")
    except TypeError as exc:
        return _LineageVerdict(
            verdict="failed",
            reason=f"lineage check errored — not prunable ({exc})",
            downstream=None,
            provider_error=f"lineage check errored ({exc})",
            unavailable=True,
        )
    # Informational-only consumers (dbt test nodes): listed on the
    # card but never block. Absence of the capability means no extras.
    # A failing extras hook is a provider error, recorded on the
    # verdict; the verdict itself still rests on the main call.
    extra: list[str] = []
    extra_error: str | None = None
    extra_fn = getattr(provider, "get_non_blocking_consumers", None)
    if callable(extra_fn):
        extra_call = call_provider(
            lambda: call_hook(
                provider, "get_non_blocking_consumers", col.table, col.name, error_type=None
            ),
            want="get_non_blocking_consumers failed",
        )
        if extra_call.error is not None:
            extra_error = extra_call.error
        elif isinstance(extra_call.value, (list, tuple, set)):
            extra = [str(e) for e in extra_call.value]
        else:
            extra_error = (
                "get_non_blocking_consumers returned "
                f"{type(extra_call.value).__name__}, expected list"
            )
    downstream = consumers + [e for e in extra if e not in consumers]
    if not consumers:
        if static_review:
            label = _consumer_label(provider)
            reason = f"not read by any {label}, check warehouse usage before removing"
        else:
            reason = "no downstream consumers"
        return _LineageVerdict(
            verdict="passed",
            reason=reason,
            downstream=downstream,
            provider_error=extra_error,
        )
    return _LineageVerdict(
        verdict="failed",
        reason=f"has {len(consumers)} downstream consumer(s): {', '.join(consumers[:3])}",
        downstream=downstream,
        provider_error=extra_error,
    )


class LineageGuard:
    """Keep columns with downstream consumers."""

    name = "lineage"
    route = "downstream"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: LineageGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: Lineage guard configuration.
            context: Per-table guard inputs; defaults when omitted.

        Returns:
            The guard result.
        """
        lineage_provider: LineageProvider | None = None
        if context is not None:
            lineage_provider = context.lineage_provider

        decl = context.declared_capabilities if context is not None else None
        lineage_declined = isinstance(decl, dict) and decl.get("lineage") is False

        if not config.enabled and lineage_provider is None and lineage_declined:
            return _not_applicable_result(candidates)

        static_review = context.static_lineage_review if context is not None else False
        if not config.enabled:
            return _not_evaluated_result(candidates)

        if lineage_provider is None:
            return _no_provider_result(candidates)

        passed: list[ColumnMetadata] = []
        failed: list[ColumnMetadata] = []
        reasons: dict[str, str] = {}
        downstream_map: dict[str, list[str]] = {}
        # Same convention as keep-alive / cleanup_list: every provider
        # call that errors is a data-source failure, not just an unknown.
        provider_errors: dict[str, str] = {}

        unavailable: list[str] = []

        for col in candidates:
            verdict = _classify_column(col, lineage_provider, static_review)
            if verdict.downstream is not None:
                downstream_map[col.name] = verdict.downstream
            if verdict.provider_error is not None:
                provider_errors[col.name] = verdict.provider_error
            if verdict.unavailable:
                unavailable.append(col.name)
            (passed if verdict.verdict == "passed" else failed).append(col)
            reasons[col.name] = verdict.reason

        return GuardResult(
            passed=passed,
            failed=failed,
            reasons=reasons,
            metadata={
                "enabled": True,
                "evaluated": True,
                "downstream_map": downstream_map,
                "unavailable": unavailable,
                "provider_errors": provider_errors,
                "data_source_failures": data_source_failures_from_provider_errors(
                    "lineage", provider_errors, candidates
                ),
            },
        )

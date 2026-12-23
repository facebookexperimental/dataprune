# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage guard: flags columns queried ≤ N times in window."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import ConfigDict, Field, StrictInt

from dataprune.core.guards.base import GuardContext, GuardResult
from dataprune.core.models import ColumnMetadata
from dataprune.core.types import StrictModel


class UsageGuardConfig(StrictModel):
    """Usage guard configuration.

    Args:
        max_queries: Query counts at or below this are prunable.
        window_days: Usage window in days.
    """

    model_config = ConfigDict(extra="forbid")

    max_queries: StrictInt = Field(
        default=2,
        ge=0,
        description="Max allowed query count in window to be considered prunable",
    )
    # Any window 1..30 is accepted here; whether the adapter serves a
    # given window is the pipeline's check against the adapter's
    # declared supported_usage_windows.
    window_days: StrictInt = Field(default=30, ge=1, le=30, description="Usage window in days")


@dataclass
class _UsageInputs:
    """Context values the usage guard reads."""

    unknown_count: int = 0
    unknown_sample: list[str] = field(default_factory=list)
    static_review: bool = False
    lineage_enabled: bool = True
    review_reason: str | None = None
    usage_as_of: str | None = None


def _read_inputs(context: GuardContext | None) -> _UsageInputs:
    """Context values the usage guard reads, defaulted when omitted."""
    inputs = _UsageInputs()
    if context is None:
        return inputs
    # Context may carry counts from pipeline.discover for warning
    inputs.unknown_count = context.unknown_usage_count or 0
    inputs.unknown_sample = list(context.unknown_usage_columns) or []
    inputs.static_review = context.static_lineage_review
    inputs.lineage_enabled = context.lineage_enabled
    raw_reason = context.usage_review_reason
    if isinstance(raw_reason, str) and raw_reason.strip():
        inputs.review_reason = raw_reason.strip()
    usage_as_of = context.usage_as_of
    if isinstance(usage_as_of, str) and usage_as_of.strip():
        inputs.usage_as_of = usage_as_of.strip()
    return inputs


def _classify_column(col: ColumnMetadata, *, max_q: int, inputs: _UsageInputs) -> tuple[str, str]:
    """Classify one column: (verdict, reason)."""
    # Absent from usage result means UNKNOWN, not zero. Distinguish
    # "source says zero" (explicit 0) from "source didn't mention
    # it" (None). Only the first is a candidate; the second is
    # UNKNOWN and must NOT be prunable (fail closed), as a failed
    # lineage lookup leaves its entry absent rather than [].
    if col.query_count is None:
        if inputs.static_review:
            # Static-lineage source (dbt): unknown is structural, not a
            # signal. Defer to lineage/recency for REVIEW routing; the
            # pipeline never prunes from this path. With lineage
            # disabled there is no REVIEW routing — columns stay kept.
            if inputs.lineage_enabled:
                return (
                    "passed",
                    "usage unknown (static-lineage source) — deferred to "
                    "lineage/recency, never prunable on usage alone",
                )
            return (
                "passed",
                "usage unknown (static-lineage source) — lineage guard disabled, column stays kept",
            )
        return "failed", "usage unknown — not prunable (absent from usage result)"
    if col.query_count <= max_q:
        # A declared review reason names why the recorded count is
        # only partial evidence; the pipeline routes such survivors
        # to REVIEW instead of pruning them.
        if inputs.review_reason is not None:
            return (
                "passed",
                f"low usage: {col.query_count} <= {max_q}; {inputs.review_reason}",
            )
        return "passed", f"low usage: {col.query_count} <= {max_q}"
    return "failed", f"high usage: {col.query_count} > {max_q}"


def _build_metadata(
    *,
    max_q: int,
    window_days: int,
    inputs: _UsageInputs,
    effective_unknown: int,
    effective_sample: list[str],
    deferred: list[str],
) -> dict[str, Any]:
    """Guard metadata, including the unknown-usage warning."""
    metadata: dict[str, Any] = {
        "enabled": True,
        "evaluated": True,
        "max_queries": max_q,
        "window_days": window_days,
    }
    if inputs.review_reason is not None:
        metadata["review_reason"] = inputs.review_reason
    if inputs.usage_as_of is not None:
        metadata["usage_as_of"] = inputs.usage_as_of
    # Emit a Guard Warning when usage is unknown for any column,
    # naming the count: silence let truncated columns ship.
    if effective_unknown > 0:
        sample_str = ", ".join(effective_sample[:10])
        more = (
            f" (+{effective_unknown - len(effective_sample)} more)"
            if effective_unknown > len(effective_sample)
            else ""
        )
        if inputs.static_review:
            if inputs.lineage_enabled:
                metadata["warning"] = (
                    f"usage unknown for {effective_unknown} columns (static-lineage source) — "
                    f"deferred to lineage/recency for REVIEW routing; sample: {sample_str}{more}"
                )
            else:
                metadata["warning"] = (
                    f"usage unknown for {effective_unknown} columns (static-lineage source) — "
                    f"lineage guard disabled, columns stay kept; sample: {sample_str}{more}"
                )
        else:
            metadata["warning"] = (
                f"usage unknown for {effective_unknown} columns — treated as not prunable "
                f"(absent from usage result, not zero); sample: {sample_str}{more}"
            )
        metadata["unknown_usage_count"] = effective_unknown
        if effective_sample:
            metadata["unknown_usage_sample"] = effective_sample
    if deferred:
        metadata["deferred_unknown"] = deferred
    return metadata


class UsageGuard:
    """Flag columns queried at most N times in the window."""

    name = "usage"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: UsageGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: Usage guard configuration.
            context: Per-table guard inputs; defaults when omitted.

        Returns:
            The guard result.
        """
        max_q = config.max_queries
        passed: list[ColumnMetadata] = []
        failed: list[ColumnMetadata] = []
        reasons: dict[str, str] = {}
        unknown_count = 0
        unknown_sample: list[str] = []
        inputs = _read_inputs(context)

        deferred: list[str] = []
        for col in candidates:
            verdict, reasons[col.name] = _classify_column(col, max_q=max_q, inputs=inputs)
            if col.query_count is None:
                unknown_count += 1
                if len(unknown_sample) < 10:
                    unknown_sample.append(col.name)
                if inputs.static_review:
                    deferred.append(col.name)
            (passed if verdict == "passed" else failed).append(col)

        # Prefer context count if available (pipeline.discover counts all schema absent),
        # else use counted unknowns within candidates (which is same set after discover).
        effective_unknown = inputs.unknown_count if inputs.unknown_count else unknown_count
        effective_sample = inputs.unknown_sample if inputs.unknown_sample else unknown_sample
        metadata = _build_metadata(
            max_q=max_q,
            window_days=config.window_days,
            inputs=inputs,
            effective_unknown=effective_unknown,
            effective_sample=effective_sample,
            deferred=deferred,
        )

        return GuardResult(
            passed=passed,
            failed=failed,
            reasons=reasons,
            metadata=metadata,
        )

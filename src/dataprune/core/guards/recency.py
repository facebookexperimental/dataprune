# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recency guard: column must exist > N days to be prunable."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import ConfigDict, Field, StrictInt

from dataprune.core.guards.base import GuardContext, GuardResult, is_checkpoint_ok
from dataprune.core.models import ColumnMetadata, is_valid_proven_age
from dataprune.core.types import StrictModel


class RecencyGuardConfig(StrictModel):
    """Recency guard configuration.

    Args:
        min_age_days: Columns must exist at least this many days.
    """

    model_config = ConfigDict(extra="forbid")

    min_age_days: StrictInt = Field(
        default=90,
        ge=0,
        description="Column must exist at least this many days",
    )


@dataclass
class _Checkpoint:
    """Checkpoint result, validated into typed fields."""

    cols: set[str] | None = None
    as_of: str | None = None
    warning: str | None = None
    status: str | None = None
    max_as_of: str | None = None
    unproven: dict[str, str] = field(default_factory=dict)

    @property
    def unavailable(self) -> bool:
        """Whether the checkpoint is unavailable: it does not prove age."""
        return not is_checkpoint_ok(self.status, self.warning)


def _read_checkpoint(context: GuardContext | None) -> _Checkpoint:
    """Checkpoint result from the context, validated into typed fields."""
    checkpoint = _Checkpoint()
    if context is None:
        return checkpoint
    # Checkpoint result from pipeline.discover.
    result = context.recency_checkpoint
    if result is None:
        return checkpoint
    if hasattr(result, "columns"):
        raw = getattr(result, "columns", None)
        if isinstance(raw, (set, frozenset, list, tuple)):
            checkpoint.cols = set(raw)
    if hasattr(result, "checkpoint_as_of"):
        ds_val = getattr(result, "checkpoint_as_of", None)
        if isinstance(ds_val, str) and ds_val.strip():
            checkpoint.as_of = ds_val.strip()
    if hasattr(result, "warning"):
        checkpoint.warning = getattr(result, "warning", None)
    if hasattr(result, "status"):
        checkpoint.status = getattr(result, "status", None)
    if hasattr(result, "max_as_of"):
        checkpoint.max_as_of = getattr(result, "max_as_of", None)
    if hasattr(result, "unproven_reasons"):
        raw_unproven = getattr(result, "unproven_reasons", None)
        if isinstance(raw_unproven, dict):
            checkpoint.unproven = {str(k): str(v) for k, v in raw_unproven.items()}
    return checkpoint


def _classify_column(
    col: ColumnMetadata,
    *,
    min_age: int,
    ref: date,
    checkpoint: _Checkpoint,
    static_review: bool,
    defer_clause: str,
) -> tuple[str, str, bool, bool]:
    """Classify one column: (verdict, reason, threshold-proven, deferred)."""
    # 1. Checkpoint unavailable first: it must never be overridden by
    #    a proven age. Static-lineage sources warn and continue to
    #    lineage for REVIEW; every other source withholds. Distinguish
    #    from "column absent at checkpoint" (too recent), which always
    #    blocks.
    if checkpoint.unavailable:
        cause = checkpoint.status or "unavailable"
        if static_review:
            return (
                "passed",
                f"recency unknown — checkpoint unavailable ({cause}), warned, {defer_clause}",
                False,
                True,
            )
        # Name the failed path via status/warning. The warning may be
        # non-string (a plugin shape), so stringify before slicing.
        if checkpoint.warning:
            return (
                "failed",
                f"recency unknown — checkpoint unavailable ({cause}): {str(checkpoint.warning)[:200]}",
                False,
                False,
            )
        return (
            "failed",
            f"recency unknown — checkpoint unavailable ({cause}) — not prunable",
            False,
            False,
        )

    # 2. Current checkpoint denies the column: succeeded (status ok) but
    #    absent -> too recent, unless the adapter supplied a truthful
    #    unproven reason (e.g. a DDL-based checkpoint), which renders as
    #    "age unknown" instead.
    # A "too recent: " reason states a known age newer than the
    # cutoff, so it renders as-is: prefixing it with "age
    # unknown: " would claim the age is unknown when it is not.
    # This runs before carried proof: the current checkpoint's refusal
    # always wins over a proven age carried from an earlier scan. A
    # column the checkpoint confirms present is not denied.
    if (checkpoint.cols is None or col.name not in checkpoint.cols) and (
        checkpoint.status == "ok" or (checkpoint.cols is not None and checkpoint.as_of is not None)
    ):
        unproven = checkpoint.unproven.get(col.name)
        if unproven:
            if unproven.startswith("too recent: "):
                return ("failed", unproven, False, False)
            return ("failed", f"age unknown: {unproven}", False, False)
        if checkpoint.as_of:
            return (
                "failed",
                f"too recent: absent at checkpoint ds={checkpoint.as_of} (< {min_age}d) — "
                f"column younger than {min_age} days or never appeared in usage log",
                False,
                False,
            )
        return (
            "failed",
            f"too recent: absent at checkpoint (< {min_age}d) — not in checkpoint partition",
            False,
            False,
        )

    # 3. Carried proof via ColumnMetadata field. Only reached when the
    #    current checkpoint is silent (no confirmation, no denial):
    #    pipeline.discover sets proven_age_ge_days only when the current
    #    checkpoint proves it, and a provider may carry its own proof.
    proven_ge = getattr(col, "proven_age_ge_days", None)
    # The shared predicate excludes bools: True is an int in Python,
    # so a bare isinstance check would let it prove age.
    if is_valid_proven_age(proven_ge) and proven_ge is not None and proven_ge >= min_age:
        threshold_proven = True
        chk = getattr(col, "proven_checkpoint_as_of", None) or checkpoint.as_of
        if chk:
            return (
                "passed",
                f"present at checkpoint ds={chk} (>= {proven_ge}d, threshold {min_age}d)",
                threshold_proven,
                False,
            )
        return (
            "passed",
            f"present at checkpoint (>= {proven_ge}d >= {min_age}d)",
            threshold_proven,
            False,
        )

    # 4. Context-based threshold proven: the current checkpoint confirms
    #    the column present.
    if checkpoint.cols is not None and col.name in checkpoint.cols:
        if checkpoint.as_of:
            return (
                "passed",
                f"present at checkpoint ds={checkpoint.as_of} (>= {min_age}d)",
                True,
                False,
            )
        return ("passed", f"present at checkpoint (>= {min_age}d)", True, False)

    # 5. Exact age path (DuckDB synthetic, or any source with real created_date).
    #    Unknown age warns and continues only for static-lineage
    #    sources; a known young age always blocks.
    if not col.created_date or not col.created_date.strip():
        if static_review:
            return (
                "passed",
                f"recency unknown (created_date missing) — warned, {defer_clause}",
                False,
                True,
            )
        return (
            "failed",
            "recency unknown — not prunable (created_date missing)",
            False,
            False,
        )
    try:
        age = col.age_days(reference=ref)
    except Exception as e:
        if static_review:
            return (
                "passed",
                f"recency unknown ({e}) — warned, {defer_clause}",
                False,
                True,
            )
        return ("failed", f"recency unknown — not prunable ({e})", False, False)
    if age is None:
        if static_review:
            return (
                "passed",
                f"recency unknown (created_date unparsable) — warned, {defer_clause}",
                False,
                True,
            )
        return (
            "failed",
            "recency unknown — not prunable (created_date unparsable)",
            False,
            False,
        )
    if age >= min_age:
        return ("passed", f"old enough: {age}d >= {min_age}d", False, False)
    return ("failed", f"too recent: {age}d < {min_age}d", False, False)


def _build_metadata(
    *,
    min_age: int,
    ref: date,
    checkpoint: _Checkpoint,
    threshold_proven: set[str],
    unknown_deferred: list[str],
    static_review: bool,
    lineage_enabled: bool,
) -> dict[str, Any]:
    """Guard metadata, including the checkpoint warning."""
    meta: dict[str, Any] = {
        "enabled": True,
        "evaluated": True,
        "min_age_days": min_age,
        "reference_date": ref.isoformat(),
    }
    if threshold_proven:
        meta["threshold_proven"] = sorted(threshold_proven)
    if checkpoint.as_of:
        meta["checkpoint_as_of"] = checkpoint.as_of
    if checkpoint.max_as_of:
        meta["max_as_of"] = checkpoint.max_as_of
    if checkpoint.status:
        meta["checkpoint_status"] = checkpoint.status
    # meta["warning"] surfaces in the Guard Warnings table via pipeline.
    if checkpoint.warning:
        # Warn only when unavailable — an absent column is not a warning.
        meta["warning"] = checkpoint.warning
    elif checkpoint.unavailable and checkpoint.status:
        meta["warning"] = f"recency checkpoint unavailable — {checkpoint.status} — recency unknown"
    if unknown_deferred:
        meta["recency_unknown_deferred"] = sorted(unknown_deferred)
        if "warning" not in meta:
            sample = ", ".join(sorted(unknown_deferred)[:10])
            if lineage_enabled:
                meta["warning"] = (
                    f"recency unknown for {len(unknown_deferred)} column(s) "
                    "(static-lineage source) — warned, continuing to lineage "
                    f"for REVIEW; sample: {sample}"
                )
            else:
                meta["warning"] = (
                    f"recency unknown for {len(unknown_deferred)} column(s) "
                    "(static-lineage source) — lineage guard disabled, columns "
                    f"stay kept; sample: {sample}"
                )
    return meta


class RecencyGuard:
    """Keep columns too recent to prune."""

    name = "recency"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: RecencyGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: Recency guard configuration.
            context: Per-table guard inputs; defaults when omitted.

        Returns:
            The guard result.
        """
        min_age = config.min_age_days
        checkpoint = _read_checkpoint(context)
        ref = context.today if context is not None else date.today()

        static_review = context.static_lineage_review if context is not None else False
        lineage_enabled = context.lineage_enabled if context is not None else True
        # With lineage disabled there is no REVIEW routing — columns stay kept.
        defer_clause = (
            "continuing to lineage for REVIEW"
            if lineage_enabled
            else "column stays kept (lineage guard disabled)"
        )

        passed: list[ColumnMetadata] = []
        failed: list[ColumnMetadata] = []
        reasons: dict[str, str] = {}
        threshold_proven: set[str] = set()
        unknown_deferred: list[str] = []

        for col in candidates:
            verdict, reason, proven, deferred_flag = _classify_column(
                col,
                min_age=min_age,
                ref=ref,
                checkpoint=checkpoint,
                static_review=static_review,
                defer_clause=defer_clause,
            )
            if proven:
                threshold_proven.add(col.name)
            if deferred_flag:
                unknown_deferred.append(col.name)
            (passed if verdict == "passed" else failed).append(col)
            reasons[col.name] = reason

        meta = _build_metadata(
            min_age=min_age,
            ref=ref,
            checkpoint=checkpoint,
            threshold_proven=threshold_proven,
            unknown_deferred=unknown_deferred,
            static_review=static_review,
            lineage_enabled=lineage_enabled,
        )

        return GuardResult(
            passed=passed,
            failed=failed,
            reasons=reasons,
            metadata=meta,
        )

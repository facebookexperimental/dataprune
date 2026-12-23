# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Column-kind guard: only physically stored (native) columns are prunable.

Derived columns free no storage, and unknown kinds fail closed. See
``docs/configuration.md`` § ``column_kind_guard``.
"""

from __future__ import annotations

from typing import Any

from pydantic import ConfigDict, Field, StrictBool

from dataprune.core.guards.base import GuardContext, GuardResult, disabled_result
from dataprune.core.models import ColumnMetadata
from dataprune.core.types import StrictModel


class ColumnKindGuardConfig(StrictModel):
    """Column-kind guard configuration.

    Only native columns are prunable; the check defaults on because
    derived filtering is safety-critical.

    Args:
        enabled: Whether the column-kind check runs.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = Field(
        default=True,
        description=(
            "Enable column-kind check — when True, only native columns pass; "
            "derived and unknown-kind columns are kept (do-not-prune). "
            'An adapter without column kinds declares {"column_kind": False} in its '
            "declared capabilities, and the guard reads NOT APPLICABLE; "
            "disabling the guard leaves the check not evaluated and makes emit refuse."
        ),
    )


def _not_applicable_result(
    candidates: list[ColumnMetadata],
    adapter_label: str,
) -> GuardResult:
    """Not-applicable result when the adapter declares no column-kind capability."""
    na_reason = (
        f"{adapter_label} does not expose column kind — NOT APPLICABLE: "
        "no native/derived distinction available; "
        "kind-aware warehouses will have it applied"
    )
    return GuardResult(
        passed=candidates,
        failed=[],
        reasons={
            c.name: "column kind unknown for all columns (adapter without native/derived) — allowed"
            for c in candidates
        },
        metadata={
            "enabled": True,
            "evaluated": False,
            "applicable": False,
            "not_applicable_reason": na_reason,
            "evaluated_per_column": {c.name: False for c in candidates},
            "warning": na_reason,
            "native": 0,
            "derived": 0,
            "unknown": len(candidates),
        },
    )


def _classify_column(col: ColumnMetadata) -> tuple[str, str, str]:
    """Classify one column by kind: verdict, reason, and count bucket."""
    kind_raw = getattr(col, "column_kind", None)
    if kind_raw is None:
        return (
            "failed",
            "column kind unknown (column_kind is None) — not prunable (fail closed; "
            "source did not say, UNKNOWN != native)",
            "unknown",
        )

    kind = str(kind_raw).strip().lower() if isinstance(kind_raw, str) else ""
    if not kind:
        return (
            "failed",
            f"column kind empty/whitespace (raw={kind_raw!r}) — not prunable (fail closed)",
            "unknown",
        )

    if kind == "native":
        return (
            "passed",
            "native column — may be prunable if other guards pass",
            "native",
        )
    if kind == "derived":
        return (
            "failed",
            "derived column — computed at query time, no logging stopped and no storage freed — not prunable",
            "derived",
        )
    return (
        "failed",
        f"column kind unrecognised ({kind_raw!r} -> {kind!r}) — not prunable (fail closed; "
        "only native is prunable)",
        "unknown",
    )


def _build_metadata(
    native_count: int,
    derived_count: int,
    unknown_count: int,
    total: int,
    all_none: bool,
    adapter_label: str,
    declared_column_kind: bool = False,
) -> dict[str, Any]:
    """Guard metadata with the kind counts and the unknown-kind warning."""
    meta: dict[str, Any] = {
        "enabled": True,
        "evaluated": True,
        "native": native_count,
        "derived": derived_count,
        "unknown": unknown_count,
    }
    if unknown_count > 0:
        if all_none and declared_column_kind:
            # The adapter declares kinds present, so an all-unknown
            # result is a source failure, never "kinds don't
            # apply": verdicts stay fail-closed and the warning
            # must not advise declaring the capability false.
            meta["warning"] = (
                f"{adapter_label} declares column kinds but reported none for any column — "
                "every column was kept (fail closed; the adapter's warnings give the reason); "
                f"native={native_count} derived={derived_count} unknown={unknown_count}"
            )
        elif all_none:
            # No kind data for any column: every column kept.
            meta["warning"] = (
                f"{adapter_label} reported no column kind for any column — "
                "every column was kept (fail closed; "
                "source did not say). If kinds don't apply to this adapter, "
                "declare `column_kind: False` so the guard reports NOT APPLICABLE instead; "
                f"native={native_count} derived={derived_count} unknown={unknown_count}"
            )
        else:
            # Partial result — some columns missing kind
            meta["warning"] = (
                f"kind unknown for {unknown_count} of {total} columns — fail closed as kept; "
                f"native={native_count} derived={derived_count} unknown={unknown_count}; "
                f"unknown means source did not say, not native"
            )
    return meta


class ColumnKindGuard:
    """Reject derived columns; unknown kinds fail closed.

    A None kind keeps its column; only an explicit `column_kind: False`
    declaration makes the guard not applicable.
    """

    name = "column_kind"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: ColumnKindGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: Column-kind guard configuration.
            context: Per-table guard inputs; defaults when omitted.

        Returns:
            The guard result.
        """
        if not config.enabled:
            return disabled_result(candidates, "column-kind check disabled")

        adapter_name = context.adapter_name if context is not None else None
        adapter_label = f"{adapter_name} adapter" if adapter_name else "this adapter"

        all_none = (
            all(getattr(c, "column_kind", None) is None for c in candidates)
            if candidates
            else False
        )

        decl = context.declared_capabilities if context is not None else None
        declared_column_kind = isinstance(decl, dict) and decl.get("column_kind") is True

        if all_none:
            # No kind data for any column. This is NOT APPLICABLE only
            # when the adapter explicitly declares the column_kind
            # capability false; otherwise the guard ran and keeps
            # every column fail-closed (a None kind keeps its
            # column), with one warning telling the adapter author
            # to declare the capability.
            declared_na = isinstance(decl, dict) and decl.get("column_kind") is False
            if declared_na:
                return _not_applicable_result(candidates, adapter_label)
            # Fall through to the per-column loop: every None kind fails.

        passed: list[ColumnMetadata] = []
        failed: list[ColumnMetadata] = []
        reasons: dict[str, str] = {}
        counts = {"native": 0, "derived": 0, "unknown": 0}

        for col in candidates:
            verdict, reason, bucket = _classify_column(col)
            (passed if verdict == "passed" else failed).append(col)
            counts[bucket] += 1
            reasons[col.name] = reason

        meta = _build_metadata(
            counts["native"],
            counts["derived"],
            counts["unknown"],
            len(candidates),
            all_none,
            adapter_label,
            declared_column_kind,
        )

        return GuardResult(
            passed=passed,
            failed=failed,
            reasons=reasons,
            metadata=meta,
        )

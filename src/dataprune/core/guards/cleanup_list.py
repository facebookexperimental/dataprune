# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list guard: skip columns already on the cleanup list."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pydantic import ConfigDict, Field, StrictBool

from dataprune.adapters._accessors import call_hook
from dataprune.adapters._contract import provides_protocol
from dataprune.adapters.protocols import (
    CleanupListCoverageProvider,
    CleanupListProvider,
    CleanupListVersionProvider,
)
from dataprune.core.guards.base import (
    GuardContext,
    GuardResult,
    call_provider,
    data_source_failures_from_provider_errors,
    disabled_result,
)
from dataprune.core.models import ColumnMetadata
from dataprune.core.types import StrictModel

logger = logging.getLogger(__name__)


class CleanupListGuardConfig(StrictModel):
    """Cleanup-list guard configuration.

    Args:
        enabled: Whether the cleanup-list check runs.
        columns: Columns already on the cleanup list.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = Field(default=False, description="Enable cleanup-list check")
    columns: list[str] = Field(
        default_factory=list,
        description=(
            "Columns already on the cleanup list (skip to avoid duplicate work). "
            "Each entry is `column` or `<table>.<column>`; when the config lists "
            "more than one table, every entry must name its table"
        ),
    )


def _provider_covers_table(provider: Any, table: str) -> tuple[bool | None, str | None]:
    """Coverage and probe error for one table; None coverage when unknown.

    Only an explicit bool is a coverage decision. Any other value is a
    provider failure: coercing it would read unknown coverage as
    confirmed uncovered.
    """
    if not provides_protocol(provider, CleanupListCoverageProvider):
        return None, None
    call = call_provider(
        lambda: call_hook(provider, "covers_table", table, error_type=None),
        want="covers_table failed",
    )
    if call.error is not None:
        return None, call.error
    if not isinstance(call.value, bool):
        return None, (f"covers_table failed: returned {type(call.value).__name__}, expected bool")
    return call.value, None


def _provider_list_path(provider: Any) -> str:
    """Configured cleanup-list path, for the scheduled verdict's source."""
    # cleanup_list_path first: it is what record() records on the record.
    for attr in ("cleanup_list_path", "config_path"):
        path = getattr(provider, attr, None)
        if isinstance(path, str) and path.strip():
            return path
    return "cleanup config"


def scheduled_source_key(table: str, column: str) -> str:
    """Source-map key for a scheduled column: table and column joined by NUL.

    Table-qualified so the same name on two tables never shares a
    scheduling decision, and a plain string so guard metadata stays
    JSON-safe.
    """
    return f"{table}\x00{column}"


def _coverage_warning(provider: Any, table: str) -> str:
    """Coverage warning for a table the provider has no entries for."""
    if provides_protocol(provider, CleanupListCoverageProvider):
        call = call_provider(
            lambda: call_hook(provider, "coverage_warning", table, error_type=None),
            want="coverage_warning failed",
        )
        if call.error is not None:
            return (
                f"cleanup coverage warning failed for table {table}: {call.error} "
                "— coverage not verified"
            )
        # Display only: a non-string answer reads as absent, never as text.
        if isinstance(call.value, str) and call.value:
            return call.value
    return (
        f"cleanup config has no entries for table {table} — check did not "
        "run for this table; no other table's list was used"
    )


@dataclass
class _CleanupState:
    """Per-column accumulators for one cleanup-list run."""

    passed: list[ColumnMetadata] = field(default_factory=list)
    failed: list[ColumnMetadata] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    version_map: dict[str, str] = field(default_factory=dict)
    provider_errors: dict[str, str] = field(default_factory=dict)
    primary_errors: dict[str, str] = field(default_factory=dict)
    actually_cleaned: set[str] = field(default_factory=set)
    cleaned_source: dict[str, str] = field(default_factory=dict)
    not_applicable_names: set[str] = field(default_factory=set)


def _coverage_tables(
    provider: Any,
    candidates: list[ColumnMetadata],
) -> tuple[set[str], set[str], dict[str, str]]:
    """Tables the provider has no entries for, tables it confirms, and probe errors."""
    uncovered_tables: set[str] = set()
    confirmed_tables: set[str] = set()
    coverage_errors: dict[str, str] = {}
    for table in {col.table for col in candidates}:
        coverage, error = _provider_covers_table(provider, table)
        if error is not None:
            coverage_errors[table] = error
        if coverage is False:
            uncovered_tables.add(table)
        elif coverage is True:
            confirmed_tables.add(table)
    return uncovered_tables, confirmed_tables, coverage_errors


def _is_on_manual_list(
    column: str,
    table: str,
    entries: set[str],
    spellings: frozenset[str],
) -> bool:
    """Whether a column is on the manual list, bare or table-qualified.

    A folded entry matches either bare (``fold(column)``) or qualified
    (``fold(spelling) + "." + fold(column)``) for the scanned table's
    own name or any configured spelling of it. No splitting on dots:
    table names can contain dots, so the full folded entry compares.
    """
    folded_column = column.strip().casefold()
    if folded_column in entries:
        return True
    if f"{table.strip().casefold()}.{folded_column}" in entries:
        return True
    return any(f"{spelling}.{folded_column}" in entries for spelling in spellings)


def _check_column(
    col: ColumnMetadata,
    provider: CleanupListProvider | None,
    already_cleaned_set: set[str],
    confirmed_tables: set[str],
    uncovered_tables: set[str],
    state: _CleanupState,
    spellings: frozenset[str],
) -> None:
    """Check one column against the manual and provider lists, fail-closed."""
    if col.table in uncovered_tables:
        if _is_on_manual_list(col.name, col.table, already_cleaned_set, spellings):
            state.failed.append(col)
            state.actually_cleaned.add(col.name)
            state.reasons[col.name] = (
                "already on the cleanup list (manual list) — skip to avoid duplicate work"
            )
        else:
            state.passed.append(col)
            state.reasons[col.name] = (
                f"cleanup list check not applicable for {col.table} (no cleanup entries)"
            )
            state.not_applicable_names.add(col.name)
        return
    is_cleaned = _is_on_manual_list(col.name, col.table, already_cleaned_set, spellings)
    provider_confirmed = False
    version: str | None = None

    if provider is not None:
        # Lambda, not partial: the attribute lookup must happen inside
        # call_provider's try, so a provider without the method fails
        # closed instead of raising.
        call = call_provider(
            lambda: provider.is_on_cleanup_list(col.table, col.name),
            want="is_on_cleanup_list failed",
        )
        if call.error is not None:
            # Fail-closed: provider error counts as already cleaned.
            state.provider_errors[col.name] = call.error
            state.primary_errors[col.name] = call.error
            logger.warning(
                "Cleanup list is_on_cleanup_list failed for %s: %s — conservatively skipping",
                col.name,
                call.exception,
            )
            is_cleaned = True
        else:
            if not isinstance(call.value, bool):
                # Validate before coercing: a non-bool answer is a
                # provider failure, not "not on the list". A
                # falsy non-bool would otherwise clear the
                # column for pruning with no failure recorded.
                malformed = (
                    "is_on_cleanup_list failed: returned "
                    f"{type(call.value).__name__}, expected bool"
                )
                state.provider_errors[col.name] = malformed
                state.primary_errors[col.name] = malformed
                logger.warning(
                    "Cleanup list is_on_cleanup_list malformed for %s: %s — "
                    "conservatively skipping",
                    col.name,
                    malformed,
                )
                is_cleaned = True
            else:
                if call.value:
                    is_cleaned = True
                    provider_confirmed = True
                # The version decides nothing; call it only if implemented,
                # and only on a well-typed primary answer: the raising
                # path skips it on a primary failure, and a malformed
                # primary already fails closed. A version error must
                # never overwrite an existing primary error.
                if provides_protocol(provider, CleanupListVersionProvider):
                    version_call = call_provider(
                        lambda: provider.get_cleanup_list_version(col.table, col.name),
                        want="get_cleanup_list_version failed",
                    )
                    if version_call.error is not None:
                        if col.name not in state.provider_errors:
                            state.provider_errors[col.name] = version_call.error
                        logger.warning(
                            "Cleanup list get_version failed for %s: %s",
                            col.name,
                            version_call.exception,
                        )
                        version = None
                    else:
                        version = version_call.value

    # Track version only when resolved.
    if version is not None:
        state.version_map[col.name] = version

    if is_cleaned:
        state.failed.append(col)
        err = state.provider_errors.get(col.name, "")
        # Only a primary lookup failure fails closed to KEEP: a
        # confirmed hit whose version lookup failed is still on the
        # list, so it is scheduled with the version unknown.
        if "is_on_cleanup_list failed" in err:
            state.reasons[col.name] = f"cleanup list check failed: {err} — conservatively skipping"
        else:
            state.actually_cleaned.add(col.name)
            key = scheduled_source_key(col.table, col.name)
            ver_str = f" version={version}" if version else ""
            if provider_confirmed:
                # The provider list is the operative removal
                # mechanism, so it wins over the manual list when
                # both name the column.
                state.cleaned_source[key] = _provider_list_path(provider)
                if "get_cleanup_list_version failed" in err:
                    state.reasons[col.name] = (
                        "already on the cleanup list (version unknown)"
                        " — skip to avoid duplicate work"
                    )
                else:
                    state.reasons[col.name] = (
                        f"already on the cleanup list{ver_str} — skip to avoid duplicate work"
                    )
            elif col.table in confirmed_tables:
                state.cleaned_source[key] = "manual list"
                state.reasons[col.name] = (
                    f"already on the cleanup list{ver_str} — skip to avoid duplicate work"
                )
            else:
                state.cleaned_source[key] = "manual list; coverage not verified"
                state.reasons[col.name] = (
                    "already on the cleanup list (manual list; coverage not"
                    f" verified){ver_str} — skip to avoid duplicate work"
                )
    else:
        state.passed.append(col)
        state.reasons[col.name] = "not on the cleanup list"


def _build_warning(
    provider: Any,
    uncovered_tables: set[str],
    base_warning: str | None,
    provider_errors: dict[str, str],
    coverage_errors: dict[str, str] | None = None,
) -> str | None:
    """Combined guard warning from coverage gaps, probe errors, and provider errors."""
    warning = base_warning
    if uncovered_tables:
        coverage_reason = "; ".join(
            _coverage_warning(provider, table) for table in sorted(uncovered_tables)
        )
        logger.warning(coverage_reason)
        warning = f"{coverage_reason}; {warning}" if warning else coverage_reason

    if coverage_errors:
        probe_reason = "; ".join(
            f"cleanup coverage check failed for table {table}: {error} — coverage not verified"
            for table, error in sorted(coverage_errors.items())
        )
        logger.warning(probe_reason)
        warning = f"{probe_reason}; {warning}" if warning else probe_reason

    # Provider errors surface as Guard Warnings, not just metadata.
    if provider_errors:
        err_sample = next(iter(provider_errors.values()))[:200] if provider_errors else ""
        err_warning = (
            f"cleanup list provider errors: {len(provider_errors)} column(s) failed "
            f"lookup, treated as on the cleanup list (fail-closed, withheld); "
            f"sample: {err_sample} — {sorted(provider_errors.keys())[:3]}"
        )
        warning = f"{warning}; {err_warning}" if warning else err_warning
    return warning


def _build_evaluation(
    candidates: list[ColumnMetadata],
    has_source: bool,
    provider_errors: dict[str, str],
    not_applicable_names: set[str],
) -> tuple[dict[str, bool], bool]:
    """Per-column evaluated flags and the guard-level evaluated flag."""
    # Unevaluated unless a source exists; only a primary-check
    # failure marks a column unevaluated.
    evaluated_per_column: dict[str, bool] = {}
    for col in candidates:
        if not has_source:
            evaluated_per_column[col.name] = False
        else:
            err = provider_errors.get(col.name, "")
            # Primary failure is "is_on_cleanup_list failed"; secondary keeps True
            if "is_on_cleanup_list failed" in err:
                evaluated_per_column[col.name] = False
            else:
                evaluated_per_column[col.name] = True
    # Name-keyed map: a name unevaluated for any table reads unevaluated.
    for name in not_applicable_names:
        evaluated_per_column[name] = False

    # Any unevaluated column keeps the guard unevaluated.
    evaluated = has_source and all(evaluated_per_column.values()) if candidates else has_source
    return evaluated_per_column, evaluated


def _build_metadata(
    state: _CleanupState,
    evaluated_per_column: dict[str, bool],
    evaluated: bool,
    warning: str | None,
    candidates: list[ColumnMetadata],
) -> dict[str, Any]:
    """Guard metadata from the run accumulators."""
    meta: dict[str, Any] = {
        "enabled": True,
        "evaluated": evaluated,
        "evaluated_per_column": evaluated_per_column,
        "already_cleaned": sorted(state.actually_cleaned),
        "already_cleaned_source": {
            name: state.cleaned_source[name] for name in sorted(state.cleaned_source)
        },
        "version_map": state.version_map,
        "version_lock_aware": False,
        "provider_errors": state.provider_errors,
        "data_source_failures": data_source_failures_from_provider_errors(
            "cleanup_list", state.primary_errors, candidates
        ),
        "skipped_due_to_error": sorted(state.provider_errors.keys()),
    }
    if warning:
        meta["warning"] = warning
    return meta


class CleanupListGuard:
    """Skip columns already on the cleanup list."""

    name = "cleanup_list"
    route = "scheduled"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: CleanupListGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: Cleanup-list guard configuration.
            context: Per-table guard inputs; defaults when omitted.

        Returns:
            The guard result.
        """
        provider: CleanupListProvider | None = None
        if context is not None:
            provider = context.cleanup_list_provider

        # Casefold + strip so " User_ID " matches user_id.
        already_cleaned_set = {c.strip().casefold() for c in config.columns if c.strip()}
        spellings = context.table_spellings if context is not None else frozenset()
        has_source = provider is not None or bool(already_cleaned_set)
        decl = context.declared_capabilities if context is not None else None
        capability_declined = isinstance(decl, dict) and decl.get("cleanup_list") is False

        if not has_source and capability_declined:
            # No cleanup-config system to check against and the adapter says
            # so explicitly: NOT APPLICABLE, not a skipped check. Warns
            # visibly; emit may allow with warnings.
            na_reason = (
                "cleanup list check has no source and adapter declares no "
                "cleanup_list capability — NOT APPLICABLE: nothing to check against"
            )
            logger.warning(na_reason)
            return GuardResult(
                passed=candidates,
                failed=[],
                reasons={
                    c.name: "cleanup list check not applicable (no source)" for c in candidates
                },
                metadata={
                    "enabled": config.enabled,
                    "evaluated": False,
                    "applicable": False,
                    "not_applicable_reason": na_reason,
                    "evaluated_per_column": {c.name: False for c in candidates},
                    "warning": na_reason,
                },
            )

        if not has_source:
            # No source and no declaration either way: the check did not run.
            not_eval_reason = (
                "cleanup list check has no source — no provider wired and no "
                "columns configured; check did not run and is "
                "recorded as NOT EVALUATED"
            )
            logger.warning(not_eval_reason)
            return GuardResult(
                passed=candidates,
                failed=[],
                reasons={
                    c.name: "cleanup list check not evaluated (no source)" for c in candidates
                },
                metadata={
                    "enabled": config.enabled,
                    "evaluated": False,
                    "evaluated_per_column": {c.name: False for c in candidates},
                    "warning": not_eval_reason,
                },
            )

        if not config.enabled:
            # A runnable check was explicitly disabled: still NOT EVALUATED.
            return disabled_result(candidates, "cleanup list check disabled")

        uncovered_tables, confirmed_tables, coverage_errors = (
            _coverage_tables(provider, candidates) if provider is not None else (set(), set(), {})
        )
        if uncovered_tables and len(uncovered_tables) == len({c.table for c in candidates}):
            na_reason = "; ".join(
                _coverage_warning(provider, table) for table in sorted(uncovered_tables)
            )
            logger.warning(na_reason)
            manual_failed = [
                c
                for c in candidates
                if _is_on_manual_list(c.name, c.table, already_cleaned_set, spellings)
            ]
            manual_failed_names = {c.name for c in manual_failed}
            return GuardResult(
                passed=[c for c in candidates if c not in manual_failed],
                failed=manual_failed,
                reasons={
                    c.name: (
                        "already on the cleanup list (manual list) — skip to avoid duplicate work"
                        if c.name in manual_failed_names
                        else f"cleanup list check not applicable for {c.table} (no cleanup entries)"
                    )
                    for c in candidates
                },
                metadata={
                    "enabled": True,
                    "evaluated": False,
                    "applicable": False,
                    "not_applicable_reason": na_reason,
                    "already_cleaned": sorted(manual_failed_names),
                    # No covered table was evaluated, so nothing is scheduled:
                    # uncovered-table manual hits stay KEEP.
                    "already_cleaned_source": {},
                    "evaluated_per_column": {
                        c.name: c.name in manual_failed_names for c in candidates
                    },
                    "warning": na_reason,
                },
            )

        state = _CleanupState()
        warning: str | None = None
        if provider is None and not already_cleaned_set:
            warning = "cleanup list provider not wired and no columns — guard enabled but no-op"
            logger.warning(warning)

        for col in candidates:
            _check_column(
                col,
                provider,
                already_cleaned_set,
                confirmed_tables,
                uncovered_tables,
                state,
                spellings,
            )

        warning = _build_warning(
            provider, uncovered_tables, warning, state.provider_errors, coverage_errors
        )
        evaluated_per_column, evaluated = _build_evaluation(
            candidates, has_source, state.provider_errors, state.not_applicable_names
        )
        meta = _build_metadata(state, evaluated_per_column, evaluated, warning, candidates)

        return GuardResult(
            passed=state.passed,
            failed=state.failed,
            reasons=state.reasons,
            metadata=meta,
        )

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Critical guard: protect columns via protected columns / patterns."""

from __future__ import annotations

import logging
import re

from pydantic import ConfigDict, Field, field_validator

from dataprune.core.guards.base import (
    GuardContext,
    GuardResult,
    compile_patterns,
    validate_regex_list,
)
from dataprune.core.models import ColumnMetadata
from dataprune.core.types import StrictModel

logger = logging.getLogger(__name__)


class CriticalGuardConfig(StrictModel):
    """Critical guard configuration.

    Args:
        protected_columns: Exact column names that are protected.
        protected_patterns: Regex patterns for protected columns.
    """

    model_config = ConfigDict(extra="forbid")

    @field_validator("protected_patterns")
    @classmethod
    def _validate_regexes(cls, value: list[str]) -> list[str]:
        return validate_regex_list(value, field="protected_patterns")

    protected_columns: list[str] = Field(
        default_factory=list,
        description="Exact column names that are protected",
    )
    protected_patterns: list[str] = Field(
        default_factory=list,
        description="Regex patterns for protected columns",
    )


def _misconfigured_result(
    candidates: list[ColumnMetadata],
    protected_exact: set[str],
    protected_patterns_raw: list[str],
    invalid_patterns: list[str],
    warning_str: str,
) -> GuardResult:
    """Fail-closed result when any protected pattern is invalid."""
    reasons_all = {
        c.name: (
            f"critical guard misconfigured: {warning_str} — "
            "treated as protected (fail-closed, worst outcome prevented)"
        )
        for c in candidates
    }
    return GuardResult(
        passed=[],
        failed=list(candidates),
        reasons=reasons_all,
        metadata={
            "enabled": True,
            "evaluated": True,
            "protected_exact": list(protected_exact),
            "protected_patterns": protected_patterns_raw,
            "matched": {},
            "invalid_patterns": invalid_patterns,
            "warning": warning_str,
        },
    )


def _classify_column(
    col: ColumnMetadata,
    protected_exact: set[str],
    valid_patterns: list[tuple[str, re.Pattern[str]]],
) -> tuple[str, str, str | None]:
    """Classify one column: verdict, reason, and the match that protected it."""
    if col.name.casefold() in protected_exact:
        return ("failed", f"protected exact match: {col.name}", f"exact:{col.name}")
    for pat_str, pat_re in valid_patterns:
        if pat_re.search(col.name):
            return ("failed", f"protected pattern '{pat_str}' matched", pat_str)
    return ("passed", "not in protected list", None)


class CriticalGuard:
    """Protect columns named by the protected list or patterns."""

    name = "critical"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: CriticalGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: Critical guard configuration.
            context: Per-table guard inputs; unused by this guard.

        Returns:
            The guard result.
        """
        # Protected columns block; exact-match casefolded, originals kept for metadata.
        protected_exact_raw = set(config.protected_columns)
        protected_exact = {c.casefold() for c in protected_exact_raw}
        protected_patterns_raw = list(config.protected_patterns)

        # Keep (pattern, compiled) pairs; case-insensitive, warehouses fold case.
        valid_patterns, invalid_patterns = compile_patterns(
            protected_patterns_raw,
            on_invalid=lambda pat: logger.warning("Invalid critical regex skipped: %s", pat),
        )

        # Fail-closed: any invalid pattern withholds everything — it may have been protection.
        if invalid_patterns:
            warning_str = f"invalid protected patterns (fail-closed, all columns withheld as protected): {invalid_patterns}"
            logger.warning(warning_str)
            return _misconfigured_result(
                candidates,
                protected_exact,
                protected_patterns_raw,
                invalid_patterns,
                warning_str,
            )

        passed: list[ColumnMetadata] = []
        failed: list[ColumnMetadata] = []  # failed means protected, should NOT be pruned
        reasons: dict[str, str] = {}
        matched: dict[str, str] = {}

        for col in candidates:
            verdict, reason, match = _classify_column(col, protected_exact, valid_patterns)
            (passed if verdict == "passed" else failed).append(col)
            reasons[col.name] = reason
            if match is not None:
                matched[col.name] = match

        return GuardResult(
            passed=passed,
            failed=failed,
            reasons=reasons,
            metadata={
                "enabled": True,
                "evaluated": True,
                "protected_exact": list(protected_exact),
                "protected_patterns": protected_patterns_raw,
                "matched": matched,
                "invalid_patterns": invalid_patterns,
            },
        )

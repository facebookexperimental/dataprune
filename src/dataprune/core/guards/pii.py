# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""PII/compliance guard: flag columns matching PII-name patterns for manual review.

Runs last in the guard funnel (after critical); flagged columns go to
review, never auto-prune. Fail-closed: any invalid include pattern withholds
every candidate for review, and invalid exclude patterns are ignored so
columns stay flagged.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ConfigDict, Field, StrictBool, field_validator

from dataprune.core.guards.base import (
    GuardContext,
    GuardResult,
    compile_patterns,
    disabled_result,
    validate_regex_list,
)
from dataprune.core.models import ColumnMetadata
from dataprune.core.types import StrictModel

logger = logging.getLogger(__name__)


class PIIGuardConfig(StrictModel):
    """PII guard configuration.

    Args:
        enabled: Whether the PII check runs.
        patterns: Include patterns; matches route to manual review.
        exclude_patterns: Exclude patterns; each suppresses only the
            token it explains.
    """

    model_config = ConfigDict(extra="forbid")

    @field_validator("patterns")
    @classmethod
    def _validate_include_patterns(cls, value: list[str]) -> list[str]:
        return validate_regex_list(value, field="patterns")

    @field_validator("exclude_patterns")
    @classmethod
    def _validate_exclude_patterns(cls, value: list[str]) -> list[str]:
        return validate_regex_list(value, field="exclude_patterns")

    enabled: StrictBool = Field(default=True, description="Enable PII/compliance check")
    # `.*pii.*` belongs to critical_guard (KEEP); this guard flags
    # email/phone/ssn/address for REVIEW.
    # An exclude suppresses only the token(s) it explains:
    # `ip_address_email` stays flagged via `email`.
    # Core = longest literal: an ip_address include classifies as address
    # and the default excludes cancel it; a standalone IP include must
    # use (^|_)ip(_|$).
    patterns: list[str] = Field(
        default_factory=lambda: [
            r"(^|_)email(_|$)",
            r"(^|_)phone(_|$)",
            r"(^|_)ssn(_|$)",
            r"(^|_)address(_|$)",
        ],
        description=(
            "Include patterns — token-boundary anchored (^|_)TOKEN(_|$) with IGNORECASE. "
            "Matches exact, prefix, suffix, and middle tokens like `user_phone_number` or "
            "`home_address_line1`, but not substrings without underscore boundaries like "
            "`myemail`, `email2`, `addressable`, or `paid_amount` (same as `.*_id$` vs `_id`). "
            "If an include matches but an exclude explains that specific token, that token "
            "is suppressed; other tokens still drive a flag (e.g., ip_address_email → email "
            "still flagged). An invalid regex is a config error at load; in the guard any "
            "invalid include withholds every candidate."
        ),
    )
    exclude_patterns: list[str] = Field(
        default_factory=lambda: [
            r"(^|_)ip_address(_|$)",
            r"(^|_)mac_address(_|$)",
        ],
        description=(
            "Exclude patterns — token-level denylist. Each exclude explains only the PII "
            "token(s) it contains: `ip_address` and `mac_address` explain the `address` token "
            "because they are not postal addresses; IP itself is outside this guard's declared "
            "scope (email/phone/ssn/address) and still personal data under GDPR (hash = "
            "pseudonymised). They do NOT suppress other tokens, so `ip_address_email` remains "
            "flagged via `email`. Exclude wins only for the token it explains. An invalid "
            "regex is a config error at load; in the guard an invalid exclude is ignored so "
            "the column stays flagged (fail-closed safe)."
        ),
    )


_PII_TOKENS = ["email", "phone", "ssn", "address"]


def _extract_core(pat_str: str) -> str:
    """Longest literal token in a pattern."""
    # Extract longest [a-z]+(?:_[a-z]+)* token, e.g. "(^|_)ip_address(_|$)" -> "ip_address"
    cands = [m.group(0) for m in re.finditer(r"[A-Za-z]+(?:_[A-Za-z]+)*", pat_str)]
    if not cands:
        return pat_str.lower()
    return max(cands, key=len).lower()


def _build_exclude_infos(
    valid_excludes: list[tuple[str, re.Pattern[str]]],
) -> list[dict[str, Any]]:
    """Per-exclude core and explained tokens."""
    infos: list[dict[str, Any]] = []
    for pat_str, pat_re in valid_excludes:
        core = _extract_core(pat_str)
        explains = {t for t in _PII_TOKENS if t in core.lower()}
        infos.append(
            {"pat_str": pat_str, "pat_re": pat_re, "core": core, "explains": explains},
        )
    return infos


def _ineffective_excludes(exclude_infos: list[dict[str, Any]]) -> list[str]:
    """Excludes explaining no PII token (they would silently never match)."""
    ineffective: list[str] = []
    for einfo in exclude_infos:
        if not einfo["explains"]:
            ineffective.append(einfo["pat_str"])
            logger.warning(
                "Ineffective PII exclude pattern (explains no PII token): %s",
                einfo["pat_str"],
            )
    return ineffective


def _misconfiguration_warning(
    invalid_patterns: list[str],
    invalid_exclude_patterns: list[str],
    ineffective_exclude_patterns: list[str],
) -> str:
    """Combined warning for the no-valid-include-patterns fail-closed path."""
    parts: list[str] = []
    if invalid_patterns:
        parts.append(
            f"invalid include patterns (fail-closed, all columns withheld as REVIEW): {invalid_patterns}",
        )
    else:
        parts.append(
            "include patterns empty while guard enabled — fail-closed, all columns withheld as REVIEW",
        )
    if invalid_exclude_patterns:
        parts.append(
            f"invalid exclude patterns ignored (fail-closed safe): {invalid_exclude_patterns}",
        )
    if ineffective_exclude_patterns:
        parts.append(
            f"ineffective exclude patterns (explain no PII token): {ineffective_exclude_patterns}",
        )
    return "; ".join(parts) if parts else "PII guard has no valid patterns"


def _misconfigured_result(
    candidates: list[ColumnMetadata],
    config: PIIGuardConfig,
    invalid_patterns: list[str],
    invalid_exclude_patterns: list[str],
    ineffective_exclude_patterns: list[str],
    warning: str,
) -> GuardResult:
    """Fail-closed result when no include pattern is valid."""
    logger.warning(warning)
    reasons_all = {
        c.name: (
            f"PII guard misconfigured: {warning} — "
            "treated as needs review (fail-closed, worst outcome prevented)"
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
            "patterns": config.patterns,
            "exclude_patterns": config.exclude_patterns,
            "matched": {},
            "excluded": {},
            "excluded_matches": {},
            "needs_manual_review": True,
            "invalid_patterns": invalid_patterns,
            "invalid_exclude_patterns": invalid_exclude_patterns,
            "ineffective_exclude_patterns": ineffective_exclude_patterns,
            "warning": warning,
        },
    )


def _build_include_infos(
    valid_patterns: list[tuple[str, re.Pattern[str]]],
) -> list[dict[str, Any]]:
    """Per-include core and the PII token it drives."""
    include_infos: list[dict[str, Any]] = []
    for pat_str, pat_re in valid_patterns:
        core = _extract_core(pat_str)
        token = core if core in _PII_TOKENS else next((t for t in _PII_TOKENS if t in core), core)
        include_infos.append(
            {"pat_str": pat_str, "pat_re": pat_re, "core": core, "token": token},
        )
    return include_infos


def _token_span(span: tuple[int, int], match_text: str) -> tuple[int, int]:
    """A match span trimmed to its token text.

    Patterns anchor a token with ``(^|_)`` / ``(_|$)``; the consumed
    boundary underscore is not part of the token, so matches that
    only share it do not cover the same token. ``^`` and ``$``
    consume nothing. Strip every leading/trailing underscore: a
    token's own text never starts or ends with the separator.
    """
    start, end = span
    leading = len(match_text) - len(match_text.lstrip("_"))
    trailing = len(match_text) - len(match_text.rstrip("_"))
    if leading + trailing >= len(match_text):
        return (start, start)
    return (start + leading, end - trailing)


def _span_contains(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    """Whether ``inner`` lies entirely inside ``outer``."""
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _iter_matches(pat_re: re.Pattern[str], name: str) -> list[re.Match[str]]:
    """All pattern occurrences, including ones sharing a boundary underscore.

    ``finditer`` consumes the trailing ``(_|$)`` underscore, so a
    token after it — ``mac_address_address`` — never matches. Advance
    one past each match start instead: the shared underscore can
    then begin the next occurrence.
    """
    matches: list[re.Match[str]] = []
    pos = 0
    while pos <= len(name):
        match = pat_re.search(name, pos)
        if match is None:
            break
        matches.append(match)
        pos = match.start() + 1
    return matches


@dataclass(frozen=True)
class _PIIVerdict:
    """One column's PII outcome."""

    verdict: str
    reason: str
    matched: str | None = None
    excluded: str | None = None
    excluded_match: dict[str, str] | None = None


def _classify_column(
    col: ColumnMetadata,
    include_infos: list[dict[str, Any]],
    exclude_infos: list[dict[str, Any]],
) -> _PIIVerdict:
    """Classify one column by PII include and exclude occurrences."""
    # Find ALL include occurrences (not just the first), with spans.
    include_occs: list[dict[str, Any]] = []
    for info in include_infos:
        for m in _iter_matches(info["pat_re"], col.name):
            include_occs.append(
                {
                    "pat_str": info["pat_str"],
                    "token": info["token"],
                    "core": info["core"],
                    "span": m.span(),
                    "token_span": _token_span(m.span(), m.group(0)),
                    "match_text": m.group(0),
                },
            )

    if not include_occs:
        return _PIIVerdict(verdict="passed", reason="no PII pattern matched")

    # Find ALL exclude occurrences, with spans.
    exclude_occs: list[dict[str, Any]] = []
    for einfo in exclude_infos:
        for m in _iter_matches(einfo["pat_re"], col.name):
            exclude_occs.append(
                {
                    "pat_str": einfo["pat_str"],
                    "core": einfo["core"],
                    "explains": einfo["explains"],
                    "span": m.span(),
                    "token_span": _token_span(m.span(), m.group(0)),
                    "match_text": m.group(0),
                },
            )

    explained_occs: list[dict[str, Any]] = []
    uncovered_occs: list[dict[str, Any]] = []

    for inc in include_occs:
        is_explained = False
        explaining_exclude: dict[str, Any] | None = None
        for exc in exclude_occs:
            # Explained only when the include token sits inside the
            # exclude token: sharing a boundary underscore is not
            # coverage of the token itself.
            if inc["token"] in exc["explains"] and _span_contains(
                exc["token_span"], inc["token_span"]
            ):
                is_explained = True
                explaining_exclude = exc
                break
        if is_explained:
            explained_occs.append({**inc, "explained_by": explaining_exclude})
        else:
            uncovered_occs.append(inc)

    if not uncovered_occs:
        # All PII tokens explained by excludes — fully suppressed; keep first for audit.
        first = explained_occs[0] if explained_occs else include_occs[0]
        exp_by = first.get("explained_by") if isinstance(first, dict) else None
        exclude_pat = (
            exp_by["pat_str"] if exp_by else (exclude_occs[0]["pat_str"] if exclude_occs else "")
        )
        return _PIIVerdict(
            verdict="passed",
            reason=(
                f"PII pattern '{first['pat_str']}' matched but suppressed by "
                f"exclude '{exclude_pat}' — not flagged"
            ),
            excluded=exclude_pat,
            excluded_match={"include": first["pat_str"], "exclude": exclude_pat},
        )
    # An unexplained token must be flagged; the first
    # uncovered one drives the reason.
    driver = uncovered_occs[0]
    suppressed_tokens = sorted({e["token"] for e in explained_occs})
    suppressed_info = ""
    if suppressed_tokens:
        excl_pats = sorted(
            {e["explained_by"]["pat_str"] for e in explained_occs if e.get("explained_by")},
        )
        suppressed_info = (
            f" (suppressed: {', '.join(suppressed_tokens)} via {', '.join(excl_pats)})"
        )
    return _PIIVerdict(
        verdict="failed",
        reason=(
            f"PII token '{driver['token']}' matched via pattern '{driver['pat_str']}'"
            f"{suppressed_info} — needs manual review"
        ),
        matched=driver["pat_str"],
    )


def _build_metadata(
    config: PIIGuardConfig,
    matched: dict[str, str],
    excluded: dict[str, str],
    excluded_matches: dict[str, dict[str, str]],
    invalid_exclude_patterns: list[str],
    ineffective_exclude_patterns: list[str],
) -> dict[str, Any]:
    """Guard metadata with the skipped-pattern warnings."""
    # Invalid includes never reach here: any one returns the
    # misconfigured result. Surface skipped patterns in Guard
    # Warnings so misconfigurations stay visible.
    warning_parts: list[str] = []
    if invalid_exclude_patterns:
        warning_parts.append(
            f"invalid exclude patterns skipped (fail-closed safe, ignored): {invalid_exclude_patterns}",
        )
    if ineffective_exclude_patterns:
        warning_parts.append(
            f"ineffective exclude patterns (explain no PII token): "
            f"{ineffective_exclude_patterns} — pattern explains none of "
            f"{_PII_TOKENS}, so it will never suppress anything; "
            "it stays in config but is reported as ineffective",
        )

    meta: dict[str, Any] = {
        "enabled": True,
        "evaluated": True,
        "patterns": config.patterns,
        "exclude_patterns": config.exclude_patterns,
        "matched": matched,
        "excluded": excluded,
        "excluded_matches": excluded_matches,
        "needs_manual_review": True,
        "invalid_patterns": [],
        "invalid_exclude_patterns": invalid_exclude_patterns,
        "ineffective_exclude_patterns": ineffective_exclude_patterns,
    }
    if warning_parts:
        meta["warning"] = "; ".join(warning_parts)
    return meta


class PIIGuard:
    """Flag columns matching PII-name patterns for manual review."""

    name = "pii"
    route = "review"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: PIIGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: PII guard configuration.
            context: Per-table guard inputs; unused by this guard.

        Returns:
            The guard result.
        """
        if not config.enabled:
            return disabled_result(candidates, "PII check disabled")

        # Keep (pattern, compiled) pairs so invalid patterns can't misattribute matches.
        # Case-insensitive: warehouses fold case.
        valid_patterns, invalid_patterns = compile_patterns(
            config.patterns,
            on_invalid=lambda pat: logger.warning("Invalid PII regex skipped: %s", pat),
        )

        # Fail-closed: ignore invalid exclude, column stays flagged.
        valid_excludes, invalid_exclude_patterns = compile_patterns(
            config.exclude_patterns,
            on_invalid=lambda pat: logger.warning("Invalid PII exclude regex skipped: %s", pat),
        )

        # Token-level scoping: an exclude suppresses only the token(s) it explains.
        # Precompute per-exclude cores even with no includes, so
        # ineffective-exclude warnings still fire.
        exclude_infos = _build_exclude_infos(valid_excludes)
        ineffective_exclude_patterns = _ineffective_excludes(exclude_infos)

        # Invalid patterns must surface in Guard Warnings (pipeline renders meta["warning"]).
        # Fail-closed: any invalid include pattern withholds everything — it may have
        # been the pattern that would have detected PII.
        if invalid_patterns or not valid_patterns:
            # Silently passing would put PII on the prune list (worst outcome).
            warning = _misconfiguration_warning(
                invalid_patterns,
                invalid_exclude_patterns,
                ineffective_exclude_patterns,
            )
            return _misconfigured_result(
                candidates,
                config,
                invalid_patterns,
                invalid_exclude_patterns,
                ineffective_exclude_patterns,
                warning,
            )

        # Precompute include infos (only reachable with valid patterns).
        include_infos = _build_include_infos(valid_patterns)

        passed: list[ColumnMetadata] = []
        failed: list[ColumnMetadata] = []
        reasons: dict[str, str] = {}
        matched: dict[str, str] = {}
        excluded: dict[str, str] = {}  # fully suppressed -> which exclude
        excluded_matches: dict[str, dict[str, str]] = {}  # audit for fully suppressed

        for col in candidates:
            verdict = _classify_column(col, include_infos, exclude_infos)
            (passed if verdict.verdict == "passed" else failed).append(col)
            reasons[col.name] = verdict.reason
            if verdict.matched is not None:
                matched[col.name] = verdict.matched
            if verdict.excluded is not None:
                excluded[col.name] = verdict.excluded
            if verdict.excluded_match is not None:
                excluded_matches[col.name] = verdict.excluded_match

        meta = _build_metadata(
            config,
            matched,
            excluded,
            excluded_matches,
            invalid_exclude_patterns,
            ineffective_exclude_patterns,
        )

        return GuardResult(
            passed=passed,
            failed=failed,
            reasons=reasons,
            metadata=meta,
        )

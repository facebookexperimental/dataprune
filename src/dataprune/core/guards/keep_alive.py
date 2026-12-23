# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Keep-Alive guard: check for explicit keep-alive tags with optional expiry."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from pydantic import ConfigDict, Field, StrictBool

from dataprune.adapters._accessors import call_hook
from dataprune.adapters._contract import provides_protocol
from dataprune.adapters.protocols import KeepAliveLockState
from dataprune.core.expiry import date_only_expiry_instant, parse_expiry_value
from dataprune.core.guards.base import (
    GuardContext,
    GuardResult,
    call_provider,
    data_source_failures_from_provider_errors,
    disabled_result,
)
from dataprune.core.models import (
    ColumnMetadata,
    KeepAliveTag,
    extract_raw_expiry_value,
    unknown_tag_keys,
)
from dataprune.core.types import StrictModel
from dataprune.storage.keep_alive.contract import KeepAliveReader

logger = logging.getLogger(__name__)


class KeepAliveGuardConfig(StrictModel):
    """Keep-alive guard configuration.

    Args:
        enabled: Whether the keep-alive tag check runs.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool = Field(default=True, description="Enable keep-alive tag check")


def _tag_expiry_order_key(d: datetime | date) -> datetime:
    """Order key for tag expiries: dates rank by the instant they lapse.

    A date-only expiry D lapses at D+1 12:00 UTC (the shared
    Anywhere-on-Earth rule), so it outranks any datetime hold that ends
    before then.
    """
    if isinstance(d, datetime):
        return d
    return date_only_expiry_instant(d)


def _redacted_tag(raw: Any) -> Any:
    """A raw tag with `owner` removed; the stored tag is untouched.

    `owner` is not a reason and must not reach reports; `actor`
    (who placed the hold) still shows where the reason names it.
    """
    if isinstance(raw, dict):
        return {k: v for k, v in raw.items() if k != "owner"}
    return raw


def _display_tags(raw_tags: list[Any]) -> str:
    """Reason-text rendering of raw tags with `owner` removed."""
    shown = [_redacted_tag(tag) for tag in raw_tags]
    return f" tags={shown}" if shown else ""


@dataclass
class _FetchState:
    """Mutable fetch bookkeeping across one guard run."""

    provider_errors: dict[str, str] = field(default_factory=dict)
    logged_provider_errors: set[str] = field(default_factory=set)
    busy_text: str | None = None
    busy_failed: str | None = None
    skipped: list[str] = field(default_factory=list)


def _resolve_clocks(context: GuardContext | None) -> tuple[date, datetime]:
    """Reference date and instant for expiry checks, from the injected clocks.

    Direct calls without a context read the live clock; the pipeline
    always passes a context built with the scan's clock.
    """
    reference_date = context.today if context is not None else date.today()
    now = context.now if context is not None else datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    return reference_date, now


def _fetch_column(
    col: ColumnMetadata,
    provider: KeepAliveReader,
    state: _FetchState,
) -> tuple[bool, list[Any]]:
    """Fetch one column's hold verdict and raw tags, fail-closed."""
    is_keep = False
    raw_tags: list[Any] = []
    if state.busy_text is not None:
        state.provider_errors[col.name] = (
            f"is_keep_alive not attempted: store busy ({state.busy_text})"
        )
        state.skipped.append(col.name)
        is_keep = True
    else:
        # Lambda, not partial: the attribute lookup must happen inside
        # call_provider's try, so a provider without the method fails
        # closed instead of raising.
        call = call_provider(
            lambda: call_hook(provider, "is_keep_alive", col.table, col.name, error_type=None),
            want="is_keep_alive failed",
        )
        if call.error is not None:
            # Fail-closed: provider error → conservatively
            # treat as keep-alive (do NOT prune)
            # A busy error is named as such: the grouped summary
            # shows the first cause, and "store busy" must read
            # as busy, not as a generic failure.
            if call.busy:
                state.provider_errors[col.name] = (
                    f"is_keep_alive failed: store busy ({call.exception})"
                )
            else:
                state.provider_errors[col.name] = call.error
            if str(call.exception) not in state.logged_provider_errors:
                state.logged_provider_errors.add(str(call.exception))
                logger.warning(
                    "KeepAlive is_keep_alive failed for %s: %s — conservatively keeping",
                    col.name,
                    call.exception,
                )
            is_keep = True
            if call.busy:
                state.busy_text = str(call.exception)
                if state.busy_failed is None:
                    state.busy_failed = col.name
        else:
            is_keep = call.value
        # Validate before coercing: a non-bool answer is a
        # provider failure, not "not held". A falsy non-bool
        # (None, 0, "") would otherwise prune the column with
        # no failure recorded.
        if col.name not in state.provider_errors and not isinstance(is_keep, bool):
            malformed = f"is_keep_alive returned {type(is_keep).__name__}, expected bool"
            state.provider_errors[col.name] = malformed
            if malformed not in state.logged_provider_errors:
                state.logged_provider_errors.add(malformed)
                logger.warning(
                    "KeepAlive is_keep_alive malformed for %s: %s — conservatively keeping",
                    col.name,
                    malformed,
                )
            is_keep = True
        # Fetch tags even when is_keep is False: providers report an
        # all-expired tag set as not keep-alive, so fetching only on
        # True would make expired tags invisible (no warning, reason
        # claims "no keep-alive tag"). A fetch failure fails closed.
        if col.name not in state.provider_errors:
            get_tags = getattr(provider, "get_keep_alive_tags", None)
            if callable(get_tags):
                fetched_call = call_provider(
                    lambda: call_hook(
                        provider, "get_keep_alive_tags", col.table, col.name, error_type=None
                    ),
                    want="get_keep_alive_tags failed",
                )
                if fetched_call.error is None:
                    fetched = fetched_call.value
                    if not isinstance(fetched, list):
                        malformed_tags = (
                            f"get_keep_alive_tags returned {type(fetched).__name__}, expected list"
                        )
                        state.provider_errors[col.name] = malformed_tags
                        if malformed_tags not in state.logged_provider_errors:
                            state.logged_provider_errors.add(malformed_tags)
                            logger.warning(
                                "KeepAlive get_tags malformed for %s: %s — conservatively keeping",
                                col.name,
                                malformed_tags,
                            )
                        raw_tags = []
                    else:
                        raw_tags = fetched
                else:
                    if fetched_call.busy:
                        state.provider_errors[col.name] = (
                            f"get_keep_alive_tags failed: store busy ({fetched_call.exception})"
                        )
                    else:
                        state.provider_errors[col.name] = fetched_call.error
                    if str(fetched_call.exception) not in state.logged_provider_errors:
                        state.logged_provider_errors.add(str(fetched_call.exception))
                        logger.warning(
                            "KeepAlive get_tags failed for %s: %s — conservatively keeping",
                            col.name,
                            fetched_call.exception,
                        )
                    raw_tags = []
                    if fetched_call.busy:
                        state.busy_text = str(fetched_call.exception)
                        if state.busy_failed is None:
                            state.busy_failed = col.name
    return is_keep, raw_tags


def _parse_tags(
    col: ColumnMetadata,
    raw_tags: list[Any],
    reference_date: date,
    now: datetime,
) -> tuple[list[KeepAliveTag], list[KeepAliveTag], list[dict[str, Any]], list[str], set[str]]:
    """Parse raw tags into valid/expired/invalid, plus parse errors and unknown keys."""
    valid: list[KeepAliveTag] = []
    expired: list[KeepAliveTag] = []
    invalid: list[dict[str, Any]] = []
    expiry_parse_errors: list[str] = []
    unknown_keys: set[str] = set()
    for rt in raw_tags:
        # Detect malformed expiry: expiry key was provided but unparsable
        found_raw, raw_expiry_val = extract_raw_expiry_value(rt)
        parsed_expiry = parse_expiry_value(raw_expiry_val) if found_raw else None
        is_invalid_expiry = False
        if found_raw and parsed_expiry is None:
            # found=True guarantees raw was non-empty/non-None,
            # so this is truly unparsable
            is_invalid_expiry = True
            invalid.append(
                {
                    "raw_tag": rt if isinstance(rt, dict) else str(rt),
                    "raw_expiry": str(raw_expiry_val),
                    "reason": f"unparsable expiry value: {raw_expiry_val!r}",
                },
            )
            expiry_parse_errors.append(
                f"tag={_redacted_tag(rt)!r} has unparsable expiry {raw_expiry_val!r} — treated as permanent (fail-closed)",
            )
            logger.warning(
                "KeepAlive invalid expiry for %s: raw=%r value=%r — treated as permanent",
                col.name,
                _redacted_tag(rt),
                raw_expiry_val,
            )

        # Unknown keys on a dict tag: loud, never silent.
        # The tag still parses (unknown keys are not read)
        # and still holds — the warning names the keys.
        unknown = unknown_tag_keys(rt)
        if unknown:
            unknown_keys.update(unknown)
            logger.warning(
                "KeepAlive unknown tag key(s) for %s: keys=%r — tag still holds",
                col.name,
                unknown,
            )

        try:
            nt = KeepAliveTag.from_raw(rt)
        except Exception:
            # Fallback to string representation as permanent tag
            nt = KeepAliveTag(tag=str(rt))
        # Invalid expiry is treated as permanent (fail-closed) → goes to valid
        if not is_invalid_expiry and nt.is_expired(reference_date, now):
            expired.append(nt)
        else:
            valid.append(nt)
    return valid, expired, invalid, expiry_parse_errors, unknown_keys


def _expired_tag_verdict(
    raw_tags: list[Any],
    expired: list[KeepAliveTag],
    invalid_suffix: str,
) -> tuple[str, str]:
    """Verdict for a column whose tags all expired: re-enter pipeline."""
    tag_str = _display_tags(raw_tags)
    if expired:
        latest_exp = _latest_expiry(
            (t.expires_at for t in expired),
            key=_tag_expiry_order_key,
        )
        if latest_exp is not None:
            if isinstance(latest_exp, datetime):
                exp_label = latest_exp.isoformat()
            else:
                exp_label = latest_exp.isoformat()
            return (
                "passed",
                f"keep-alive tag expired{tag_str} — expired on {exp_label}, re-enters pipeline{invalid_suffix}",
            )
        return (
            "passed",
            f"keep-alive tag expired{tag_str} — expired, re-enters pipeline{invalid_suffix}",
        )
    # Unreachable in practice (non-empty tags always split); handled anyway.
    return (
        "passed",
        f"keep-alive tag expired{tag_str} — expired, re-enters pipeline{invalid_suffix}",
    )


def _decide_column(
    col: ColumnMetadata,
    *,
    is_keep: bool,
    raw_tags: list[Any],
    valid: list[KeepAliveTag],
    expired: list[KeepAliveTag],
    provider_errors: dict[str, str],
    provider: KeepAliveReader | None,
    invalid_expiry_map: dict[str, list[dict[str, Any]]],
) -> tuple[str, str]:
    """Decide one column's verdict and reason from its fetched and parsed tags."""
    # Fail-closed: provider errors keep the column (is_keep forced True above).
    if col.name in provider_errors:
        return (
            "failed",
            f"keep-alive check failed: {provider_errors[col.name]} — conservatively excluded",
        )

    if provider is None:
        # No provider → open (allow all) + warning already set
        return "passed", "no keep-alive provider"

    # Build invalid-expiry suffix inline (no closure over loop variables).
    invalid_suffix = ""
    if col.name in invalid_expiry_map:
        raw_vals = [str(v.get("raw_expiry", "")) for v in invalid_expiry_map.get(col.name, [])]
        seen_vals: set[str] = set()
        uniq_vals: list[str] = []
        for rv in raw_vals:
            if rv not in seen_vals:
                seen_vals.add(rv)
                uniq_vals.append(rv)
        invalid_suffix = f" (warning: unparsable expiry {uniq_vals!r} — treated as permanent)"

    if is_keep:
        if raw_tags:
            if valid:
                # A non-expired tag protects; an invalid expiry
                # counts as valid.
                tag_str = _display_tags(raw_tags)
                if any(t.expires_at is None for t in valid):
                    # A dateless hold never lapses, whatever dated
                    # holds sit next to it.
                    return (
                        "failed",
                        f"keep-alive tag present{tag_str} — permanently excluded{invalid_suffix}",
                    )
                exp_dates = [t.expires_at for t in valid if t.expires_at is not None]
                if exp_dates:
                    # Latest expiry governs when protection lapses.
                    latest = _latest_expiry(exp_dates, key=_tag_expiry_order_key)
                    assert latest is not None  # exp_dates is non-empty here
                    if isinstance(latest, datetime):
                        latest_str = latest.isoformat()
                    else:
                        latest_str = latest.isoformat()
                    tag_reasons = [t.reason for t in valid if t.reason]
                    reason_str = f" reason={tag_reasons[-1]}" if tag_reasons else ""
                    return (
                        "failed",
                        f"keep-alive tag present{tag_str}{reason_str} — protected until {latest_str}{invalid_suffix}",
                    )
                return (
                    "failed",
                    f"keep-alive tag present{tag_str} — permanently excluded{invalid_suffix}",
                )
            # All tags expired → re-enter pipeline.
            return _expired_tag_verdict(raw_tags, expired, invalid_suffix)
        # Keep-alive with no tags → conservatively keep.
        return (
            "failed",
            f"keep-alive tag present — permanently excluded{invalid_suffix}",
        )
    # Defensive: valid tags override a False verdict (fail-closed).
    if valid:
        tag_str = _display_tags(raw_tags)
        return (
            "failed",
            f"keep-alive tag present{tag_str} — permanently excluded{invalid_suffix}",
        )
    if expired:
        return _expired_tag_verdict(raw_tags, expired, invalid_suffix)
    return "passed", "no keep-alive tag"


def _summarize_warnings(
    *,
    skipped: list[str],
    busy_text: str | None,
    invalid_expiry_map: dict[str, list[dict[str, Any]]],
    expiry_parse_errors: dict[str, list[str]],
    unknown_tag_keys_by_column: dict[str, set[str]],
    expired_tags_map: dict[str, list[dict[str, Any]]],
    passed_names: set[str],
    warning: str | None,
) -> str | None:
    """Fold the per-column warnings into the guard warning, logging each."""
    # One summary line for skipped columns, not one per column:
    # a 500-column table would otherwise log 499 skipped warnings.
    if skipped:
        logger.warning(
            "KeepAlive checks skipped for %d column(s) after busy error: store busy (%s) — conservatively keeping",
            len(skipped),
            busy_text,
        )

    # Malformed expiry warns distinctly from "no expiry".
    if invalid_expiry_map:
        invalid_summary = "; ".join(
            f"{col}: {', '.join(errs)}" for col, errs in expiry_parse_errors.items()
        )
        invalid_warning = f"keep-alive has {len(expiry_parse_errors)} column(s) with unparsable expiry: {invalid_summary} — treated as permanent (fail-closed)"
        logger.warning(invalid_warning)
        warning = f"{warning}; {invalid_warning}" if warning else invalid_warning

    # Unknown tag keys warn distinctly: the tag still holds, but
    # the key is not read — a renamed key like `justification`
    # must not silently stop providing its reason.
    if unknown_tag_keys_by_column:
        unknown_summary = "; ".join(
            f"{col}: unknown key(s) {sorted(keys)}"
            for col, keys in unknown_tag_keys_by_column.items()
        )
        unknown_warning = f"keep-alive has {len(unknown_tag_keys_by_column)} column(s) with unknown tag key(s): {unknown_summary} — tags still hold (fail-closed)"
        logger.warning(unknown_warning)
        warning = f"{warning}; {unknown_warning}" if warning else unknown_warning

    # Expired tags warn distinctly from invalid expiry: the column
    # re-enters the pipeline as unprotected, so the run record must say
    # so where warnings are read, not only in per-column reasons.
    # Only columns that actually re-entered (passed) are named: a
    # column kept by another live hold — a valid tag, or an adapter
    # hold — has an expired tag in its history but was not treated
    # as unprotected.
    expired_cols = sorted(name for name in expired_tags_map if name in passed_names)
    if expired_cols:
        expired_warning = (
            f"keep-alive tags expired for {len(expired_cols)} column(s): "
            f"{', '.join(expired_cols[:10])} — treated as unprotected, re-enter pipeline"
        )
        logger.warning(expired_warning)
        warning = f"{warning}; {expired_warning}" if warning else expired_warning
    return warning


def _latest_expiry(
    values: Iterable[datetime | date | None],
    *,
    key: Callable[[datetime | date], datetime],
) -> datetime | date | None:
    """Latest non-None expiry, ordered by the caller's explicit key."""
    dated = [v for v in values if v is not None]
    return max(dated, default=None, key=key)


def _read_lock_state(provider: KeepAliveLockState) -> tuple[bool, str | None]:
    """Read the lock state; a raising or malformed probe reads as degraded."""
    call = call_provider(
        lambda: provider.get_lock_state(),
        want="get_lock_state failed",
    )
    if call.error is not None:
        logger.warning(
            "KeepAlive get_lock_state failed: %s — treating lock as degraded",
            call.exception,
        )
        return True, call.error
    state = call.value
    if (
        not isinstance(state, tuple)
        or len(state) != 2
        or not isinstance(state[0], bool)
        or (state[1] is not None and not isinstance(state[1], str))
    ):
        malformed = (
            f"get_lock_state returned {type(state).__name__}, expected tuple[bool, str | None]"
        )
        logger.warning(
            "KeepAlive get_lock_state malformed: %s — treating lock as degraded",
            malformed,
        )
        return True, malformed
    return state[0], state[1]


class KeepAliveGuard:
    """Keep columns carrying explicit keep-alive tags."""

    name = "keep_alive"

    def run(
        self,
        candidates: list[ColumnMetadata],
        config: KeepAliveGuardConfig,
        context: GuardContext | None = None,
    ) -> GuardResult:
        """Evaluate candidates and split into passed / failed.

        Args:
            candidates: Columns to evaluate.
            config: Keep-alive guard configuration.
            context: Per-table guard inputs; defaults when omitted.

        Returns:
            The guard result.
        """
        if not config.enabled:
            return disabled_result(candidates, "keep-alive check disabled")

        provider: KeepAliveReader | None = None
        if context is not None:
            provider = context.keep_alive_provider

        reference_date, now = _resolve_clocks(context)

        passed: list[ColumnMetadata] = []
        failed: list[ColumnMetadata] = []
        reasons: dict[str, str] = {}
        tags_map: dict[str, list[Any]] = {}
        provider_errors: dict[str, str] = {}
        valid_tags_map: dict[str, list[dict[str, Any]]] = {}
        expired_tags_map: dict[str, list[dict[str, Any]]] = {}
        invalid_expiry_map: dict[str, list[dict[str, Any]]] = {}
        expiry_parse_errors: dict[str, list[str]] = {}
        unknown_tag_keys_by_column: dict[str, set[str]] = {}

        # Fails OPEN with no provider (offline-hermetic); provider exceptions fail CLOSED.
        warning: str | None = None
        if provider is None:
            warning = "keep-alive provider not wired — guard enabled but allows all (demo no-op, prod must wire provider)"
            logger.warning(warning)

        # First busy error, if any: further provider reads would hit
        # the same lock and each cost the full busy timeout, so the
        # remaining columns are marked not evaluated immediately.
        # The busy failure is recorded as a provider error, not as an
        # ordinary not-evaluated verdict: the guard metadata carries
        # store_busy, and skipped columns get a not-attempted entry
        # naming the busy cause, so a later rule can tell a check
        # that could not run from one that simply did not evaluate.
        # Non-busy errors stay per-column: one column's failure must
        # not mark the rest unevaluated.
        # One provider error text, one warning: a provider-level
        # failure (e.g. a provider outage) fails for every column
        # with the same error. Per-column entries still land in
        # provider_errors (the grouped summary), so nothing is lost.
        fetch_state = _FetchState(provider_errors=provider_errors)
        for col in candidates:
            if provider is None:
                is_keep = False
                raw_tags: list[Any] = []
            else:
                is_keep, raw_tags = _fetch_column(col, provider, fetch_state)

            tags_map[col.name] = raw_tags

            valid, expired, invalid, parse_errors, unknown_keys = _parse_tags(
                col, raw_tags, reference_date, now
            )

            valid_tags_map[col.name] = [t.model_dump(mode="json") for t in valid]
            # Only record columns with an actually expired tag: an entry for
            # every column (even an empty list) makes `if expired_tags_map`
            # below warn that tags expired for columns that have none.
            if expired:
                expired_tags_map[col.name] = [t.model_dump(mode="json") for t in expired]
            if invalid:
                invalid_expiry_map[col.name] = invalid
            if parse_errors:
                expiry_parse_errors.setdefault(col.name, []).extend(parse_errors)
            if unknown_keys:
                unknown_tag_keys_by_column.setdefault(col.name, set()).update(unknown_keys)

            verdict, reasons[col.name] = _decide_column(
                col,
                is_keep=is_keep,
                raw_tags=raw_tags,
                valid=valid,
                expired=expired,
                provider_errors=provider_errors,
                provider=provider,
                invalid_expiry_map=invalid_expiry_map,
            )
            (passed if verdict == "passed" else failed).append(col)

        warning = _summarize_warnings(
            skipped=fetch_state.skipped,
            busy_text=fetch_state.busy_text,
            invalid_expiry_map=invalid_expiry_map,
            expiry_parse_errors=expiry_parse_errors,
            unknown_tag_keys_by_column=unknown_tag_keys_by_column,
            expired_tags_map=expired_tags_map,
            passed_names={c.name for c in passed},
            warning=warning,
        )

        # Degraded provider locking is report-level: a second
        # process's writes may silently lose tags.
        # Declared capability (KeepAliveLockState); providers without it simply report nothing.
        lock_degraded = False
        if provides_protocol(provider, KeepAliveLockState):
            lock_degraded, lock_reason = _read_lock_state(provider)
            if lock_degraded:
                degraded_reason = lock_reason or (
                    "keep-alive provider lock degraded — cross-process protection lost"
                )
                warning = f"{warning}; {degraded_reason}" if warning else degraded_reason

        # Any provider error (primary or secondary) marks the column unevaluated.
        has_provider = provider is not None
        evaluated_per_column: dict[str, bool] = {}
        for col in candidates:
            if not has_provider:
                evaluated_per_column[col.name] = False
            else:
                if col.name in provider_errors:
                    evaluated_per_column[col.name] = False
                else:
                    evaluated_per_column[col.name] = True

        # Any unevaluated column keeps the guard unevaluated.
        evaluated = (
            has_provider and all(evaluated_per_column.values()) if candidates else has_provider
        )

        meta: dict[str, Any] = {
            "enabled": True,
            "evaluated": evaluated,
            "evaluated_per_column": evaluated_per_column,
            "lock_degraded": lock_degraded,
            # True when a store-busy failure stopped the provider: the
            # busy failure is a provider error (see provider_errors),
            # not an ordinary not-evaluated verdict, so a later rule
            # can tell a check that could not run from one that
            # simply did not evaluate.
            "store_busy": fetch_state.busy_text is not None,
            # Columns whose keep-alive check did not complete because
            # the store was busy: the one that raised the busy error,
            # plus the ones skipped after it. The recommendations step must
            # not refresh their verdicts from this scan: a KEEP
            # verdict here is "check unknown", not "hold found", and
            # refreshing it would revoke approvals on a lock blip.
            # Every other column keeps its outcome, including
            # non-busy provider errors (still KEEP + supersession).
            "not_attempted": sorted(
                ([fetch_state.busy_failed] if fetch_state.busy_failed is not None else [])
                + fetch_state.skipped
            ),
            "tags_map": tags_map,
            "provider_errors": provider_errors,
            # One data-source failure per provider error (busy, unreadable
            # provider, ...): the check could not run, so the scan records
            # it instead of silently exiting 0.
            "data_source_failures": data_source_failures_from_provider_errors(
                "keep_alive", provider_errors, candidates
            ),
            "valid_tags_map": valid_tags_map,
            "expired_tags_map": expired_tags_map,
            "invalid_expiry_map": invalid_expiry_map,
            "expiry_parse_errors": expiry_parse_errors,
            "reference_date": reference_date.isoformat(),
        }

        if warning:
            meta["warning"] = warning

        return GuardResult(
            passed=passed,
            failed=failed,
            reasons=reasons,
            metadata=meta,
        )

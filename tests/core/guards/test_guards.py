# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for each guard."""

import logging
from datetime import UTC, date

import pytest
from guard_contexts import make_guard_context
from helpers import TESTS_DIR, make_column

from dataprune.core.clock import ScanClock
from dataprune.core.guards import (
    CircuitBreakerGuard,
    CriticalGuard,
    LineageGuard,
    RecencyGuard,
    UsageGuard,
)
from dataprune.core.guards.circuit_breaker import CircuitBreakerConfig
from dataprune.core.guards.critical import CriticalGuardConfig
from dataprune.core.guards.lineage import LineageGuardConfig
from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig
from dataprune.core.guards.recency import RecencyGuardConfig
from dataprune.core.guards.usage import UsageGuardConfig
from dataprune.core.keep_alive.providers import adapter_keep_alive_provider
from dataprune.core.models import ColumnMetadata

# New guards configs are registered via registry, imported inside test bodies where needed
# to avoid module-scope import issues flagged in review (see tests: import registry inside test bodies)


class FakeLineageProvider:
    def __init__(self, downstream_map=None):
        self.map = downstream_map or {}

    def get_downstream_consumers(self, table, column):
        return self.map.get(column, [])


class FakeKeepAliveProvider:
    def __init__(self, keep_alive_set=None, tags_map=None):
        self.keep_set = keep_alive_set or set()
        self.tags_map = tags_map or {}

    def is_keep_alive(self, table, column):
        return column in self.keep_set

    def get_keep_alive_tags(self, table, column):
        return self.tags_map.get(column, ["keep-tag"] if column in self.keep_set else [])


class FakeCleanupListProvider:
    def __init__(self, cleaned_set=None):
        self.cleaned = cleaned_set or set()

    def is_on_cleanup_list(self, table, column):
        return column in self.cleaned

    def get_cleanup_list_version(self, table, column):
        return "v2" if column in self.cleaned else None


def _make_col(name, query_count, age_days, table="test_table"):
    return make_column(name, table=table, query_count=query_count, age_days=age_days)


def test_usage_guard(sample_columns):
    guard = UsageGuard()
    config = UsageGuardConfig(max_queries=2, window_days=30)

    result = guard.run(sample_columns, config)
    # unused_old_col (0), low_usage_old (1), user_id (0), legacy_unused (0) should pass
    passed_names = {c.name for c in result.passed}
    assert "unused_old_col" in passed_names
    assert "low_usage_old" in passed_names
    assert "user_id" in passed_names
    assert "legacy_unused" in passed_names
    # used_recent_col (100) should fail
    failed_names = {c.name for c in result.failed}
    assert "used_recent_col" in failed_names
    assert result.total == len(sample_columns)


def test_usage_guard_edge_zero():
    guard = UsageGuard()
    config = UsageGuardConfig(max_queries=0)
    cols = [_make_col("a", 0, 100), _make_col("b", 1, 100)]
    result = guard.run(cols, config)
    assert len(result.passed) == 1
    assert result.passed[0].name == "a"


def test_recency_guard(sample_columns):
    guard = RecencyGuard()
    config = RecencyGuardConfig(min_age_days=90)

    result = guard.run(sample_columns, config)
    passed_names = {c.name for c in result.passed}
    # used_recent_col age 5 should fail
    assert "used_recent_col" not in passed_names
    # old ones should pass
    assert "unused_old_col" in passed_names
    assert "low_usage_old" in passed_names


def test_recency_guard_with_reference_date():
    guard = RecencyGuard()
    config = RecencyGuardConfig(min_age_days=90)
    ref = date.today()
    cols = [_make_col("old", 0, 100), _make_col("new", 0, 10)]
    result = guard.run(cols, config, context=make_guard_context(today=ref))
    assert len(result.passed) == 1
    assert result.passed[0].name == "old"


def test_recency_guard_too_recent_reason_renders_as_is():
    """A 'too recent: ' unproven reason states a known age: no 'age unknown: ' prefix."""
    from types import SimpleNamespace

    guard = RecencyGuard()
    config = RecencyGuardConfig(min_age_days=30)
    checkpoint = SimpleNamespace(
        columns=set(),
        status="ok",
        checkpoint_as_of=None,
        warning=None,
        max_as_of=None,
        unproven_reasons={
            "a": "too recent: table created 2026-01-01, newer than the 30d cutoff",
            "b": "age proof disabled: age_proof option is off",
        },
    )
    cols = [_make_col("a", 0, 100), _make_col("b", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context(recency_checkpoint=checkpoint))
    assert {c.name for c in result.failed} == {"a", "b"}
    assert result.reasons["a"] == "too recent: table created 2026-01-01, newer than the 30d cutoff"
    assert result.reasons["b"] == "age unknown: age proof disabled: age_proof option is off"


def test_lineage_guard():
    guard = LineageGuard()
    config = LineageGuardConfig(enabled=True)
    provider = FakeLineageProvider(downstream_map={"a": ["pipeline_1"], "b": []})

    cols = [_make_col("a", 0, 100), _make_col("b", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context(lineage_provider=provider))

    assert len(result.passed) == 1
    assert result.passed[0].name == "b"
    assert len(result.failed) == 1
    assert result.failed[0].name == "a"


def test_lineage_guard_disabled():
    guard = LineageGuard()
    config = LineageGuardConfig(enabled=False)
    cols = [_make_col("a", 0, 100), _make_col("b", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context())
    assert len(result.passed) == 2
    assert len(result.failed) == 0


def test_critical_guard_exact():
    guard = CriticalGuard()
    config = CriticalGuardConfig(protected_columns=["user_id", "email_pii"])
    cols = [_make_col("user_id", 0, 100), _make_col("other_col", 0, 100)]
    result = guard.run(cols, config)
    passed_names = {c.name for c in result.passed}
    failed_names = {c.name for c in result.failed}
    assert "other_col" in passed_names
    assert "user_id" in failed_names


def test_critical_guard_regex():
    guard = CriticalGuard()
    config = CriticalGuardConfig(protected_patterns=[r".*_id$", r".*pii.*"])
    cols = [
        _make_col("account_id", 0, 100),
        _make_col("name", 0, 100),
        _make_col("email_pii", 0, 100),
    ]
    result = guard.run(cols, config)
    passed_names = {c.name for c in result.passed}
    failed_names = {c.name for c in result.failed}
    assert "name" in passed_names
    assert "account_id" in failed_names
    assert "email_pii" in failed_names


def test_critical_guard_allowlist_alias_rejected():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="allowlist"):
        CriticalGuardConfig(allowlist=["legacy_col"], allowlist_regex=[r"tmp_.*"])


def test_circuit_breaker_static_method():
    config = CircuitBreakerConfig(max_prune_fraction=0.3, enabled=True)
    halted, reason = CircuitBreakerGuard.should_halt(40, 100, config)
    assert halted is True
    assert reason is not None
    assert "40/100" in reason

    halted2, _ = CircuitBreakerGuard.should_halt(10, 100, config)
    assert halted2 is False


def test_circuit_breaker_threshold_boundary():
    config = CircuitBreakerConfig(max_prune_fraction=0.2)
    assert CircuitBreakerGuard.should_halt(19, 100, config) == (False, None)
    assert CircuitBreakerGuard.should_halt(20, 100, config) == (False, None)
    assert CircuitBreakerGuard.should_halt(21, 100, config) == (
        True,
        "Circuit breaker tripped: 21/100 (21.0%) would be pruned, exceeds "
        "threshold 20.0%. To allow this run, raise the limit with "
        "--max-prune-fraction or circuit_breaker.max_prune_fraction in the config.",
    )


def test_circuit_breaker_nan_threshold_halts():
    """A threshold that bypassed validation must not leave the breaker open."""
    config = CircuitBreakerConfig.model_construct(max_prune_fraction=float("nan"), enabled=True)
    halted, reason = CircuitBreakerGuard.should_halt(1, 100, config)
    assert halted is True
    assert reason is not None
    assert reason.startswith(
        "Circuit breaker tripped: 1/100 (1.0%) would be pruned, exceeds threshold nan%. "
    )


def test_circuit_breaker_nan_ratio_halts():
    """A ratio that cannot be compared with the threshold halts the run."""
    halted, reason = CircuitBreakerGuard.should_halt(float("nan"), 100, CircuitBreakerConfig())
    assert halted is True
    assert reason is not None
    assert reason.startswith(
        "Circuit breaker tripped: nan/100 (nan%) would be pruned, exceeds threshold 20.0%. "
    )


@pytest.mark.parametrize("threshold", [1.5, float("inf"), -0.1, float("-inf")])
def test_circuit_breaker_out_of_range_threshold_halts(threshold):
    """A threshold that bypassed validation must not leave the breaker open.

    Above 1, every ratio is within the threshold, so the ratio check
    alone never halts. Outside 0 to 1 the threshold itself is the
    problem, and the reason says so instead of naming a ratio.
    """
    config = CircuitBreakerConfig.model_construct(max_prune_fraction=threshold, enabled=True)
    assert CircuitBreakerGuard.should_halt(100, 100, config) == (
        True,
        f"Circuit breaker tripped: threshold {threshold} is outside the valid "
        "range 0 to 1. Set circuit_breaker.max_prune_fraction in the config, "
        "or pass --max-prune-fraction, as a fraction from 0 to 1.",
    )


def test_circuit_breaker_zero_and_one_thresholds():
    """The ends of the valid range keep the ratio check and its reason."""
    zero = CircuitBreakerConfig(max_prune_fraction=0)
    assert CircuitBreakerGuard.should_halt(0, 100, zero) == (False, None)
    assert CircuitBreakerGuard.should_halt(1, 100, zero) == (
        True,
        "Circuit breaker tripped: 1/100 (1.0%) would be pruned, exceeds "
        "threshold 0.0%. To allow this run, raise the limit with "
        "--max-prune-fraction or circuit_breaker.max_prune_fraction in the config.",
    )
    one = CircuitBreakerConfig(max_prune_fraction=1)
    assert CircuitBreakerGuard.should_halt(100, 100, one) == (False, None)


def test_circuit_breaker_default_pinned():
    """Pin the default prune fraction.

    The 0.2 default leaves substantial headroom above healthy prune
    rates, so ordinary variance cannot trip it, while a failed usage
    ingestion — where nearly every column appears unused — still
    halts at once. A higher default would let a much larger share of
    a table through before tripping. The denominator is the current
    schema size, which changes as schemas evolve, so a deployment
    with a volatile schema tunes the value conservatively. Changing
    the default means updating the reasoning in
    ``dataprune/core/guards/circuit_breaker.py``, not just this
    assertion.
    """
    cfg = CircuitBreakerConfig()
    assert cfg.max_prune_fraction == 0.2, (
        "CircuitBreakerConfig default changed — 0.2 leaves headroom above "
        "healthy prune rates while still halting when usage ingestion fails "
        "and nearly every column appears unused. If changing it, update the "
        "reasoning in dataprune/core/guards/circuit_breaker.py and justify "
        "the new value."
    )
    # Also ensure default is active when no explicit value passed
    assert CircuitBreakerConfig.model_fields["max_prune_fraction"].default == 0.2


def test_circuit_breaker_rejects_out_of_range():
    """A typo'd guard config must not quietly disable a safety guard.

    max_prune_fraction is a fraction 0-1. A common slip in
    a config file is writing 50 instead of 0.5 or 20 instead
    of 0.2. Without ge/le validation, ratio > 50 is never true so the
    breaker becomes a no-op — validates fine, scan looks normal, safety
    off. Registry rejects unknown keys but not out-of-range values, so
    the model itself must enforce 0<=x<=1.
    """

    import pytest
    from pydantic import ValidationError

    # percent-vs-fraction slips that would silently disable breaker
    for bad in (50, 20, 1.5, -0.1, -5):
        with pytest.raises(ValidationError):
            CircuitBreakerConfig(max_prune_fraction=bad)

    # boundaries are valid
    assert CircuitBreakerConfig(max_prune_fraction=0).max_prune_fraction == 0
    assert CircuitBreakerConfig(max_prune_fraction=1).max_prune_fraction == 1
    assert CircuitBreakerConfig(max_prune_fraction=1.0).max_prune_fraction == 1.0


def test_usage_window_days_capped_at_30():
    """window_days cannot exceed 30, let alone the 365-day retention.

    No Snowflake scan can request a usage window past ACCESS_HISTORY
    retention through configuration; the model clamps it first.
    """

    import pytest
    from pydantic import ValidationError

    for bad in (31, 90, 365, 400):
        with pytest.raises(ValidationError):
            UsageGuardConfig(window_days=bad)
    assert UsageGuardConfig(window_days=30).window_days == 30


def test_pii_guard_flags_matching():
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig(
        patterns=[r".*pii.*", r".*email.*", r".*phone.*", r".*ssn.*", r".*address.*"],
    )
    cols = [
        _make_col("user_email", 0, 100),
        _make_col("phone_number", 0, 100),
        _make_col("regular_col", 0, 100),
        _make_col("ssn_hash", 0, 100),
    ]
    result = guard.run(cols, config)
    failed_names = {c.name for c in result.failed}
    passed_names = {c.name for c in result.passed}
    assert "user_email" in failed_names
    assert "phone_number" in failed_names
    assert "ssn_hash" in failed_names
    assert "regular_col" in passed_names
    assert result.metadata["needs_manual_review"] is True


def test_pii_guard_disabled():
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig(enabled=False)
    cols = [_make_col("email_pii", 0, 100)]
    result = guard.run(cols, config)
    assert len(result.passed) == 1
    assert len(result.failed) == 0


def test_pii_guard_invalid_include_pattern_fails_closed():
    """An invalid include pattern withholds every candidate; the reason names the misconfiguration."""
    import pytest
    from pydantic import ValidationError

    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    # Config load refuses the invalid pattern, naming the field and the pattern.
    with pytest.raises(ValidationError) as excinfo:
        PIIGuardConfig(patterns=[r"[invalid", r".*email.*"])
    assert "patterns" in str(excinfo.value)
    assert "[invalid" in str(excinfo.value)
    # Guard alone (validation bypassed) withholds everything, never PRUNE.
    config = PIIGuardConfig.model_construct(
        enabled=True,
        patterns=[r"[invalid", r".*email.*"],
        exclude_patterns=[],
    )
    cols = [_make_col("user_email", 0, 100), _make_col("safe_col", 0, 100)]
    result = guard.run(cols, config)
    assert {c.name for c in result.failed} == {"user_email", "safe_col"}
    assert result.passed == []
    assert "misconfigured" in result.reasons["user_email"].lower()
    assert "[invalid" in result.reasons["user_email"]
    assert result.metadata["invalid_patterns"] == ["[invalid"]
    assert result.metadata["evaluated"] is True


def test_pii_guard_invalid_ssn_pattern_refused_at_load(tmp_path):
    """An invalid ssn pattern refuses at config load; the guard alone withholds."""
    import pytest
    from pydantic import ValidationError
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    cfg = tmp_path / "bad.yml"
    cfg.write_text(
        "table: t\n"
        "pii_guard:\n"
        "  patterns:\n"
        '    - "(^|_)email(_|$)"\n'
        '    - "(^|_)phone(_|$)"\n'
        '    - "(^|_)ssn(_|$"\n'
        '    - "(^|_)address(_|$)"\n',
        encoding="utf-8",
    )
    # Config load refuses, naming the field and the pattern.
    with pytest.raises(ValidationError) as excinfo:
        DataPruneConfig.from_yaml(cfg)
    assert "pii_guard" in str(excinfo.value)
    assert "patterns" in str(excinfo.value)
    assert "(^|_)ssn(_|$" in str(excinfo.value)
    # config show reports it the same way.
    result = StrictCliRunner().invoke(cli, ["config", "show", "--config", str(cfg)])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "could not be parsed" in result.output
    assert "(^|_)ssn(_|$" in result.output
    # Guard alone (validation bypassed) withholds the column, never PRUNE.
    config = PIIGuardConfig.model_construct(
        enabled=True,
        patterns=[
            "(^|_)email(_|$)",
            "(^|_)phone(_|$)",
            "(^|_)ssn(_|$",
            "(^|_)address(_|$)",
        ],
        exclude_patterns=[],
    )
    cols = [_make_col("ssn_number", 0, 100), _make_col("regular_col", 0, 100)]
    guard_result = PIIGuard().run(cols, config)
    assert "ssn_number" in {c.name for c in guard_result.failed}
    assert guard_result.passed == []
    assert "(^|_)ssn(_|$" in guard_result.reasons["ssn_number"]


def test_critical_guard_invalid_pattern_is_config_error():
    """An invalid critical pattern is a config error at load, naming the field and pattern."""
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as excinfo:
        CriticalGuardConfig(protected_patterns=["[invalid"])
    assert "protected_patterns" in str(excinfo.value)
    assert "[invalid" in str(excinfo.value)


def test_critical_exact_match_is_case_insensitive():
    """Exact-match must be case-insensitive, metadata keeps original casing."""
    guard = CriticalGuard()
    config = CriticalGuardConfig(protected_columns=["secret_token"], protected_patterns=[])
    cols = [
        _make_col("secret_token", 0, 100),
        _make_col("SECRET_TOKEN", 0, 100),
        _make_col("Secret_Token", 0, 100),
    ]
    result = guard.run(cols, config)
    assert len(result.failed) == 3
    assert {c.name for c in result.failed} == {"secret_token", "SECRET_TOKEN", "Secret_Token"}
    # reasons/matched keep original casing
    assert result.reasons["SECRET_TOKEN"] == "protected exact match: SECRET_TOKEN"
    assert result.reasons["Secret_Token"] == "protected exact match: Secret_Token"


def test_keep_alive_guard_respects_tags():
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=True)
    provider = FakeKeepAliveProvider(keep_alive_set={"important_col"})
    cols = [_make_col("important_col", 0, 100), _make_col("other_col", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context(keep_alive_provider=provider))
    assert len(result.failed) == 1
    assert result.failed[0].name == "important_col"
    assert "permanently excluded" in result.reasons["important_col"]


def test_keep_alive_guard_holds_without_tags():
    """Held with no tags still fails closed: keep, permanently excluded."""
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=True)
    provider = FakeKeepAliveProvider(
        keep_alive_set={"important_col"}, tags_map={"important_col": []}
    )
    cols = [_make_col("important_col", 0, 100), _make_col("other_col", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context(keep_alive_provider=provider))
    assert len(result.failed) == 1
    assert result.failed[0].name == "important_col"
    assert result.reasons["important_col"] == "keep-alive tag present — permanently excluded"


def test_keep_alive_guard_disabled():
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=False)
    cols = [_make_col("a", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context())
    assert len(result.passed) == 1


def test_keep_alive_guard_no_provider_warns():
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=True)
    cols = [_make_col("a", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context())
    # No provider wired → should warn, not silently no-op
    assert len(result.passed) == 1
    assert "warning" in result.metadata
    assert "not wired" in result.metadata["warning"]


def test_keep_alive_guard_fail_closed_on_provider_error():
    """Review feedback: fail-closed, not fail-open."""
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    class ThrowingIsKeep:
        def is_keep_alive(self, table, column):
            raise RuntimeError("timeout")

        def get_keep_alive_tags(self, table, column):
            return []

    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=True)
    cols = [_make_col("a", 0, 100)]
    result = guard.run(
        cols, config, context=make_guard_context(keep_alive_provider=ThrowingIsKeep())
    )
    # Fail-closed: provider error → conservatively excluded (kept), not prunable
    assert len(result.failed) == 1
    assert result.failed[0].name == "a"
    assert "provider_errors" in result.metadata
    assert "a" in result.metadata["provider_errors"]
    assert "conservatively excluded" in result.reasons["a"]


def test_keep_alive_guard_fail_closed_inner_tags_error():
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    class ThrowingGetTags:
        def is_keep_alive(self, table, column):
            return True

        def get_keep_alive_tags(self, table, column):
            raise RuntimeError("tag fail")

    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=True)
    cols = [_make_col("a", 0, 100)]
    result = guard.run(
        cols, config, context=make_guard_context(keep_alive_provider=ThrowingGetTags())
    )
    assert len(result.failed) == 1
    assert result.metadata["tags_map"]["a"] == []
    assert "a" in result.metadata["provider_errors"]


def test_keep_alive_guard_get_tags_dedupe_logs_once(caplog):
    """One get_tags error text warns once, though every column's fetch fails."""
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    class ThrowingGetTags:
        def is_keep_alive(self, table, column):
            return False

        def get_keep_alive_tags(self, table, column):
            raise RuntimeError("tag store down")

    guard = KeepAliveGuard()
    config = KeepAliveGuardConfig(enabled=True)
    cols = [_make_col(name, 0, 100) for name in ("a", "b", "c")]
    with caplog.at_level(logging.WARNING):
        result = guard.run(
            cols, config, context=make_guard_context(keep_alive_provider=ThrowingGetTags())
        )
    assert set(result.metadata["provider_errors"]) == {"a", "b", "c"}
    warnings = [
        record
        for record in caplog.records
        if record.levelname == "WARNING" and "get_tags failed" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_keep_alive_guard_busy_error_short_circuits_remaining(caplog):
    """After the first busy error, the guard stops calling the provider.

    Each column would otherwise wait the full busy timeout against the
    same lock. The remaining columns are marked not evaluated with the
    first failure's warning, and every column stays kept (fail-closed).
    """
    import sqlite3

    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.storage.contracts import StoreBusyError

    calls: list[str] = []

    class BusyProvider:
        def is_keep_alive(self, table, column):
            calls.append(column)
            raise StoreBusyError(sqlite3.OperationalError("database is locked"))

        def get_keep_alive_tags(self, table, column):
            calls.append(f"tags:{column}")
            return []

    guard = KeepAliveGuard()
    cols = [_make_col(name, 0, 100) for name in ("a", "b", "c")]
    result = guard.run(
        cols,
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(keep_alive_provider=BusyProvider()),
    )
    assert calls == ["a"]
    assert result.metadata["evaluated"] is False
    assert result.metadata["evaluated_per_column"] == {"a": False, "b": False, "c": False}
    assert {c.name for c in result.failed} == {"a", "b", "c"}
    assert set(result.metadata["provider_errors"]) == {"a", "b", "c"}
    # Busy is a provider error, not an ordinary not-evaluated verdict:
    # the flag names it, and skipped columns say not attempted.
    assert result.metadata["store_busy"] is True
    assert "is_keep_alive failed" in result.metadata["provider_errors"]["a"]
    assert "not attempted" in result.metadata["provider_errors"]["b"]
    assert "not attempted" in result.metadata["provider_errors"]["c"]
    # Skipped columns share one summary warning, not one line each.
    skipped = [r for r in caplog.records if "skipped for 2" in r.message]
    assert len(skipped) == 1


def test_keep_alive_guard_busy_tags_error_short_circuits_remaining():
    """A busy error on the secondary tag read also stops further reads."""
    import sqlite3

    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
    from dataprune.storage.contracts import StoreBusyError

    calls: list[str] = []

    class BusyTagsProvider:
        def is_keep_alive(self, table, column):
            calls.append(column)
            return True

        def get_keep_alive_tags(self, table, column):
            calls.append(f"tags:{column}")
            raise StoreBusyError(sqlite3.OperationalError("database table is locked"))

    guard = KeepAliveGuard()
    cols = [_make_col(name, 0, 100) for name in ("a", "b", "c")]
    result = guard.run(
        cols,
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(keep_alive_provider=BusyTagsProvider()),
    )
    assert calls == ["a", "tags:a"]
    assert result.metadata["evaluated_per_column"] == {"a": False, "b": False, "c": False}
    assert {c.name for c in result.failed} == {"a", "b", "c"}
    assert result.metadata["store_busy"] is True
    assert "get_keep_alive_tags failed" in result.metadata["provider_errors"]["a"]
    assert "not attempted" in result.metadata["provider_errors"]["b"]


def test_keep_alive_guard_non_busy_error_stays_per_column():
    """A non-busy provider error must not mark the rest unevaluated."""
    from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig

    class MixedProvider:
        def is_keep_alive(self, table, column):
            if column == "a":
                raise RuntimeError("boom")
            return False

        def get_keep_alive_tags(self, table, column):
            return []

    guard = KeepAliveGuard()
    cols = [_make_col(name, 0, 100) for name in ("a", "b", "c")]
    result = guard.run(
        cols,
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(keep_alive_provider=MixedProvider()),
    )
    assert result.metadata["evaluated_per_column"] == {"a": False, "b": True, "c": True}
    assert {c.name for c in result.failed} == {"a"}
    assert {c.name for c in result.passed} == {"b", "c"}
    assert result.metadata["store_busy"] is False


def test_cleanup_list_guard_skips_cleaned():
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig

    guard = CleanupListGuard()
    config = CleanupListGuardConfig(
        enabled=True,
        columns=["old_col"],
    )
    provider = FakeCleanupListProvider(cleaned_set={"provider_cleaned"})
    cols = [
        _make_col("old_col", 0, 100),
        _make_col("provider_cleaned", 0, 100),
        _make_col("new_col", 0, 100),
    ]
    result = guard.run(cols, config, context=make_guard_context(cleanup_list_provider=provider))
    failed_names = {c.name for c in result.failed}
    assert "old_col" in failed_names
    assert "provider_cleaned" in failed_names
    assert len(result.passed) == 1
    assert result.passed[0].name == "new_col"
    # already_cleaned reflects real resolutions (config + provider)
    assert "old_col" in result.metadata["already_cleaned"]
    assert "provider_cleaned" in result.metadata["already_cleaned"]


def test_cleanup_list_guard_disabled():
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig

    guard = CleanupListGuard()
    config = CleanupListGuardConfig(enabled=False)
    cols = [_make_col("a", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context())
    assert len(result.passed) == 1
    assert result.metadata["enabled"] is False


def test_cleanup_list_guard_fail_closed_on_provider_error():
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig

    class ThrowingProvider:
        def is_on_cleanup_list(self, table, column):
            raise RuntimeError("down")

        def get_cleanup_list_version(self, table, column):
            return "v1"

    guard = CleanupListGuard()
    config = CleanupListGuardConfig(enabled=True, columns=[])
    cols = [_make_col("a", 0, 100)]
    result = guard.run(
        cols, config, context=make_guard_context(cleanup_list_provider=ThrowingProvider())
    )
    # Fail-closed: treat as already cleaned
    assert len(result.failed) == 1
    assert "provider_errors" in result.metadata
    assert "a" in result.metadata["provider_errors"]


def test_cleanup_list_guard_version_error_scheduled_version_unknown():
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig

    class ThrowingVersion:
        def is_on_cleanup_list(self, table, column):
            return True

        def get_cleanup_list_version(self, table, column):
            raise RuntimeError("fail")

    guard = CleanupListGuard()
    config = CleanupListGuardConfig(enabled=True)
    cols = [_make_col("a", 0, 100)]
    result = guard.run(
        cols, config, context=make_guard_context(cleanup_list_provider=ThrowingVersion())
    )
    assert len(result.failed) == 1
    # A confirmed hit whose version lookup fails is still on the list:
    # scheduled with the version unknown, with the error recorded.
    assert "a" not in result.metadata["version_map"]
    assert "a" in result.metadata["provider_errors"]
    assert "a" in result.metadata["already_cleaned"]
    assert "a" in result.metadata["skipped_due_to_error"]
    assert "version unknown" in result.reasons["a"]


def test_cleanup_list_guard_version_hook_is_optional():
    """A provider without the version method is not probed for versions."""
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig

    class VersionlessProvider:
        def covers_table(self, table):
            return True

        def coverage_warning(self, table):
            return None

        def is_on_cleanup_list(self, table, column):
            return column == "listed"

    guard = CleanupListGuard()
    config = CleanupListGuardConfig(enabled=True, columns=[])
    cols = [_make_col("listed", 0, 100), _make_col("new_col", 0, 100)]
    result = guard.run(
        cols, config, context=make_guard_context(cleanup_list_provider=VersionlessProvider())
    )
    assert {c.name for c in result.failed} == {"listed"}
    assert {c.name for c in result.passed} == {"new_col"}
    assert not result.metadata.get("provider_errors")
    assert not result.metadata.get("warning")


def test_cleanup_list_guard_no_provider_warns_when_no_list():
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig

    guard = CleanupListGuard()
    config = CleanupListGuardConfig(enabled=True, columns=[])
    cols = [_make_col("a", 0, 100)]
    result = guard.run(cols, config, context=make_guard_context())
    assert "warning" in result.metadata


def test_cleanup_list_error_not_reported_as_cleaned():
    """Error path must not be reported as cleaned."""
    from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig

    class ErrorProvider:
        def is_on_cleanup_list(self, table, column):
            if column == "err_col":
                raise RuntimeError("boom")
            return column == "real_clean"

        def get_cleanup_list_version(self, table, column):
            return "v1" if column == "real_clean" else None

    guard = CleanupListGuard()
    config = CleanupListGuardConfig(enabled=True)
    cols = [_make_col("err_col", 0, 100), _make_col("real_clean", 0, 100)]
    result = guard.run(
        cols, config, context=make_guard_context(cleanup_list_provider=ErrorProvider())
    )
    assert "real_clean" in result.metadata["already_cleaned"]
    assert "err_col" not in result.metadata["already_cleaned"]
    assert "err_col" in result.metadata["skipped_due_to_error"]
    assert "real_clean" not in result.metadata["skipped_due_to_error"]
    # sets disjoint
    assert set(result.metadata["already_cleaned"]).isdisjoint(
        set(result.metadata["skipped_due_to_error"]),
    )


# ---------------------------------------------------------------------------
# exclude_patterns + middle-token recall
# ---------------------------------------------------------------------------


def test_pii_guard_must_be_flagged_comprehensive():
    """MUST be flagged list."""
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    must_flag = [
        "email",
        "phone",
        "ssn",
        "address",
        "user_email",
        "contact_email",
        "mobile_phone",
        "user_ssn",
        "street_address",
        "mailing_address",
        "email_address",
        "email_backup",
        "phone_home",
        "ssn_number",
        "address_line1",
        "phone_number",
        "ssn_hash",
        "user_phone_number",
        "home_address_line1",
        "customer_email_hash",
        "contact_ssn_masked",
        "shipping_address_zip",
        "recipient_email_id",
        "hashed_ssn_value",
        "primary_phone_no",
        "USER_EMAIL",
        "Street_Address",
        "EMAIL",
        "Phone_Home",
        "SSN_NUMBER",
        "Mailing_Address",
        "Contact_Email",
        "SSN",
        "USER_PHONE",
    ]
    cols = [_make_col(n, 0, 100) for n in must_flag]
    result = guard.run(cols, config)
    failed = {c.name for c in result.failed}
    for name in must_flag:
        assert name in failed, f"{name} MUST be flagged"


def test_pii_guard_must_not_be_flagged_comprehensive():
    """MUST NOT be flagged list."""
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    must_not = [
        "ip_address_hash",
        "mac_address_raw",
        "addressable",
        "myemail",
        "email2",
        "paid_amount",
        "remediation",
        "safe_col",
    ]
    cols = [_make_col(n, 0, 100) for n in must_not]
    result = guard.run(cols, config)
    failed = {c.name for c in result.failed}
    passed = {c.name for c in result.passed}
    for name in must_not:
        assert name in passed, f"{name} MUST NOT be flagged"
        assert name not in failed


def test_pii_guard_exclude_patterns():
    """Exclude list must suppress known non-PII senses."""
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    cols = [
        _make_col("ip_address_hash", 0, 100),
        _make_col("ip_address", 0, 100),
        _make_col("mac_address_raw", 0, 100),
        _make_col("mac_address", 0, 100),
        _make_col("user_ip_address_hash", 0, 100),
        _make_col("home_address_line1", 0, 100),  # should still be flagged
    ]
    result = guard.run(cols, config)
    failed = {c.name for c in result.failed}
    passed = {c.name for c in result.passed}
    assert "ip_address_hash" in passed
    assert "ip_address" in passed
    assert "mac_address_raw" in passed
    assert "mac_address" in passed
    assert "user_ip_address_hash" in passed
    assert "home_address_line1" in failed  # not excluded, postal


def test_pii_guard_exclude_wins_over_include():
    """Design Q1: exclude always wins — explicit semantic denylist overrides include."""
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig(
        patterns=[r"(^|_)address(_|$)"],
        exclude_patterns=[r"(^|_)ip_address(_|$)"],
    )
    cols = [_make_col("ip_address_hash", 0, 100), _make_col("street_address", 0, 100)]
    result = guard.run(cols, config)
    assert "street_address" in {c.name for c in result.failed}
    assert "ip_address_hash" in {c.name for c in result.passed}
    # metadata must record which exclude suppressed
    assert "ip_address_hash" in result.metadata["excluded"]


def test_pii_guard_invalid_exclude_fail_open_safe():
    """Design Q2: invalid exclude regex — fail-open safe (ignore, stay flagged).

    For compliance, safe is to keep column flagged if exclude is invalid, not to
    suppress. An invalid exclude is a config error at load; in the guard it
    stays ignored.
    """
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig.model_construct(
        enabled=True,
        patterns=[r"(^|_)email(_|$)"],
        exclude_patterns=[r"[invalid", r"(^|_)ip_address(_|$)"],
    )
    cols = [
        _make_col("user_email", 0, 100),  # should stay flagged despite invalid exclude
        _make_col("ip_address_hash", 0, 100),  # should be excluded by valid exclude
    ]
    result = guard.run(cols, config)
    failed = {c.name for c in result.failed}
    passed = {c.name for c in result.passed}
    assert "user_email" in failed, "invalid exclude must not unflag valid PII — fail-open safe"
    assert "ip_address_hash" in passed
    assert "[invalid" in result.metadata["invalid_exclude_patterns"]
    assert "[invalid" not in result.metadata.get("excluded", {}).get("user_email", "")


def test_pii_guard_exclude_metadata_audit_trail():
    """Design Q3: metadata must record which exclude suppressed a match for audit."""
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    cols = [_make_col("ip_address_hash", 0, 100), _make_col("street_address", 0, 100)]
    result = guard.run(cols, config)
    # ip_address_hash excluded
    assert "ip_address_hash" in result.metadata["excluded"]
    assert "ip_address_hash" in result.metadata["excluded_matches"]
    detail = result.metadata["excluded_matches"]["ip_address_hash"]
    assert "include" in detail and "exclude" in detail
    assert "address" in detail["include"].lower()
    assert "ip_address" in detail["exclude"].lower()
    # audit: reason mentions both
    reason = result.reasons["ip_address_hash"]
    assert "suppressed by exclude" in reason
    assert "ip_address" in reason.lower()
    # street_address not excluded, has matched
    assert "street_address" in result.metadata["matched"]


def test_pii_guard_example_yaml_in_sync():
    """Design Q4: defaults duplicated in pii.py and dataprune.yml.example — test sync."""

    import yaml

    from dataprune.core.guards.pii import PIIGuardConfig

    cfg = PIIGuardConfig()
    example_path = TESTS_DIR.parent / "dataprune.yml.example"
    assert example_path.exists(), "dataprune.yml.example must exist"
    data = yaml.safe_load(example_path.read_text())
    yml_pii = data.get("pii_guard", {})
    yml_patterns = yml_pii.get("patterns", [])
    yml_excludes = yml_pii.get("exclude_patterns", [])

    # Must match exactly — prevents drift
    assert yml_patterns == cfg.patterns, (
        f"dataprune.yml.example patterns drift from code defaults: "
        f"yml={yml_patterns} vs code={cfg.patterns}"
    )
    assert yml_excludes == cfg.exclude_patterns, (
        f"dataprune.yml.example exclude_patterns drift from code defaults: "
        f"yml={yml_excludes} vs code={cfg.exclude_patterns}"
    )


def test_pii_guard_keep_alive_pinning():
    """PII protection not overridable by keep-alive — pin current pipeline order.

    keep_alive runs first and routes to `kept`, so a tagged PII column never reaches
    pii guard. Leave behaviour alone, but pin it so it can't silently change.
    """
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    # Adapter with keep_alive on a PII column
    adapter = DuckDBAdapter(
        table_name="synthetic_wide_table",
        num_columns=100,
        seed=42,
        keep_alive_columns={"contact_email", "street_address"},
    )
    config = DataPruneConfig(table="synthetic_wide_table")
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.keep_alive_guard.enabled = True
    config.cleanup_list_guard.enabled = False
    config.pii_guard.enabled = True
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=adapter_keep_alive_provider(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )
    result = pipeline.run("synthetic_wide_table")
    # PII columns with keep-alive tag must NOT be prunable — they are kept, not pruned
    assert "contact_email" in result.kept
    assert "street_address" in result.kept
    assert "contact_email" not in result.prunable
    assert "street_address" not in result.prunable
    # They are kept via keep_alive, not via pii needs_review (since keep_alive runs first)
    assert "contact_email" not in result.needs_review
    assert result.data_source_failures == []
    # Guard order pin: keep_alive first, pii last
    guard_names = [name for name, _, _ in pipeline.guards]
    assert guard_names[0] == "keep_alive"
    assert guard_names[-1] == "pii"


# ---------------------------------------------------------------------------
# Exclude scoping — token explained, not whole column
# ---------------------------------------------------------------------------


def test_pii_guard_exclude_scopes_to_explained_token():
    """Exclude suppresses only the token it explains.

    ip_address_owner_email etc must be flagged because email/phone/ssn remain
    unexplained even though address is explained by ip_address/mac_address.
    """
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    must_flag = [
        "ip_address_owner_email",
        "ip_address_user_phone",
        "mac_address_contact_email",
        "ip_address_ssn",
        "signup_ip_address_email",
    ]
    cols = [_make_col(n, 0, 100) for n in must_flag]
    result = guard.run(cols, config)
    failed = {c.name for c in result.failed}
    for name in must_flag:
        assert name in failed, f"{name} must be flagged — has PII token beyond ip/mac_address"
        # Reason must be honest: says which token drove flag, not just "something matched"
        reason = result.reasons[name]
        # Should mention the driving token (email/phone/ssn) and suppressed address
        assert "email" in reason.lower() or "phone" in reason.lower() or "ssn" in reason.lower()
        assert "suppressed" in reason.lower()


def test_pii_guard_exclude_needs_token_span_containment():
    """An exclude explains an include only when the include token sits inside it.

    A shared boundary underscore is not coverage: the second `address`
    in `home_address_ip_address` and in `mac_address_address` is a
    postal token the `ip_address`/`mac_address` exclude does not cover.
    """
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    cols = [
        _make_col("home_address_ip_address", 0, 100),
        _make_col("mac_address_address", 0, 100),
        _make_col("ip_address_home_address", 0, 100),
        _make_col("ip_address_email", 0, 100),
        _make_col("ip_address", 0, 100),
        _make_col("home_ip_address", 0, 100),
        _make_col("mac_address", 0, 100),
    ]
    result = guard.run(cols, config)
    failed = {c.name for c in result.failed}
    passed = {c.name for c in result.passed}
    for name in (
        "home_address_ip_address",
        "mac_address_address",
        "ip_address_home_address",
        "ip_address_email",
    ):
        assert name in failed, f"{name} must be flagged — its address token is not covered"
    assert "email" in result.reasons["ip_address_email"].lower()
    for name in ("ip_address", "home_ip_address", "mac_address"):
        assert name in passed, f"{name} must not be flagged — its address token is covered"


def test_pii_guard_token_at_start_of_exclude_is_covered():
    """An include token starting exactly where its exclude starts is covered.

    The exclude token span starts at the same offset as the include
    token span here: containment must allow equal starts, or a column
    whose only token is the exclude's own token is flagged wrongly.
    """
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig(exclude_patterns=[r"(^|_)address_book(_|$)"])
    cols = [
        _make_col("address_book", 0, 100),
        _make_col("home_address_book", 0, 100),
    ]
    result = guard.run(cols, config)
    passed = {c.name for c in result.passed}
    assert passed == {"address_book", "home_address_book"}, result.reasons


def test_pii_guard_exclude_without_trailing_anchor_still_covers():
    """An exclude with no trailing anchor covers the token it names.

    The include match consumes the trailing separator underscore that
    the anchor-less exclude match never reaches, so only the trimmed
    token spans line up: the trimmed include token sits inside the
    exclude token. A following unexplained token still flags.
    """
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig(exclude_patterns=[r"(^|_)ip_address"])
    cols = [
        _make_col("ip_address_foo", 0, 100),
        _make_col("ip_address_foo_email", 0, 100),
    ]
    result = guard.run(cols, config)
    assert {c.name for c in result.passed} == {"ip_address_foo"}, result.reasons
    assert {c.name for c in result.failed} == {"ip_address_foo_email"}, result.reasons


def test_pii_guard_multiword_include_overlapping_exclude_is_flagged():
    """A multi-word include that only overlaps its exclude is flagged.

    The ``address_book`` include occurrence spans past the ``ip_address``
    exclude occurrence, sharing only part of it: overlap is not
    coverage, so the column stays flagged.
    """
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig(patterns=[r"(^|_)address_book(_|$)"])
    cols = [_make_col("ip_address_book", 0, 100)]
    result = guard.run(cols, config)
    assert {c.name for c in result.failed} == {"ip_address_book"}, result.reasons
    assert "address" in result.reasons["ip_address_book"].lower()


def test_pii_guard_exclude_contrast_explained_unexplained():
    """Contrast that pins intended semantics."""
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    cols = [
        _make_col("ip_address", 0, 100),
        _make_col("ip_address_hash", 0, 100),
        _make_col("mac_address_raw", 0, 100),
        _make_col("ip_address_email", 0, 100),
    ]
    result = guard.run(cols, config)
    passed = {c.name for c in result.passed}
    failed = {c.name for c in result.failed}

    # Fully explained -> NOT flagged
    assert "ip_address" in passed, "ip_address only token is address explained by ip_address"
    assert "ip_address_hash" in passed, "hashed IP columns must not be flagged (regression)"
    assert "mac_address_raw" in passed

    # One token explained, one not -> MUST be flagged
    assert "ip_address_email" in failed, "ip_address explains address but email remains"
    # Audit for suppressed case still honest
    assert "ip_address" in result.metadata["excluded"]
    assert "ip_address_hash" in result.metadata["excluded"]
    # Flagged despite suppression must show driver token
    assert "email" in result.reasons["ip_address_email"].lower()


def test_pii_guard_two_excludes_firing_on_one_column():
    """At least one case with two excludes firing on one column."""
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig()
    cols = [_make_col("ip_address_mac_address_email", 0, 100)]
    result = guard.run(cols, config)
    failed = {c.name for c in result.failed}
    assert "ip_address_mac_address_email" in failed
    reason = result.reasons["ip_address_mac_address_email"]
    # Must say email drove flag, and both ip_address and mac_address suppressed address
    assert "email" in reason.lower()
    assert "ip_address" in reason.lower()
    assert "mac_address" in reason.lower()
    assert "suppressed" in reason.lower()


# ---------------------------------------------------------------------------
# Duplicate compile + ineffective exclude
# ---------------------------------------------------------------------------


def test_pii_guard_invalid_include_pattern_warns_once_and_withholds(caplog):
    """One invalid include warns once and withholds every candidate."""
    import logging

    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig.model_construct(
        enabled=True,
        patterns=["[invalid", "(^|_)email(_|$)"],
        exclude_patterns=[],
    )
    cols = [_make_col("user_email", 0, 100)]

    # Capture at WARNING level
    caplog.set_level(logging.WARNING)
    caplog.clear()
    result = guard.run(cols, config)

    # Fail-closed: every candidate withheld, never PRUNE.
    assert {c.name for c in result.failed} == {"user_email"}
    assert result.passed == []
    assert "misconfigured" in result.reasons["user_email"].lower()
    # Exactly one warning for the single invalid include, at compile and once for the
    # misconfiguration; a duplicated compile block would double the first.
    invalid_warnings = [rec for rec in caplog.records if "Invalid PII regex skipped" in rec.message]
    assert len(invalid_warnings) == 1, (
        f"expected 1 warning, got {len(invalid_warnings)}: {invalid_warnings}"
    )
    misconfigured_warnings = [rec for rec in caplog.records if "fail-closed" in rec.message]
    assert len(misconfigured_warnings) == 1
    # Also metadata
    assert result.metadata["invalid_patterns"] == ["[invalid"]


def test_pii_guard_invalid_exclude_single_warning(caplog):
    """One invalid exclude is a config error at load; in the guard it stays ignored, once."""
    import logging

    import pytest
    from pydantic import ValidationError

    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    # Config load refuses the invalid exclude, naming the field and the pattern.
    with pytest.raises(ValidationError) as excinfo:
        PIIGuardConfig(
            patterns=["(^|_)email(_|$)"],
            exclude_patterns=["[invalid", "(^|_)ip_address(_|$)"],
        )
    assert "exclude_patterns" in str(excinfo.value)
    assert "[invalid" in str(excinfo.value)
    # Guard alone (validation bypassed) ignores the invalid exclude: the column
    # stays flagged, and the skip warns once.
    config = PIIGuardConfig.model_construct(
        enabled=True,
        patterns=["(^|_)email(_|$)"],
        exclude_patterns=["[invalid", "(^|_)ip_address(_|$)"],
    )
    cols = [_make_col("user_email", 0, 100), _make_col("ip_address_hash", 0, 100)]
    caplog.set_level(logging.WARNING)
    caplog.clear()
    result = guard.run(cols, config)

    assert "user_email" in {c.name for c in result.failed}
    assert "ip_address_hash" in {c.name for c in result.passed}
    invalid_ex_warnings = [
        rec for rec in caplog.records if "Invalid PII exclude regex skipped" in rec.message
    ]
    assert len(invalid_ex_warnings) == 1
    assert result.metadata["invalid_exclude_patterns"] == ["[invalid"]


def test_pii_guard_ineffective_exclude_reported_via_metadata_and_warnings():
    """Exclude that explains nothing is silent no-op — must be visible.

    Requirements:
    - Surfaced in metadata alongside invalid_patterns keys
    - Via pipeline warnings channel (Guard Warnings table / markdown)
    - Not silently dropped from config
    """
    from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig

    guard = PIIGuard()
    config = PIIGuardConfig(
        patterns=["(^|_)email(_|$)", "(^|_)address(_|$)"],
        exclude_patterns=["^sandbox_.*", "(^|_)test(_|$)"],
    )
    cols = [
        _make_col("sandbox_user_email", 0, 100),
        _make_col("test_email", 0, 100),
        _make_col("user_email", 0, 100),
    ]
    result = guard.run(cols, config)

    # Behaviour stays: ineffective excludes do NOT suppress (token-scoping correct)
    failed = {c.name for c in result.failed}
    assert "sandbox_user_email" in failed, (
        "sandbox exclude explains no token, so should still be flagged"
    )
    assert "test_email" in failed
    assert "user_email" in failed

    # But must be reported via metadata key following naming style
    assert "ineffective_exclude_patterns" in result.metadata
    ineffective = result.metadata["ineffective_exclude_patterns"]
    assert "^sandbox_.*" in ineffective
    assert "(^|_)test(_|$)" in ineffective
    # Stays in config (not dropped)
    assert "^sandbox_.*" in config.exclude_patterns
    assert "(^|_)test(_|$)" in config.exclude_patterns

    # And via pipeline warnings channel (warning key)
    assert "warning" in result.metadata
    warning_msg = result.metadata["warning"]
    assert "ineffective" in warning_msg.lower()
    assert "sandbox" in warning_msg.lower() or "^sandbox_.*" in warning_msg

    # Pipeline collects warnings into Guard Warnings table — test the collection path
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline, Discovery

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=20, seed=1)
    cfg = DataPruneConfig(table="synthetic_wide_table")
    cfg.pii_guard.patterns = ["(^|_)email(_|$)", "(^|_)address(_|$)"]
    cfg.pii_guard.exclude_patterns = ["^sandbox_.*", "(^|_)test(_|$)"]
    cfg.usage_guard.max_queries = 1000
    cfg.recency_guard.min_age_days = 1
    cfg.lineage_guard.enabled = False
    cfg.critical_guard.protected_columns = []
    cfg.critical_guard.protected_patterns = []
    cfg.keep_alive_guard.enabled = False
    cfg.cleanup_list_guard.enabled = False
    cfg.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=adapter_keep_alive_provider(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=cfg,
    )
    candidates = [
        adapter.get_metadata_map()[c.name] for c in adapter.get_all_columns("synthetic_wide_table")
    ]
    discovery = Discovery(
        table="synthetic_wide_table",
        all_columns=tuple(c.name for c in candidates),
        columns=tuple(candidates),
    )
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    validation = pipeline.validate(discovery, context, review_failure, static_failure)
    # Pipeline warnings should contain pii entry for ineffective excludes
    assert "pii" in validation.warnings or any(
        "ineffective" in v.lower() for v in validation.warnings.values()
    )


# --- PII misconfiguration must fail closed, asserted on outcome not wording ----
#
# The defect these replace: an empty or all-invalid pattern list left
# valid_patterns empty, nothing matched, and every PII column passed to the
# prune list while the scan looked normal. Asserting on the warning text would
# pass against main too — these assert which columns end up where.


def _pii_cols():
    return [
        ColumnMetadata(name="user_email", table="t", query_count=0, created_date="2024-01-01"),
        ColumnMetadata(name="safe_col", table="t", query_count=0, created_date="2024-01-01"),
    ]


def test_pii_empty_pattern_list_fails_every_column_closed():
    """patterns: [] with the guard enabled cannot silently pass PII."""
    result = PIIGuard().run(_pii_cols(), PIIGuardConfig(enabled=True, patterns=[]))
    assert result.passed == [], "empty patterns passed columns — PII would reach the prune list"
    assert len(result.failed) == 2


def test_pii_all_invalid_patterns_fail_every_column_closed():
    """A config typo that makes every regex uncompilable must not disable detection."""
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PIIGuardConfig(enabled=True, patterns=["[unclosed", "(also_bad"])
    result = PIIGuard().run(
        _pii_cols(),
        PIIGuardConfig.model_construct(
            enabled=True,
            patterns=["[unclosed", "(also_bad"],
            exclude_patterns=[],
        ),
    )
    assert result.passed == []
    assert len(result.failed) == 2


def test_pii_misconfigured_pattern_is_evaluated_and_reviewed():
    """The misconfigured-pattern early return counts as evaluated, not unevaluated.

    Without the explicit flag, the record would list pii as not evaluated
    and emit would refuse — even though the guard ran and withheld
    every column for review.
    """
    from dataprune.adapters.protocols import ColumnReport, Known
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline
    from dataprune.core.runs import RunRecord

    class _Adapter:
        def get_all_columns(self, table):
            from dataprune.adapters.protocols import SchemaColumn

            # Native kinds so columns reach the PII guard; this test
            # is about PII, not kind.
            return [SchemaColumn(name=n, kind=Known("native")) for n in ("user_email", "safe_col")]

        def get_column_usage(self, table, window_days):
            return [
                ColumnReport(
                    name=n, table=table, query_count=Known(0), created_on=Known(date(2024, 1, 1))
                )
                for n in ("user_email", "safe_col")
            ]

    config = DataPruneConfig()
    config.pii_guard.enabled = True
    config.pii_guard.patterns = []

    adapter = _Adapter()
    result = DataPrunePipeline(usage_provider=adapter, schema_provider=adapter, config=config).run(
        "t"
    )
    assert result.guard_metadata["pii"]["evaluated"] is True
    assert set(result.needs_review) == {"user_email", "safe_col"}
    assert "pii" not in RunRecord.from_result(result, run_id="r", adapter="fake").not_evaluated


def test_pii_one_bad_pattern_withholds_everything():
    """A single bad include withholds everything: it may have been the detecting pattern."""
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PIIGuardConfig(enabled=True, patterns=[r"(^|_)email(_|$)", "[unclosed"])
    result = PIIGuard().run(
        _pii_cols(),
        PIIGuardConfig.model_construct(
            enabled=True,
            patterns=[r"(^|_)email(_|$)", "[unclosed"],
            exclude_patterns=[],
        ),
    )
    assert result.passed == []
    assert {c.name for c in result.failed} == {"user_email", "safe_col"}
    assert "misconfigured" in result.reasons["user_email"].lower()


def test_pii_disabled_still_passes_and_is_not_caught_by_the_empty_branch():
    """Disabled is a deliberate choice; misconfigured is not. They must not converge."""
    result = PIIGuard().run(_pii_cols(), PIIGuardConfig(enabled=False, patterns=[]))
    assert len(result.passed) == 2
    assert result.failed == []


def test_disabled_guard_metadata_lists_enabled_first():
    from dataprune.core.guards.lineage import LineageGuard

    result = LineageGuard().run(
        [_make_col("a", 0, 100)],
        LineageGuardConfig(enabled=False),
        make_guard_context(),
    )
    assert list(result.metadata)[:2] == ["enabled", "evaluated"]


def test_tag_expiry_order_key_dates_rank_by_aoe_deadline():
    from datetime import datetime

    from dataprune.core.guards.keep_alive import _latest_expiry, _tag_expiry_order_key

    assert _tag_expiry_order_key(date(2030, 6, 1)) == datetime(
        2030, 6, 2, 12, tzinfo=UTC
    )  # date-literal: parse-only
    noon = datetime(2030, 6, 1, 12, tzinfo=UTC)  # date-literal: parse-only
    assert _tag_expiry_order_key(noon) == noon
    # A date-only expiry on the same day outranks a noon datetime: dates
    # rank by the instant they lapse (D+1 12:00 UTC, the AoE rule).
    assert _latest_expiry([date(2030, 6, 1), noon], key=_tag_expiry_order_key) == date(
        2030, 6, 1
    )  # date-literal: parse-only


def test_guards_declare_their_routes():
    """Each guard declares its routing; only the three special routes differ."""
    from dataprune.core.guards.cleanup_list import CleanupListGuard
    from dataprune.core.guards.column_kind import ColumnKindGuard
    from dataprune.core.guards.critical import CriticalGuard
    from dataprune.core.guards.keep_alive import KeepAliveGuard
    from dataprune.core.guards.lineage import LineageGuard
    from dataprune.core.guards.pii import PIIGuard
    from dataprune.core.guards.recency import RecencyGuard
    from dataprune.core.guards.usage import UsageGuard

    assert LineageGuard.route == "downstream"
    assert PIIGuard.route == "review"
    assert CleanupListGuard.route == "scheduled"
    for guard in (
        KeepAliveGuard,
        ColumnKindGuard,
        UsageGuard,
        RecencyGuard,
        CriticalGuard,
    ):
        assert getattr(guard, "route", "standard") == "standard"


def _pii_pipeline():
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = DuckDBAdapter(table_name="synthetic_wide_table", num_columns=100, seed=42)
    config = DataPruneConfig(table="synthetic_wide_table")
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.pii_guard.enabled = True
    config.circuit_breaker.max_prune_fraction = 1.0
    return DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=adapter_keep_alive_provider(adapter, "duckdb"),
        cleanup_list_provider=adapter,
        config=config,
    )


def test_pii_routing_follows_the_declared_route(monkeypatch):
    """The pipeline routes PII failures by the guard's declared route, not its name."""
    from dataprune.core.guards.pii import PIIGuard

    result = _pii_pipeline().run("synthetic_wide_table")
    assert "contact_email" in result.needs_review
    assert result.guard_metadata["pii"]["route"] == "review"
    monkeypatch.setattr(PIIGuard, "route", "standard")
    patched = _pii_pipeline().run("synthetic_wide_table")
    assert "contact_email" in patched.kept
    assert "contact_email" not in patched.needs_review
    assert patched.guard_metadata["pii"]["route"] == "standard"

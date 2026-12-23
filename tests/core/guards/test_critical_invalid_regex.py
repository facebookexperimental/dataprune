# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Invalid critical-guard regex silently unprotects the column.

Before the fix:

    protected_patterns = ['secret_[', 'nomatch']    # first invalid
    secret_token -> prunable: ['secret_token']  protected: []  warning: None

Critical exists to protect columns someone named. A typo in config removes
protection and report says nothing.

Port of the PII guard fix. The same defect exists because that fix never applied next door.

Fix: invalid protected_patterns must fail closed and emit warning. We choose
fail-closed withhold-all (failed=protected for all candidates) because broken
protection means cannot know what it was protecting — bigger hammer than PII
REVIEW, justified for protection guard.

Tests: behavioural difference, not missing attribute, so regression can run at old.
"""

from __future__ import annotations

from helpers import make_column

from dataprune.core.guards.critical import CriticalGuard, CriticalGuardConfig
from dataprune.core.models import ColumnMetadata


def _col(name: str) -> ColumnMetadata:
    return make_column(name, created_date="2020-01-01")


def test_invalid_protected_pattern_fail_closed():
    # Config load refuses the invalid pattern; guard alone (validation
    # bypassed) withholds everything.
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as excinfo:
        CriticalGuardConfig(protected_patterns=["secret_[", "nomatch"])
    assert "protected_patterns" in str(excinfo.value)
    assert "secret_[" in str(excinfo.value)
    guard = CriticalGuard()
    config = CriticalGuardConfig.model_construct(
        protected_columns=[],
        protected_patterns=["secret_[", "nomatch"],
    )
    candidates = [_col("secret_token"), _col("other_col")]

    result = guard.run(candidates, config)

    # Fail-closed: all columns withheld as protected when any regex invalid
    assert len(result.failed) == 2, (
        f"expected all protected, got passed {[c.name for c in result.passed]}"
    )
    assert len(result.passed) == 0
    assert "secret_token" in [c.name for c in result.failed]
    # Warning must be surfaced in metadata (and via logger)
    assert result.metadata.get("warning") is not None
    assert "secret_[" in result.metadata.get("warning", "")
    assert "secret_[" in result.metadata.get("invalid_patterns", [])


def test_invalid_allowlist_regex_alias_rejected():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="allowlist_regex"):
        CriticalGuardConfig(allowlist_regex=["secret_["])


def test_valid_pattern_still_protects_regression():
    # Regression: valid pattern must still protect, no warning. Must PASS at old.
    guard = CriticalGuard()
    config = CriticalGuardConfig(protected_patterns=["secret_.*"])
    candidates = [_col("secret_token"), _col("other")]

    result = guard.run(candidates, config)

    assert [c.name for c in result.failed] == ["secret_token"]
    assert [c.name for c in result.passed] == ["other"]
    # No invalid, so no fail-closed warning (metadata warning may be absent)
    assert result.metadata.get("invalid_patterns") == []


def test_no_patterns_no_protection_regression():
    # Regression: no patterns → no protection, must PASS at old
    guard = CriticalGuard()
    config = CriticalGuardConfig(protected_patterns=[])
    candidates = [_col("secret_token")]

    result = guard.run(candidates, config)

    assert len(result.passed) == 1
    assert len(result.failed) == 0

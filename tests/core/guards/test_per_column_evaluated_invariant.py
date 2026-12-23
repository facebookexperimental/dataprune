# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Parametrized invariant: per-column provider error must not collapse into guard-level unevaluated.

Partial provider failure disappeared from run-record audit because
guard-level evaluated used any(evaluated_per_column.values()) — one success hid
the failure. Fix is all() + persisting evaluated_per_column to RunRecord.

Aggregate must be False on partial failure, not True.
Skipping must be derived from guard's own metadata contract (evaluated_per_column
in metadata), not a literal dict alone. Single classification predicate
(_GUARD_PER_COLUMN_SETUPS) and unclassified guard with channel must FAIL not skip.

Do NOT assert blanket rule "any provider failure => not evaluated".
Verified at guards/cleanup_list.py:70-110 — criterion is whether failed call feeds guard's decision.
Keep-alive tags do (expiry decides), cleanup-list version lookup does not.
Each guard declares which calls are decision-bearing; invariant asserts only those affect evaluated_per_column.
One guard (keep_alive) is decision-bearing, not two — only its secondary is decision-bearing.

Parametrization is over the declared guard sections. 9 guards today:
4 emit the per-column channel and are fully exercised (cleanup-list
and keep-alive through mixed provider outcomes; lineage and
column-kind through their not-applicable results, the only results
carrying the channel), and 5 have no per-column channel and skip
with a reason naming why.
"""

from __future__ import annotations

import pytest
from guard_contexts import make_guard_context
from helpers import make_column

from dataprune.core.config import GUARD_SECTION_NAMES, DataPruneConfig
from dataprune.core.guards.circuit_breaker import CircuitBreakerGuard
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.guards.column_kind import ColumnKindGuard, ColumnKindGuardConfig
from dataprune.core.guards.critical import CriticalGuard
from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
from dataprune.core.guards.pii import PIIGuard
from dataprune.core.guards.recency import RecencyGuard
from dataprune.core.guards.usage import UsageGuard
from dataprune.core.models import ColumnMetadata, FunnelStage, PipelineResult
from dataprune.core.runs import RunRecord


def _col(name: str) -> ColumnMetadata:
    return make_column(name, created_date="2020-01-01")


# ---- Primary failure providers (is_* raises) ----


class _MixedCleanupListProvider:
    """Provider that raises for err_col on primary, succeeds for ok_col."""

    def is_on_cleanup_list(self, table: str, column: str) -> bool:
        if column == "err_col":
            raise RuntimeError("boom")
        return False

    def get_cleanup_list_version(self, table: str, column: str):
        return None


class _MixedKeepAliveProvider:
    """Provider that raises for err_col on primary, succeeds for ok_col."""

    def is_keep_alive(self, table: str, column: str) -> bool:
        if column == "err_col":
            raise RuntimeError("timeout")
        return False

    def get_keep_alive_tags(self, table: str, column: str):
        return []


# ---- Secondary failure providers ----


class _CleanupListSecondaryProvider:
    """Secondary get_cleanup_list_version raises — NOT decision-bearing.

    Verified at guards/cleanup_list.py:70-110: version lookup does NOT feed decision
    whether column is already cleaned. So secondary failure must NOT mark not evaluated.
    """

    def is_on_cleanup_list(self, table: str, column: str) -> bool:
        return False

    def get_cleanup_list_version(self, table: str, column: str):
        if column == "err_col":
            raise RuntimeError("version boom")
        return None  # noqa: RET501


class _KeepAliveSecondaryProvider:
    """Secondary get_keep_alive_tags raises — IS decision-bearing.

    Tags decide expiry; if they cannot be read, guard cannot distinguish live vs expired
    and keeps column by default. Keeping is correct; calling it evaluated is not.
    """

    def is_keep_alive(self, table: str, column: str) -> bool:
        # err_col returns True so it goes to get_tags path, ok_col returns False
        return column == "err_col"

    def get_keep_alive_tags(self, table: str, column: str):
        if column == "err_col":
            raise RuntimeError("tags boom")
        return []


# Single classification predicate for guards with per-column error channel.
# Each setup: (guard class, config factory, context factory, expected
# evaluated_per_column, expected passed names, expected failed names,
# run-record state: "not_evaluated" or "not_applicable").
# Cleanup-list and keep-alive carry the channel on their main path, so
# their setups mix one provider success with one provider failure.
# Lineage and column-kind carry the channel only on their
# not-applicable results (their main paths record per-column provider
# errors as data-source failures instead), so their setups declare the
# capability absent and pin the channel's all-False map plus the
# record's not-applicable classification.
_GUARD_PER_COLUMN_SETUPS = {
    "cleanup_list_guard": (
        CleanupListGuard,
        lambda: CleanupListGuardConfig(enabled=True),
        lambda: make_guard_context(cleanup_list_provider=_MixedCleanupListProvider()),
        {"ok_col": True, "err_col": False},
        {"ok_col"},
        {"err_col"},
        "not_evaluated",
    ),
    "keep_alive_guard": (
        KeepAliveGuard,
        lambda: KeepAliveGuardConfig(enabled=True),
        lambda: make_guard_context(keep_alive_provider=_MixedKeepAliveProvider()),
        {"ok_col": True, "err_col": False},
        {"ok_col"},
        {"err_col"},
        "not_evaluated",
    ),
    "lineage_guard": (
        LineageGuard,
        lambda: LineageGuardConfig(enabled=False),
        lambda: make_guard_context(declared_capabilities={"lineage": False}),
        {"ok_col": False, "err_col": False},
        {"ok_col", "err_col"},
        set(),
        "not_applicable",
    ),
    "column_kind_guard": (
        ColumnKindGuard,
        lambda: ColumnKindGuardConfig(enabled=True),
        lambda: make_guard_context(declared_capabilities={"column_kind": False}),
        {"ok_col": False, "err_col": False},
        {"ok_col", "err_col"},
        set(),
        "not_applicable",
    ),
}

# Guards whose metadata truly has no per-column channel, with why.
# A guard in neither dict fails as unclassified, so a new guard
# section cannot silently join the skipped set.
_NO_PER_COLUMN_CHANNEL = {
    "circuit_breaker": (
        "scan-level prunable-fraction check (should_halt); it issues "
        "no per-column verdicts and emits no per-column metadata"
    ),
    "critical_guard": (
        "decides from column names against protected patterns; no provider call can fail per column"
    ),
    "pii_guard": (
        "decides from column names against PII patterns; no provider call can fail per column"
    ),
    "recency_guard": (
        "decides from each column's creation date against the "
        "reference date; no provider call can fail per column"
    ),
    "usage_guard": (
        "decides from usage evidence carried on the columns and "
        "the guard context; no provider call can fail per column"
    ),
}

# Secondary failure setups with expected outcome
# (guard_class, config_factory, provider, ctx_key, expected_evaluated_per_column, expected_aggregate)
_GUARD_SECONDARY_SETUPS = {
    "cleanup_list_guard": (
        CleanupListGuard,
        lambda: CleanupListGuardConfig(enabled=True),
        _CleanupListSecondaryProvider(),
        "cleanup_list_provider",
        {"ok_col": True, "err_col": True},  # secondary NOT decision-bearing => still evaluated
        True,
    ),
    "keep_alive_guard": (
        KeepAliveGuard,
        lambda: KeepAliveGuardConfig(enabled=True),
        _KeepAliveSecondaryProvider(),
        "keep_alive_provider",
        {"ok_col": True, "err_col": False},  # secondary IS decision-bearing => not evaluated
        False,
    ),
}

# Which guards have secondary decision-bearing? Sweep answer is one guard, not two.
_SECONDARY_DECISION_BEARING = {
    "cleanup_list_guard": False,
    "keep_alive_guard": True,
}

_ALL_GUARDS = {
    "circuit_breaker": CircuitBreakerGuard,
    "column_kind_guard": ColumnKindGuard,
    "cleanup_list_guard": CleanupListGuard,
    "critical_guard": CriticalGuard,
    "keep_alive_guard": KeepAliveGuard,
    "lineage_guard": LineageGuard,
    "pii_guard": PIIGuard,
    "recency_guard": RecencyGuard,
    "usage_guard": UsageGuard,
}


def _has_per_column_channel(metadata: dict) -> bool:
    return "evaluated_per_column" in metadata


def _config_for(config_key: str, enabled: bool):
    """Guard config with the given enabled state, where the guard has one."""
    model_cls = DataPruneConfig.model_fields[config_key].annotation
    if "enabled" in model_cls.model_fields:
        return model_cls(enabled=enabled)
    return model_cls()


def _smoke_metadata_for_guard(config_key: str) -> dict:
    """Merged metadata from smoke runs covering each guard's result shapes.

    Three probes: enabled with a plain context, enabled with the
    lineage and column-kind capabilities declared absent, and
    disabled with those declarations. The channel key appears on
    different shapes per guard (main path for cleanup-list and
    keep-alive, not-applicable results for lineage and
    column-kind), so no single probe suffices. No exception is
    caught: a guard that crashes on a smoke run fails the test
    instead of reading as channel-less.
    """
    guard_cls = _ALL_GUARDS[config_key]
    if not hasattr(guard_cls, "run"):
        # Scan-level check (circuit breaker): no per-column run
        # protocol exists to smoke, and none is claimed.
        return {}
    cols = [_col("a"), _col("b")]
    declined = make_guard_context(declared_capabilities={"lineage": False, "column_kind": False})
    probes = [
        (_config_for(config_key, True), make_guard_context()),
        (_config_for(config_key, True), declined),
        (_config_for(config_key, False), declined),
    ]
    merged: dict = {}
    for cfg, context in probes:
        result = guard_cls().run(cols, cfg, context=context)
        merged.update(result.metadata or {})
    return merged


@pytest.mark.parametrize(
    "config_key",
    GUARD_SECTION_NAMES,
    ids=lambda k: k,
)
def test_per_column_evaluation_isolation(config_key: str) -> None:
    if config_key not in _GUARD_PER_COLUMN_SETUPS:
        smoke_meta = _smoke_metadata_for_guard(config_key)
        if _has_per_column_channel(smoke_meta):
            pytest.fail(
                f"Unclassified guard '{config_key}' has per-column channel "
                f"(metadata contains evaluated_per_column={smoke_meta.get('evaluated_per_column')}) "
                f"but is not in _GUARD_PER_COLUMN_SETUPS. Add a setup.",
            )
        if config_key not in _NO_PER_COLUMN_CHANNEL:
            pytest.fail(
                f"Unclassified guard '{config_key}': smoke metadata shows no "
                "per-column channel, but no no-channel reason is recorded. "
                "Add a setup or a _NO_PER_COLUMN_CHANNEL entry.",
            )
        pytest.skip(
            f"{config_key} has no per-column error channel: {_NO_PER_COLUMN_CHANNEL[config_key]}",
        )

    (
        guard_cls,
        config_factory,
        context_factory,
        expected_epc,
        expected_passed,
        expected_failed,
        record_state,
    ) = _GUARD_PER_COLUMN_SETUPS[config_key]
    guard = guard_cls()
    config = config_factory()
    cols = [_col("ok_col"), _col("err_col")]
    context = context_factory()

    result = guard.run(cols, config, context=context)

    assert _has_per_column_channel(result.metadata)
    epc = result.metadata["evaluated_per_column"]
    assert isinstance(epc, dict)
    assert epc == expected_epc

    assert "evaluated" in result.metadata
    assert result.metadata["evaluated"] is False

    passed_names = {c.name for c in result.passed}
    failed_names = {c.name for c in result.failed}
    assert passed_names == expected_passed
    assert failed_names == expected_failed

    short = config_key.replace("_guard", "")
    funnel = [FunnelStage(name="discovered", count=2, columns=["ok_col", "err_col"])]
    pr2 = PipelineResult(
        table="t",
        total_columns=2,
        funnel=funnel,
        prunable=["ok_col"],
        kept=["err_col"],
        needs_review=[],
        halted=False,
        halt_reason=None,
        warnings={},
        guard_metadata={short: result.metadata},
    )
    rec = RunRecord.from_result(pr2, run_id="test_run", adapter="test_adapter")
    if record_state == "not_evaluated":
        assert short in rec.not_evaluated
        assert rec.evaluated_per_column[short] == expected_epc
    else:
        # Not-applicable wins in the record: neither evaluated nor
        # not-evaluated, and the all-False map is not carried as a
        # per-column evaluation.
        assert short in rec.not_applicable
        assert short not in rec.not_evaluated
        assert short not in rec.evaluated_per_column


@pytest.mark.parametrize(
    "config_key",
    sorted(_GUARD_SECONDARY_SETUPS.keys()),
    ids=lambda k: f"{k}_secondary",
)
def test_secondary_failure_decision_bearing(config_key: str) -> None:
    """Secondary failure affects evaluated only if decision-bearing.

    Keep-alive tags do (expiry), cleanup-list version lookup does not.
    This is why the defect existed: previous invariant passed with primary/secondary split.
    Sweep answer is one guard (keep_alive), not two.
    """
    guard_cls, config_factory, provider, ctx_key, expected_epc, expected_agg = (
        _GUARD_SECONDARY_SETUPS[config_key]
    )
    guard = guard_cls()
    config = config_factory()
    cols = [_col("ok_col"), _col("err_col")]
    context = make_guard_context(**{ctx_key: provider})

    result = guard.run(cols, config, context=context)

    epc = result.metadata["evaluated_per_column"]
    assert epc == expected_epc, (
        f"{config_key} secondary: expected {expected_epc}, got {epc} — "
        f"decision_bearing={_SECONDARY_DECISION_BEARING[config_key]}"
    )
    assert result.metadata["evaluated"] is expected_agg

    # Verify decision-bearing declaration matches expectation
    is_bearing = _SECONDARY_DECISION_BEARING[config_key]
    if config_key == "keep_alive_guard":
        assert is_bearing is True, "keep_alive secondary IS decision-bearing"
    elif config_key == "cleanup_list_guard":
        assert is_bearing is False, "cleanup-list secondary NOT decision-bearing"

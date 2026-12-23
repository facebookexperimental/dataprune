# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression for funnel collapse with a partial adapter: missing provider vs failing provider.

A partial adapter without keep-alive retained every column: every slot wired
unconditionally, so the guard failed closed on the missing method. A full
adapter implements all providers, so the demo never caught it.

This file ensures:
  1. An adapter missing a provider method does NOT kill the funnel (unwired -> allow all).
  2. A wired provider that raises still fails closed (keep).
  3. The explicit capability check helper behaves as specified.

KeepAliveGuard two postures that must both survive:
  provider is None      -> warn, allow all   (unwired; hermetic tests rely on this)
  provider raises       -> fail closed, keep (a wired provider that errors)
Do not collapse them.

See also: KeepAliveGuard postures in dataprune/core/guards/keep_alive.py
"""

from datetime import date, timedelta

import pytest

from dataprune.adapters.protocols import (
    CleanupListProvider,
    ColumnReport,
    KeepAliveProvider,
    Known,
    LineageProvider,
    OwnerProvider,
    RecencyCheckpointProvider,
    SchemaProvider,
    Unknown,
    UsageProvider,
    known_or_unknown,
)
from dataprune.cli.commands.scan import provider_or_none
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline


def _make_col(name, query_count=0, age_days=200, table="events_wide"):
    return ColumnReport(
        name=name,
        table=table,
        query_count=known_or_unknown(query_count, "usage not reported for this column"),
        created_on=Known(date.today() - timedelta(days=age_days)),
    )


# ---------------------------------------------------------------------------
# Helpers mimicking a partial adapter vs DuckDBAdapter
# ---------------------------------------------------------------------------


class FakePartialAdapter:
    """Implements 4 of 5 providers, intentionally missing keep-alive (the bug)."""

    def __init__(self):
        self._cols = ["col_a", "col_b", "col_c"]

    def get_all_columns(self, table):
        from dataprune.adapters.protocols import SchemaColumn

        # Native kinds so columns reach the keep-alive stage; this
        # test is about keep-alive wiring, not kind.
        return [SchemaColumn(name=c, kind=Known("native")) for c in self._cols]

    def get_column_usage(self, table, window_days):
        return [_make_col(c) for c in self._cols]

    def get_downstream_consumers(self, table, column):
        return Known([])

    def resolve_owner(self, table, column):
        return Known("owner")

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_cleanup_list_version(self, table, column):
        return Unknown("no cleanup list version reported")

    # Note: no is_keep_alive, no get_keep_alive_tags -> should wire as None


class FakeFullAdapter:
    """Implements all five, like DuckDBAdapter."""

    # No kind distinction, like DuckDB.
    declared_capabilities = {"column_kind": False}

    def __init__(self):
        self._cols = ["col_a", "col_b"]

    def get_all_columns(self, table):
        from dataprune.adapters.protocols import SchemaColumn

        return [SchemaColumn(name=c) for c in self._cols]

    def get_column_usage(self, table, window_days):
        return [_make_col(c) for c in self._cols]

    def get_downstream_consumers(self, table, column):
        return Known([])

    def resolve_owner(self, table, column):
        return Known("owner")

    def is_keep_alive(self, table, column):
        return Known(False)

    def get_keep_alive_tags(self, table, column):
        return Known([])

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_cleanup_list_version(self, table, column):
        return Unknown("no cleanup list version reported")


class RaisingKeepAliveProvider:
    def is_keep_alive(self, table, column):
        raise RuntimeError("keep-alive source down")

    def get_keep_alive_tags(self, table, column):
        return []


# ---------------------------------------------------------------------------
# Capability helper unit tests
# ---------------------------------------------------------------------------


def test_provider_or_none_returns_obj_when_present():
    adapter = FakeFullAdapter()
    assert provider_or_none(adapter, KeepAliveProvider) is adapter
    assert provider_or_none(adapter, SchemaProvider) is adapter
    assert provider_or_none(adapter, UsageProvider) is adapter
    assert provider_or_none(adapter, LineageProvider) is adapter
    assert provider_or_none(adapter, OwnerProvider) is adapter
    assert provider_or_none(adapter, CleanupListProvider) is adapter


def test_provider_or_none_returns_none_when_missing():
    adapter = FakePartialAdapter()
    assert provider_or_none(adapter, KeepAliveProvider) is None
    # optional capability the fake never declared
    assert provider_or_none(adapter, RecencyCheckpointProvider) is None
    assert provider_or_none(FakeFullAdapter(), RecencyCheckpointProvider) is None


# ---------------------------------------------------------------------------
# Funnel behavior: missing vs failing
# ---------------------------------------------------------------------------


def test_adapter_missing_keep_alive_does_not_kill_funnel():
    """Missing method -> provider None -> allow all (unwired posture).

    A partial adapter without keep-alive must not collapse the funnel.
    After fix, missing keep-alive should behave like hermetic tests:
    warn and allow all, not fail closed.
    """
    adapter = FakePartialAdapter()

    # Simulate fixed CLI wiring
    keep_provider = provider_or_none(adapter, KeepAliveProvider)
    assert keep_provider is None, "Partial adapter should be unwired for keep-alive"

    config = DataPruneConfig(table="events_wide")
    # Turn off other guards so we can isolate keep-alive stage
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.pii_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.keep_alive_guard.enabled = True
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=provider_or_none(adapter, LineageProvider),
        owner_provider=provider_or_none(adapter, OwnerProvider),
        keep_alive_provider=keep_provider,  # None -> allow all
        cleanup_list_provider=provider_or_none(adapter, CleanupListProvider),
        config=config,
    )

    result = pipeline.run("events_wide")
    # Funnel: discovered 3, keep_alive_not_evaluated still 3 (not 0) — guard did not run
    discovered = next(s for s in result.funnel if s.name == "discovered")
    ka_stage = next(s for s in result.funnel if "keep_alive" in s.name)
    assert discovered.count == 3
    assert ka_stage.count == 3, f"missing provider should allow all, got {ka_stage.count}"
    # When provider missing, evaluated=False, so stage must be _not_evaluated not _passed
    assert ka_stage.name == "keep_alive_not_evaluated"
    assert len(result.prunable) == 3
    # Warning surfaced
    assert "keep_alive" in result.warnings or any("keep_alive" in k for k in result.warnings)


def test_wired_keep_alive_raising_still_fails_closed():
    """Wired provider that raises must fail closed (keep), not allow all.

    The two postures must NOT collapse: turning a real provider failure into
    'allow all' would let a broken keep-alive source read as 'nothing is protected'.
    """
    adapter = FakeFullAdapter()

    config = DataPruneConfig(table="events_wide")
    config.usage_guard.max_queries = 1000
    config.recency_guard.min_age_days = 1
    config.lineage_guard.enabled = False
    config.critical_guard.protected_columns = []
    config.critical_guard.protected_patterns = []
    config.pii_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.keep_alive_guard.enabled = True
    config.circuit_breaker.max_prune_fraction = 1.0

    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        owner_provider=adapter,
        keep_alive_provider=RaisingKeepAliveProvider(),  # wired but broken
        cleanup_list_provider=adapter,
        config=config,
    )

    result = pipeline.run("events_wide")
    discovered = next(s for s in result.funnel if s.name == "discovered")
    ka_stage = next(s for s in result.funnel if "keep_alive" in s.name)

    assert discovered.count == 2
    assert ka_stage.count == 0, "raising provider must fail closed -> 0 passed"
    # When provider raises, evaluated=False, so stage must be _not_evaluated
    assert ka_stage.name == "keep_alive_not_evaluated"
    assert len(result.prunable) == 0
    assert len(result.kept) == 2
    # Provider error surfaced
    assert "keep_alive_provider_errors" in result.warnings


def test_partial_adapter_via_cli_wiring_integration():
    """Full CLI helper integration: a partial adapter without `is_keep_alive` is wired as None for keep-alive."""
    adapter = FakePartialAdapter()
    assert provider_or_none(adapter, SchemaProvider) is not None
    assert provider_or_none(adapter, UsageProvider) is not None
    assert provider_or_none(adapter, KeepAliveProvider) is None, (
        "A partial adapter without is_keep_alive must wire keep-alive as None."
    )


def test_in_repo_adapters_declare_only_known_capabilities():
    """Every in-repo adapter declares only known capability names (no stale keys)."""
    from dataprune.adapters._registry import ADAPTER_REGISTRY
    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.core.guards.base import (
        KNOWN_ADAPTER_CAPABILITIES,
        validate_capability_declarations,
    )

    assert set(KNOWN_ADAPTER_CAPABILITIES) == {
        "usage",
        "schema",
        "column_kind",
        "lineage",
        "owner",
        "keep_alive",
        "cleanup_list",
    }
    adapters = dict(ADAPTER_REGISTRY)
    adapters["databricks"] = DatabricksAdapter
    for _name, cls in sorted(adapters.items()):
        declared = vars(cls).get("declared_capabilities")
        if declared is None:
            continue
        assert validate_capability_declarations(declared) == declared


def test_unknown_capability_error_names_known_keys():
    """An unknown capability key fails through the generic error, which lists the known ones."""
    from dataprune.core.guards.base import validate_capability_declarations

    with pytest.raises(ValueError) as excinfo:
        validate_capability_declarations({"examplewh": False})
    assert "cleanup_list" in str(excinfo.value)
    assert validate_capability_declarations({"cleanup_list": False}) == {"cleanup_list": False}

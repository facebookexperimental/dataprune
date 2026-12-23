# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Guards package — composable checks for pruning candidates."""

from dataprune.core.guards.base import Guard, GuardContext, GuardResult, ProviderCall, call_provider
from dataprune.core.guards.circuit_breaker import CircuitBreakerConfig, CircuitBreakerGuard
from dataprune.core.guards.cleanup_list import (
    CleanupListGuard,
    CleanupListGuardConfig,
    scheduled_source_key,
)
from dataprune.core.guards.column_kind import ColumnKindGuard, ColumnKindGuardConfig
from dataprune.core.guards.critical import CriticalGuard, CriticalGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
from dataprune.core.guards.pii import PIIGuard, PIIGuardConfig
from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig
from dataprune.core.guards.usage import UsageGuard, UsageGuardConfig

# Route each built-in guard declares, by check name ("standard" when
# it declares none). Evidence and the decision policy read routes from
# here, so a stored card's checks route the way the pipeline did.
BUILTIN_GUARD_ROUTES: dict[str, str] = {
    guard.name: getattr(guard, "route", "standard")
    for guard in (
        KeepAliveGuard,
        CleanupListGuard,
        ColumnKindGuard,
        UsageGuard,
        RecencyGuard,
        LineageGuard,
        CriticalGuard,
        PIIGuard,
        CircuitBreakerGuard,
    )
}

__all__ = [
    "BUILTIN_GUARD_ROUTES",
    "Guard",
    "GuardContext",
    "GuardResult",
    "ProviderCall",
    "call_provider",
    "UsageGuard",
    "RecencyGuard",
    "LineageGuard",
    "CriticalGuard",
    "PIIGuard",
    "KeepAliveGuard",
    "CleanupListGuard",
    "CircuitBreakerGuard",
    "ColumnKindGuard",
    "UsageGuardConfig",
    "RecencyGuardConfig",
    "LineageGuardConfig",
    "CriticalGuardConfig",
    "PIIGuardConfig",
    "KeepAliveGuardConfig",
    "CleanupListGuardConfig",
    "scheduled_source_key",
    "CircuitBreakerConfig",
    "ColumnKindGuardConfig",
]

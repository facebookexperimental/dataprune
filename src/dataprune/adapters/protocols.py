# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The adapter-author surface: protocols, hook types, and errors.

This module is the stable import for adapter authors. Core reaches
concrete adapters only through the adapter boundary, whose private
modules hold the registry, the contract checks, and the hook
accessors core calls.
"""

from __future__ import annotations

from dataprune.adapters._contract import (
    ADAPTER_API_VERSION,
    EXPERIMENTAL_HOOKS,
    AdapterContractError,
    AdapterError,
    AdapterProtocol,
    AmbiguousTableError,
    CleanupListCoverageProvider,
    CleanupListProvider,
    CleanupListVersionProvider,
    CliConstructible,
    ColumnAge,
    ColumnReport,
    DdlTarget,
    DescribedAdapter,
    KeepAliveCheckProvider,
    KeepAliveLockState,
    KeepAliveProvider,
    LineageProvider,
    ManifestRequiredError,
    OptionsConstructible,
    OwnerContactProvider,
    OwnerProvider,
    OwnerWarningsProvider,
    ProvenAge,
    RecencyCheckpoint,
    RecencyCheckpointProvider,
    ScanContext,
    SchemaColumn,
    SchemaProvider,
    SchemaWarningsProvider,
    UsageAsOfProvider,
    UsageProvider,
)
from dataprune.adapters._values import (
    NOT_REPORTED,
    Failed,
    Known,
    SourceValue,
    Unknown,
    failed_from,
    known_or_unknown,
)
from dataprune.core.models import JSONScalar, KeepAliveTag

# The stable surface (docs/adapter-protocol.md): the source values
# and hook types, the errors an adapter raises, the contract
# version, and the provider and capability protocols.
__all__ = [
    "Known",
    "Unknown",
    "Failed",
    "SourceValue",
    "NOT_REPORTED",
    "known_or_unknown",
    "failed_from",
    "SchemaColumn",
    "ColumnReport",
    "ProvenAge",
    "ColumnAge",
    "RecencyCheckpoint",
    "ScanContext",
    "DdlTarget",
    "KeepAliveTag",
    "JSONScalar",
    "ADAPTER_API_VERSION",
    "EXPERIMENTAL_HOOKS",
    "AdapterError",
    "AmbiguousTableError",
    "ManifestRequiredError",
    "AdapterContractError",
    "AdapterProtocol",
    "UsageProvider",
    "SchemaProvider",
    "LineageProvider",
    "OwnerProvider",
    "KeepAliveCheckProvider",
    "KeepAliveProvider",
    "CleanupListProvider",
    "CleanupListVersionProvider",
    "CleanupListCoverageProvider",
    "RecencyCheckpointProvider",
    "UsageAsOfProvider",
    "OwnerContactProvider",
    "SchemaWarningsProvider",
    "DescribedAdapter",
    "KeepAliveLockState",
    "OwnerWarningsProvider",
    "CliConstructible",
    "OptionsConstructible",
]

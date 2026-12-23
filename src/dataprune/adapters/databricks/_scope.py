# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Per-scan evidence caches for the Databricks adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dataprune.adapters._contract import LineageUnavailableError

if TYPE_CHECKING:
    from dataprune.adapters.databricks.lineage import CatalogView
    from dataprune.adapters.databricks.safety import CoverageResult
    from dataprune.adapters.databricks.schema import TableMeta


@dataclass
class _ScanScope:
    """Every evidence cache the Databricks adapter reads within one scan.

    The adapter holds one scope and replaces it wholesale at each
    ``set_scan_context`` and at ``close()``, so a reused adapter never
    serves a previous scan's evidence or replays its cached failures.
    Scan output (``_schema_warnings``, read after the scan) and
    connection state (``_identity``, set once per connection) stay on
    the adapter, outside the scope.
    """

    table_meta: dict[str, TableMeta] = field(default_factory=dict)
    columns: dict[tuple[str, str, str], tuple[list[str], dict[str, str | None]]] = field(
        default_factory=dict
    )
    lineage: dict[str, list[str]] = field(default_factory=dict)
    lineage_failures: dict[str, LineageUnavailableError] = field(default_factory=dict)
    catalog_views: dict[str, list[CatalogView]] = field(default_factory=dict)
    catalog_views_failures: dict[str, LineageUnavailableError] = field(default_factory=dict)
    catalog_view_events: dict[str, dict[str, int | None]] = field(default_factory=dict)
    catalog_view_events_failures: dict[str, LineageUnavailableError] = field(default_factory=dict)
    use_share: bool | None = None
    use_share_failure: LineageUnavailableError | None = None
    shared: dict[str, bool] = field(default_factory=dict)
    coverage: dict[int, CoverageResult] = field(default_factory=dict)

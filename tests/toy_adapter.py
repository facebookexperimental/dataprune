# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A minimal third-party adapter written only against the documented contract.

Shared by the toy adapter proof (test_toy_adapter.py) and the adapter
contract suite.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

from dataprune.adapters import ADAPTER_API_VERSION
from dataprune.adapters.protocols import (
    ColumnReport,
    Known,
    SchemaColumn,
    SourceValue,
    Unknown,
    known_or_unknown,
)


class ToyAdapter:
    """Minimal contract implementation. No dataprune imports except models/protocols."""

    adapter_api_version = ADAPTER_API_VERSION

    def __init__(self, table_name: str = "", stale_after_days: int = 90):
        self.table_name = table_name
        self.stale_after_days = stale_after_days

    @classmethod
    def from_options(cls, options: Mapping[str, str], table_name: str = "") -> ToyAdapter:
        return cls(
            table_name=table_name,
            stale_after_days=int(options.get("stale_after_days", "90")),
        )

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [
            SchemaColumn(name=c, kind=Known("native"))
            for c in ("old_unused", "hot_col", "mystery_col", "keep_col")
        ]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        counts = {"old_unused": 0, "hot_col": 50, "mystery_col": None, "keep_col": 0}
        return [
            ColumnReport(
                name=name,
                table=table,
                query_count=known_or_unknown(query_count, "usage not reported for this column"),
                created_on=Known(date(2020, 1, 1)),
                data_type=Known("VARCHAR"),
            )
            for name, query_count in counts.items()
        ]

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def resolve_owner(self, table: str, column: str) -> SourceValue[str]:
        return Known("team-toy")

    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        return Known(column == "keep_col")

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known(["keep"] if column == "keep_col" else [])

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Unknown("no cleanup list version reported")

    def describe(self) -> dict:
        return {"source": "toy", "manifest_path": None, "has_catalog": True}

    def get_schema_warnings(self) -> dict[str, str]:
        return {}

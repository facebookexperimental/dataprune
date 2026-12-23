# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Test-only access to DuckDB adapter internals.

These helpers exist only for tests: the adapter's demo tables are
seeded in memory, and tests need the live connection and the preset
name to check determinism. They reach into adapter internals on
purpose, so production code never depends on them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import duckdb

    from dataprune.adapters.duckdb_adapter import DuckDBAdapter


def duckdb_connection(adapter: DuckDBAdapter) -> duckdb.DuckDBPyConnection:
    """Live DuckDB connection for an initialized demo adapter."""
    adapter._ensure_initialized_for_table(adapter.table_name)
    return adapter._conn


def duckdb_schema_shape_name(adapter: DuckDBAdapter) -> str | None:
    """Shape preset name for a demo adapter, or None when unshaped."""
    return adapter._schema_shape_name

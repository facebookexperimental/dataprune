# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression: DuckDBAdapter must not DROP pre-existing table."""

from __future__ import annotations

import duckdb
import pytest

from dataprune.adapters.duckdb_adapter import DuckDBAdapter


def test_existing_table_not_destroyed(tmp_path):
    """A persistent DB with payroll_secret must survive adapter init."""
    db_path = tmp_path / "dp.duckdb"

    # Create pre-existing table with sensitive column
    conn = duckdb.connect(str(db_path))
    conn.execute("CREATE TABLE orders (id INTEGER, payroll_secret VARCHAR)")
    conn.execute("INSERT INTO orders VALUES (1, 'secret1'), (2, 'secret2')")
    conn.close()

    # Adapter should refuse to drop, not destroy
    with pytest.raises(RuntimeError, match="already exists"):
        adapter = DuckDBAdapter(table_name="orders", db_path=str(db_path))
        # Trigger per-table init
        adapter.get_all_columns("orders")

    # Verify original table still exists with original data
    conn2 = duckdb.connect(str(db_path))
    rows = conn2.execute("SELECT id, payroll_secret FROM orders ORDER BY id").fetchall()
    assert rows == [(1, "secret1"), (2, "secret2")], "payroll_secret must be preserved"

    cols = conn2.execute("PRAGMA table_info('orders')").fetchall()
    col_names = [c[1] for c in cols]
    assert col_names == ["id", "payroll_secret"]
    conn2.close()


def test_fallback_without_drop(tmp_path):
    """Fallback path (unsupported type) must not contain DROP TABLE."""
    import pathlib

    import dataprune.adapters.duckdb_adapter as duckdb_adapter_mod

    source = pathlib.Path(duckdb_adapter_mod.__file__).read_text()
    # Ensure DROP TABLE IF EXISTS is not in the seeding path anymore
    # (it would destroy colliding table)
    assert "DROP TABLE IF EXISTS" not in source, "DROP TABLE must be removed from demo seeding path"

    # Normal synthetic still works even with fallback path present (no DROP)
    adapter = DuckDBAdapter(table_name="wide_table", db_path=":memory:")
    assert len(adapter.get_all_columns("wide_table")) == 500

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression: DuckDB existence check ignores schema.

_table_exists does base = name.split(".")[-1] then filters on table_name only,
so other.foo blocks creating main.foo.
Must filter on schema as well, defaulting to current schema when unqualified.
The duckdb_tables() fallback has same omission.

Regression test against real entry point — get_all_columns on adapter with db_path,
not by calling _table_exists directly.
"""

import os
import tempfile

import duckdb

from dataprune.adapters.duckdb_adapter import DuckDBAdapter


def test_other_schema_does_not_block_main():
    tmp = tempfile.mktemp(suffix=".duckdb")
    try:
        conn = duckdb.connect(tmp)
        conn.execute("CREATE SCHEMA other")
        conn.execute("CREATE TABLE other.synthetic_wide_table (x INT)")
        conn.close()

        adapter = DuckDBAdapter(db_path=tmp)
        # This was the defect on c6f436a: RuntimeError refusing free name
        cols = adapter.get_all_columns("main.synthetic_wide_table")
        assert len(cols) == 500

        # Verify both schemas now have the table
        conn2 = duckdb.connect(tmp)
        rows = conn2.execute(
            "SELECT table_name, schema_name FROM duckdb_tables() WHERE table_name='synthetic_wide_table' ORDER BY schema_name",
        ).fetchall()
        conn2.close()
        # Should have both main and other
        schemas = [r[1] for r in rows]
        assert "other" in schemas
        assert "main" in schemas
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def test_unqualified_defaults_to_current_schema():
    tmp = tempfile.mktemp(suffix=".duckdb")
    try:
        conn = duckdb.connect(tmp)
        conn.execute("CREATE SCHEMA other")
        conn.execute("CREATE TABLE other.t (x INT)")
        conn.close()

        adapter = DuckDBAdapter(db_path=tmp)
        # Unqualified 't' should default to main (current_schema), so other.t should not block it
        cols = adapter.get_all_columns("t")
        assert len(cols) > 0
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

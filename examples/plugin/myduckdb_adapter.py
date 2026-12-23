# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import duckdb

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn


class MyDuckDBAdapter:
    adapter_api_version = 1
    display_name = "My DuckDB"
    declared_capabilities = {"column_kind": False}  # no native/derived distinction

    def __init__(self, table_name="", path="warehouse.duckdb"):
        self.table_name = table_name
        self.path = path
        self.con = duckdb.connect(path, read_only=True)

    @classmethod
    def from_options(cls, options, table_name=""):
        return cls(table_name=table_name, path=options.get("path", "warehouse.duckdb"))

    def get_all_columns(self, table):
        rows = self.con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        return [SchemaColumn(name=row[0], data_type=Known(row[1])) for row in rows]

    def get_column_usage(self, table, window_days):
        # Substring matching is a simplification; parse the SQL for
        # production use. Omitting created_on means unknown age, so
        # the recency guard keeps every column until you return real
        # creation dates.
        counts = {c.name: 0 for c in self.get_all_columns(table)}
        for (sql,) in self.con.execute("SELECT query_text FROM query_log").fetchall():
            for c in counts:
                if c in sql:
                    counts[c] += 1
        return [
            ColumnReport(
                name=c,
                table=table,
                query_count=Known(n),
            )
            for c, n in counts.items()
        ]

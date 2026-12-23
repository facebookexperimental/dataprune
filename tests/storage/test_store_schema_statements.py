# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Schema statements split on completeness, not on semicolons."""

from __future__ import annotations

from store_harness import SqliteStore

import dataprune.storage.sqlite_schema as sqlite_module
from dataprune.storage.sqlite_schema import schema_statements


def test_schema_statements_are_complete_statements():
    """The split yields one complete statement per table/index."""
    statements = schema_statements()
    assert len(statements) == 16
    for statement in statements:
        assert statement.startswith(("CREATE TABLE", "CREATE INDEX", "CREATE UNIQUE INDEX"))


def test_schema_statements_keep_semicolon_in_string(monkeypatch):
    """A semicolon inside a string literal does not split a statement."""
    monkeypatch.setattr(
        sqlite_module,
        "SCHEMA",
        "CREATE TABLE t (id TEXT PRIMARY KEY, note TEXT DEFAULT 'a;b');\n"
        "CREATE INDEX idx_t ON t (id);\n",
    )
    assert schema_statements() == [
        "CREATE TABLE t (id TEXT PRIMARY KEY, note TEXT DEFAULT 'a;b');",
        "CREATE INDEX idx_t ON t (id);",
    ]


def test_apply_schema_with_semicolon_in_default(tmp_path, monkeypatch):
    """A default containing a semicolon still creates the table on open."""
    monkeypatch.setattr(
        sqlite_module,
        "SCHEMA",
        "CREATE TABLE recommendations (id TEXT PRIMARY KEY);\n"
        "CREATE TABLE decision_events (seq INTEGER PRIMARY KEY);\n"
        "CREATE TABLE column_presence (adapter TEXT);\n"
        "CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT);\n"
        "CREATE TABLE unevaluated_acknowledgements (id INTEGER PRIMARY KEY);\n"
        "CREATE TABLE extra (note TEXT DEFAULT 'a;b');\n",
    )
    store = SqliteStore(tmp_path / "rec.db")
    try:
        cols = {row["name"] for row in store._conn.execute("PRAGMA table_info(extra)")}
        assert cols == {"note"}
    finally:
        store.close()

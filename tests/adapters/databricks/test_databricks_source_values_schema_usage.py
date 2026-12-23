# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the Databricks adapter's schema column types and untyped usage rows.

A non-blank reported type is ``Known``; NULL or blank is ``Unknown``
(no reported type). Short, invalid or duplicate rows, and non-string
types, refuse the table instead. Usage rows carry no ``data_type``;
core reads the schema types for the report.
"""

from __future__ import annotations

import pytest
from databricks_canned import inventory_handler, make_adapter

from dataprune.adapters.databricks import DatabricksAdapterError
from dataprune.adapters.protocols import NOT_REPORTED, Failed, Known, Unknown

TABLE = "main.demo.wide_events"


def _columns(columns):
    adapter, _connection = make_adapter(inventory_handler(columns=columns))
    return adapter.get_all_columns(TABLE)


def test_reported_types_are_known():
    by_name = {col.name: col for col in _columns([("a", "BIGINT"), ("b", "STRING")])}
    assert by_name["a"].data_type == Known("BIGINT")
    assert by_name["b"].data_type == Known("STRING")


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_missing_type_is_unknown(raw):
    (col,) = _columns([("a", raw)])
    assert col.data_type == Unknown("no data type reported")


def test_short_row_refuses_table():
    with pytest.raises(DatabricksAdapterError, match="outside the documented shape"):
        _columns([("a",)])


def test_non_string_type_refuses_table():
    with pytest.raises(DatabricksAdapterError, match="non-string data type"):
        _columns([("a", 42)])


def test_usage_rows_carry_no_data_type():
    adapter, _connection = make_adapter(inventory_handler())
    rows = adapter.get_column_usage(TABLE, 30)
    assert rows, "the canned usage read returns rows"
    for row in rows:
        assert row.data_type is NOT_REPORTED


def test_usage_created_on_is_not_reported():
    adapter, _connection = make_adapter(inventory_handler())
    for row in adapter.get_column_usage(TABLE, 30):
        assert row.created_on is NOT_REPORTED


def test_usage_rows_have_no_failed_values():
    adapter, _connection = make_adapter(inventory_handler())
    rows = adapter.get_column_usage(TABLE, 30)
    assert rows, "the canned usage read returns rows"
    for row in rows:
        assert not isinstance(row.query_count, Failed)


def test_scan_stores_name_type_schema_fingerprint(cli_runner, monkeypatch, tmp_path):
    from store_harness import SqliteStore

    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.cli.app import cli
    from dataprune.core.recommendations import schema_fingerprint_for_table

    adapter, _connection = make_adapter(
        inventory_handler(columns=[("a", "BIGINT"), ("b", "STRING")])
    )
    monkeypatch.setattr(DatabricksAdapter, "from_options", lambda options, table_name="": adapter)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(
        "adapter:\n"
        "  type: databricks\n"
        "tables:\n"
        "  - name: main.demo.wide_events\n"
        "lineage_guard:\n"
        "  enabled: false\n"
        "recency_guard:\n"
        "  min_age_days: 0\n",
        encoding="utf-8",
    )
    store = tmp_path / "rec.db"
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
            "--store",
            str(store),
            "--max-prune-fraction",
            "1.0",
        ],
    )
    assert out.exit_code == 0, out.output
    expected = schema_fingerprint_for_table({"a": "BIGINT", "b": "STRING"})
    with SqliteStore(str(store)) as store_db:
        for name in ("a", "b"):
            rec = store_db.get("databricks", TABLE, name)
            assert rec is not None
            assert rec.schema_fingerprint == expected

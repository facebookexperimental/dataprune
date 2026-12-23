# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Usage and schema provider results must satisfy the adapter contract.

A usage row that repeats a column, carries a non-count query_count, or
names a different table than the one scanned must fail the table
instead of silently letting the column through as prunable.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from dataprune.adapters._contract import (
    AdapterContractError,
    validate_columns_result,
    validate_usage_result,
)
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, known_or_unknown
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import ColumnMetadata
from dataprune.core.pipeline import DataPrunePipeline


def _row(name, *, table="t", query_count=0):
    return ColumnMetadata(
        name=name,
        table=table,
        query_count=query_count,
        created_date="2020-01-01",
        data_type="VARCHAR",
    )


def _typed_row(name, *, table="t", query_count=0):
    return ColumnReport(
        name=name,
        table=table,
        query_count=known_or_unknown(query_count, "usage not reported for this column"),
        created_on=Known(date(2020, 1, 1)),
        data_type=Known("VARCHAR"),
    )


def test_usage_rejects_duplicate_column_names():
    rows = [_row("hot", query_count=900), _row("hot", query_count=0)]
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", rows)
    assert "duplicate" in str(excinfo.value)
    assert "hot" in str(excinfo.value)


def test_usage_case_variants_are_distinct_names():
    rows = [_row("Col", query_count=1), _row("col", query_count=2)]
    assert validate_usage_result("test", "t", rows) == rows


@pytest.mark.parametrize("bad_count", [-1, True, False, 1.0, "3", 2.5, Decimal("3")])
def test_usage_rejects_non_count_query_counts(bad_count):
    rows = [_row("a", query_count=bad_count)]
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", rows)
    assert "query_count" in str(excinfo.value)


@pytest.mark.parametrize("good_count", [None, 0, 1, 900])
def test_usage_accepts_none_and_non_negative_int_counts(good_count):
    rows = [_row("a", query_count=good_count)]
    assert validate_usage_result("test", "t", rows) == rows


@pytest.mark.parametrize("bad_table", ["other", "schema.t", "T", ""])
def test_usage_rejects_row_for_a_different_table(bad_table):
    rows = [_row("a", table=bad_table)]
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", rows)
    assert "table" in str(excinfo.value)
    assert bad_table in str(excinfo.value)


def test_columns_rejects_duplicate_names():
    with pytest.raises(AdapterContractError) as excinfo:
        validate_columns_result(
            "test",
            "t",
            [SchemaColumn(name="a"), SchemaColumn(name="a"), SchemaColumn(name="b")],
        )
    assert "duplicate" in str(excinfo.value)
    assert "a" in str(excinfo.value)


def test_columns_case_variants_are_distinct_names():
    cols = [SchemaColumn(name="Col"), SchemaColumn(name="col")]
    assert validate_columns_result("test", "t", cols) == cols


def test_usage_rejects_unhashable_column_name():
    rows = [_row(["a"])]
    with pytest.raises(AdapterContractError):
        validate_usage_result("test", "t", rows)


def test_columns_rejects_non_string_kind():
    with pytest.raises(AdapterContractError) as excinfo:
        validate_columns_result("test", "t", [SchemaColumn(name="a", kind=123)])
    assert "returned int for kind; expected a source value" in str(excinfo.value)


def test_columns_accepts_typed_and_default_kind():
    cols = [SchemaColumn(name="a", kind=Known("native")), SchemaColumn(name="b")]
    assert validate_columns_result("test", "t", cols) == cols
    for raw in ("native", None):
        with pytest.raises(AdapterContractError, match="expected a source value"):
            validate_columns_result("test", "t", [SchemaColumn(name="a", kind=raw)])


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("name", 123),
        ("name", None),
        ("created_date", 12345),
        ("created_date", 1.5),
        ("data_type", 123),
        ("data_type", 1.5),
        ("owner", 123),
        ("owner", 1.5),
    ],
)
def test_usage_rejects_non_string_row_fields(field, bad_value):
    row = _row("a")
    setattr(row, field, bad_value)
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", [row])
    assert field in str(excinfo.value)


@pytest.mark.parametrize("bad_age", [True, False, -1, 1.5, "90"])
def test_usage_rejects_non_int_proven_age(bad_age):
    row = _row("a")
    row.proven_age_ge_days = bad_age
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", [row])
    assert "proven_age_ge_days" in str(excinfo.value)


@pytest.mark.parametrize("good_age", [None, 0, 1, 90, 36500])
def test_usage_accepts_none_and_non_negative_int_proven_age(good_age):
    row = _row("a")
    row.proven_age_ge_days = good_age
    row.proven_checkpoint_as_of = "2024-01-01"
    assert validate_usage_result("test", "t", [row]) == [row]


@pytest.mark.parametrize("bad_age", [36501, 10**100])
def test_usage_rejects_proven_age_above_cap(bad_age):
    row = _row("a")
    row.proven_age_ge_days = bad_age
    row.proven_checkpoint_as_of = "2024-01-01"
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", [row])
    assert "proven_age_ge_days" in str(excinfo.value)
    assert "36500" in str(excinfo.value)


def test_usage_error_truncates_huge_values():
    row = _row("a")
    row.owner = ["x" * 200000]
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", [row])
    message = str(excinfo.value)
    assert "…" in message
    assert len(message) < 500
    assert "x" * 1000 not in message


@pytest.mark.parametrize("bad_ds", [123, 1.5, True])
def test_usage_rejects_non_string_proven_checkpoint_ds(bad_ds):
    row = _row("a")
    row.proven_age_ge_days = 90
    row.proven_checkpoint_as_of = bad_ds
    with pytest.raises(AdapterContractError) as excinfo:
        validate_usage_result("test", "t", [row])
    assert "proven_checkpoint_as_of" in str(excinfo.value)


def test_usage_validation_handles_many_columns():
    rows = [_row(f"col_{i}", query_count=i % 3) for i in range(30000)]
    assert validate_usage_result("test", "t", rows) == rows


class _ShapedProvider:
    def __init__(self, columns, usage):
        self._columns = columns
        self._usage = usage

    def get_all_columns(self, table):
        return self._columns

    def get_column_usage(self, table, window_days):
        return self._usage


def _pipeline(provider):
    return DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        config=DataPruneConfig(table="t"),
    )


def test_pipeline_fails_table_on_duplicate_usage_rows():
    provider = _ShapedProvider(
        [SchemaColumn(name="hot"), SchemaColumn(name="dead")],
        [_typed_row("hot", query_count=900), _typed_row("hot", query_count=0), _typed_row("dead")],
    )
    with pytest.raises(AdapterContractError):
        _pipeline(provider).run("t")


def test_pipeline_fails_table_on_negative_usage_count():
    provider = _ShapedProvider([SchemaColumn(name="a")], [_typed_row("a", query_count=-1)])
    with pytest.raises(AdapterContractError):
        _pipeline(provider).run("t")


def test_pipeline_fails_table_on_mismatched_usage_table():
    provider = _ShapedProvider([SchemaColumn(name="a")], [_typed_row("a", table="other")])
    with pytest.raises(AdapterContractError):
        _pipeline(provider).run("t")


def test_pipeline_fails_table_on_duplicate_schema_columns():
    provider = _ShapedProvider([SchemaColumn(name="a"), SchemaColumn(name="a")], [_typed_row("a")])
    with pytest.raises(AdapterContractError):
        _pipeline(provider).run("t")


def test_usage_normalizes_none_created_date_to_empty():
    """A None created_date normalizes to "" (unknown) without mutating the provider row."""
    row = _row("a")
    row.created_date = None
    (normalized,) = validate_usage_result("test", "t", [row])
    assert normalized.created_date == ""
    assert row.created_date is None


def test_pipeline_none_created_date_is_unknown_age_kept():
    """An unreported creation date stays age unknown and fails closed through recency."""
    row = ColumnReport(name="a", table="t", query_count=Known(0), data_type=Known("VARCHAR"))
    provider = _ShapedProvider([SchemaColumn(name="a")], [row])
    result = _pipeline(provider).run("t")
    assert result.prunable == []
    assert result.kept == ["a"]


def test_pipeline_fails_table_on_non_string_kind():
    provider = _ShapedProvider([SchemaColumn(name="a", kind=Known(123))], [_typed_row("a")])
    with pytest.raises(AdapterContractError) as excinfo:
        _pipeline(provider).run("t")
    assert "kind" in str(excinfo.value)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("created_on", 12345),
        ("data_type", 123),
        ("name", 123),
    ],
)
def test_pipeline_fails_table_on_non_string_usage_fields(field, bad_value):
    if field == "data_type":
        row = ColumnReport(
            name="a",
            table="t",
            query_count=Known(0),
            created_on=Known(date(2020, 1, 1)),
            data_type=Known(bad_value),
        )
    elif field == "created_on":
        row = ColumnReport(name="a", table="t", query_count=Known(0), created_on=Known(bad_value))
    elif field == "name":
        row = _typed_row(bad_value)
    provider = _ShapedProvider([SchemaColumn(name="a")], [row])
    with pytest.raises(AdapterContractError) as excinfo:
        _pipeline(provider).run("t")
    assert field in str(excinfo.value)

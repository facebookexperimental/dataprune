# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the Snowflake adapter's typed recency-checkpoint encodings.

A proven checkpoint is a ``Known`` map with ``Known(ColumnAge(True))``
per proven column and ``Unknown(<reason>)`` per unproven column; a
failed read is ``Failed(<warning>, code="checkpoint_query_failed")``.
Core's mapper reads them back as today's legacy encodings.
"""

from __future__ import annotations

import pytest
from snowflake_canned import FQN, TABLE, FakeCursor, FakeScript
from snowflake_canned import make_adapter as _adapter

from dataprune.adapters.protocols import (
    NOT_REPORTED,
    ColumnAge,
    Failed,
    Known,
    Unknown,
)
from dataprune.adapters.snowflake.recency import _proved
from dataprune.core.adapter_values import checkpoint


def _days_ago(days):
    from datetime import UTC, datetime, timedelta

    return datetime.now(UTC) - timedelta(days=days)


def _ddl_row(operation, properties=None, object_name=FQN, ts=None, domain="TABLE"):
    """A DDL history row; ts=None serves the scenario's LAST_DDL."""
    import json as json_lib

    return (
        ts,
        json_lib.dumps(
            {
                "objectDomain": domain,
                "objectName": object_name,
                "operationType": operation,
                "properties": properties,
            }
        ),
    )


def _add_entry(column_key, sub_op="ADD"):
    return _ddl_row(
        "ALTER",
        {"columns": [{"objectId": 77, "objectName": column_key, "subOperationType": sub_op}]},
    )


def test_all_proven_shortcut_is_known_true_per_column():
    adapter = _adapter(FakeScript())
    result = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert result.columns == Known({name: Known(ColumnAge(True)) for name in ("A", "B", "C")})


def test_refusal_is_unknown_with_exact_reason_per_column():
    script = FakeScript(
        columns=["A", "B"],
        observed_rows=[(FQN, "A"), (FQN, "B")],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
        show_evolution="Y",
    )
    adapter = _adapter(script)
    result = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert result.columns == Known(
        {
            name: Unknown(
                "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS: schema evolution is enabled; "
                "columns may appear with no DDL"
            )
            for name in ("A", "B")
        }
    )


def test_mixed_path1_proves_unvetoed_and_holds_vetoed():
    script = FakeScript(
        columns=["NEW_COL", "OLD_COL"],
        observed_rows=[(FQN, "NEW_COL"), (FQN, "OLD_COL")],
        ddl_rows=[_add_entry("NEW_COL")],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    result = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert isinstance(result.columns, Known)
    assert result.columns.value["OLD_COL"] == Known(ColumnAge(True))
    vetoed = result.columns.value["NEW_COL"]
    assert isinstance(vetoed, Unknown)
    assert "ADD" in vetoed.reason


def test_query_failed_table_lookup_carries_warning_and_code():
    adapter = _adapter(FakeScript(table_exists=False))
    result = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert result.columns == Failed(
        "recency checkpoint unavailable — table lookup failed: "
        "Table DATAPRUNE_DEMO.DEMO.WIDE_EVENTS not found in INFORMATION_SCHEMA.TABLES",
        code="checkpoint_query_failed",
    )


def test_query_failed_reread_carries_warning_and_code(monkeypatch):
    script = FakeScript(
        columns=["A", "B"],
        created=_days_ago(400),
        last_ddl=_days_ago(400),
    )
    orig_fetchall = FakeCursor.fetchall
    tables_reads = []

    def failing_fetchall(self):
        if "INFORMATION_SCHEMA.TABLES" in self._sql:
            tables_reads.append(True)
            if len(tables_reads) > 1:
                raise RuntimeError("tables boom")
        return orig_fetchall(self)

    monkeypatch.setattr(FakeCursor, "fetchall", failing_fetchall)
    adapter = _adapter(script)
    result = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert result.columns == Failed(
        "recency checkpoint unavailable — table metadata re-read failed: "
        "Snowflake query failed: tables boom",
        code="checkpoint_query_failed",
    )


@pytest.mark.parametrize("days", [0, -1])
def test_vacuous_proof_proves_whole_schema(days):
    adapter = _adapter(FakeScript(columns=["A", "B"]))
    result = adapter.get_recency_checkpoint_columns(TABLE, days)
    assert result.columns == Known({name: Known(ColumnAge(True)) for name in ("A", "B")})


def test_over_365_refusal_is_unknown_per_column():
    adapter = _adapter(FakeScript(columns=["A", "B"]))
    result = adapter.get_recency_checkpoint_columns(TABLE, 400)
    assert result.columns == Known(
        {
            name: Unknown("min_age_days=400 exceeds the 365-day ACCESS_HISTORY retention")
            for name in ("A", "B")
        }
    )


def test_checkpoint_dates_are_not_reported():
    adapter = _adapter(FakeScript())
    result = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert result.checkpoint_as_of is NOT_REPORTED
    assert result.max_as_of is NOT_REPORTED


def test_proved_lets_proven_win_over_reasons():
    result = _proved({"A"}, {"A": "stale reason", "B": "reason B"})
    assert result.columns == Known({"A": Known(ColumnAge(True)), "B": Unknown("reason B")})


def test_core_view_matches_legacy_encoding_for_mixed_case():
    script = FakeScript(
        columns=["NEW_COL", "OLD_COL"],
        observed_rows=[(FQN, "NEW_COL"), (FQN, "OLD_COL")],
        ddl_rows=[_add_entry("NEW_COL")],
        created=_days_ago(400),
        last_ddl=_days_ago(5),
    )
    adapter = _adapter(script)
    typed = adapter.get_recency_checkpoint_columns(TABLE, 90)
    assert isinstance(typed.columns, Known)
    legacy = checkpoint(typed, "snowflake", TABLE)
    assert legacy.status == "ok"
    assert legacy.columns == {"OLD_COL"}
    assert legacy.unproven_reasons == {"NEW_COL": typed.columns.value["NEW_COL"].reason}
    assert "ADD" in legacy.unproven_reasons["NEW_COL"]
    assert legacy.warning is None

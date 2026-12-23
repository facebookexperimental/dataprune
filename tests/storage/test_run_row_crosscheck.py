# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The run row agrees with its record: any derived-column mismatch refuses."""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_run_record

from dataprune.core.models import DataSourceFailure
from dataprune.core.runs import RunRecord
from dataprune.storage.sqlite_backend import SqliteBackend

# Every derived column, a tampered value that passes the schema CHECKs,
# and the adapter/table spelling that still selects the row.
_TAMPERED_COLUMNS = [
    ("run_id", "other-run", "duckdb", "t"),
    ("adapter", "snowflake", "snowflake", "t"),
    ("table_name", "other", "duckdb", "other"),
    ("recorded_at", "2021-01-01T00:00:00+00:00", "duckdb", "t"),
    ("record_version", 99, "duckdb", "t"),
    ("dataprune_version", "changed", "duckdb", "t"),
    ("evidence_fingerprint", "changed", "duckdb", "t"),
    ("outcome", "halted", "duckdb", "t"),
    ("error", "boom", "duckdb", "t"),
    ("failed_stage", "scan", "duckdb", "t"),
    ("data_source_failure_count", 99, "duckdb", "t"),
    ("total_columns", 999, "duckdb", "t"),
    ("prunable_count", 999, "duckdb", "t"),
    ("needs_review_count", 999, "duckdb", "t"),
]


@pytest.mark.parametrize("column,value,adapter,table", _TAMPERED_COLUMNS)
def test_tampered_column_refused(
    tmp_path: Path, column: str, value, adapter: str, table: str
) -> None:
    from dataprune.core.runs import StoredRunError

    backend = SqliteBackend(tmp_path / "rec.db")
    try:
        backend.append_run(make_run_record())
        backend._conn.execute(f"UPDATE scan_runs SET {column} = ?", (value,))
        backend._conn.commit()
        with pytest.raises(StoredRunError, match=column):
            backend.latest_run(adapter, table)
    finally:
        backend.close()


def test_stored_rows_match_derived_columns(tmp_path: Path) -> None:
    """Insert and read share one derivation: a stored row matches it exactly."""
    from dataprune.storage.sqlite_backend import _derived_run_columns

    rec: RunRecord = make_run_record(
        prunable=["a"],
        data_source_failures=[
            DataSourceFailure(check="usage", table="t", columns=["a"], cause="down")
        ],
    )
    backend = SqliteBackend(tmp_path / "rec.db")
    try:
        backend.append_run(rec)
        row = backend._conn.execute("SELECT * FROM scan_runs").fetchone()
        for column, expected in _derived_run_columns(rec).items():
            assert row[column] == expected, column
        back = backend.latest_run("duckdb", "t")
        assert back is not None
        assert [f.check for f in back.record.data_source_failures] == ["usage"]
        assert back.record.data_source_failures[0].columns == ["a"]
    finally:
        backend.close()

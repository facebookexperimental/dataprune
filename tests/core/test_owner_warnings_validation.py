# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Owner-warning validation: a bad provider shape warns, never poisons the record."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from dataprune.adapters._contract import AdapterContractError
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.core.adapter_values import OwnerView
from dataprune.core.config import DataPruneConfig
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RunRecord
from dataprune.storage.sqlite_backend import SqliteBackend


class _BadWarningsProvider:
    """Owner provider whose warnings are not ``dict[str, str]``."""

    def resolve_owner(self, table, column):
        return Known("team-a")

    def get_owner_warnings(self):
        return {"owner": 5, 7: "x"}


class _ListWarningsProvider:
    """Owner provider whose warnings are not a dict at all."""

    def resolve_owner(self, table, column):
        return Known("team-a")

    def get_owner_warnings(self):
        return []


def test_owner_view_rejects_non_str_str_warnings() -> None:
    with pytest.raises(AdapterContractError, match=r"dict\[str, str\]"):
        OwnerView(_BadWarningsProvider(), "probe").get_owner_warnings()


def test_owner_view_rejects_non_dict_warnings() -> None:
    with pytest.raises(AdapterContractError, match=r"expected dict\[str, str\]"):
        OwnerView(_ListWarningsProvider(), "probe").get_owner_warnings()


class _Schema:
    def __init__(self, cols):
        self._cols = cols

    def get_all_columns(self, table):
        return [SchemaColumn(name=c, kind=Known("native")) for c in self._cols]


class _Usage:
    def __init__(self, metas):
        self._metas = metas

    def get_column_usage(self, table, window_days):
        return list(self._metas)


def test_bad_owner_warnings_warn_and_store_reads_back(tmp_path: Path) -> None:
    """The scan completes with the contract failure as a warning; the record reads back."""
    metas = [
        ColumnReport(
            name="a",
            table="t",
            query_count=Known(0),
            created_on=Known(date(2020, 1, 1)),
        )
    ]
    config = DataPruneConfig(table="t")
    config.keep_alive_guard.enabled = False
    config.cleanup_list_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.circuit_breaker.max_prune_fraction = 1.0
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(metas),
        schema_provider=_Schema(["a"]),
        owner_provider=_BadWarningsProvider(),
        config=config,
    )
    result = pipeline.run("t")
    warning = result.warnings.get("owner")
    assert isinstance(warning, str)
    assert "get_owner_warnings failed:" in warning
    assert "dict[str, str]" in warning
    rec = RunRecord.from_result(result, run_id="run-owner-1", adapter="duckdb")
    backend = SqliteBackend(tmp_path / "rec.db")
    try:
        backend.append_run(rec)
        back = backend.latest_run("duckdb", "t")
        assert back is not None
        assert back.record.warnings["owner"] == warning
    finally:
        backend.close()

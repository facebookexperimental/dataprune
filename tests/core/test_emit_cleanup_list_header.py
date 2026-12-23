# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list header uses the record path; other adapters keep the default path."""

from __future__ import annotations

import pytest
from cleanup_list_fake import register_flat_cleanup_list_adapter
from helpers import make_run_record

from dataprune.core.emit import emit_cleanup_list
from dataprune.core.runs import RunRecord


def _record(adapter: str = "duckdb") -> RunRecord:
    return make_run_record(
        ["col_a"],
        run_id="run_examplewh_123",
        recorded_at="2026-08-20T00:00:00+00:00",
        table="events_wide",
        adapter=adapter,
        discovered=10,
        cleanup_list_path=None,
    )


@pytest.fixture
def _flat_cleanup(monkeypatch):
    return register_flat_cleanup_list_adapter(monkeypatch)


def test_emit_cleanup_list_header_uses_record_path(_flat_cleanup):
    rec = _record(adapter=_flat_cleanup)
    rec.cleanup_list_path = "custom/cleanup"
    snippet = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "custom/cleanup" in snippet


def test_emit_cleanup_list_header_unchanged_for_other_adapters():
    rec = _record(adapter="duckdb")
    snippet = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "column_cleanup" in snippet
    assert "dataprune/column_cleanup" not in snippet

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list path on records: round-trip, default, and from_result suppression."""

from __future__ import annotations

from helpers import make_run_record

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


def test_cleanup_list_path_round_trips_and_defaults_when_key_missing():
    rec = _record()
    rec.cleanup_list_path = "custom/cleanup"
    assert RunRecord.from_dict(rec.to_dict()).cleanup_list_path == "custom/cleanup"
    raw = rec.to_dict()
    del raw["cleanup_list_path"]
    assert RunRecord.from_dict(raw).cleanup_list_path is None


def test_from_result_suppresses_path_when_guard_not_evaluated():
    from dataprune.core.models import PipelineResult
    from dataprune.core.runs import RunRecord

    for meta in (
        {"evaluated": False, "applicable": False},
        {"evaluated": False},
        {"applicable": False},
    ):
        result = PipelineResult(
            table="events_archive",
            total_columns=1,
            guard_metadata={"cleanup_list": meta},
        )
        rec = RunRecord.from_result(
            result,
            run_id="r1",
            adapter="duckdb",
            cleanup_list_path="custom/cleanup",
        )
        assert rec.cleanup_list_path is None
        assert "cleanup_list" in rec.not_applicable or "cleanup_list" in rec.not_evaluated


def test_from_result_keeps_path_when_guard_evaluated():
    from dataprune.core.models import PipelineResult
    from dataprune.core.runs import RunRecord

    result = PipelineResult(
        table="events_wide",
        total_columns=1,
        guard_metadata={"cleanup_list": {"evaluated": True}},
    )
    rec = RunRecord.from_result(
        result, run_id="r1", adapter="duckdb", cleanup_list_path="custom/cleanup"
    )
    assert rec.cleanup_list_path == "custom/cleanup"

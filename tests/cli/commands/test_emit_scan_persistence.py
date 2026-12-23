# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A scan that cannot persist what emit reads must not exit 0.

If the run record or the recommendations were not written, emit would
read the previous run as current. The scan must fail, and every emitted
DDL / cleanup-list snippet must carry the record's run id and timestamp
so staleness is visible in the output itself.
"""

from __future__ import annotations

from helpers import make_run_record
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.emit import emit_cleanup_list, emit_ddl
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService


def _record() -> object:
    return make_run_record(
        ["col_a"],
        run_id="run_header_1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
    )


def test_scan_exits_nonzero_when_run_record_cannot_be_written(tmp_path, monkeypatch):
    # The run-record step fails: the scan must not exit 0 with emit
    # reading a previous run as current.
    monkeypatch.chdir(tmp_path)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(RunService, "record_run", _boom)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(tmp_path / "rec.db"),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "emit" in result.output
    assert "previous run" in result.output


def test_scan_exits_nonzero_when_proposals_cannot_be_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(RecommendationService, "apply_proposals", _boom)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--store",
            str(tmp_path / "rec.db"),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "emit" in result.output
    assert "previous run" in result.output


def test_halt_with_persistence_failure_still_prints_summary_and_exits_4(tmp_path, monkeypatch):
    # A halt exits 4, but the persistence summary must still print:
    # otherwise the halt hides the lost record or proposals.
    monkeypatch.chdir(tmp_path)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(RecommendationService, "apply_proposals", _boom)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0",
            "--store",
            str(tmp_path / "rec.db"),
        ],
    )
    assert result.exit_code == 4, result.output
    assert "Scan halted due to circuit breaker" in result.output
    assert "Scan could not persist what emit reads back" in result.output
    assert "previous run" in result.output


def test_ddl_carries_run_id_and_timestamp_header():
    rec = _record()
    out = emit_ddl(rec, rec.to_dict(), approved_columns=["col_a"])
    lines = out.splitlines()
    # The synthetic-data note leads; the run header follows it.
    assert lines[0].startswith("-- ")
    assert "SYNTHETIC demo data" in lines[0]
    assert lines[1].startswith("-- ")
    assert "run_header_1" in lines[1]
    assert "2026-09-10T00:00:00+00:00" in lines[1]
    assert 'DROP COLUMN "col_a"' in out


def test_cleanup_list_snippet_carries_run_id_and_timestamp_header():
    rec = _record()
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "run_header_1" in out
    assert "2026-09-10T00:00:00+00:00" in out
    assert '"col_a"' in out

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The checklist must not claim lineage was evaluated when it was only acknowledged."""

from __future__ import annotations

from helpers import make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.emit import emit_markdown
from dataprune.core.recommendations import UnevaluatedAcknowledgement


def _record(not_evaluated: list[str], not_applicable: list[str] | None = None):
    return make_run_record(
        ["col_a"],
        run_id="run_lineage_1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
        not_evaluated=not_evaluated,
        not_applicable=not_applicable or [],
    )


def _ack() -> UnevaluatedAcknowledgement:
    return UnevaluatedAcknowledgement(
        guard="lineage",
        reason="lineage source not wired yet",
        actor="tester",
        run_id="run_lineage_1",
        adapter="duckdb",
        table="events_wide",
        columns=["col_a"],
    )


def test_acknowledged_lineage_not_claimed_evaluated():
    rec = _record(["lineage"])
    out = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"], acknowledgement=_ack())
    assert "lineage guard was evaluated" not in out
    assert "Lineage was NOT EVALUATED (acknowledged)" in out


def test_evaluated_lineage_still_claims_evaluated():
    rec = _record([])
    out = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "lineage guard was evaluated in this record" in out


def test_not_applicable_lineage_wording_unchanged():
    rec = _record([], not_applicable=["lineage"])
    out = emit_markdown(rec, rec.to_dict(), approved_columns=["col_a"])
    assert "Lineage was NOT APPLICABLE" in out
    assert "lineage guard was evaluated" not in out


def test_cli_checklist_with_stored_acknowledgement(tmp_path):
    from helpers import seed_run

    rec = _record(["lineage"])
    store_path = tmp_path / "rec.db"
    seed_run(store_path, rec)
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_lineage_1"
        )
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
        store.record_unevaluated_acknowledgement(_ack())
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "lineage guard was evaluated" not in result.output
    assert "Lineage was NOT EVALUATED (acknowledged)" in result.output

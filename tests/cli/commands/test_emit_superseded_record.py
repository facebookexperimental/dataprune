# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit must refuse a superseded stored run; checklist renders it with a banner.

- An explicitly requested run that is not the latest refuses for emit,
  naming the newer run.
- An unknown run id refuses with the store's own message.
- The force-override guidance is offered only when the record is at
  least as new as the store's KEEP verdict.
"""

from __future__ import annotations

from helpers import make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.emit import emit_ddl
from dataprune.core.emit.gating import _approval_blocked_explanation
from dataprune.core.runs import RunRecord


def _record(run_id: str = "run_old") -> RunRecord:
    return make_run_record(
        ["col_a"],
        run_id=run_id,
        recorded_at="2026-09-10T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
    )


def _store_with_approval(tmp_path, run_id: str, verdict: str = "prune"):
    """Seed a run for ``run_id`` and approve its column."""
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record(run_id))
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb",
            "events_wide",
            "col_a",
            schema_fingerprint="fp",
            run_id=run_id,
            verdict=verdict,
        )
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def test_emit_refuses_when_store_saw_a_newer_run(tmp_path):
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record("run_old"))
    _store_with_approval(tmp_path, "run_newer")
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--run-id",
            "run_old",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "run_newer" in result.output
    assert "approve --force" not in result.output
    assert "DROP COLUMN" not in result.output


def test_emit_refusal_when_store_never_saw_record_run(tmp_path):
    # The store holds a row from a different run, not the requested one.
    _store_with_approval(tmp_path, "run_other")
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--run-id",
            "run_record",
            "--store",
            str(tmp_path / "rec.db"),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "no stored run for run 'run_record'" in result.output
    assert "DROP COLUMN" not in result.output


def test_emit_refusal_when_store_saw_record_run_then_newer_one(tmp_path):
    # The store holds the requested run, then a newer run: the
    # requested run is not the latest, so emit refuses it.
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record("run_record"))
    seed_run(store_path, _record("run_later"))
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--run-id",
            "run_record",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "is not the latest run" in result.output
    assert "run_later" in result.output
    assert "DROP COLUMN" not in result.output


def test_checklist_run_id_with_newer_store_renders_with_banner(tmp_path):
    # checklist --run-id <older run> with a store that saw a newer run
    # renders the read-only checklist with a superseded banner; emit
    # still refuses the same record.
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record("run_old"))
    _store_with_approval(tmp_path, "run_newer")
    checklist_result = StrictCliRunner().invoke(
        cli,
        [
            "checklist",
            "--run-id",
            "run_old",
            "--store",
            str(store_path),
        ],
    )
    assert checklist_result.exit_code == 0, checklist_result.output
    assert "superseded by run run_newer" in checklist_result.output
    emit_result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--run-id",
            "run_old",
            "--store",
            str(store_path),
        ],
    )
    assert emit_result.exit_code == 1, emit_result.output


def test_force_guidance_withheld_when_keep_verdict_is_newer_than_record():
    rec = _record("run_old")
    out = _approval_blocked_explanation(
        rec,
        ["col_a"],
        keep_verdict_columns=["col_a"],
        column_states={"col_a": "PROPOSED"},
        force_guidance_allowed=False,
    )
    assert "approve --force" not in out
    assert "rescan" in out.lower()


def test_blocked_explanation_carries_exact_table_note():
    rec = make_run_record(
        ["col_a"],
        table="ord\u200bers",
        adapter="duckdb",
        run_id="run_old",
        recorded_at="2026-09-10T00:00:00+00:00",
    )
    out = _approval_blocked_explanation(
        rec,
        ["col_a"],
        keep_verdict_columns=["col_a"],
        column_states={"col_a": "PROPOSED"},
        force_guidance_allowed=True,
    )
    assert "<TABLE>" in out
    assert 'Table: ord\\u200bers (exact: "ord\\u200bers")' in out
    plain = _approval_blocked_explanation(
        _record("run_old"),
        ["col_a"],
        keep_verdict_columns=["col_a"],
        column_states={"col_a": "PROPOSED"},
        force_guidance_allowed=True,
    )
    assert "exact:" not in plain


def test_force_guidance_offered_when_record_is_current():
    rec = _record("run_old")
    out = _approval_blocked_explanation(
        rec,
        ["col_a"],
        keep_verdict_columns=["col_a"],
        column_states={"col_a": "PROPOSED"},
        force_guidance_allowed=True,
    )
    assert "approve --force" in out


def test_emit_ddl_withholds_force_guidance_for_stale_keep_verdict():
    rec = _record("run_old")
    out = emit_ddl(
        rec,
        rec.to_dict(),
        approved_columns=[],
        keep_verdict_columns=["col_a"],
        column_states={"col_a": "PROPOSED"},
        force_guidance_allowed=False,
    )
    assert "approve --force" not in out
    assert "DROP COLUMN" not in out

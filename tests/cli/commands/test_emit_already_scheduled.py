# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit withholds ALREADY_SCHEDULED columns and lists them as comments."""

from __future__ import annotations

from dataprune.core.emit import emit_cleanup_list, emit_ddl, emit_markdown
from dataprune.core.runs import RunRecord


def _rec(**overrides) -> RunRecord:
    fields = {
        "run_id": "run1",
        "recorded_at": "2026-09-10T00:00:00+00:00",
        "table": "t",
        "adapter": "duckdb",
        "funnel": {"discovered": 3, "final_prunable": 1},
        "prunable": ["c_prune"],
        "halted": False,
        "halt_reason": None,
        "warnings": {},
        "not_evaluated": [],
        "already_scheduled": ["c_list", "c_manual"],
        "already_scheduled_sources": {
            "c_list": "lists/cleanup",
            "c_manual": "manual list",
        },
    }
    fields.update(overrides)
    return RunRecord(**fields)


def test_emit_ddl_lists_scheduled_as_comment():
    rec = _rec()
    out = emit_ddl(rec, rec.to_dict(), dialect="duckdb", approved_columns=rec.prunable)
    assert 'DROP COLUMN "c_prune"' in out
    stmts = [ln for ln in out.splitlines() if not ln.startswith("--")]
    assert not any("c_list" in ln or "c_manual" in ln for ln in stmts)
    assert "-- already scheduled by lists/cleanup: c_list" in out
    assert "-- already scheduled by manual list: c_manual" in out


def test_emit_cleanup_list_lists_scheduled_as_comment():
    import json

    rec = _rec()
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=rec.prunable)
    assert "# already scheduled by lists/cleanup: c_list" in out
    assert "# already scheduled by manual list: c_manual" in out
    snippet = json.loads(out[out.index("{") :])
    assert snippet == {"index": ["c_prune"]}


def test_emit_checklist_shows_scheduled_section():
    rec = _rec()
    out = emit_markdown(rec, rec.to_dict(), approved_columns=rec.prunable)
    assert "- [ ] `c_prune`" in out
    assert "## Already Scheduled for Removal" in out
    assert "c_list" in out
    assert "lists/cleanup" in out
    assert "c_manual" in out
    assert "manual list" in out


def test_emit_withholds_store_verdict_scheduled():
    rec = _rec(prunable=["c_stale"], already_scheduled=[], already_scheduled_sources={})
    raw = rec.to_dict()
    out = emit_markdown(
        raw=raw,
        rec=rec,
        approved_columns=[],
        scheduled_verdict_columns=["c_stale"],
    )
    assert "- [ ] `c_stale`" not in out
    assert "ALREADY_SCHEDULED" in out
    assert "already scheduled for removal" in out
    assert "c_stale" in out


def test_emit_checklist_withheld_scheduled_section():
    rec = _rec(
        prunable=["c_prune", "c_stale"],
        already_scheduled=[],
        already_scheduled_sources={},
    )
    out = emit_markdown(
        rec,
        rec.to_dict(),
        approved_columns=["c_prune"],
        scheduled_verdict_columns=["c_stale"],
    )
    assert "- [ ] `c_prune`" in out
    assert "- [ ] `c_stale`" not in out
    assert "## Withheld: Already Scheduled" in out
    assert "ALREADY_SCHEDULED" in out


def test_emit_ddl_withholds_store_verdict_scheduled():
    rec = _rec(prunable=["c_stale"], already_scheduled=[], already_scheduled_sources={})
    out = emit_ddl(
        rec,
        rec.to_dict(),
        dialect="duckdb",
        approved_columns=[],
        scheduled_verdict_columns=["c_stale"],
    )
    assert "DROP COLUMN" not in out
    assert "already scheduled for removal" in out
    assert "c_stale" in out


def test_emitted_then_scheduled_neither_listed_nor_reprinted(tmp_path):
    """An EMITTED column a later scan schedules stays out of re-emit output.

    Composition of re-emit with the scheduled verdict: the column is
    withheld as scheduled, never named in the "Already emitted" comment,
    and never reprinted — even with --include-emitted.
    """

    from helpers import seed_run
    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(
        store_path,
        RunRecord(
            run_id="run1",
            recorded_at="2026-09-10T00:00:00+00:00",
            table="t",
            adapter="duckdb",
            funnel={"discovered": 1, "final_prunable": 1},
            prunable=["x"],
            halted=False,
            halt_reason=None,
            warnings={},
            not_evaluated=[],
        ),
    )
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "already_scheduled"},
        )
    finally:
        store.close()
    for extra in ([], ["--include-emitted"]):
        emitted = StrictCliRunner().invoke(
            cli,
            [
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
                *extra,
            ],
        )
        # All candidates blocked: refusal, like the KEEP all-blocked path.
        assert emitted.exit_code != 0
        assert 'DROP COLUMN "x"' not in emitted.output
        assert "Already emitted" not in emitted.output
        assert "already scheduled for removal" in emitted.output


def test_blocked_ddl_includes_record_scheduled():
    rec = _rec(prunable=["c_stale"], already_scheduled=["c_list"])
    out = emit_ddl(
        rec,
        rec.to_dict(),
        dialect="duckdb",
        approved_columns=[],
    )
    assert "DROP COLUMN" not in out
    assert "-- already scheduled by lists/cleanup: c_list" in out


def test_blocked_cleanup_list_includes_record_scheduled():
    rec = _rec(prunable=["c_stale"], already_scheduled=["c_list"])
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=[])
    assert "Cannot emit removal instructions" in out
    assert "# already scheduled by lists/cleanup: c_list" in out


def test_blocked_checklist_includes_record_scheduled():
    rec = _rec(prunable=["c_stale"], already_scheduled=["c_list"])
    out = emit_markdown(rec, rec.to_dict(), approved_columns=[])
    assert "- [ ] `c_stale`" not in out
    assert "## Already Scheduled for Removal" in out
    assert "lists/cleanup" in out


def test_scheduled_comment_truncates_long_lists():
    scheduled = [f"col_{i:02d}" for i in range(12)]
    rec = _rec(
        prunable=[],
        already_scheduled=scheduled,
        already_scheduled_sources={name: "lists/cleanup" for name in scheduled},
    )
    out = emit_ddl(rec, rec.to_dict(), dialect="duckdb", approved_columns=rec.prunable)
    assert "12 column(s); first 10:" in out
    assert "2 more" in out
    assert "`dataprune checklist --store '<store>' --table t`" in out
    assert "col_11" not in out


def test_checklist_scheduled_truncation_points_at_source():
    scheduled = [f"col_{i:02d}" for i in range(12)]
    rec = _rec(
        prunable=["c_prune"],
        already_scheduled=scheduled,
        already_scheduled_sources={name: "lists/cleanup" for name in scheduled},
    )
    out = emit_markdown(rec, rec.to_dict(), approved_columns=rec.prunable)
    assert "## Already Scheduled for Removal" in out
    assert "12 column(s); first 10:" in out
    assert "(full list: lists/cleanup)" in out
    section = out[out.index("## Already Scheduled for Removal") :]
    assert "dataprune checklist" not in section


def test_checklist_scheduled_truncation_unknown_source_points_at_record():
    scheduled = [f"col_{i:02d}" for i in range(12)]
    rec = _rec(
        prunable=["c_prune"],
        already_scheduled=scheduled,
        already_scheduled_sources={},
    )
    out = emit_markdown(rec, rec.to_dict(), approved_columns=rec.prunable)
    assert "(full list in the run record)" in out


def test_scheduled_comment_escapes_names():
    rec = _rec(
        prunable=[],
        already_scheduled=["evil\nDROP"],
        already_scheduled_sources={"evil\nDROP": "weird\n-- x"},
    )
    out = emit_ddl(rec, rec.to_dict(), dialect="duckdb", approved_columns=rec.prunable)
    assert "\nDROP" not in out
    assert "-- already scheduled by weird\\n-- x: evil\\nDROP" in out

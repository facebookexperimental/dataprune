# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit and checklist split withheld columns by their real reason.

An explicitly rejected column must not read as "pending approval";
a REVIEW column must not read as "prunable"; a force-approved KEEP
column must not vanish silently — it is reported as approved but
KEEP in the latest scan, not emitted.
"""

from __future__ import annotations

from pathlib import Path

from helpers import _future_expiry, make_run_record
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction

REJECT_EXPIRY = _future_expiry(365)


def _seed_store(store_path: Path, *, with_approval: bool) -> None:
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {c: "INT" for c in ("a", "b", "c", "d", "e", "f")},
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={
                "a": "prune",
                "b": "prune",
                "c": "prune",
                "d": "review",
                "e": "keep",
                "f": "prune",
            },
        )
        if with_approval:
            store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        store.decide(
            "duckdb",
            "t",
            "b",
            actor="u",
            action="reject",
            reason="backfill",
            expires_at=REJECT_EXPIRY,
        )
        store.decide("duckdb", "t", "f", actor="u", action="reject", reason="never")
        # Force-approved KEEP column, outside the record's candidates.
        store.decide(
            "duckdb", "t", "e", actor="u", action="approve", reason="keep override", force=True
        )
    finally:
        store.close()


def _seed_run(store_path: Path, *, prunable: list[str], run_id: str = "run1") -> None:
    from helpers import seed_run

    record = make_run_record(
        prunable,
        table="t",
        run_id=run_id,
        needs_review=["d"],
        funnel={"discovered": 4, "final_prunable": 3},
    )
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store_path, record)


def _section(output: str, heading: str) -> str:
    """Text under one markdown heading, up to the next heading."""
    parts = output.split(heading)
    assert len(parts) == 2, f"missing section {heading} in {output!r}"
    return parts[1].split("\n## ")[0]


def test_emit_ddl_splits_rejected_review_and_approved_keep(tmp_path, monkeypatch, cli_runner):
    """DDL withheld line names rejected, review, and approved-KEEP separately."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_run(store_path, prunable=["a", "b", "c", "f"])
    _seed_store(store_path, with_approval=True)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert 'DROP COLUMN "a"' in out.stdout
    assert 'DROP COLUMN "e"' not in out.stdout
    assert f"Rejected (until {REJECT_EXPIRY}): b" in out.stdout
    assert "Rejected (permanent): f" in out.stdout
    assert "Withheld, needs review: d" in out.stdout
    assert "Withheld pending approval: c" in out.stdout
    assert "Approved but KEEP in the latest scan — not emitted: e" in out.stdout
    # The rejected and review columns must not also sit in the pending list.
    assert "Withheld pending approval: b" not in out.stdout
    assert "Withheld pending approval: d" not in out.stdout


def test_emit_cleanup_list_splits_withheld_groups(tmp_path, monkeypatch, cli_runner):
    """The cleanup-list snippet carries the same withheld split."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_run(store_path, prunable=["a", "b", "c", "f"])
    _seed_store(store_path, with_approval=True)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert f"Rejected (until {REJECT_EXPIRY}): b" in out.stdout
    assert "Withheld, needs review: d" in out.stdout
    assert "Approved but KEEP in the latest scan — not emitted: e" in out.stdout


def test_checklist_splits_rejected_review_and_approved_keep(tmp_path, monkeypatch, cli_runner):
    """Checklist sections: rejected, needs review, and approved-KEEP are distinct."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_run(store_path, prunable=["a", "b", "c", "f"])
    _seed_store(store_path, with_approval=True)
    out = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    pending = _section(out.stdout, "## Withheld Pending Approval")
    assert "`c`" in pending
    assert "`b`" not in pending
    assert "`d`" not in pending
    assert "prunable" in pending
    rejected = _section(out.stdout, "## Rejected")
    assert f"`b` (until {REJECT_EXPIRY})" in rejected
    assert "`f` (permanent)" in rejected
    review = _section(out.stdout, "## Withheld: Needs Review")
    assert "`d`" in review
    assert "not prunable" in review
    approved_keep = _section(out.stdout, "## Approved but KEEP in Latest Scan")
    assert "`e`" in approved_keep


def test_checklist_older_run_keeps_held_approved_keep(tmp_path, monkeypatch, cli_runner):
    """A held, approved, KEEP-verdict column stays in the approved-KEEP section.

    For an older run, the approved-KEEP section excludes the held
    columns from its candidates: the column is approved and KEEP in
    the latest scan, but a live store hold withholds it, so it must
    still read as approved-but-KEEP, not vanish.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_run(store_path, prunable=["h", "a"], run_id="run1")
    _seed_run(store_path, prunable=["a"], run_id="run2")
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"h": "INT", "a": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"h": "keep", "a": "prune"},
        )
        # Hold the KEEP-verdict column with a store hold, then force-approve
        # it: the hold stands on the APPROVED column.
        store.decide("duckdb", "t", "h", actor="u", action=DecisionAction.KEEP_ALIVE, reason="hold")
        store.decide(
            "duckdb", "t", "h", actor="u", action="approve", reason="keep override", force=True
        )
    finally:
        store.close()
    out = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--store",
            str(store_path),
            "--run-id",
            "run1",
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    approved_keep = _section(out.stdout, "## Approved but KEEP in Latest Scan")
    assert "`h`" in approved_keep


def test_emit_refusal_names_rejected_separately(tmp_path, monkeypatch, cli_runner):
    """With nothing approved, the refusal still separates rejected from pending."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed_run(store_path, prunable=["b", "c", "f"])
    _seed_store(store_path, with_approval=False)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert out.stdout == ""
    assert f"Rejected (until {REJECT_EXPIRY}): b" in out.stderr
    # Pending renders comma-joined (the CLI stack's output polish),
    # not as a Python list.
    assert "1 column(s) pending human approval: c." in out.stderr
    assert "Approved but KEEP in the latest scan — not emitted: e" in out.stderr

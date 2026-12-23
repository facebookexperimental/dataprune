# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Per-step atomic saves: record run, save evidence, refresh recommendations.

Each step is its own transaction with its own status flip; a failed
step leaves earlier steps committed and later steps unattempted.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from helpers import TESTS_DIR
from store_harness import SqliteStore

from dataprune.core.guards import scheduled_source_key
from dataprune.core.models import (
    ColumnMetadata,
    DataSourceFailure,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    PipelineResult,
    Verdict,
)
from dataprune.core.recommendations import (
    RecommendationState,
    schema_fingerprint_for_table,
)
from dataprune.core.runs import RUN_RECORD_VERSION, RunRecord, StoredRun, StoredRunError
from dataprune.storage.sqlite_backend import _is_busy_error

_TS = "2025-01-01T00:00:00+00:00"


def _card(
    name: str,
    verdict: Verdict = Verdict.PRUNE,
    checks: list[GuardCheckDetail] | None = None,
    data_type: str | None = "VARCHAR",
) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name,
            table="t",
            query_count=0,
            created_date="2020-01-01",
            data_type=data_type,
        ),
        verdict=verdict,
        checks=checks or [],
    )


def _rec(
    run_id: str,
    *,
    cards: list[EvidenceCard] | None = None,
    kept: list[str] | None = None,
    prunable: list[str] | None = None,
    record_version: int = RUN_RECORD_VERSION,
    **overrides: object,
) -> RunRecord:
    cards = cards if cards is not None else []
    rec = RunRecord(
        run_id=run_id,
        recorded_at=_TS,
        table="t",
        adapter="duckdb",
        record_version=record_version,
        evidence_cards=list(cards),
        funnel_stages=[FunnelStage(name="discovered", count=len(cards), columns=[])],
        kept=list(kept or []),
        prunable=list(prunable if prunable is not None else [c.column.name for c in cards]),
        total_columns=len(cards),
    )
    for key, value in overrides.items():
        setattr(rec, key, value)
    return rec


def _store(tmp_path: Path, name: str = "rec.db") -> SqliteStore:
    return SqliteStore(tmp_path / name)


def _statuses(store: SqliteStore, run_id: str) -> tuple[str, str, str]:
    stored = store.run_by_id(run_id)
    assert stored is not None
    return ("saved", stored.evidence_status, stored.proposals_status)


def _hold(
    store_path: Path,
    seconds: float,
    acquired: threading.Event,
    released: threading.Event | None = None,
) -> None:
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("BEGIN EXCLUSIVE")
        acquired.set()
        time.sleep(seconds)
        if released is not None:
            released.set()
        conn.execute("ROLLBACK")
    finally:
        conn.close()


def _hold_lock(
    store_path: Path,
    seconds: float = 2.0,
    released: threading.Event | None = None,
) -> tuple[threading.Thread, threading.Event]:
    acquired = threading.Event()
    holder = threading.Thread(target=_hold, args=(store_path, seconds, acquired, released))
    holder.start()
    assert acquired.wait(timeout=10), "holder never acquired the lock"
    return holder, acquired


def test_each_step_commits_independently(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a"), _card("b")])
        stored = store.record_run(rec)
        assert (stored.evidence_status, stored.proposals_status) == (
            "pending",
            "pending",
        )
        assert stored.record is rec
        # Committed: a second connection already sees the run row.
        reader = SqliteStore(path, read_only=True)
        try:
            assert reader.latest_run("duckdb", "t") is not None
            assert reader.evidence_for_run(stored) is None
        finally:
            reader.close()
        assert store.save_evidence(stored) == "saved"
        assert _statuses(store, "run1") == ("saved", "saved", "pending")
        assert store.evidence_for_run(stored) is not None
        assert store.list() == []
        result = store.save_proposals(stored, rec.evidence_cards)
        assert result is not None and len(result) == 2
        assert _statuses(store, "run1") == ("saved", "saved", "saved")
        assert {r.column for r in store.list()} == {"a", "b"}
        assert store._conn.in_transaction is False
    finally:
        store.close()


def test_step3_failure_leaves_steps_1_and_2_committed(tmp_path: Path, monkeypatch):
    store = _store(tmp_path)
    try:
        # A prior run's recommendations: the failed step must leave them exactly.
        store.record_observation(
            "duckdb",
            "t",
            {"a": "VARCHAR", "b": "VARCHAR", "c": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run0",
            verdicts={"a": "prune", "b": "prune", "c": "prune"},
        )
        before = {
            (r.column, r.last_seen_run_id, r.scan_verdict, tuple(r.scan_verdict_blockers))
            for r in store.list()
        }
        from dataprune.storage.sqlite_decisions import SqliteDecisionTx

        rec = _rec("run1", cards=[_card("a"), _card("b"), _card("c")])
        stored = store.record_run(rec)
        store.save_evidence(stored)
        real_insert = SqliteDecisionTx.insert_recommendation
        real_update = SqliteDecisionTx.update_scan_fields

        def _fail_on_b_insert(self, row):
            if row.column == "b":
                raise RuntimeError("injected recommendations failure")
            return real_insert(self, row)

        def _fail_on_b_update(self, rec_id, **kwargs):
            row = self._conn.execute(
                "SELECT column_name FROM recommendations WHERE id = ?", (rec_id,)
            ).fetchone()
            if row is not None and row["column_name"] == "b":
                raise RuntimeError("injected recommendations failure")
            return real_update(self, rec_id, **kwargs)

        monkeypatch.setattr(SqliteDecisionTx, "insert_recommendation", _fail_on_b_insert)
        monkeypatch.setattr(SqliteDecisionTx, "update_scan_fields", _fail_on_b_update)
        with pytest.raises(RuntimeError, match="injected recommendations failure"):
            store.save_proposals(stored, rec.evidence_cards)
        assert store._conn.in_transaction is False
        # Steps 1-2 stayed saved; step 3 failed; recommendations untouched.
        assert _statuses(store, "run1") == ("saved", "saved", "failed")
        assert store.evidence_for_run(stored) is not None
        assert store.evidence_for_run(stored).run_seq == stored.seq
        after = {
            (r.column, r.last_seen_run_id, r.scan_verdict, tuple(r.scan_verdict_blockers))
            for r in store.list()
        }
        assert after == before
    finally:
        store.close()


def test_busy_at_each_step_writes_nothing_for_that_step_or_later(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.1")
    path = tmp_path / "rec.db"
    store = _store(tmp_path)
    try:
        # Busy at step 1: no run row at all.
        holder, _ = _hold_lock(path)
        try:
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                store.record_run(_rec("run1", cards=[_card("a")]))
            assert _is_busy_error(excinfo.value)
        finally:
            holder.join(timeout=10)
        assert store.list_runs() == []
        assert store._conn.in_transaction is False

        # Busy at step 2: the run row lands, evidence does not.
        rec = _rec("run1", cards=[_card("a")])
        stored = store.record_run(rec)
        holder, _ = _hold_lock(path)
        try:
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                store.save_evidence(stored)
            assert _is_busy_error(excinfo.value)
        finally:
            holder.join(timeout=10)
        assert _statuses(store, "run1") == ("saved", "pending", "pending")
        assert store.evidence_for_run(stored) is None
        assert store._conn.in_transaction is False
        # The step retries cleanly once the lock clears.
        assert store.save_evidence(stored) == "saved"

        # Busy at step 3: run + evidence land, recommendations do not.
        holder, _ = _hold_lock(path)
        try:
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                store.save_proposals(stored, rec.evidence_cards)
            assert _is_busy_error(excinfo.value)
        finally:
            holder.join(timeout=10)
        assert _statuses(store, "run1") == ("saved", "saved", "pending")
        assert store.list() == []
        assert store._conn.in_transaction is False
        assert store.save_proposals(stored, rec.evidence_cards) is not None
        assert _statuses(store, "run1") == ("saved", "saved", "saved")
    finally:
        store.close()


@pytest.mark.parametrize("step", ["evidence", "recommendations"])
def test_busy_step_returns_after_one_timeout(tmp_path: Path, monkeypatch, step: str):
    """A busy step skips the failed-marking: one timeout, not two.

    The marking would wait a second full timeout on the same lock,
    so a busy step that returns after one timeout proves the skip.
    """
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "1.0")
    path = tmp_path / "rec.db"
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        stored = store.record_run(rec)
        if step == "recommendations":
            store.save_evidence(stored)
        released = threading.Event()
        holder, _ = _hold_lock(path, seconds=8.0, released=released)
        try:
            started = time.monotonic()
            with pytest.raises(sqlite3.OperationalError) as excinfo:
                if step == "evidence":
                    store.save_evidence(stored)
                else:
                    store.save_proposals(stored, rec.evidence_cards)
            elapsed = time.monotonic() - started
            assert _is_busy_error(excinfo.value)
            # The step gave up at the 1.0 s timeout, before the holder
            # released the lock: it had already raised while `released`
            # was unset.
            assert not released.is_set(), "busy step returned only after the lock released"
        finally:
            holder.join(timeout=10)
        assert released.is_set(), "holder never released the lock"
        assert elapsed < 5, f"busy step took {elapsed:.2f}s"
        assert _statuses(store, "run1") == (
            ("saved", "pending", "pending") if step == "evidence" else ("saved", "saved", "pending")
        )
    finally:
        store.close()


def test_nonbusy_storage_error_in_step3_marks_step_failed(tmp_path: Path, monkeypatch):
    """A non-busy storage error in step 3 marks the step failed."""
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        stored = store.record_run(rec)
        store.save_evidence(stored)

        def _fail_disk(*args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(store._service._proposal_engine, "_propose_one", _fail_disk)
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            store.save_proposals(stored, rec.evidence_cards)
        assert _statuses(store, "run1") == ("saved", "saved", "failed")
    finally:
        store.close()


def test_save_proposals_step_row_busy_reraises_unmarked(tmp_path: Path, monkeypatch):
    """A busy step-row write re-raises unmarked: the proposals stand, the step stays pending."""
    from dataprune.storage.contracts import StoreBusyError

    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        stored = store.record_run(rec)
        store.save_evidence(stored)
        original = sqlite3.OperationalError("database is locked")

        def _fail_busy(*args, **kwargs):
            raise StoreBusyError(original)

        monkeypatch.setattr(store._runs, "record_step", _fail_busy)
        with pytest.raises(sqlite3.OperationalError) as excinfo:
            store.save_proposals(stored, rec.evidence_cards)
        assert excinfo.value is original
        assert _statuses(store, "run1") == ("saved", "saved", "pending")
        assert [r.column for r in store.list()] == ["a"]
        assert store.list()[0].last_seen_run_id == "run1"
    finally:
        store.close()


def test_save_proposals_step_row_io_error_marks_failed(tmp_path: Path, monkeypatch):
    """A failed step-row write marks the step failed and re-raises: the scan exits non-zero."""
    from dataprune.storage.contracts import StoreUnavailableError

    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        stored = store.record_run(rec)
        store.save_evidence(stored)
        original = sqlite3.OperationalError("disk I/O error")

        def _fail_disk(*args, **kwargs):
            raise StoreUnavailableError(original)

        monkeypatch.setattr(store._runs, "record_step", _fail_disk)
        with pytest.raises(sqlite3.OperationalError) as excinfo:
            store.save_proposals(stored, rec.evidence_cards)
        assert excinfo.value is original
        assert _statuses(store, "run1") == ("saved", "saved", "failed")
        assert [r.column for r in store.list()] == ["a"]
        assert store.list()[0].last_seen_run_id == "run1"
    finally:
        store.close()


_CHILD_SCRIPT = """\
import os
import sys

from dataprune.core.models import ColumnMetadata, EvidenceCard, FunnelStage, Verdict
from store_harness import SqliteStore
from dataprune.core.runs import RunRecord

mode, path = sys.argv[1], sys.argv[2]
store = SqliteStore(path)
cards = [
    EvidenceCard(
        column=ColumnMetadata(name=name, table="t", query_count=0,
                               created_date="2020-01-01", data_type="VARCHAR"),
        verdict=Verdict.PRUNE,
        checks=[],
    )
    for name in ("a", "b", "c")
]
rec = RunRecord(run_id="run1", recorded_at="2025-01-01T00:00:00+00:00",
                     table="t", adapter="duckdb",
                     evidence_cards=cards,
                     funnel_stages=[FunnelStage(name="discovered", count=3, columns=[])],
                     prunable=["a", "b", "c"], total_columns=3)
if mode.startswith("kill-commit-") or mode.startswith("kill-after-commit-"):
    kill_on = int(mode.split("-")[-1])
    kill_after = mode.startswith("kill-after-commit-")

    class _KillOnCommitConnection:
        def __init__(self, conn):
            self._conn = conn
            self._commits = 0

        def __getattr__(self, name):
            return getattr(self._conn, name)

        def commit(self):
            self._commits += 1
            if self._commits == kill_on and not kill_after:
                os._exit(42)
            self._conn.commit()
            if self._commits == kill_on and kill_after:
                os._exit(42)

    store._conn = _KillOnCommitConnection(store._conn)
stored = store.record_run(rec)
if mode == "after-step1":
    os._exit(0)
store.save_evidence(stored)
if mode == "after-step2":
    os._exit(0)
if mode == "mid-step3":
    def _die(*args, **kwargs):
        os._exit(42)
    store._service._proposal_engine._propose_one = _die
store.save_proposals(stored, rec.evidence_cards)
if mode == "mid-step3":
    os._exit(99)
"""


def _run_child(
    tmp_path: Path, mode: str, *, seed: bool
) -> tuple[Path, subprocess.CompletedProcess[str]]:
    path = tmp_path / f"{mode}.db"
    if seed:
        store = SqliteStore(path)
        try:
            store.record_observation(
                "duckdb",
                "t",
                {"a": "VARCHAR", "b": "VARCHAR", "c": "VARCHAR"},
                schema_fingerprint="fp",
                run_id="run0",
                verdicts={"a": "prune", "b": "prune", "c": "prune"},
            )
        finally:
            store.close()
    script = tmp_path / f"child_{mode}.py"
    script.write_text(_CHILD_SCRIPT, encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [
                str(TESTS_DIR.parent / "src"),
                str(TESTS_DIR.parent),
                str(TESTS_DIR.parent / "tests"),
            ]
        ),
    )
    proc = subprocess.run(
        [sys.executable, str(script), mode, str(path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return path, proc


def test_os_exit_between_steps_leaves_exactly_recorded_status(tmp_path: Path):
    for mode, want in (
        ("after-step1", ("saved", "pending", "pending")),
        ("after-step2", ("saved", "saved", "pending")),
    ):
        path, proc = _run_child(tmp_path, mode, seed=False)
        assert proc.returncode == 0, proc.stderr
        store = SqliteStore(path)
        try:
            assert _statuses(store, "run1") == want
            check = sqlite3.connect(path)
            try:
                assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            finally:
                check.close()
        finally:
            store.close()


def test_os_exit_mid_step3_leaves_recommendations_unchanged(tmp_path: Path):
    path, proc = _run_child(tmp_path, "mid-step3", seed=True)
    assert proc.returncode == 42, proc.stderr
    store = SqliteStore(path)
    try:
        assert _statuses(store, "run1") == ("saved", "saved", "pending")
        # The in-flight recommendations transaction rolled back: the seed
        # run's recommendations are exactly as before.
        assert {r.column for r in store.list()} == {"a", "b", "c"}
        assert all(r.last_seen_run_id == "run0" for r in store.list())
        check = sqlite3.connect(path)
        try:
            assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            check.close()
    finally:
        store.close()


@pytest.mark.parametrize(
    "mode,want",
    [
        ("kill-commit-1", None),
        ("kill-commit-2", ("saved", "pending", "pending")),
        ("kill-commit-3", ("saved", "saved", "pending")),
    ],
)
def test_os_exit_at_step_commit_leaves_exact_status(tmp_path: Path, mode: str, want):
    """A crash at a step's COMMIT lands nothing for that step.

    The status flip and the step's data commit together, so dying
    at COMMIT leaves exactly the pre-step status.
    """
    path, proc = _run_child(tmp_path, mode, seed=(mode == "kill-commit-3"))
    assert proc.returncode == 42, proc.stderr
    store = SqliteStore(path)
    try:
        if want is None:
            assert store.list_runs() == []
        else:
            assert _statuses(store, "run1") == want
            if mode == "kill-commit-3":
                assert all(r.last_seen_run_id == "run0" for r in store.list())
        check = sqlite3.connect(path)
        try:
            assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            check.close()
    finally:
        store.close()


def test_os_exit_between_proposals_commits_applies_proposals_leaves_step_pending(
    tmp_path: Path, capsys
):
    """A crash between the recommendations step's two commits: proposals land, step pending.

    The decision transaction commits first, then the step row: dying
    after the first commit leaves the recommendations applied (and the
    refresh ledger recorded) with the step still pending, so emit
    refuses with the unfinished-run line instead of acting on a run
    whose save never finished.
    """
    path, proc = _run_child(tmp_path, "kill-after-commit-3", seed=True)
    assert proc.returncode == 42, proc.stderr
    store = SqliteStore(path)
    try:
        assert _statuses(store, "run1") == ("saved", "saved", "pending")
        # The decision commit landed a new generation for this run;
        # the seed generation is untouched beside it.
        assert {r.column for r in store.list() if r.last_seen_run_id == "run1"} == {
            "a",
            "b",
            "c",
        }
        assert {r.column for r in store.list() if r.last_seen_run_id == "run0"} == {
            "a",
            "b",
            "c",
        }
        stored = store.run_by_id("run1")
        assert stored is not None
        check = sqlite3.connect(path)
        try:
            row = check.execute(
                "SELECT run_seq FROM recommendations_refreshed WHERE run_id = 'run1'"
            ).fetchone()
            assert row is not None and row[0] == stored.seq
            assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            check.close()
        from dataprune.cli.commands._emit_context import _refuse_unfinished_run

        with pytest.raises(SystemExit):
            _refuse_unfinished_run(stored)
        assert "saving did not finish" in capsys.readouterr().err
    finally:
        store.close()


def test_injected_failure_mid_recommendations_at_4000_columns_writes_none(
    tmp_path: Path, monkeypatch
):
    store = _store(tmp_path)
    try:
        from dataprune.storage.sqlite_decisions import SqliteDecisionTx

        cards = [_card(f"col_{i:05d}", data_type="INT") for i in range(4000)]
        rec = _rec("run1", cards=cards)
        stored = store.record_run(rec)
        store.save_evidence(stored)
        real_insert = SqliteDecisionTx.insert_recommendation

        def _fail_midway(self, row):
            if row.column == "col_02000":
                raise RuntimeError("injected mid-recommendations failure")
            return real_insert(self, row)

        monkeypatch.setattr(SqliteDecisionTx, "insert_recommendation", _fail_midway)
        with pytest.raises(RuntimeError, match="injected mid-recommendations failure"):
            store.save_proposals(stored, rec.evidence_cards)
        assert store._conn.in_transaction is False
        assert _statuses(store, "run1") == ("saved", "saved", "failed")
        assert store.list() == []
        # Steps 1-2 stayed committed.
        assert store.evidence_for_run(stored) is not None
    finally:
        store.close()


def test_crash_run_records_skipped_steps(tmp_path: Path):
    store = _store(tmp_path)
    try:
        rec = RunRecord.from_failure(
            table="t",
            adapter="duckdb",
            run_id="run1",
            error="RuntimeError: boom",
            failed_stage="validate",
        )
        store.record(rec)
        stored = store.latest_run("duckdb", "t")
        assert stored is not None
        assert stored.record.error == "RuntimeError: boom"
        assert (stored.evidence_status, stored.proposals_status) == (
            "skipped",
            "skipped",
        )
        assert store.evidence_for_run(stored) is None
        assert store.list() == []
    finally:
        store.close()


def test_crash_run_per_step_marks_skipped(tmp_path: Path):
    store = _store(tmp_path)
    try:
        rec = RunRecord.from_failure(
            table="t", adapter="duckdb", run_id="run1", error="RuntimeError: boom"
        )
        stored = store.record_run(rec)
        assert stored.evidence_status == "skipped"
        assert store.save_evidence(stored) == "skipped"
        assert store.save_proposals(stored, []) is None
        assert _statuses(store, "run1") == ("saved", "skipped", "skipped")
    finally:
        store.close()


def test_usage_failure_skips_recommendations_and_keeps_prior(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run0",
            verdicts={"a": "prune"},
        )
        rec = _rec(
            "run1",
            cards=[_card("a")],
            data_source_failures=[DataSourceFailure(check="usage", table="t", columns=["a"])],
        )
        stored = store.record_run(rec)
        assert store.save_evidence(stored) == "saved"
        assert store.save_proposals(stored, rec.evidence_cards) is None
        assert _statuses(store, "run1") == ("saved", "saved", "skipped")
        kept = store.list()
        assert len(kept) == 1 and kept[0].last_seen_run_id == "run0"
    finally:
        store.close()


def test_steps_without_a_run_row_raise(tmp_path: Path):
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        ghost = StoredRun(
            seq=999,
            record=rec,
            attempt=1,
            evidence_status="pending",
            proposals_status="pending",
        )
        with pytest.raises(StoredRunError, match="no stored run with seq 999"):
            store.save_evidence(ghost)
        with pytest.raises(StoredRunError, match="no stored run with seq 999"):
            store.save_proposals(ghost, rec.evidence_cards)
        assert store.list_runs() == []
    finally:
        store.close()


def test_recommendations_require_finished_evidence(tmp_path: Path):
    """Recommendations refuse when the evidence step never finished."""
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        stored = store.record_run(rec)
        with pytest.raises(StoredRunError, match="evidence step"):
            store.save_proposals(stored, rec.evidence_cards)
        assert _statuses(store, "run1") == ("saved", "pending", "pending")
        assert store.list() == []
    finally:
        store.close()


def test_resume_without_evidence_refuses_both_steps(tmp_path: Path):
    """A resume from latest_run() with no bound evidence refuses.

    A run read back from the store carries no cards, so save_evidence
    must not record ``skipped``, and save_recommendations with the empty
    card list must not mark every known column absent.
    """
    store = _store(tmp_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "VARCHAR", "b": "VARCHAR", "c": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run0",
            verdicts={"a": "prune", "b": "prune", "c": "prune"},
        )
        before = {
            (r.column, r.last_seen_run_id, r.scan_verdict, tuple(r.scan_verdict_blockers))
            for r in store.list()
        }
        rec = _rec("run2", cards=[_card("a"), _card("b"), _card("c")])
        store.record_run(rec)
        latest = store.latest_run("duckdb", "t")
        assert latest is not None
        assert latest.record.evidence_cards == []
        with pytest.raises(StoredRunError, match="needs the run's cards"):
            store.save_evidence(latest)
        with pytest.raises(StoredRunError):
            store.save_proposals(latest, latest.record.evidence_cards)
        assert _statuses(store, "run2") == ("saved", "pending", "pending")
        after = {
            (r.column, r.last_seen_run_id, r.scan_verdict, tuple(r.scan_verdict_blockers))
            for r in store.list()
        }
        assert after == before
    finally:
        store.close()


def test_resume_with_superseded_evidence_refuses_recommendations(tmp_path: Path):
    """An older run whose evidence was superseded cannot resume recommendations.

    Its evidence is gone (``evidence_for_run`` returns None), and its
    recommendations with no cards must refuse instead of marking every
    column absent.
    """
    store = _store(tmp_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "VARCHAR", "b": "VARCHAR", "c": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run0",
            verdicts={"a": "prune", "b": "prune", "c": "prune"},
        )
        before = {
            (r.column, r.last_seen_run_id, r.scan_verdict, tuple(r.scan_verdict_blockers))
            for r in store.list()
        }
        rec_a = _rec("runA", cards=[_card("a"), _card("b"), _card("c")])
        rec_b = _rec("runB", cards=[_card("a"), _card("b"), _card("c")])
        stored_a = store.record_run(rec_a)
        stored_b = store.record_run(rec_b)
        assert store.save_evidence(stored_b) == "saved"
        assert store.save_evidence(stored_a) == "superseded"
        latest_a = store.run_by_id("runA")
        assert latest_a is not None
        assert store.evidence_for_run(latest_a) is None
        with pytest.raises(StoredRunError, match="full cards"):
            store.save_proposals(latest_a, [])
        assert _statuses(store, "runA") == ("saved", "superseded", "pending")
        after = {
            (r.column, r.last_seen_run_id, r.scan_verdict, tuple(r.scan_verdict_blockers))
            for r in store.list()
        }
        assert after == before
    finally:
        store.close()


def test_record_does_all_three_steps(tmp_path: Path):
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a"), _card("b")])
        store.record(rec)
        assert _statuses(store, "run1") == ("saved", "saved", "saved")
        assert store.evidence_for_run(store.run_by_id("run1", table="t")) is not None
        assert {r.column for r in store.list()} == {"a", "b"}
    finally:
        store.close()


def test_empty_table_recommendations_mark_absent(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run0",
            verdicts={"a": "prune"},
        )
        # An empty table carries no evidence payload, so step 2 is
        # skipped — but step 3 still runs and marks the drop.
        rec = _rec(
            "run1",
            cards=[],
            kept=[],
            prunable=[],
            total_columns=0,
            funnel_stages=[],
        )
        stored = store.record_run(rec)
        assert store.save_evidence(stored) == "skipped"
        result = store.save_proposals(stored, [])
        assert result is not None and len(result) == 0
        assert _statuses(store, "run1") == ("saved", "skipped", "saved")
        row = store._conn.execute(
            "SELECT absent_since_run_id FROM column_presence WHERE column_name = 'a'"
        ).fetchone()
        assert row is not None and row["absent_since_run_id"] == "run1"
    finally:
        store.close()


def test_empty_cards_with_funnel_stages_still_save_evidence(tmp_path: Path):
    """A funnel stage is evidence payload even with zero cards (empty table)."""
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[], kept=[], prunable=[], total_columns=0)
        stored = store.record_run(rec)
        assert store.save_evidence(stored) == "saved"
        stored = store.evidence_for_run(store.run_by_id("run1", table="t"))
        assert stored is not None and stored.payload.evidence_cards == []
    finally:
        store.close()


def _seed_for_equivalence(store: SqliteStore, fingerprint: str) -> None:
    """Prior rows the observation refreshes: a scheduled column and an approved one.

    Seeded with the observation's fingerprint, so the observation
    takes the touch path (a changed fingerprint would open a new
    generation and reset the approval by design).
    """
    store.propose("duckdb", "t", "c_sched", schema_fingerprint=fingerprint, run_id="seed")
    store.propose("duckdb", "t", "c_norefresh", schema_fingerprint=fingerprint, run_id="seed")
    store.decide("duckdb", "t", "c_norefresh", actor="u", action="approve", reason="ok")


def _equivalence_result() -> tuple[PipelineResult, RunRecord]:
    cards = [
        _card(
            "c_prune",
            Verdict.PRUNE,
            checks=[
                GuardCheckDetail(
                    guard="usage",
                    passed=True,
                    reason="unused",
                    metadata={"evaluated": True},
                ),
                GuardCheckDetail(
                    guard="lineage",
                    passed=False,
                    reason="has consumers",
                    metadata={"evaluated": True},
                ),
                GuardCheckDetail(
                    guard="pii",
                    passed=False,
                    reason="earlier guard decided",
                    metadata={"evaluated": True, "skip_reason": "earlier_guard"},
                ),
            ],
        ),
        _card("c_keep", Verdict.KEEP),
        _card("c_review", Verdict.REVIEW),
        _card("c_sched", Verdict.ALREADY_SCHEDULED),
        _card("c_norefresh", Verdict.KEEP),
    ]
    result = PipelineResult(
        table="t",
        total_columns=5,
        funnel=[],
        evidence_cards=cards,
        prunable=["c_prune"],
        kept=["c_keep", "c_norefresh"],
        needs_review=["c_review"],
        already_scheduled=["c_sched"],
        already_scheduled_sources={"c_sched": "cleanup config"},
        guard_metadata={
            "keep_alive": {"not_attempted": ["c_norefresh"]},
            "cleanup_list": {
                "already_cleaned_source": {scheduled_source_key("t", "c_sched"): "cleanup config"}
            },
        },
        data_source_failures=[
            DataSourceFailure(check="lineage", table="t", columns=["c_norefresh"])
        ],
    )
    # Typed adapter, as a scan writes it: the store normalizes the key.
    rec = RunRecord.from_result(
        result, run_id="run1", adapter="DuckDB", candidate_commit="deadbeef"
    )
    return result, rec


def test_save_proposals_derives_inputs_from_stored_cards(tmp_path: Path):
    """The store path derives recommendation inputs from the stored cards.

    The record carries the adapter as typed (``DuckDB``); the CLI
    normalizes its adapter name before proposing, and the store
    normalizes the record's adapter before keying recommendations, so
    rows land under ``duckdb``. The resume shape: the run is re-read
    from the store (its decoded record carries no cards) and the
    cards come from stored evidence, so a save_proposals that ignored
    its cards argument would write absence marks for every column.
    """
    result, rec = _equivalence_result()
    fingerprint = schema_fingerprint_for_table(
        {card.column.name: card.column.data_type for card in result.evidence_cards}
    )
    store = SqliteStore(tmp_path / "b.db")
    try:
        _seed_for_equivalence(store, fingerprint)
        stored = store.record_run(rec)
        assert store.save_evidence(stored) == "saved"
        latest = store.latest_run("duckdb", "t")
        assert latest is not None
        assert latest.record.evidence_cards == []
        stored_cards = store.evidence_for_run(latest)
        assert stored_cards is not None
        proposed = store.save_proposals(latest, stored_cards.payload.evidence_cards)
        assert proposed is not None
        # Recommendations are keyed by the normalized adapter, not the typed one.
        assert store.get("duckdb", "t", "c_prune") is not None
        assert {r.column: r for r in proposed}["c_sched"].scan_scheduled_source == "cleanup config"
    finally:
        store.close()

    store = SqliteStore(tmp_path / "b.db", read_only=True)
    try:
        rows = {r.column: r for r in store.list()}
        # New rows carry the commit the scan proposed against.
        for column in ("c_prune", "c_keep", "c_review"):
            assert rows[column].candidate_commit == "deadbeef"
        # The no-refresh column kept its approval.
        assert rows["c_norefresh"].state == RecommendationState.APPROVED
        # The earlier-guard failure is not a blocker.
        assert rows["c_prune"].scan_verdict_blockers == ["lineage"]
    finally:
        store.close()


class _FailCommitConnection:
    """Connection wrapper whose Nth commit fails with a non-busy error.

    Non-busy on purpose: the failed-marking runs (busy failures
    skip it), so the guard and the marking itself are exercised.
    """

    def __init__(self, conn: sqlite3.Connection, fail_on: int) -> None:
        self._conn = conn
        self._fail_on = fail_on
        self._commits = 0

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def commit(self) -> None:
        self._commits += 1
        if self._commits == self._fail_on:
            raise RuntimeError("injected commit failure")
        self._conn.commit()


def _trace_counts(store: SqliteStore, fn) -> tuple[int, int]:
    """BEGIN/COMMIT statements issued while fn runs."""
    seen: list[str] = []
    store._conn.set_trace_callback(seen.append)
    try:
        fn()
    finally:
        store._conn.set_trace_callback(None)
    begins = sum(1 for s in seen if s.upper().startswith("BEGIN"))
    commits = sum(1 for s in seen if s.upper().startswith("COMMIT"))
    return begins, commits


def test_each_step_is_one_transaction(tmp_path: Path):
    """Run steps commit in their own transactions; recommendations takes two.

    The recommendations step commits the decision transaction first
    and the step row second, so a crash between the two leaves the
    recommendations saved and the step pending.
    """
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        stored = None

        def _record():
            nonlocal stored
            stored = store.record_run(rec)

        assert _trace_counts(store, _record) == (1, 1)
        assert stored is not None
        assert _trace_counts(store, lambda: store.save_evidence(stored)) == (1, 1)
        assert _trace_counts(store, lambda: store.save_proposals(stored, rec.evidence_cards)) == (
            2,
            2,
        )
        # A whole run is four transactions: one per step, with the
        # recommendations step taking two.
        rec2 = _rec("run2", cards=[_card("a")])
        assert _trace_counts(store, lambda: store.record(rec2)) == (4, 4)
    finally:
        store.close()


def test_record_observation_is_one_transaction(tmp_path: Path):
    store = _store(tmp_path)
    try:
        cols = {f"col_{i:04d}": "INT" for i in range(600)}

        def _observe():
            store.record_observation("duckdb", "t", cols, schema_fingerprint="fp", run_id="run1")

        assert _trace_counts(store, _observe) == (1, 1)
    finally:
        store.close()


def test_absence_marks_roll_back_with_failed_observation(tmp_path: Path, monkeypatch):
    """A column goes absent, then a failure mid-table: no absence mark lands."""
    store = _store(tmp_path)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"a": "VARCHAR", "b": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="run0",
            verdicts={"a": "prune", "b": "prune"},
        )
        from dataprune.storage.sqlite_decisions import SqliteDecisionTx

        real_update = SqliteDecisionTx.update_scan_fields

        def _fail_on_a(self, rec_id, **kwargs):
            row = self._conn.execute(
                "SELECT column_name FROM recommendations WHERE id = ?", (rec_id,)
            ).fetchone()
            if row is not None and row["column_name"] == "a":
                raise RuntimeError("injected failure")
            return real_update(self, rec_id, **kwargs)

        monkeypatch.setattr(SqliteDecisionTx, "update_scan_fields", _fail_on_a)
        with pytest.raises(RuntimeError, match="injected failure"):
            store.record_observation(
                "duckdb", "t", {"a": "VARCHAR"}, schema_fingerprint="fp", run_id="run1"
            )
        row = store._conn.execute(
            "SELECT absent_since_run_id FROM column_presence WHERE column_name = 'b'"
        ).fetchone()
        assert row is None
    finally:
        store.close()


def _interleave_rec(run_id: str, verdict: Verdict) -> RunRecord:
    return _rec(run_id, cards=[_card("a", verdict)])


def test_evidence_binds_to_own_seq_not_max_seq(tmp_path: Path):
    """A1 B1 A2: A's evidence is bound to A's seq, not to B's (MAX)."""
    store = _store(tmp_path)
    try:
        stored_a = store.record_run(_interleave_rec("runA", Verdict.PRUNE))
        store.record_run(_interleave_rec("runB", Verdict.KEEP))
        assert store.save_evidence(stored_a) == "saved"
        ev = store.evidence_for_run(stored_a)
        assert ev is not None and ev.run_seq == stored_a.seq
        assert ev.payload.evidence_cards[0].verdict == Verdict.PRUNE
    finally:
        store.close()


def test_interleave_newest_run_wins(tmp_path: Path):
    """A1 B1 B2 B3 A2 A3: the older run's late steps record superseded."""
    store = _store(tmp_path)
    try:
        rec_a = _interleave_rec("runA", Verdict.PRUNE)
        rec_b = _interleave_rec("runB", Verdict.KEEP)
        stored_a = store.record_run(rec_a)
        stored_b = store.record_run(rec_b)
        assert store.save_evidence(stored_b) == "saved"
        assert store.save_proposals(stored_b, rec_b.evidence_cards) is not None
        assert store.save_evidence(stored_a) == "superseded"
        assert store.save_proposals(stored_a, rec_a.evidence_cards) is None
        assert _statuses(store, "runA") == ("saved", "superseded", "superseded")
        assert _statuses(store, "runB") == ("saved", "saved", "saved")
        ev_b = store.evidence_for_run(stored_b)
        assert ev_b is not None
        assert ev_b.payload.evidence_cards[0].verdict == Verdict.KEEP
        assert store.evidence_for_run(stored_a) is None
        kept = store.get("duckdb", "t", "a")
        assert kept is not None
        assert kept.last_seen_run_id == "runB"
        assert kept.scan_verdict == "keep"
    finally:
        store.close()


_RACE_CHILD = """\
import os
import random
import sys
import time

from dataprune.core.models import ColumnMetadata, EvidenceCard, FunnelStage, Verdict
from store_harness import SqliteStore
from dataprune.core.runs import RunRecord

run_id, verdict_name, path, seed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
random.seed(seed)
store = SqliteStore(path)
card = EvidenceCard(
    column=ColumnMetadata(name="a", table="t", query_count=0,
                          created_date="2020-01-01", data_type="VARCHAR"),
    verdict=Verdict[verdict_name],
    checks=[],
)
rec = RunRecord(run_id=run_id, recorded_at="2025-01-01T00:00:00+00:00",
                     table="t", adapter="duckdb",
                     evidence_cards=[card],
                     funnel_stages=[FunnelStage(name="discovered", count=1, columns=[])],
                     prunable=["a"], total_columns=1)
stored = store.record_run(rec)
time.sleep(random.uniform(0, 0.05))
store.save_evidence(stored)
time.sleep(random.uniform(0, 0.05))
store.save_proposals(stored, rec.evidence_cards)
"""


def test_two_process_race_newest_run_wins(tmp_path: Path):
    """Two processes racing one table: the newest run's evidence and recommendations win."""
    path = tmp_path / "race.db"
    SqliteStore(path).close()
    script = tmp_path / "race_child.py"
    script.write_text(_RACE_CHILD, encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [
                str(TESTS_DIR.parent / "src"),
                str(TESTS_DIR.parent),
                str(TESTS_DIR.parent / "tests"),
            ]
        ),
    )
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), "runA", "PRUNE", str(path), "1"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ),
        subprocess.Popen(
            [sys.executable, str(script), "runB", "KEEP", str(path), "2"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ),
    ]
    try:
        for proc in procs:
            _, err = proc.communicate(timeout=60)
            assert proc.returncode == 0, err
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
    store = SqliteStore(path, read_only=True)
    try:
        runs = store.list_runs()
        assert len(runs) == 2
        newest = runs[0]
        oldest = runs[1]
        assert newest.seq > oldest.seq
        ev = store.evidence_for_run(newest)
        assert ev is not None
        assert ev.payload.run_id == newest.record.run_id
        kept = store.get("duckdb", "t", "a")
        assert kept is not None
        assert kept.last_seen_run_id == newest.record.run_id
    finally:
        store.close()


def test_failing_rerun_of_saved_step_stays_saved(tmp_path: Path):
    """The failed-marking never overwrites a step that already landed."""
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        stored = store.record_run(rec)
        assert store.save_evidence(stored) == "saved"
        store._conn = _FailCommitConnection(store._conn, fail_on=1)
        with pytest.raises(RuntimeError, match="injected commit failure"):
            store.save_evidence(stored)
        assert _statuses(store, "run1") == ("saved", "saved", "pending")
    finally:
        store.close()


def test_record_stops_after_failed_evidence_step(tmp_path: Path):
    """record() does not attempt recommendations after a failed evidence step."""
    store = _store(tmp_path)
    try:
        rec = _rec("run1", cards=[_card("a")])
        # Fail the second commit (save_evidence's): the first
        # (record_run's) lands, the marking commit after it succeeds.
        store._conn = _FailCommitConnection(store._conn, fail_on=2)
        with pytest.raises(RuntimeError, match="injected commit failure"):
            store.record(rec)
        assert _statuses(store, "run1") == ("saved", "failed", "pending")
        assert store.list() == []
    finally:
        store.close()

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Schema v4 behaviors: attempts, step rows, versions, request ids."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.core.recommendations import schema_fingerprint_for_table
from dataprune.core.runs import RunRecord


def _rec(run_id: str, adapter: str = "duckdb") -> RunRecord:
    return RunRecord(
        run_id=run_id,
        recorded_at="2025-01-01T00:00:00+00:00",
        table="t",
        adapter=adapter,
        total_columns=0,
    )


def _step_rows(path: Path, seq: int, step: str) -> list[str]:
    conn = sqlite3.connect(path)
    try:
        return [
            row[0]
            for row in conn.execute(
                "SELECT status FROM run_steps WHERE run_seq = ? AND step = ? ORDER BY id",
                (seq, step),
            )
        ]
    finally:
        conn.close()


def _version(path: Path, rec_id: str) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(
            conn.execute("SELECT version FROM recommendations WHERE id = ?", (rec_id,)).fetchone()[
                0
            ]
        )
    finally:
        conn.close()


def _event_count(path: Path, rec_id: str) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM decision_events WHERE recommendation_id = ?",
                (rec_id,),
            ).fetchone()[0]
        )
    finally:
        conn.close()


def test_attempts_number_rescans_under_one_key(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        first = store.record_run(_rec("run1"))
        second = store.record_run(_rec("run1"))
        assert first.attempt == 1
        assert second.attempt == 2
        assert [r.attempt for r in store.runs_for_id("run1")] == [2, 1]
    finally:
        store.close()
    conn = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO scan_runs (run_id, adapter, table_name, attempt,"
                " recorded_at, record_version, outcome, record_gzip)"
                " VALUES ('run1', 'duckdb', 't', 1, '2025-01-01T00:00:00+00:00', 1, 'ok', x'00')"
            )
    finally:
        conn.close()


@pytest.mark.parametrize("step", ["evidence", "recommendations"])
def test_step_status_is_newest_row(tmp_path: Path, step: str):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        stored = store.record_run(_rec("run1"))
        field = "evidence_status" if step == "evidence" else "proposals_status"
        assert getattr(store.run_by_id("run1", table="t"), field) == "pending"
        store._conn.execute("BEGIN IMMEDIATE")
        try:
            store._repo.append_step(stored, step, "saved")
            assert getattr(store.run_by_id("run1", table="t"), field) == "saved"
            store._repo.append_step(stored, step, "superseded")
            assert getattr(store.run_by_id("run1", table="t"), field) == "superseded"
        finally:
            store._conn.commit()
    finally:
        store.close()


def test_crash_run_skipped_rows_read_back_after_record_run(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        rec = _rec("run1")
        rec.error = "boom"
        stored = store.record_run(rec)
        assert (stored.evidence_status, stored.proposals_status) == (
            "skipped",
            "skipped",
        )
        reread = store.run_by_id("run1", table="t")
        assert reread is not None
        assert (reread.evidence_status, reread.proposals_status) == (
            "skipped",
            "skipped",
        )
    finally:
        store.close()


def test_attempt_key_normalizes_adapter(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        # The second record carries the raw spelling: a lookup on the
        # raw spelling would miss the first row and hit the UNIQUE
        # constraint on insert.
        first = store.record_run(_rec("run1", adapter="duckdb"))
        second = store.record_run(_rec("run1", adapter="DuckDB"))
        assert first.attempt == 1
        assert second.attempt == 2
        assert [r.attempt for r in store.runs_for_id("run1")] == [2, 1]
    finally:
        store.close()


def test_duplicate_append_is_a_noop(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        stored = store.record_run(_rec("run1"))
        # The caller owns the append transaction: it begins and commits.
        store._conn.execute("BEGIN IMMEDIATE")
        store._repo.append_step(stored, "evidence", "saved")
        store._repo.append_step(stored, "evidence", "saved")
        store._conn.commit()
        assert _step_rows(path, stored.seq, "evidence") == ["saved"]
    finally:
        store.close()


def test_failed_lands_only_without_a_row(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        stored = store.record_run(_rec("run1"))
        store._runs.mark_step(stored, "recommendations")
        store._runs.mark_step(stored, "recommendations")
        assert _step_rows(path, stored.seq, "recommendations") == ["failed"]
        # The caller owns the append transaction: it begins and commits.
        store._conn.execute("BEGIN IMMEDIATE")
        store._repo.append_step(stored, "evidence", "saved")
        store._conn.commit()
        store._runs.mark_step(stored, "evidence")
        assert _step_rows(path, stored.seq, "evidence") == ["saved"]
    finally:
        store.close()


def test_owned_noop_step_rolls_back_under_shared_reader(tmp_path: Path, monkeypatch):
    """An owned no-op step append rolls back instead of committing: no busy wait.

    A COMMIT with nothing written still waits for readers to release
    SHARED, so the owned entry point must roll back when nothing changed.
    """
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        stored = store.record_run(_rec("run1"))
        store._repo.append_step_standalone(stored, "evidence", "saved")
        reader = sqlite3.connect(path)
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM scan_runs LIMIT 1")
            seen: list[str] = []
            store._conn.set_trace_callback(seen.append)
            try:
                started = time.monotonic()
                store._repo.append_step_standalone(stored, "evidence", "saved")
                elapsed = time.monotonic() - started
            finally:
                store._conn.set_trace_callback(None)
            assert elapsed < 1.5, f"owned no-op took {elapsed:.2f}s"
            kinds = [
                s.upper().split()[0]
                for s in seen
                if s.upper().startswith(("BEGIN", "COMMIT", "ROLLBACK"))
            ]
            assert "ROLLBACK" in kinds
            assert "COMMIT" not in kinds
        finally:
            reader.execute("ROLLBACK")
            reader.close()
    finally:
        store.close()


def test_failed_owned_step_rolls_back(tmp_path: Path, monkeypatch):
    """A failed owned step append rolls back: no dangling transaction.

    Without the rollback the connection stays inside the transaction
    holding its lock, so the next owned append fails to begin one.
    """
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        stored = store.record_run(_rec("run1"))

        def _fail(*args, **kwargs):
            raise RuntimeError("injected failure")

        monkeypatch.setattr(store._repo, "append_step", _fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            store._repo.append_step_standalone(stored, "evidence", "saved")
        assert store._conn.in_transaction is False
        monkeypatch.undo()
        store._repo.append_step_standalone(stored, "evidence", "saved")
        assert _step_rows(path, stored.seq, "evidence") == ["saved"]
    finally:
        store.close()


def test_version_equals_event_count(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        rec = store.propose("duckdb", "t", "c", schema_fingerprint="fp1", run_id="run1")
        assert _version(path, rec.id) == 1 == _event_count(path, rec.id)
        rec = store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        assert _version(path, rec.id) == 2 == _event_count(path, rec.id)
        from helpers import insert_lapsed_rejection

        insert_lapsed_rejection(store, "duckdb", "t", "c", "2020-01-01", actor="u", reason="wait")
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert _version(path, rec.id) == 3 == _event_count(path, rec.id)
        rec = store.note_reject_expired("duckdb", "t", "c")
        assert rec is not None
        assert _version(path, rec.id) == 4 == _event_count(path, rec.id)

        # Carry: a live rejection rides into the new generation.
        carried = store.propose("duckdb", "t", "d", schema_fingerprint="fp1", run_id="run1")
        store.decide(
            "duckdb", "t", "d", actor="u", action="reject", reason="wait", expires_at="2099-01-01"
        )
        fp2 = schema_fingerprint_for_table({"d": "BIGINT"})
        observed = store.record_observation(
            "duckdb", "t", {"d": "BIGINT"}, schema_fingerprint=fp2, run_id="run2"
        )
        new_row = next(r for r in observed if r.column == "d")
        assert new_row.generation == carried.generation + 1
        assert _version(path, new_row.id) == 2 == _event_count(path, new_row.id)

        # Emit: one EMIT event, and a second emit for the same run adds none.
        emitted = store.propose("duckdb", "t", "e", schema_fingerprint="fp1", run_id="run1")
        store.decide("duckdb", "t", "e", actor="u", action="approve", reason="ok")
        assert (
            store.record_emit_once("duckdb", "t", "e", actor="u", reason="emit", run_id="run1")
            is not None
        )
        assert _version(path, emitted.id) == 3 == _event_count(path, emitted.id)
        assert (
            store.record_emit_once("duckdb", "t", "e", actor="u", reason="emit", run_id="run1")
            is None
        )
        assert _version(path, emitted.id) == 3 == _event_count(path, emitted.id)
    finally:
        store.close()


def test_request_id_index(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
            " reason, prev_state, new_state, expires_at, force, request_id, request_hash, origin)"
            " VALUES ('x', 'u', 'now', 'approve', 'ok', 'proposed', 'approved', NULL, 0,"
            " 'req-1', 'hash-1', 'human')"
        )
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
                " reason, prev_state, new_state, expires_at, force, request_id, request_hash, origin)"
                " VALUES ('y', 'u', 'now', 'approve', 'ok', 'proposed', 'approved', NULL, 0,"
                " 'req-1', 'hash-2', 'human')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
                " reason, prev_state, new_state, expires_at, force, request_id, request_hash, origin)"
                " VALUES ('y', 'u', 'now', 'approve', 'ok', 'proposed', 'approved', NULL, 0,"
                " 'req-2', NULL, 'human')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
                " reason, prev_state, new_state, expires_at, force, request_id, request_hash, origin)"
                " VALUES ('y', 'u', 'now', 'approve', 'ok', 'proposed', 'approved', NULL, 0,"
                " NULL, 'hash-3', 'human')"
            )
        conn.execute(
            "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
            " reason, prev_state, new_state, expires_at, force, request_id, request_hash, origin)"
            " VALUES ('y', 'u', 'now', 'approve', 'ok', 'proposed', 'approved', NULL, 0, NULL, NULL, 'human')"
        )
        conn.execute(
            "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
            " reason, prev_state, new_state, expires_at, force, request_id, request_hash, origin)"
            " VALUES ('z', 'u', 'now', 'approve', 'ok', 'proposed', 'approved', NULL, 0, NULL, NULL, 'human')"
        )
        conn.commit()
    finally:
        conn.close()

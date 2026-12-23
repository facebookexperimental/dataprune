# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""record_observation commits once per table, not per column or per batch.

A failed observation rolls back the whole table; nothing lands.
Per-column semantics (verdict refresh, approval revocation, event order)
are unchanged.
"""

from __future__ import annotations

import sqlite3

import pytest
from store_harness import SqliteStore

from dataprune.core.recommendations import DecisionAction, RecommendationState


def _store(tmp_path):
    return SqliteStore(tmp_path / "rec.db")


def test_record_observation_writes_past_500_columns(tmp_path):
    store = _store(tmp_path)
    try:
        cols = {f"col_{i:04d}": "INT" for i in range(1200)}
        recs = store.record_observation(
            "duckdb",
            "t",
            cols,
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={c: "prune" for c in cols},
        )
        assert len(recs) == 1200
        assert store.get("duckdb", "t", "col_1199") is not None
        # Second scan flips one verdict to KEEP while the column is
        # approved: the approval is revoked, exactly as per-column.
        store.decide("duckdb", "t", "col_0600", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            cols,
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={**{c: "prune" for c in cols}, "col_0600": "keep"},
        )
        rec = store.get("duckdb", "t", "col_0600")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
        assert rec.last_seen_run_id == "run2"
        assert any(
            e.action == DecisionAction.PROPOSE and "keep" in (e.reason or "") for e in rec.events
        )
        # Event seqs stay unique and gapless: no column's propose
        # reuses or skips a seq.
        seqs = [
            e.seq
            for r in store.list(adapter="duckdb", table="t")
            for e in r.events
            if e.seq is not None
        ]
        assert sorted(seqs) == list(range(1, len(seqs) + 1))
    finally:
        store.close()


def test_propose_statement_budget_per_column(tmp_path):
    """One column costs at most 8, 9, 13 statements (first, rescan, new generation)."""
    store = _store(tmp_path)
    try:

        def _count(fn) -> int:
            seen: list[str] = []
            store._conn.set_trace_callback(seen.append)
            try:
                fn()
            finally:
                store._conn.set_trace_callback(None)
            return len(seen)

        first = _count(
            lambda: store.record_observation(
                "duckdb", "t", {"c": "INT"}, schema_fingerprint="fp1", run_id="run1"
            )
        )
        rescan = _count(
            lambda: store.record_observation(
                "duckdb", "t", {"c": "INT"}, schema_fingerprint="fp1", run_id="run2"
            )
        )
        new_generation = _count(
            lambda: store.record_observation(
                "duckdb", "t", {"c": "BIGINT"}, schema_fingerprint="fp2", run_id="run3"
            )
        )
        assert first <= 8
        assert rescan <= 9
        assert new_generation <= 13
    finally:
        store.close()


def test_returned_recommendation_equals_reread(tmp_path):
    """Returned recommendations carry the stored, canonical form.

    Blockers keep the caller's order, duplicates and whitespace
    unless normalized; the stored row is sorted, de-duplicated and
    stripped. Full equality also pins the PROPOSE event on a first
    insert: returning without it would differ from the re-read.
    """
    store = _store(tmp_path)
    try:
        [rec] = store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp1",
            run_id="run1",
            verdicts={"c": "keep"},
            verdict_blockers={"c": ["z-guard", " a-guard ", "z-guard", ""]},
        )
        reread = store.get("duckdb", "t", "c")
        assert rec == reread
        assert rec.scan_verdict_blockers == ["a-guard", "z-guard"]
        # Refresh (touch) with different messy blockers.
        [rec2] = store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp1",
            run_id="run2",
            verdicts={"c": "keep"},
            verdict_blockers={"c": ["m-guard", " b-guard", "m-guard"]},
        )
        assert rec2 == store.get("duckdb", "t", "c")
        assert rec2.scan_verdict_blockers == ["b-guard", "m-guard"]
        # Scheduled refresh: same normalization on its return path.
        [rec3] = store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp1",
            run_id="run3",
            verdicts={"c": "already_scheduled"},
            verdict_blockers={"c": ["s-guard", " s-guard ", "a-guard"]},
            scheduled_sources={"c": "cleanup-list"},
        )
        assert rec3 == store.get("duckdb", "t", "c")
        assert rec3.scan_verdict_blockers == ["a-guard", "s-guard"]
        assert rec3.scan_scheduled_source == "cleanup-list"
    finally:
        store.close()


def test_failed_observation_rolls_back_whole_table(tmp_path, monkeypatch):
    """A failure mid-observation writes none of the table's proposals."""
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    store = _store(tmp_path)
    try:
        cols = {f"col_{i:04d}": "INT" for i in range(600)}
        real_insert = SqliteDecisionTx.insert_recommendation

        def _fail_midway(self, row):
            if row.column == "col_0500":
                raise RuntimeError("injected observation failure")
            return real_insert(self, row)

        monkeypatch.setattr(SqliteDecisionTx, "insert_recommendation", _fail_midway)
        with pytest.raises(RuntimeError, match="injected observation failure"):
            store.record_observation(
                "duckdb",
                "t",
                cols,
                schema_fingerprint="fp",
                run_id="run1",
            )
        # One transaction per table: earlier columns rolled back too.
        assert store.get("duckdb", "t", "col_0499") is None
        assert store.get("duckdb", "t", "col_0500") is None
        assert store.get("duckdb", "t", "col_0599") is None
    finally:
        store.close()


class _FailCommitConnection:
    """Connection wrapper whose Nth commit fails with a busy error."""

    def __init__(self, conn: sqlite3.Connection, fail_on: int) -> None:
        self._conn = conn
        self._fail_on = fail_on
        self._commits = 0

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def commit(self) -> None:
        self._commits += 1
        if self._commits == self._fail_on:
            raise sqlite3.OperationalError("database is locked")
        self._conn.commit()


def test_failed_absence_commit_rolls_back(tmp_path):
    """A failed COMMIT rolls back: no dangling transaction, no resurrection.

    Removing the rollback leaves the connection in a transaction
    holding PENDING (other connections cannot read) and lets the next
    commit on that connection land the absence row this call reported
    as failed.
    """
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run0")
        store.propose("duckdb", "t", "b", schema_fingerprint="fp", run_id="run0")
        # The single commit in record_observation.
        store._conn = _FailCommitConnection(store._conn, fail_on=1)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.record_observation(
                "duckdb", "t", {"a": "INT"}, schema_fingerprint="fp", run_id="run1"
            )
        assert store._conn.in_transaction is False
        # Another connection can read: no dangling PENDING lock.
        other = sqlite3.connect(str(path), timeout=1)
        try:
            assert other.execute("SELECT COUNT(*) FROM column_presence").fetchone()[0] == 0
        finally:
            other.close()
        # A later write on the same connection must not land the failed absence row.
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run2")
        other = sqlite3.connect(str(path), timeout=1)
        try:
            assert other.execute("SELECT COUNT(*) FROM column_presence").fetchone()[0] == 0
            assert (
                other.execute(
                    "SELECT COUNT(*) FROM recommendations WHERE column_name = 'c'"
                ).fetchone()[0]
                == 1
            )
        finally:
            other.close()
    finally:
        store.close()


def test_failed_batch_commit_rolls_back(tmp_path):
    """A COMMIT that times out rolls the observation back, not dangle it.

    Without the rollback, the connection keeps its PENDING lock (no
    other connection can even read the store) and the next write on
    that connection silently commits the observation the scan
    reported as failed.
    """
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        # record_observation commits once per table: fail that commit.
        store._conn = _FailCommitConnection(store._conn, fail_on=1)
        cols = {f"col_{i:04d}": "INT" for i in range(600)}
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.record_observation(
                "duckdb",
                "t",
                cols,
                schema_fingerprint="fp",
                run_id="run1",
            )
        assert store._conn.in_transaction is False
        # Another connection can read: no dangling PENDING lock.
        other = sqlite3.connect(path)
        try:
            assert other.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0] == 0
        finally:
            other.close()
        # A later write on the same connection must not resurrect the observation.
        store.record_observation(
            "duckdb",
            "t",
            {"col_new": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
        )
        other = sqlite3.connect(path)
        try:
            assert other.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0] == 1
        finally:
            other.close()
    finally:
        store.close()

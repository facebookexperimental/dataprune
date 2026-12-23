# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Foreign keys are enforced and CHECKs backstop every writer."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pytest
from helpers import make_run_record
from store_harness import SqliteStore

from dataprune.core.recommendations import (
    DecisionAction,
    DecisionOrigin,
    RecommendationState,
)
from dataprune.storage.contracts import NewDecisionEvent

ADAPTER = "duckdb"
TABLE = "t1"
NOW = "2026-12-14T00:00:00+00:00"


def test_foreign_keys_on_for_both_open_kinds(tmp_path: Path) -> None:
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        assert store._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        store.close()
    store = SqliteStore(path, read_only=True)
    try:
        assert store._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        store.close()


def test_orphan_event_refused_at_commit_store_unchanged(
    tmp_path: Path,
) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        conn = store._conn
        before = conn.execute("SELECT COUNT(*) FROM decision_events").fetchone()
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO decision_events"
            " (recommendation_id, actor, recorded_at, action, reason,"
            " prev_state, new_state, expires_at, force, origin)"
            " VALUES ('missing-id', 'u', ?, 'reject', 'wide',"
            " 'proposed', 'rejected', NULL, 0, 'human')",
            (NOW,),
        )
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.commit()
        conn.rollback()
        after = conn.execute("SELECT COUNT(*) FROM decision_events").fetchone()
        assert after == before
    finally:
        store.close()


def test_orphan_run_step_refused_at_commit(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        conn = store._conn
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO run_steps (run_seq, step, status, recorded_at, error)"
            " VALUES (999999, 'evidence', 'saved', ?, NULL)",
            (NOW,),
        )
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.commit()
        conn.rollback()
    finally:
        store.close()


def _insert_event(
    conn: sqlite3.Connection,
    rec_id: str,
    *,
    origin: str = "human",
    action: str = "reject",
    new_state: str = "rejected",
    actor: str = "u",
) -> None:
    conn.execute(
        "INSERT INTO decision_events"
        " (recommendation_id, actor, recorded_at, action, reason,"
        " prev_state, new_state, expires_at, force, origin)"
        " VALUES (?, ?, ?, ?, 'wide', 'proposed', ?, NULL, 0, ?)",
        (rec_id, actor, NOW, action, new_state, origin),
    )


def _seeded_rec_id(store: SqliteStore) -> str:
    return store.propose(ADAPTER, TABLE, "a", schema_fingerprint="fp", run_id="run1").id


@pytest.mark.parametrize(
    "kwargs",
    [
        {"origin": "bogus"},
        {"action": "bogus"},
        {"new_state": "bogus"},
        {"actor": ""},
    ],
    ids=["origin", "action", "new_state", "actor"],
)
def test_event_check_violations_refused(tmp_path: Path, kwargs) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        rec_id = _seeded_rec_id(store)
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            _insert_event(store._conn, rec_id, **kwargs)
    finally:
        store.close()


def test_blank_run_id_refused(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / "rec.db")
    try:
        conn = store._conn
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            conn.execute(
                "INSERT INTO scan_runs"
                " (run_id, adapter, table_name, attempt, recorded_at,"
                " record_version, outcome, record_gzip)"
                " VALUES ('', 'duckdb', 't1', 1, ?, 3, 'ok', zeroblob(8))",
                (NOW,),
            )
        conn.rollback()
    finally:
        store.close()


def _insert_blob_row(store: SqliteStore, blob_dict: dict) -> None:
    blob = gzip.compress(json.dumps(blob_dict).encode("utf-8"))
    store._conn.execute(
        "INSERT INTO scan_runs (run_id, adapter, table_name, attempt, recorded_at,"
        " record_version, outcome, record_gzip)"
        " VALUES (?, ?, ?, 1, ?, ?, 'ok', ?)",
        (
            blob_dict["run_id"],
            blob_dict["adapter"],
            blob_dict["table"],
            blob_dict["recorded_at"],
            blob_dict["record_version"],
            blob,
        ),
    )
    store._conn.commit()


def test_stored_v2_blob_refused_on_read(tmp_path: Path) -> None:
    from dataprune.core.runs import StoredRunError

    store = SqliteStore(tmp_path / "rec.db")
    try:
        blob_dict = make_run_record().to_dict()
        blob_dict["record_version"] = 2
        blob_dict["notify_error"] = "RuntimeError: webhook down"
        blob_dict["notify_undelivered"] = ["a"]
        _insert_blob_row(store, blob_dict)
        with pytest.raises(StoredRunError, match="export-only"):
            store.latest_run("duckdb", "t")
    finally:
        store.close()


def test_stored_blob_with_export_only_keys_refused_on_read(
    tmp_path: Path,
) -> None:
    from dataprune.core.runs import StoredRunError

    store = SqliteStore(tmp_path / "rec.db")
    try:
        blob_dict = make_run_record().to_dict()
        blob_dict["notify_error"] = "RuntimeError: webhook down"
        _insert_blob_row(store, blob_dict)
        with pytest.raises(StoredRunError, match="export-only"):
            store.latest_run("duckdb", "t")
    finally:
        store.close()


def test_integrity_violation_maps_to_store_integrity_error(
    tmp_path: Path,
) -> None:
    from dataprune.storage.contracts import StoreIntegrityError

    store = SqliteStore(tmp_path / "rec.db")
    try:
        rec_id = _seeded_rec_id(store)
        with (
            pytest.raises(StoreIntegrityError),
            store._repo.transaction(write=True) as tx,
        ):
            tx.append_event(
                rec_id,
                NewDecisionEvent(
                    actor="",
                    recorded_at=NOW,
                    action=DecisionAction.REJECT,
                    reason="wide",
                    prev_state=RecommendationState.PROPOSED,
                    new_state=RecommendationState.REJECTED,
                    expires_at=None,
                    origin=DecisionOrigin.HUMAN,
                ),
            )
    finally:
        store.close()

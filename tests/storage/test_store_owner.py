# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The v6 owner column: v5 upgrades on first write, checks, and propagation.

A v5 store upgrades on its first write (the owner column lands
last with its CHECK, and the stamp moves to 6, in the same
transaction); a writable open alone writes nothing, and a
read-only open of v5 reads the owner as unset without migrating
or refusing. The owner stores only on a keep, only when it
differs from the actor, and every event copy carries it.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from outcomes import assert_ok
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionOrigin,
    RecommendationState,
    live_keep_alive_hold,
)
from dataprune.storage.contracts import (
    NewDecisionEvent,
    NewRecommendation,
    StoreIntegrityError,
)
from dataprune.storage.sqlite_backend import (
    CURRENT_SCHEMA_VERSION,
    NotAStoreError,
    SqliteBackend,
)

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "stores" / "v5_store.sql"
NOW = "2026-01-01T00:00:00+00:00"


def _v5_file(tmp_path: Path, name: str = "v5.db") -> Path:
    path = tmp_path / name
    conn = sqlite3.connect(path)
    try:
        conn.executescript(FIXTURE.read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
    return path


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _event_columns(path: Path) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return [tuple(row) for row in conn.execute("PRAGMA table_info(decision_events)")]
    finally:
        conn.close()


def _table_names(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    finally:
        conn.close()


def test_v5_upgrades_on_first_write_not_on_open(tmp_path: Path) -> None:
    """A writable open writes nothing; the first write migrates and records together."""
    path = _v5_file(tmp_path)
    before = path.read_bytes()
    store = SqliteStore(path)
    try:
        rec = store.get("duckdb", "t", "b")
        assert rec is not None
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
        assert rec.events[-1].owner is None
        assert live_keep_alive_hold(rec) is not None
    finally:
        store.close()
    assert path.read_bytes() == before
    assert _user_version(path) == 5
    store = SqliteStore(path)
    try:
        store.decide(
            "duckdb",
            "t",
            "c",
            actor="alice",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold over reject",
        )
    finally:
        store.close()
    assert _user_version(path) == 6 == CURRENT_SCHEMA_VERSION
    with SqliteStore(path, read_only=True) as db:
        kept = db.get("duckdb", "t", "c")
        assert kept is not None
        assert kept.events[-1].action == DecisionAction.KEEP_ALIVE
    fresh = tmp_path / "fresh.db"
    SqliteStore(fresh).close()
    assert _event_columns(path) == _event_columns(fresh)
    assert _event_columns(path)[-1][1] == "owner"


def test_v5_read_only_open_reads_owner_unset(tmp_path: Path) -> None:
    """A read-only open of v5 neither migrates nor refuses; the owner reads unset."""
    path = _v5_file(tmp_path)
    before = path.read_bytes()
    store = SqliteStore(path, read_only=True)
    try:
        rec = store.get("duckdb", "t", "a")
        assert rec is not None
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
        assert rec.events[-1].owner is None
    finally:
        store.close()
    assert path.read_bytes() == before
    assert _user_version(path) == 5


def test_v5_missing_table_is_damaged_not_migrated(tmp_path: Path) -> None:
    """A v5 store missing a required table is damaged and refused, never migrated."""
    path = _v5_file(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE scan_runs")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    with pytest.raises(NotAStoreError, match="table scan_runs"):
        SqliteStore(path)
    with pytest.raises(NotAStoreError, match="table scan_runs"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before
    assert _user_version(path) == 5


def test_v7_store_is_refused_as_newer(tmp_path: Path) -> None:
    """A version past v6 refuses with the upgrade line, without modification."""
    path = _v5_file(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA user_version = 7")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="schema v7"):
        SqliteStore(path)
    with pytest.raises(sqlite3.DatabaseError, match="schema v7"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before


def _seeded_backend(tmp_path: Path) -> tuple[SqliteBackend, str]:
    """A fresh store with one proposed recommendation; returns backend and rec id."""
    backend = SqliteBackend(tmp_path / "owned.db")
    with backend.transaction(write=True) as tx:
        rec = tx.insert_recommendation(
            NewRecommendation(
                adapter="duckdb",
                table="t",
                column="c",
                schema_fingerprint="fp",
                generation=0,
                run_id="run1",
                candidate_commit=None,
                created_at=NOW,
                last_seen_run_id="run1",
                scan_verdict=None,
                scan_verdict_blockers=None,
                scan_scheduled_source=None,
            )
        )
        tx.append_event(
            rec.id,
            NewDecisionEvent(
                actor="system",
                recorded_at=NOW,
                action=DecisionAction.PROPOSE,
                reason="proposed by scan run run1",
                prev_state=None,
                new_state=RecommendationState.PROPOSED,
                expires_at=None,
                origin=DecisionOrigin.SCAN,
            ),
        )
        return backend, rec.id


def _keep(
    actor: str = "alice",
    owner: str | None = "bob",
    action: DecisionAction = DecisionAction.KEEP_ALIVE,
) -> NewDecisionEvent:
    return NewDecisionEvent(
        actor=actor,
        recorded_at=NOW,
        action=action,
        reason="held",
        prev_state=RecommendationState.PROPOSED,
        new_state=RecommendationState.REJECTED,
        expires_at=None,
        origin=DecisionOrigin.HUMAN,
        owner=owner,
    )


def test_owner_stores_on_keep_and_reads_back(tmp_path: Path) -> None:
    """A keep with an owner stores it; reads give it back."""
    backend, rec_id = _seeded_backend(tmp_path)
    try:
        with backend.transaction(write=True) as tx:
            stored = tx.append_event(rec_id, _keep())
            assert stored.owner == "bob"
        with backend.transaction(write=False) as tx:
            rec = tx.latest_recommendation("duckdb", "t", "c")
            assert rec is not None
            assert rec.events[-1].owner == "bob"
    finally:
        backend.close()


def test_owner_equal_to_actor_stores_null(tmp_path: Path) -> None:
    """An owner equal to the actor normalizes to NULL."""
    backend, rec_id = _seeded_backend(tmp_path)
    try:
        with backend.transaction(write=True) as tx:
            stored = tx.append_event(rec_id, _keep(actor="alice", owner="alice"))
            assert stored.owner is None
        with backend.transaction(write=False) as tx:
            rec = tx.latest_recommendation("duckdb", "t", "c")
            assert rec is not None
            assert rec.events[-1].owner is None
    finally:
        backend.close()


def test_owner_on_non_keep_event_refuses(tmp_path: Path) -> None:
    """An owner on any other action breaks the CHECK and changes nothing."""
    backend, rec_id = _seeded_backend(tmp_path)
    try:
        with (
            pytest.raises(StoreIntegrityError, match="CHECK constraint failed"),
            backend.transaction(write=True) as tx,
        ):
            tx.append_event(rec_id, _keep(action=DecisionAction.REJECT, owner="bob"))
        with backend.transaction(write=False) as tx:
            rec = tx.latest_recommendation("duckdb", "t", "c")
            assert rec is not None
            assert rec.state == RecommendationState.PROPOSED
    finally:
        backend.close()


def test_empty_owner_refuses(tmp_path: Path) -> None:
    """An empty owner breaks the CHECK and changes nothing."""
    backend, rec_id = _seeded_backend(tmp_path)
    try:
        with (
            pytest.raises(StoreIntegrityError, match="CHECK constraint failed"),
            backend.transaction(write=True) as tx,
        ):
            tx.append_event(rec_id, _keep(owner=""))
        with backend.transaction(write=False) as tx:
            rec = tx.latest_recommendation("duckdb", "t", "c")
            assert rec is not None
            assert rec.state == RecommendationState.PROPOSED
    finally:
        backend.close()


def test_migrated_store_enforces_owner_check(tmp_path: Path) -> None:
    """A migrated store refuses a non-keep owner, like a fresh one."""
    path = _v5_file(tmp_path)
    store = SqliteStore(path)
    try:
        store.decide(
            "duckdb",
            "t",
            "c",
            actor="alice",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold over reject",
        )
    finally:
        store.close()
    assert _user_version(path) == 6
    backend = SqliteBackend(path)
    try:
        with (
            pytest.raises(StoreIntegrityError, match="CHECK constraint failed"),
            backend.transaction(write=True) as tx,
        ):
            rec = tx.latest_recommendation("duckdb", "t", "c")
            assert rec is not None
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="bob",
                    recorded_at=NOW,
                    action=DecisionAction.REJECT,
                    reason="again",
                    prev_state=RecommendationState.REJECTED,
                    new_state=RecommendationState.REJECTED,
                    expires_at=None,
                    origin=DecisionOrigin.HUMAN,
                    owner="mallory",
                ),
            )
    finally:
        backend.close()


def test_owner_survives_schema_change_carry(tmp_path: Path) -> None:
    """A live keep's owner carries into the new generation."""
    backend, rec_id = _seeded_backend(tmp_path)
    try:
        with backend.transaction(write=True) as tx:
            tx.append_event(rec_id, _keep())
    finally:
        backend.close()
    store = SqliteStore(tmp_path / "owned.db")
    try:
        carried = store.record_observation(
            "duckdb", "t", {"c": "INT"}, schema_fingerprint="fp2", run_id="run2"
        )[0]
        assert carried.generation == 1
        assert carried.events[-1].action == DecisionAction.KEEP_ALIVE
        assert carried.events[-1].owner == "bob"
    finally:
        store.close()


def _rename_project(tmp_path: Path, target: str) -> tuple[Path, Path]:
    """A dbt project whose manifest knows only the target, plus store and tag paths."""
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    (proj / "target" / "manifest.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {
                    target: {
                        "unique_id": target,
                        "name": "new",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    return proj, tmp_path / "s.db"


def test_owner_survives_rekey_merge(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A merged hold carries its owner onto the target row."""
    old, new = "model.demo.old", "model.demo.new"
    proj, store = _rename_project(tmp_path, new)
    monkeypatch.chdir(proj)
    backend = SqliteBackend(store)
    try:
        with backend.transaction(write=True) as tx:
            for table in (old, new):
                rec = tx.insert_recommendation(
                    NewRecommendation(
                        adapter="dbt",
                        table=table,
                        column="cold",
                        schema_fingerprint="fp",
                        generation=0,
                        run_id="run1",
                        candidate_commit=None,
                        created_at=NOW,
                        last_seen_run_id="run1",
                        scan_verdict=None,
                        scan_verdict_blockers=None,
                        scan_scheduled_source=None,
                    )
                )
                tx.append_event(
                    rec.id,
                    NewDecisionEvent(
                        actor="system",
                        recorded_at=NOW,
                        action=DecisionAction.PROPOSE,
                        reason="proposed by scan run run1",
                        prev_state=None,
                        new_state=RecommendationState.PROPOSED,
                        expires_at=None,
                        origin=DecisionOrigin.SCAN,
                    ),
                )
                if table == old:
                    tx.append_event(rec.id, _keep())
    finally:
        backend.close()
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--from",
            old,
            "--to",
            new,
            "--store",
            str(store),
        ],
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", new, "cold")
        assert rec is not None
        carried = [e for e in rec.events if e.origin == DecisionOrigin.REKEY]
        assert len(carried) == 1
        assert carried[0].action == DecisionAction.KEEP_ALIVE
        assert carried[0].owner == "bob"


_RACE_READY = None
_RACE_GO = None


def _init_open_race(ready, go) -> None:
    """Share the start gate with pool workers via the pool initializer."""
    global _RACE_READY, _RACE_GO
    _RACE_READY = ready
    _RACE_GO = go


def _write_store_worker(args: tuple[str, str]) -> str:
    """Write one proposal the instant all racers are ready; report the write."""
    import os

    from store_harness import SqliteStore

    path_str, column = args
    assert _RACE_READY is not None and _RACE_GO is not None
    _RACE_READY.put(os.getpid())
    assert _RACE_GO.wait(timeout=60)
    store = SqliteStore(path_str)
    try:
        store.propose(
            "duckdb", "t", column, schema_fingerprint="fp", run_id="runrace", verdict="prune"
        )
        return "wrote"
    finally:
        store.close()


def test_concurrent_writes_on_v5_both_succeed_with_one_migration(tmp_path: Path) -> None:
    """Two racing writers on one v5 store both succeed; the column lands once."""
    import multiprocessing
    import struct

    ctx = multiprocessing.get_context("spawn")
    for trial in range(5):
        path = _v5_file(tmp_path, f"race-{trial}.db")
        before = struct.unpack(">I", path.read_bytes()[24:28])[0]
        ready = ctx.Queue()
        go = ctx.Event()
        with ctx.Pool(2, initializer=_init_open_race, initargs=(ready, go)) as pool:
            pending = pool.map_async(
                _write_store_worker, [(str(path), "race0"), (str(path), "race1")]
            )
            for _ in range(2):
                assert ready.get(timeout=60)
            go.set()
            seen = pending.get(timeout=120)
        assert seen == ["wrote"] * 2, seen
        assert _user_version(path) == 6
        columns = _event_columns(path)
        assert [name for _, name, *_ in columns].count("owner") == 1
        assert columns[-1][1] == "owner"
        # Exactly two write transactions in total: one migrated, both wrote.
        assert struct.unpack(">I", path.read_bytes()[24:28])[0] == before + 2
        with SqliteStore(path, read_only=True) as db:
            for column in ("race0", "race1"):
                rec = db.get("duckdb", "t", column)
                assert rec is not None
                assert rec.state == RecommendationState.PROPOSED


def test_each_write_api_migrates_v5_first(tmp_path: Path) -> None:
    """One write through each write API on v5 migrates and succeeds in one transaction."""
    from helpers import make_run_record

    from dataprune.core.runs import (
        RUN_STEP_PENDING,
        RUN_STEP_SAVED,
        RUN_STEP_SKIPPED,
        StoredRun,
    )

    # Decisions.
    path = _v5_file(tmp_path, "w-decide.db")
    store = SqliteStore(path)
    try:
        store.decide(
            "duckdb", "t", "c", actor="alice", action=DecisionAction.KEEP_ALIVE, reason="held"
        )
    finally:
        store.close()
    assert _user_version(path) == 6
    with SqliteStore(path, read_only=True) as db:
        rec = db.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE

    # Runs.
    path = _v5_file(tmp_path, "w-run.db")
    backend = SqliteBackend(path)
    try:
        stored = backend.append_run(make_run_record())
    finally:
        backend.close()
    assert _user_version(path) == 6
    backend = SqliteBackend(path, read_only=True)
    try:
        assert backend.latest_run(stored.record.adapter, stored.record.table) is not None
    finally:
        backend.close()

    # Evidence and steps, on run rows placed by raw SQL so each call is the first write.
    for name, call in (
        ("w-evidence.db", "evidence"),
        ("w-step.db", "step"),
    ):
        path = _v5_file(tmp_path, name)
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                "INSERT INTO scan_runs (run_id, adapter, table_name, attempt, recorded_at,"
                " record_version, outcome, record_gzip)"
                " VALUES ('runraw', 'duckdb', 't', 1, '2026-01-01T00:00:00+00:00', 1,"
                " 'ok', zeroblob(8))"
            )
            seq = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.commit()
        finally:
            conn.close()
        assert _user_version(path) == 5
        run = StoredRun(
            seq=int(seq),
            record=make_run_record(),
            attempt=1,
            evidence_status=RUN_STEP_PENDING,
            proposals_status=RUN_STEP_PENDING,
            notify_status=RUN_STEP_PENDING,
            notify_error=None,
            notify_owed=[],
        )
        backend = SqliteBackend(path)
        try:
            if call == "evidence":
                assert backend.append_evidence(run, None) == RUN_STEP_SKIPPED
            else:
                backend.append_step_standalone(run, "notify", RUN_STEP_SAVED)
        finally:
            backend.close()
        assert _user_version(path) == 6
        conn = sqlite3.connect(path)
        try:
            steps = conn.execute(
                "SELECT step, status FROM run_steps WHERE run_seq = ?", (int(seq),)
            ).fetchall()
        finally:
            conn.close()
        assert len(steps) == 1


def test_v6_store_missing_owner_is_damaged_on_both_paths(tmp_path: Path) -> None:
    """A v6 store without the owner column is damaged, read-only and writable alike."""
    from dataprune.storage.sqlite_schema import DamagedStoreError

    for read_only in (True, False):
        path = _v5_file(tmp_path, f"noowner-ro{read_only}.db")
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA user_version = 6")
        conn.commit()
        conn.close()
        before = path.read_bytes()
        with pytest.raises(DamagedStoreError, match="column decision_events.owner"):
            SqliteStore(path, read_only=read_only).close()
        assert path.read_bytes() == before
        assert _user_version(path) == 6


def test_v5_store_without_owner_is_not_damaged(tmp_path: Path) -> None:
    """A v5 store lacks the owner column by design: it opens for writing."""
    path = _v5_file(tmp_path)
    before = path.read_bytes()
    SqliteStore(path).close()
    assert path.read_bytes() == before
    assert _user_version(path) == 5


def test_probe_on_v5_without_store_meta(tmp_path: Path) -> None:
    """check_writable passes on a v5 store missing store_meta, changing nothing.

    The probe creates the exempt table inside its rolled-back
    transaction; the next real write migrates and creates it.
    """
    path = _v5_file(tmp_path)
    assert "store_meta" in _table_names(path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TABLE store_meta")
        conn.commit()
    finally:
        conn.close()
    before = path.read_bytes()
    backend = SqliteBackend(path)
    try:
        backend.check_writable()
    finally:
        backend.close()
    assert path.read_bytes() == before
    assert _user_version(path) == 5
    assert "store_meta" not in _table_names(path)
    store = SqliteStore(path)
    try:
        store.decide(
            "duckdb",
            "t",
            "c",
            actor="alice",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold over reject",
        )
    finally:
        store.close()
    assert _user_version(path) == 6
    assert "store_meta" in _table_names(path)


def test_failing_write_rolls_back_migration_with_body(tmp_path: Path) -> None:
    """A write that fails after migrating leaves v5 byte-identical at version 5."""
    path = _v5_file(tmp_path)
    before = path.read_bytes()
    backend = SqliteBackend(path)
    try:
        with (
            pytest.raises(StoreIntegrityError, match="CHECK constraint failed"),
            backend.transaction(write=True) as tx,
        ):
            rec = tx.latest_recommendation("duckdb", "t", "c")
            assert rec is not None
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="bob",
                    recorded_at=NOW,
                    action=DecisionAction.REJECT,
                    reason="again",
                    prev_state=RecommendationState.REJECTED,
                    new_state=RecommendationState.REJECTED,
                    expires_at=None,
                    origin=DecisionOrigin.HUMAN,
                    owner="mallory",
                ),
            )
    finally:
        backend.close()
    assert path.read_bytes() == before
    assert _user_version(path) == 5
    with SqliteStore(path, read_only=True) as db:
        rec = db.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.events[-1].owner is None


class _FailCommitConnection:
    """Connection wrapper whose Nth commit fails with a non-busy error."""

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


def test_noop_first_write_rolls_back_migration(tmp_path: Path) -> None:
    """A first write that changes nothing rolls the migration back, committing nothing."""
    path = _v5_file(tmp_path)
    before = path.read_bytes()
    backend = SqliteBackend(path)
    try:
        backend._conn = _FailCommitConnection(backend._conn, fail_on=1)
        with backend.transaction(write=True):
            pass
    finally:
        backend.close()
    assert path.read_bytes() == before
    assert _user_version(path) == 5


def test_read_after_rolled_back_migration_recomputes_columns(tmp_path: Path) -> None:
    """A read after a rolled-back migration recomputes columns instead of failing."""
    path = _v5_file(tmp_path)
    backend = SqliteBackend(path)
    try:
        with backend.transaction(write=False) as tx:
            rec = tx.latest_recommendation("duckdb", "t", "a")
            assert rec is not None
            assert rec.events[-1].owner is None
        with (
            pytest.raises(StoreIntegrityError, match="CHECK constraint failed"),
            backend.transaction(write=True) as tx,
        ):
            rec = tx.latest_recommendation("duckdb", "t", "c")
            assert rec is not None
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="bob",
                    recorded_at=NOW,
                    action=DecisionAction.KEEP_ALIVE,
                    reason="held",
                    prev_state=RecommendationState.REJECTED,
                    new_state=RecommendationState.REJECTED,
                    expires_at=None,
                    origin=DecisionOrigin.HUMAN,
                    owner="mallory",
                ),
            )
            warmed = tx.latest_recommendation("duckdb", "t", "c")
            assert warmed is not None
            assert warmed.events[-1].owner == "mallory"
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="bob",
                    recorded_at=NOW,
                    action=DecisionAction.REJECT,
                    reason="again",
                    prev_state=RecommendationState.REJECTED,
                    new_state=RecommendationState.REJECTED,
                    expires_at=None,
                    origin=DecisionOrigin.HUMAN,
                    owner="mallory",
                ),
            )
        with backend.transaction(write=False) as read_tx:
            rec = read_tx.latest_recommendation("duckdb", "t", "a")
            assert rec is not None
            assert rec.events[-1].owner is None
    finally:
        backend.close()
    assert _user_version(path) == 5

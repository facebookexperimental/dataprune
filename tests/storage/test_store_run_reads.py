# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Store schema: scan_runs, scan_evidence, and the run read protocol."""

from __future__ import annotations

import gzip
import json
import sqlite3
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.core.evidence import build_evidence_cards
from dataprune.core.guards.base import GuardResult
from dataprune.core.models import (
    ColumnMetadata,
    DataSourceFailure,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    PipelineResult,
    Verdict,
)
from dataprune.core.runs import (
    RUN_RECORD_VERSION,
    EvidencePayload,
    EvidenceUndecodableError,
    RunRecord,
    StoredRunError,
)
from dataprune.storage.sqlite_backend import (
    CURRENT_SCHEMA_VERSION,
    NotAStoreError,
    _encode_run_record,
)


def _rec(
    run_id: str,
    table: str = "t",
    adapter: str = "duckdb",
    *,
    recorded_at: str = "2025-01-01T00:00:00+00:00",
    **overrides: object,
) -> RunRecord:
    rec = RunRecord(
        run_id=run_id,
        recorded_at=recorded_at,
        table=table,
        adapter=adapter,
    )
    for key, value in overrides.items():
        setattr(rec, key, value)
    return rec


def _insert_run_row(
    path: Path,
    rec: RunRecord,
    *,
    attempt: int = 1,
    evidence_status: str = "pending",
    recommendations_status: str = "pending",
) -> int:
    """Insert one scan_runs row for a record; returns its seq.

    A non-pending status lands as a step row, as the store writes it.
    """
    blob = _encode_run_record(rec)
    outcome = "crashed" if rec.error is not None else "halted" if rec.halted else "ok"
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO scan_runs (run_id, adapter, table_name, attempt, recorded_at,"
            " record_version, dataprune_version, evidence_fingerprint, outcome,"
            " error, failed_stage, data_source_failure_count,"
            " total_columns, prunable_count, needs_review_count,"
            " record_gzip) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rec.run_id,
                rec.adapter.strip().lower(),
                rec.table,
                attempt,
                rec.recorded_at,
                rec.record_version,
                rec.dataprune_version,
                rec.evidence_fingerprint,
                outcome,
                rec.error,
                rec.failed_stage,
                len(rec.data_source_failures),
                rec.total_columns,
                len(rec.prunable),
                len(rec.needs_review),
                blob,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT MAX(seq) FROM scan_runs").fetchone()
        seq = int(row[0])
        for step, status in (
            ("evidence", evidence_status),
            ("recommendations", recommendations_status),
        ):
            if status != "pending":
                conn.execute(
                    "INSERT INTO run_steps (run_seq, step, status, recorded_at)"
                    " VALUES (?, ?, ?, ?)",
                    (seq, step, status, rec.recorded_at),
                )
        conn.commit()
        return seq
    finally:
        conn.close()


def _insert_evidence_row(
    path: Path,
    *,
    adapter: str,
    table: str,
    run_seq: int,
    payload: EvidencePayload,
) -> None:
    blob = gzip.compress(
        json.dumps(payload.to_dict(), sort_keys=True, default=str).encode("utf-8"),
        compresslevel=6,
        mtime=0,
    )
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO scan_evidence (adapter, table_name, run_seq,"
            " evidence_version, evidence_gzip) VALUES (?, ?, ?, ?, ?)",
            (adapter.strip().lower(), table, run_seq, 1, blob),
        )
        conn.commit()
    finally:
        conn.close()


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _tables(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()


def test_fresh_store_is_schema_v6_with_empty_reads(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        assert _user_version(path) == 6 == CURRENT_SCHEMA_VERSION
        assert {"scan_runs", "scan_evidence", "run_steps", "recommendations_refreshed"} <= _tables(
            path
        )
        assert store.latest_run("duckdb", "t") is None
        assert store.run_by_id("nope") is None
        assert store.runs_for_id("nope") == []
        assert store.list_runs() == []
    finally:
        store.close()


def test_dropped_scan_runs_refuses_without_writing(tmp_path: Path):
    """A store that lost its run tables is damaged and refused, never healed."""
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE scan_runs")
    conn.execute("DROP TABLE scan_evidence")
    conn.commit()
    conn.close()
    assert "scan_runs" not in _tables(path)

    before = path.read_bytes()
    with pytest.raises(NotAStoreError, match="table scan_runs"):
        SqliteStore(path)
    with pytest.raises(NotAStoreError, match="table scan_runs"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before


def test_newer_stamp_refused_for_writing_and_reading(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()
    with pytest.raises(sqlite3.DatabaseError, match=f"schema v{CURRENT_SCHEMA_VERSION + 1}"):
        SqliteStore(path)
    with pytest.raises(sqlite3.DatabaseError, match=f"schema v{CURRENT_SCHEMA_VERSION + 1}"):
        SqliteStore(path, read_only=True)


def test_foreign_db_with_scan_runs_is_not_healed(tmp_path: Path):
    path = tmp_path / "foreign.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE scan_runs (id INTEGER); CREATE TABLE other (x TEXT); PRAGMA user_version = 1;"
    )
    conn.commit()
    conn.close()
    before = path.read_bytes()
    with pytest.raises(NotAStoreError):
        SqliteStore(path)
    assert path.read_bytes() == before


def test_newest_run_is_by_seq_not_recorded_at(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    # Newer recorded_at recorded first, older recorded_at recorded second:
    # commit order (seq) wins.
    _insert_run_row(
        path,
        _rec("run-old-seq", recorded_at="2025-01-02T00:00:00+00:00"),
    )
    _insert_run_row(
        path,
        _rec("run-new-seq", recorded_at="2025-01-01T00:00:00+00:00"),
    )
    _insert_run_row(path, _rec("run-other-table", table="other"))
    store = SqliteStore(path, read_only=True)
    try:
        latest = store.latest_run("duckdb", "t")
        assert latest is not None
        assert latest.record.run_id == "run-new-seq"
        assert latest.seq == 2
        assert store.latest_run("duckdb", "other") is not None
        assert store.latest_run("duckdb", "missing") is None
        # Adapter lookups normalize; the payload keeps the original.
        assert store.latest_run(" DuckDB ", "t") is not None
        by_id = store.run_by_id("run-old-seq")
        assert by_id is not None and by_id.seq == 1
        assert store.run_by_id("run-old-seq", table="other") is None
        assert store.run_by_id("run-old-seq", adapter="snowflake") is None
        assert store.run_by_id("missing") is None
        runs = store.list_runs()
        assert [r.record.run_id for r in runs] == [
            "run-other-table",
            "run-new-seq",
            "run-old-seq",
        ]
        assert [r.record.run_id for r in store.list_runs(table="t")] == [
            "run-new-seq",
            "run-old-seq",
        ]
        assert [r.record.run_id for r in store.list_runs(table="t", limit=1)] == ["run-new-seq"]
        assert store.list_runs(adapter="snowflake") == []
        with pytest.raises(ValueError, match="limit"):
            store.list_runs(limit=-1)
    finally:
        store.close()


def test_evidence_bound_to_its_run(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    seq1 = _insert_run_row(path, _rec("run1"), evidence_status="saved")
    seq2 = _insert_run_row(path, _rec("run2"), evidence_status="saved")
    card = EvidenceCard(
        column=ColumnMetadata(
            name="col_a",
            table="t",
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
        ),
        verdict=Verdict.PRUNE,
        checks=[
            GuardCheckDetail(
                guard="usage",
                passed=True,
                reason="0 queries",
                metadata={"evaluated": True},
            )
        ],
    )
    _insert_evidence_row(
        path,
        adapter="duckdb",
        table="t",
        run_seq=seq1,
        payload=EvidencePayload(run_id="run1", table="t", adapter="duckdb", evidence_cards=[card]),
    )
    store = SqliteStore(path, read_only=True)
    try:
        run1 = store.run_by_id("run1", table="t")
        run2 = store.run_by_id("run2", table="t")
        assert run1 is not None and run2 is not None
        stored = store.evidence_for_run(run1)
        assert stored is not None
        assert stored.run_seq == seq1
        assert stored.payload.run_id == "run1"
        assert len(stored.payload.evidence_cards) == 1
        # The row is bound to run1: run2 gets None, never run1's cards.
        assert store.evidence_for_run(run2) is None
    finally:
        store.close()

    # A second run replaces the latest evidence; the row follows it.
    _insert_evidence_row(
        path,
        adapter="duckdb",
        table="t",
        run_seq=seq2,
        payload=EvidencePayload(run_id="run2", table="t", adapter="duckdb", evidence_cards=[]),
    )
    store = SqliteStore(path, read_only=True)
    try:
        run2 = store.run_by_id("run2", table="t")
        assert run2 is not None
        stored = store.evidence_for_run(run2)
        assert stored is not None
        assert stored.run_seq == seq2
        assert stored.payload.run_id == "run2"
    finally:
        store.close()

    # Evidence whose payload names another run than its run_seq is corruption.
    _insert_evidence_row(
        path,
        adapter="duckdb",
        table="t",
        run_seq=seq2,
        payload=EvidencePayload(run_id="run1", table="t", adapter="duckdb", evidence_cards=[]),
    )
    store = SqliteStore(path, read_only=True)
    try:
        run2 = store.run_by_id("run2", table="t")
        assert run2 is not None
        with pytest.raises(EvidenceUndecodableError, match="different run"):
            store.evidence_for_run(run2)
    finally:
        store.close()


def test_evidence_for_missing_seq_returns_none(tmp_path: Path):
    """An evidence row bound to a nonexistent seq is not any run's evidence."""
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    _insert_run_row(path, _rec("run1"), evidence_status="saved")
    _insert_evidence_row(
        path,
        adapter="duckdb",
        table="t",
        run_seq=999,
        payload=EvidencePayload(run_id="ghost", table="t", adapter="duckdb", evidence_cards=[]),
    )
    store = SqliteStore(path, read_only=True)
    try:
        run1 = store.run_by_id("run1", table="t")
        assert run1 is not None
        assert store.evidence_for_run(run1) is None
    finally:
        store.close()


def test_evidence_corrupt_blob_refused(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    seq = _insert_run_row(path, _rec("run1"))
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO scan_evidence (adapter, table_name, run_seq, evidence_version, evidence_gzip)"
        " VALUES ('duckdb', 't', ?, 1, ?)",
        (seq, b"not gzip"),
    )
    conn.commit()
    conn.close()
    store = SqliteStore(path, read_only=True)
    try:
        run1 = store.run_by_id("run1", table="t")
        assert run1 is not None
        with pytest.raises(EvidenceUndecodableError, match="corrupt"):
            store.evidence_for_run(run1)
    finally:
        store.close()


def test_record_and_evidence_size_bounds_at_4000_columns(tmp_path: Path):
    """A 4000-column record stays small gzipped; so does its evidence."""
    today = date.today()
    cols = [
        ColumnMetadata(
            name=f"col_{i:05d}",
            table="wide_table",
            query_count=0 if i % 3 else 5,
            created_date=(today - timedelta(days=200 + i % 300)).isoformat(),
            data_type="VARCHAR",
            column_kind="native",
        )
        for i in range(4000)
    ]
    guard_results = {
        guard: GuardResult(
            passed=cols,
            failed=[],
            reasons={c.name: f"{guard} passed for {c.name}" for c in cols},
            metadata={"enabled": True, "evaluated": True},
        )
        for guard in ("usage", "lineage")
    }
    cards = build_evidence_cards(
        prunable=cols[:1000],
        kept=cols[1000:],
        guard_results=guard_results,
        downstream_map={},
        owner_team_map={c.name: "team-alpha" for c in cols},
    )
    result = PipelineResult(
        table="wide_table",
        total_columns=4000,
        funnel=[FunnelStage(name="discovered", count=4000, columns=[])],
        evidence_cards=cards,
        prunable=[c.name for c in cols[:1000]],
        kept=[c.name for c in cols[1000:]],
        guard_metadata={
            guard: {
                "evaluated": True,
                "evaluated_per_column": {c.name: True for c in cols},
            }
            for guard in ("usage", "lineage")
        },
    )
    rec = RunRecord.from_result(result, run_id="run1", adapter="duckdb")
    record_blob = _encode_run_record(rec)
    assert len(record_blob) < 64_000
    # The record payload carries no cards: they live in the evidence
    # row, so the round trip drops the payload-only fields by design.
    assert RunRecord.from_dict(json.loads(gzip.decompress(record_blob).decode("utf-8"))) == replace(
        rec, evidence_cards=[], funnel_stages=[], kept=[]
    )

    payload = EvidencePayload(
        run_id="run1",
        table="wide_table",
        adapter="duckdb",
        evidence_cards=cards,
        funnel_stages=[FunnelStage(name="discovered", count=4000, columns=[])],
        kept=result.kept,
    )
    evidence_blob = gzip.compress(
        json.dumps(payload.to_dict(), sort_keys=True, default=str).encode("utf-8"),
        compresslevel=6,
        mtime=0,
    )
    assert len(evidence_blob) < 1_000_000


def test_from_result_carries_resume_inputs():
    """The record holds what the recommendation step needs: commit + no-refresh."""
    failures = [
        DataSourceFailure(check="usage", table="t", columns=[f"c{i:02d}" for i in range(12)])
    ]
    result = PipelineResult(
        table="t",
        total_columns=13,
        funnel=[],
        evidence_cards=[],
        prunable=[],
        guard_metadata={"keep_alive": {"evaluated": True, "not_attempted": ["c_extra"]}},
        data_source_failures=failures,
    )
    rec = RunRecord.from_result(result, run_id="r1", adapter="duckdb", candidate_commit="abc123")
    # Grouped failures keep a 10-column sample; no_refresh keeps all 12 + the extra.
    grouped = rec.data_source_failures
    assert len(grouped) == 1 and len(grouped[0].columns) == 10
    assert rec.no_refresh_columns == sorted([f"c{i:02d}" for i in range(12)] + ["c_extra"])
    assert rec.candidate_commit == "abc123"
    assert RunRecord.from_dict(rec.to_dict()) == rec
    # Records without the new keys read leniently.
    old = RunRecord.from_dict(
        {
            "run_id": "r0",
            "recorded_at": "2025-01-01T00:00:00+00:00",
            "table": "t",
            "adapter": "a",
            "record_version": 1,
        }
    )
    assert old.candidate_commit is None
    assert old.no_refresh_columns == []


def test_record_encoding_is_deterministic(tmp_path: Path):
    rec = _rec("r1", prunable=["a", "b"])
    blob1 = _encode_run_record(rec)
    blob2 = _encode_run_record(RunRecord.from_dict(rec.to_dict()))
    assert blob1 == blob2


def test_run_by_id_ambiguous_without_table_raises(tmp_path: Path):
    """A run id spanning tables needs --table; runs_for_id returns all rows."""
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    _insert_run_row(path, _rec("run1", table="t1"))
    _insert_run_row(path, _rec("run1", table="t2"))
    store = SqliteStore(path, read_only=True)
    try:
        with pytest.raises(StoredRunError, match="several tables"):
            store.run_by_id("run1")
        assert store.run_by_id("run1", table="t2") is not None
        rows = store.runs_for_id("run1")
        assert [r.record.table for r in rows] == ["t2", "t1"]
    finally:
        store.close()


def test_newer_run_record_passes_through_unwrapped(tmp_path: Path):
    """A newer record says upgrade through the store read, never "corrupt"."""
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    _insert_run_row(path, _rec("run1"))
    conn = sqlite3.connect(path)
    try:
        (blob,) = conn.execute("SELECT record_gzip FROM scan_runs").fetchone()
        data = json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
        data["record_version"] = RUN_RECORD_VERSION + 1
        data["new_key_from_0_2"] = True
        conn.execute(
            "UPDATE scan_runs SET record_gzip = ?",
            (gzip.compress(json.dumps(data, sort_keys=True).encode("utf-8")),),
        )
        conn.commit()
    finally:
        conn.close()
    store = SqliteStore(path, read_only=True)
    try:
        with pytest.raises(Exception) as excinfo:
            store.latest_run("duckdb", "t")
    finally:
        store.close()
    assert "written by a newer DataPrune" in str(excinfo.value)
    assert "corrupt" not in str(excinfo.value).replace("not corrupt", "")


def test_corrupt_run_payload_raises_neutral_error(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    _insert_run_row(path, _rec("run1"))
    conn = sqlite3.connect(path)
    conn.execute("UPDATE scan_runs SET record_gzip = ? WHERE run_id = 'run1'", (b"not gzip",))
    conn.commit()
    conn.close()
    store = SqliteStore(path, read_only=True)
    try:
        with pytest.raises(StoredRunError, match="corrupt"):
            store.latest_run("duckdb", "t")
        with pytest.raises(StoredRunError, match="corrupt"):
            store.list_runs()
    finally:
        store.close()


def test_corrupt_status_raises_neutral_error(tmp_path: Path):
    """A status outside the CHECK set fails closed on read, not via a traceback.

    The step row is built against a CHECK-less table (a hand-edited file
    can hold one); a current build cannot write it. The store is
    stamped current, so the open succeeds and the read fails closed.
    """
    from dataprune.storage.sqlite_backend import APPLICATION_ID

    path = tmp_path / "rec.db"
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE recommendations (id TEXT, relation_name TEXT, source_digest TEXT)"
        )
        for name in ("column_presence",):
            conn.execute(f"CREATE TABLE {name} (id TEXT)")
        conn.execute("CREATE TABLE decision_events (id TEXT, owner TEXT)")
        conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("CREATE TABLE unevaluated_acknowledgements (id INTEGER PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE scan_runs (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
            " run_id TEXT, adapter TEXT, table_name TEXT, record_gzip BLOB, attempt INTEGER)"
        )
        conn.execute("CREATE TABLE scan_evidence (adapter TEXT, table_name TEXT)")
        conn.execute(
            "CREATE TABLE run_steps (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " run_seq INTEGER, step TEXT, status TEXT, recorded_at TEXT, error TEXT,"
            " columns_json TEXT)"
        )
        conn.execute(
            "CREATE TABLE recommendations_refreshed (run_id TEXT, adapter TEXT,"
            " table_name TEXT, run_seq INTEGER, recorded_at TEXT,"
            " PRIMARY KEY (run_id, adapter, table_name))"
        )
        conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
        conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
        blob = _encode_run_record(_rec("run1"))
        conn.execute(
            "INSERT INTO scan_runs (run_id, adapter, table_name, record_gzip, attempt)"
            " VALUES ('run1', 'duckdb', 't', ?, 1)",
            (blob,),
        )
        conn.execute(
            "INSERT INTO run_steps (run_seq, step, status, recorded_at)"
            " VALUES (1, 'evidence', 'saved', '2025-01-01T00:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO run_steps (run_seq, step, status, recorded_at)"
            " VALUES (1, 'recommendations', 'bogus', '2025-01-01T00:00:00+00:00')"
        )
        conn.commit()
    finally:
        conn.close()
    store = SqliteStore(path, read_only=True)
    try:
        with pytest.raises(StoredRunError, match="unknown recommendations_status"):
            store.latest_run("duckdb", "t")
    finally:
        store.close()


def test_runs_table_index_column_order(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'idx_scan_runs_table'"
        ).fetchone()[0]
        assert "table_name, adapter, seq" in sql
    finally:
        conn.close()


def test_dropped_scan_runs_keeps_evidence_rows(tmp_path: Path):
    """Refusing a store that lost scan_runs leaves its evidence rows in place."""
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    _insert_run_row(path, _rec("run1"))
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO scan_evidence (adapter, table_name, run_seq, evidence_version, evidence_gzip)"
        " VALUES ('duckdb', 't', 1, 1, x'00')"
    )
    conn.execute(
        "INSERT INTO run_steps (run_seq, step, status, recorded_at)"
        " VALUES (1, 'evidence', 'saved', '2025-01-01T00:00:00+00:00')"
    )
    conn.execute(
        "INSERT INTO recommendations_refreshed (run_id, adapter, table_name, run_seq, recorded_at)"
        " VALUES ('run1', 'duckdb', 't', 1, '2025-01-01T00:00:00+00:00')"
    )
    conn.commit()
    conn.execute("DROP TABLE scan_runs")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    with pytest.raises(NotAStoreError, match="table scan_runs"):
        SqliteStore(path)
    with pytest.raises(NotAStoreError, match="table scan_runs"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM scan_evidence").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM run_steps").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM recommendations_refreshed").fetchone()[0] == 1
    finally:
        conn.close()

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Corrupt stored rows fail closed with typed store errors.

A damaged run blob, evidence blob, or acknowledgement row names
itself in a ``StoredRunError`` or ``EvidenceUndecodableError``
instead of escaping as a zlib, type, or allocation error. A
corrupt run row makes evidence fall back to a fresh scan and
makes a scan run id refuse cleanly.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.core.recommendations import UnevaluatedAcknowledgement
from dataprune.core.runs import EvidenceUndecodableError, StoredRunError
from dataprune.services.scan import check_run_id_mismatch


def _seeded_store(tmp_path: Path) -> Path:
    store_path = tmp_path / "store.db"
    record = make_run_record(["col_a"], table="t", adapter="duckdb", run_id="run1")
    seed_run(store_path, record)
    return store_path


def _update(store_path: Path, sql: str, params: tuple = ()) -> None:
    conn = sqlite3.connect(store_path)
    try:
        conn.execute(sql, params)
        conn.commit()
    finally:
        conn.close()


def _corrupt_deflate(blob: bytes) -> bytes:
    raw = bytearray(blob)
    raw[12] ^= 0xFF
    return bytes(raw)


def test_corrupt_deflate_run_blob_is_a_stored_run_error(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    conn = sqlite3.connect(store_path)
    blob = conn.execute("SELECT record_gzip FROM scan_runs").fetchone()[0]
    conn.close()
    _update(store_path, "UPDATE scan_runs SET record_gzip = ?", (_corrupt_deflate(blob),))
    store = SqliteStore(store_path)
    try:
        with pytest.raises(StoredRunError, match="stored run record is corrupt"):
            store.latest_run("duckdb", "t")
    finally:
        store.close()


def test_text_run_blob_is_a_stored_run_error(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    _update(store_path, "UPDATE scan_runs SET record_gzip = 'not a blob'")
    store = SqliteStore(store_path)
    try:
        with pytest.raises(StoredRunError, match="stored run record is corrupt"):
            store.latest_run("duckdb", "t")
    finally:
        store.close()


def test_huge_integer_run_blob_is_a_stored_run_error(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    _update(store_path, "UPDATE scan_runs SET record_gzip = ?", (2**62,))
    store = SqliteStore(store_path)
    try:
        with pytest.raises(StoredRunError, match="stored run record is corrupt"):
            store.latest_run("duckdb", "t")
    finally:
        store.close()


def test_malformed_nested_run_payload_is_a_stored_run_error(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    blob = gzip.compress(json.dumps({"data_source_failures": [5]}).encode("utf-8"))
    _update(store_path, "UPDATE scan_runs SET record_gzip = ?", (blob,))
    store = SqliteStore(store_path)
    try:
        with pytest.raises(StoredRunError, match="stored run record is corrupt"):
            store.latest_run("duckdb", "t")
    finally:
        store.close()


def test_corrupt_evidence_blob_is_undecodable(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    store = SqliteStore(store_path)
    try:
        run = store.latest_run("duckdb", "t")
        assert run is not None
        blob = gzip.compress(json.dumps({"run_id": "run1"}).encode("utf-8"))
        _update(
            store_path,
            "UPDATE scan_evidence SET evidence_gzip = ? WHERE adapter = 'duckdb'"
            " AND table_name = 't' AND run_seq = ?",
            (_corrupt_deflate(blob), run.seq),
        )
        with pytest.raises(EvidenceUndecodableError, match="is corrupt"):
            store.evidence_for_run(run)
    finally:
        store.close()


def test_non_list_acknowledgement_columns_are_a_stored_run_error(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    store = SqliteStore(store_path)
    try:
        store.record_unevaluated_acknowledgement(
            UnevaluatedAcknowledgement(
                guard="lineage",
                reason="ok",
                actor="u",
                run_id="run1",
                adapter="duckdb",
                table="t",
                columns=["col_a"],
            )
        )
        _update(store_path, "UPDATE unevaluated_acknowledgements SET columns_json = '5'")
        with pytest.raises(StoredRunError, match="acknowledgement"):
            store.unevaluated_acknowledgements()
    finally:
        store.close()


def test_bad_acknowledgement_json_is_a_stored_run_error(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    store = SqliteStore(store_path)
    try:
        store.record_unevaluated_acknowledgement(
            UnevaluatedAcknowledgement(
                guard="lineage",
                reason="ok",
                actor="u",
                run_id="run1",
                adapter="duckdb",
                table="t",
                columns=["col_a"],
            )
        )
        _update(store_path, "UPDATE unevaluated_acknowledgements SET columns_json = 'not json'")
        with pytest.raises(StoredRunError, match="acknowledgement"):
            store.unevaluated_acknowledgements()
    finally:
        store.close()


def test_latest_reusable_refuses_a_corrupt_run(tmp_path: Path) -> None:
    from dataprune.services.runs import ReuseExpectations

    store_path = _seeded_store(tmp_path)
    _update(store_path, "UPDATE scan_runs SET record_gzip = 'not a blob'")
    store = SqliteStore(store_path)
    try:
        decision = store._runs.latest_reusable(
            "duckdb", ["t"], expect=ReuseExpectations(dataprune_version="0.0.0")
        )
    finally:
        store.close()
    assert decision.run is None
    assert decision.refusal is not None
    assert decision.refusal.kind == "corrupt_run"
    assert "stored run record is corrupt" in decision.refusal.detail["error"]


def test_run_id_mismatch_refuses_a_corrupt_run(tmp_path: Path) -> None:
    store_path = _seeded_store(tmp_path)
    _update(store_path, "UPDATE scan_runs SET record_gzip = 'not a blob'")
    store = SqliteStore(store_path)
    try:
        reason = check_run_id_mismatch(store._runs, "run1", "duckdb", ["t"])
    finally:
        store.close()
    assert reason is not None
    assert "corrupt" in reason
    assert "run1" in reason

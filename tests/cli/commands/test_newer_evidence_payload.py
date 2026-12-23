# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A newer evidence payload is a cache miss: note it and scan fresh."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import yaml

from dataprune.cli.app import cli
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import EVIDENCE_VERSION

TABLE = "t1"

NEWER_NOTE = "was written by a newer DataPrune"
CORRUPT_NOTE = "is unreadable (corrupt:"


def _result(table: str) -> PipelineResult:
    return PipelineResult(
        table=table,
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
        evidence_cards=[
            EvidenceCard(
                column=ColumnMetadata(
                    name="a",
                    table=table,
                    query_count=0,
                    created_date="2020-01-01",
                    data_type="VARCHAR",
                ),
                verdict=Verdict.PRUNE,
                checks=[],
            )
        ],
        prunable=["a"],
        kept=[],
        needs_review=[],
        halted=False,
    )


def _patch_pipeline_run(monkeypatch) -> None:
    def _run(self, table, clock=None):
        return _result(table)

    monkeypatch.setattr(DataPrunePipeline, "run", _run)


def _config(tmp_path: Path, table: str = TABLE) -> str:
    path = tmp_path / "dataprune.yml"
    path.write_text(
        yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": table}]}),
        encoding="utf-8",
    )
    return str(path)


def _scan(cli_runner, tmp_path: Path, store: Path, *extra: str):
    return cli_runner.invoke(
        cli,
        ["scan", "--config", _config(tmp_path), "--no-notify", "--store", str(store), *extra],
    )


def _rewrite_evidence_blob(store: Path, mutate) -> None:
    conn = sqlite3.connect(store)
    try:
        (blob,) = conn.execute("SELECT evidence_gzip FROM scan_evidence").fetchone()
        data = json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
        mutate(data)
        conn.execute(
            "UPDATE scan_evidence SET evidence_gzip = ?",
            (gzip.compress(json.dumps(data, sort_keys=True).encode("utf-8")),),
        )
        conn.commit()
    finally:
        conn.close()


def _unrefresh(store: Path, run_id: str) -> None:
    """Drop the refreshed ledger so the retry reads the evidence, not "done"."""
    conn = sqlite3.connect(store)
    try:
        conn.execute("DELETE FROM recommendations_refreshed WHERE run_id = ?", (run_id,))
        conn.commit()
    finally:
        conn.close()


def _attempt_rows(store: Path, run_id: str) -> int:
    conn = sqlite3.connect(store)
    try:
        (count,) = conn.execute(
            "SELECT COUNT(*) FROM scan_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    finally:
        conn.close()
    return count


def _assert_note_once(result, note: str, other: str) -> None:
    combined = f"{result.stdout}\n{result.stderr}"
    assert combined.count(note) == 1, combined
    assert other not in combined, combined
    assert "stored evidence for" not in combined, combined


def test_evidence_reuse_newer_payload_scans_fresh(tmp_path: Path, monkeypatch, cli_runner) -> None:
    _patch_pipeline_run(monkeypatch)
    """A newer stored payload falls back to a fresh scan without "corrupt"."""
    store = tmp_path / "rec.db"
    first = _scan(cli_runner, tmp_path, store)
    assert first.exit_code == 0, first.output

    def bump(data) -> None:
        data["evidence_version"] = EVIDENCE_VERSION + 1

    _rewrite_evidence_blob(store, bump)
    out = cli_runner.invoke(
        cli,
        ["evidence", "--table", TABLE, "--config", _config(tmp_path), "--store", str(store)],
    )
    assert out.exit_code == 0, out.output
    combined = f"{out.stdout}\n{out.stderr}"
    assert NEWER_NOTE in combined, combined
    assert "running a fresh scan" in combined, combined
    assert "corrupt" not in combined, combined
    assert "DataPrune scan" in out.stdout, out.output


def test_retry_newer_evidence_rescans_with_note(tmp_path: Path, monkeypatch, cli_runner) -> None:
    _patch_pipeline_run(monkeypatch)
    run_id = "run-retry-newer"
    store = tmp_path / "rec.db"
    first = _scan(cli_runner, tmp_path, store, "--run-id", run_id)
    assert first.exit_code == 0, first.output
    assert _attempt_rows(store, run_id) == 1

    def bump(data) -> None:
        data["evidence_version"] = EVIDENCE_VERSION + 1

    _rewrite_evidence_blob(store, bump)
    _unrefresh(store, run_id)
    second = _scan(cli_runner, tmp_path, store, "--run-id", run_id)
    assert second.exit_code == 0, second.output
    assert _attempt_rows(store, run_id) == 2
    _assert_note_once(second, NEWER_NOTE, CORRUPT_NOTE)


def test_retry_corrupt_evidence_rescans_with_note(tmp_path: Path, monkeypatch, cli_runner) -> None:
    _patch_pipeline_run(monkeypatch)
    run_id = "run-retry-corrupt"
    store = tmp_path / "rec.db"
    first = _scan(cli_runner, tmp_path, store, "--run-id", run_id)
    assert first.exit_code == 0, first.output
    assert _attempt_rows(store, run_id) == 1
    conn = sqlite3.connect(store)
    try:
        conn.execute("UPDATE scan_evidence SET evidence_gzip = ?", (b"not gzip",))
        conn.commit()
    finally:
        conn.close()
    _unrefresh(store, run_id)
    second = _scan(cli_runner, tmp_path, store, "--run-id", run_id)
    assert second.exit_code == 0, second.output
    assert _attempt_rows(store, run_id) == 2
    _assert_note_once(second, CORRUPT_NOTE, NEWER_NOTE)

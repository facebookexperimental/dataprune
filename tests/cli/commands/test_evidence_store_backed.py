# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""evidence reads the store; --store still selects the JSONL path."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune import __version__ as _version
from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.cli.app import cli, open_sqlite_services
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import ColumnMetadata, EvidenceCard, FunnelStage, Verdict
from dataprune.core.runs import RunRecord, compute_evidence_fingerprint, evidence_config_values
from dataprune.services.runs import ReuseExpectations

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
store:
  path: dataprune.db
"""


def _write_config(tmp_path: Path) -> None:
    (tmp_path / "dataprune.yml").write_text(CONFIG, encoding="utf-8")


def _scan(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path)
    out = cli_runner.invoke(cli, ["scan", "--no-notify"])
    assert out.exit_code == 0, out.output


def _set_evidence_status(path: Path, status: str) -> None:
    conn = sqlite3.connect(path)
    try:
        if status == "pending":
            # Pending is the absence of a step row.
            conn.execute("DELETE FROM run_steps WHERE step = 'evidence'")
        else:
            conn.execute(
                "INSERT INTO run_steps (run_seq, step, status, recorded_at)"
                " SELECT seq, 'evidence', ?, '2025-01-01T00:00:00+00:00' FROM scan_runs",
                (status,),
            )
        conn.commit()
    finally:
        conn.close()


def _latest_run_id(path: Path) -> str:
    store = SqliteStore(path, read_only=True)
    try:
        runs = store.list_runs(limit=1)
        assert runs
        return runs[0].record.run_id
    finally:
        store.close()


def test_evidence_reuses_store_and_leaves_it_byte_identical(
    tmp_path: Path, monkeypatch, cli_runner
):
    _scan(tmp_path, monkeypatch, cli_runner)
    path = tmp_path / "dataprune.db"
    before = path.read_bytes()
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "stored evidence, not a fresh scan" in out.stdout
    assert "Reused evidence" in out.stdout
    assert path.read_bytes() == before


def test_evidence_reuse_matches_fresh_output(tmp_path: Path, monkeypatch, cli_runner, frozen_clock):
    _scan(tmp_path, monkeypatch, cli_runner)
    monkeypatch.chdir(tmp_path)
    reuse = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert reuse.exit_code == 0, reuse.stdout + reuse.stderr
    fresh = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table", "--fresh"])
    assert fresh.exit_code == 0, fresh.stdout + fresh.stderr
    assert "DataPrune scan" not in reuse.stdout
    assert "running a fresh scan" not in reuse.stderr
    # Same cards: the rendered tail matches, apart from the reuse
    # header/footer. The fresh scan must not print the --no-notify
    # line: evidence has no such flag.
    assert "--no-notify — skipping notifications" not in fresh.stdout
    fresh_tail = fresh.stdout.split("DataPrune Scan Results", 1)[1]
    reuse_tail = reuse.stdout.split("DataPrune Scan Results", 1)[1]
    reuse_tail = "\n".join(
        line for line in reuse_tail.splitlines() if not line.startswith("Reused evidence")
    )
    assert reuse_tail.rstrip("\n") == fresh_tail.rstrip("\n")


@pytest.mark.parametrize("status", ["pending", "failed", "skipped"])
def test_evidence_falls_back_when_evidence_step_unfinished(
    tmp_path: Path, monkeypatch, cli_runner, status: str
):
    _scan(tmp_path, monkeypatch, cli_runner)
    path = tmp_path / "dataprune.db"
    run_id = _latest_run_id(path)
    _set_evidence_status(path, status)
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "stored evidence, not a fresh scan" not in out.stdout
    assert f"has evidence {status}" in out.stderr
    assert run_id in out.stderr


def test_evidence_never_binds_older_evidence_to_newer_run(tmp_path: Path, monkeypatch, cli_runner):
    """A stale evidence row (bound to an older run) never serves a newer run."""
    _scan(tmp_path, monkeypatch, cli_runner)
    path = tmp_path / "dataprune.db"
    conn = sqlite3.connect(path)
    try:
        row = conn.execute(
            "SELECT run_seq, evidence_gzip FROM scan_evidence WHERE table_name = ?",
            ("synthetic_wide_table",),
        ).fetchone()
        assert row is not None
        old_seq, old_blob = row
    finally:
        conn.close()
    # A second scan: the newest run owns the evidence row now.
    _scan(tmp_path, monkeypatch, cli_runner)
    new_id = _latest_run_id(path)
    # Rewind the evidence row to the older run's payload: the newest
    # run's status still says saved, but its evidence is not stored.
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "UPDATE scan_evidence SET run_seq = ?, evidence_gzip = ? WHERE table_name = ?",
            (old_seq, old_blob, "synthetic_wide_table"),
        )
        conn.commit()
    finally:
        conn.close()
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "stored evidence, not a fresh scan" not in out.stdout
    assert f"no stored evidence for run {new_id}" in out.stderr


def test_evidence_falls_back_for_crash_run(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path)
    path = tmp_path / "dataprune.db"
    store = SqliteStore(path)
    try:
        rec = RunRecord.from_failure(
            table="synthetic_wide_table",
            adapter="duckdb",
            run_id="crashed-run",
            error="RuntimeError: boom",
            failed_stage="validate",
        )
        store.record_run(rec)
    finally:
        store.close()
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "stored evidence, not a fresh scan" not in out.stdout
    assert "crashed" in out.stderr


def test_evidence_falls_back_for_fingerprint_mismatch(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path)
    path = tmp_path / "dataprune.db"
    # A complete run whose fingerprint in the payload is wrong: the
    # column check never sees it, only the fingerprint check fires.
    store = SqliteStore(path)
    try:
        rec = RunRecord(
            run_id="wrong-fingerprint",
            recorded_at=datetime.now(UTC).isoformat(),
            table="synthetic_wide_table",
            adapter="duckdb",
            evidence_cards=[
                EvidenceCard(
                    column=ColumnMetadata(
                        name="col_a",
                        table="synthetic_wide_table",
                        query_count=0,
                        created_date="2020-01-01",
                        data_type="VARCHAR",
                    ),
                    verdict=Verdict.PRUNE,
                    checks=[],
                )
            ],
            funnel_stages=[FunnelStage(name="discovered", count=1, columns=[])],
            funnel={"discovered": 1},
            prunable=["col_a"],
            total_columns=1,
            evidence_fingerprint="wrong",
            dataprune_version=_version,
        )
        store.record(rec)
    finally:
        store.close()
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "stored evidence, not a fresh scan" not in out.stdout
    assert "does not match" in out.stderr


def test_reuse_picks_newer_of_table_and_canonical_runs(tmp_path: Path, monkeypatch):
    """Table and canonical names hold separate runs; the newer one wins."""

    class _CanonicalAdapter:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            return "CANONICAL_T" if table == "t" else table

    monkeypatch.setitem(ADAPTER_REGISTRY, "fakeadapter", _CanonicalAdapter)
    cfg = DataPruneConfig(adapter={"type": "fakeadapter"}, table="t")
    path = tmp_path / "rec.db"

    def _rec_for(table: str, run_id: str) -> RunRecord:
        return RunRecord(
            run_id=run_id,
            recorded_at=datetime.now(UTC).isoformat(),
            table=table,
            adapter="fakeadapter",
            evidence_cards=[
                EvidenceCard(
                    column=ColumnMetadata(
                        name="col_a",
                        table=table,
                        query_count=0,
                        created_date="2020-01-01",
                        data_type="VARCHAR",
                    ),
                    verdict=Verdict.PRUNE,
                    checks=[],
                )
            ],
            funnel_stages=[FunnelStage(name="discovered", count=1, columns=[])],
            funnel={"discovered": 1},
            prunable=["col_a"],
            total_columns=1,
            evidence_fingerprint=compute_evidence_fingerprint(
                adapter="fakeadapter",
                table=table,
                adapter_options={},
                config_values=evidence_config_values(cfg.to_dict()),
            ),
            dataprune_version=_version,
        )

    store = SqliteStore(path)
    try:
        for table, run_id in (("t", "run-old"), ("CANONICAL_T", "run-new")):
            rec = _rec_for(table, run_id)
            stored = store.record_run(rec)
            assert store.save_evidence(stored) == "saved"
    finally:
        store.close()
    services = open_sqlite_services(path, read_only=True)
    try:
        decision = services.runs.latest_reusable(
            "fakeadapter",
            {"t", "CANONICAL_T"},
            expect=ReuseExpectations(
                dataprune_version=_version,
                adapter_options={},
                config_values=evidence_config_values(cfg.to_dict()),
                max_age=timedelta(hours=24),
            ),
        )
    finally:
        services.close()
    assert decision.refusal is None
    assert decision.run is not None and decision.run.record.run_id == "run-new"
    assert decision.evidence is not None
    rec, payload = decision.run.record, decision.evidence.payload
    assert payload is not None


def test_evidence_no_store_fresh_scan_note(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter: {type: duckdb}\ntable: synthetic_wide_table\n"
        "circuit_breaker:\n  enabled: true\n  max_prune_fraction: 0.5\n",
        encoding="utf-8",
    )
    out = cli_runner.invoke(cli, ["evidence", "--table", "synthetic_wide_table"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "no store configured" in out.stderr
    assert "stored evidence, not a fresh scan" not in out.stdout

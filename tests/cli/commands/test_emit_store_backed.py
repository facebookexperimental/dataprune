# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""emit/checklist read the latest run from the store."""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.models import (
    ColumnMetadata,
    DataSourceFailure,
    EvidenceCard,
    FunnelStage,
    Verdict,
)
from dataprune.core.runs import RunRecord

_TS = "2025-01-01T00:00:00+00:00"


def _card(name: str, table: str = "t") -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name,
            table=table,
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )


def _rec(
    run_id: str,
    table: str = "t",
    *,
    columns: list[str] | None = None,
    recorded_at: str = _TS,
    **overrides: object,
) -> RunRecord:
    columns = columns if columns is not None else ["a", "b"]
    rec = RunRecord(
        run_id=run_id,
        recorded_at=recorded_at,
        table=table,
        adapter="duckdb",
        evidence_cards=[_card(c, table) for c in columns],
        funnel_stages=[FunnelStage(name="discovered", count=len(columns), columns=[])],
        funnel={"discovered": len(columns)},
        prunable=list(columns),
        kept=[],
        total_columns=len(columns),
    )
    for key, value in overrides.items():
        setattr(rec, key, value)
    return rec


def _seed(path: Path, *, runs: tuple[str, ...] = ("run1",), table: str = "t") -> None:
    store = SqliteStore(path)
    try:
        for i, run_id in enumerate(runs):
            rec = _rec(run_id, table, recorded_at=f"2025-01-0{i + 1}T00:00:00+00:00")
            store.record(rec)
            if i == 0:
                store.decide("duckdb", table, "a", actor="u", action="approve", reason="ok")
                store.decide("duckdb", table, "b", actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _export(cli_runner, path: Path, output: Path, *extra: str) -> None:
    out = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(path), "--output", str(output), *extra]
    )
    assert out.exit_code == 0, out.stdout + out.stderr


def test_checklist_store_backed_renders(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    store_backed = cli_runner.invoke(cli, ["checklist", "--table", "t", "--store", str(path)])
    assert store_backed.exit_code == 0, store_backed.stdout + store_backed.stderr
    assert "Removal Review Checklist" in store_backed.stdout
    assert "`a`" in store_backed.stdout and "`b`" in store_backed.stdout


def test_emit_store_backed_emits(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--table", "t", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert 'DROP COLUMN "a"' in out.stdout
    assert 'DROP COLUMN "b"' in out.stdout


def test_emit_store_backed_single_table_needs_no_table_flag(
    tmp_path: Path, monkeypatch, cli_runner
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr


def test_emit_store_backed_requires_table_for_multi_table_store(
    tmp_path: Path, monkeypatch, cli_runner
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.record(_rec("r1", "t1"))
        store.record(_rec("r2", "t2"))
        store.decide("duckdb", "t2", "a", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t2", "b", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert out.exit_code == 1
    assert "several tables" in out.stdout + out.stderr
    assert "t1" in out.stdout + out.stderr and "t2" in out.stdout + out.stderr
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--table", "t2", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr


def test_emit_store_backed_older_run_id_refused(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path, runs=("run1", "run2"))
    out = cli_runner.invoke(
        cli, ["emit", "--format", "ddl", "--table", "t", "--run-id", "run1", "--store", str(path)]
    )
    assert out.exit_code == 1
    assert "not the latest run" in out.stdout + out.stderr
    assert "run2" in out.stdout + out.stderr


def test_checklist_store_backed_older_run_id_shows_banner(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path, runs=("run1", "run2"))
    out = cli_runner.invoke(
        cli, ["checklist", "--table", "t", "--run-id", "run1", "--store", str(path)]
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert (
        "> This run is superseded: run1 is not the latest run for table t; the latest run is run2."
    ) in out.stdout
    assert "run1" in out.stdout and "run2" in out.stdout


def test_emit_store_backed_run_id_not_found(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    out = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--table", "t", "--run-id", "missing", "--store", str(path)],
    )
    assert out.exit_code == 1
    assert "no stored run" in out.stderr
    assert "Check --run-id and --table." in out.stderr
    assert "Re-run the scan." not in out.stderr
    assert out.stdout == ""


def test_emit_store_backed_no_run_refused(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--table", "t", "--store", str(path)])
    assert out.exit_code == 1
    assert "no recorded run" in out.stdout + out.stderr
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert out.exit_code == 1
    assert "no recorded runs" in out.stdout + out.stderr


def test_checklist_no_store_is_usage_error(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["checklist"])
    assert out.exit_code == 2
    assert "checklist needs a store" in out.stdout + out.stderr


@pytest.mark.parametrize(
    "status,reason",
    [
        ("pending", "pending"),
        ("failed", "failed"),
        ("skipped", "skipped"),
    ],
)
def test_emit_refuses_unfinished_run(
    tmp_path: Path, monkeypatch, cli_runner, status: str, reason: str
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        if status == "pending":
            store.record_run(_rec("run1"))
        elif status == "failed":
            from dataprune.storage.sqlite_decisions import SqliteDecisionTx

            stored = store.record_run(_rec("run1"))
            store.save_evidence(stored)
            fired = []

            def _fail(self, row):
                fired.append(row.column)
                raise RuntimeError("injected")

            monkeypatch.setattr(SqliteDecisionTx, "insert_recommendation", _fail)
            with pytest.raises(RuntimeError):
                store.save_proposals(stored, _rec("run1").evidence_cards)
            assert fired
        else:
            rec = _rec(
                "run1",
                data_source_failures=[DataSourceFailure(check="usage", table="t", columns=["a"])],
            )
            store.record(rec)
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--table", "t", "--store", str(path)])
    assert out.exit_code == 1
    output = out.stdout + out.stderr
    assert "run1" in output
    assert f"recommendations {status}" in output
    assert "scan again" in output.lower()
    if status == "skipped":
        assert "usage" in output.lower()


def test_checklist_refuses_unfinished_run(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.record_run(_rec("run1"))
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["checklist", "--table", "t", "--store", str(path)])
    assert out.exit_code == 1
    assert "run1" in out.stdout + out.stderr
    assert "recommendations pending" in out.stdout + out.stderr


def _seed_superseded_proposals(path: Path) -> None:
    """Two runs: the older run's recommendations recorded superseded (newer won)."""
    store = SqliteStore(path)
    try:
        stored_a = store.record_run(_rec("runA"))
        stored_b = store.record_run(_rec("runB"))
        assert store.save_evidence(stored_b) == "saved"
        assert store.save_proposals(stored_b, _rec("runB").evidence_cards) is not None
        assert store.save_evidence(stored_a) == "superseded"
        assert store.save_proposals(stored_a, _rec("runA").evidence_cards) is None
        stored = store.run_by_id("runA", table="t")
        assert stored is not None and stored.proposals_status == "superseded"
    finally:
        store.close()


def test_checklist_run_id_with_superseded_proposals_renders_banner(
    tmp_path: Path, monkeypatch, cli_runner
):
    """Checklist --run-id renders a superseded-recommendations run with the banner."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed_superseded_proposals(path)
    out = cli_runner.invoke(
        cli, ["checklist", "--table", "t", "--run-id", "runA", "--store", str(path)]
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert (
        "> This run is superseded: runA is not the latest run for table t; the latest run is runB."
    ) in out.stdout

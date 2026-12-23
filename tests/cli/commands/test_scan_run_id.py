# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""scan --run-id: validation, refusal, retry plans, and table dedupe."""

from __future__ import annotations

import gzip
import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest
import yaml
from helpers import make_run_record
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

import dataprune
import dataprune.cli.commands.scan as scan_mod
import dataprune.core.table_identity as table_identity
import dataprune.services.scan as service_scan_mod
from dataprune import __version__
from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.options import OptionSpec, ResolvedOptions
from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn, Unknown
from dataprune.cli.app import cli, open_sqlite_services
from dataprune.cli.config import apply_lineage_guard_default, resolve_adapter_options
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RUN_RECORD_VERSION
from dataprune.services.recommendations import RecommendationService
from dataprune.services.scan import evidence_fingerprint_for

TABLE = "t1"
RUN_ID = "run-1"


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


def _config(tmp_path: Path, tables: list[str]) -> str:
    p = tmp_path / "dataprune.yml"
    p.write_text(
        yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": t} for t in tables]})
    )
    return str(p)


def _scan(tmp_path: Path, path: Path, *extra: str, notify: bool = False):
    args = [
        "scan",
        "--config",
        _config(tmp_path, [TABLE]),
        "--store",
        str(path),
        *extra,
    ]
    if not notify:
        args.append("--no-notify")
    return StrictCliRunner().invoke(cli, args)


def _scan_config(tmp_path: Path, path: Path, tables: list[str], *extra: str):
    return StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path, tables),
            "--no-notify",
            "--store",
            str(path),
            *extra,
        ],
    )


def _result_keeping_a(table: str) -> PipelineResult:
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
                verdict=Verdict.KEEP,
                checks=[],
            )
        ],
        prunable=[],
        kept=["a"],
        needs_review=[],
        halted=False,
    )


def _config_protecting_a(tmp_path: Path) -> str:
    p = tmp_path / "dataprune-protecting.yml"
    p.write_text(
        yaml.safe_dump(
            {
                "adapter": {"type": "duckdb"},
                "tables": [{"name": TABLE}],
                "critical_guard": {"protected_columns": ["a"]},
            }
        )
    )
    return str(p)


def _scan_protecting_a(tmp_path: Path, path: Path, *extra: str):
    return StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            _config_protecting_a(tmp_path),
            "--no-notify",
            "--store",
            str(path),
            *extra,
        ],
    )


def _patch_pipeline_by_protection(monkeypatch, calls: list[str]) -> None:
    """Pipeline stub whose verdict for "a" follows the critical guard config."""

    def _run(self, table, clock=None):
        calls.append(table)
        if "a" in self.config.critical_guard.protected_columns:
            return _result_keeping_a(table)
        return _result(table)

    monkeypatch.setattr(DataPrunePipeline, "run", _run)


def _patch_pipeline_run(monkeypatch, behaviour) -> None:
    def _run(self, table, clock=None):
        out = behaviour(table)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(DataPrunePipeline, "run", _run)


def _attempts(path: Path, run_id: str):
    services = open_sqlite_services(path, read_only=True)
    try:
        return services.runs.runs_for_id(run_id)
    finally:
        services.close()


def _proposals(path: Path):
    store = SqliteStore(path, read_only=True)
    try:
        return store.list(table=TABLE)
    finally:
        store.close()


def _current_fingerprint() -> str:
    """Fingerprint the scan computes for the default test config.

    Service-built attempts carry it so a CLI retry reads them as
    produced under the current scan inputs, the way a CLI-written
    record does.
    """
    cfg = DataPruneConfig.model_validate(
        {"adapter": {"type": "duckdb"}, "tables": [{"name": TABLE}]}
    )
    cfg, _, _, _ = apply_lineage_guard_default(cfg, "duckdb")
    resolved = resolve_adapter_options("duckdb", flags={}, cfg=cfg, config_label="dataprune.yml")
    options = (
        resolved.fingerprint_values() if isinstance(resolved, ResolvedOptions) else dict(resolved)
    )
    return evidence_fingerprint_for("duckdb", TABLE, options, cfg)


@pytest.mark.parametrize(
    "bad",
    ["", "bad id!", "a/b", "a\\b", "x" * 129],
)
def test_scan_run_id_invalid_format(tmp_path: Path, bad: str) -> None:
    """A malformed --run-id is a usage error, before any I/O."""
    result = _scan(tmp_path, tmp_path / "rec.db", "--run-id", bad)
    assert result.exit_code == 2
    assert "--run-id" in result.output and "is invalid" in result.output


def test_scan_run_id_table_set_mismatch(tmp_path: Path, monkeypatch) -> None:
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 0, first.output
    second = _scan(tmp_path, path, "--run-id", RUN_ID, "--table", "other_table")
    assert second.exit_code == 2
    assert "different table set" in second.output


def test_refuse_run_id_mismatch_adapter_and_empty(tmp_path: Path) -> None:
    """The refusal covers the adapter, the table set, and a fresh id."""
    import click
    from fakes_storage import FakeRunRepo

    from dataprune.cli.commands.scan import _refuse_run_id_mismatch
    from dataprune.services.runs import RunService

    class _Bundle:
        def __init__(self, runs):
            self.runs = runs

    repo = FakeRunRepo()
    runs = RunService(repo, repo)
    _refuse_run_id_mismatch(_Bundle(runs), RUN_ID, "duckdb", [TABLE])  # no prior: no refusal
    runs.record_run(make_run_record(run_id=RUN_ID, table=TABLE, adapter="duckdb"))
    _refuse_run_id_mismatch(_Bundle(runs), RUN_ID, "duckdb", [TABLE])
    with pytest.raises(click.UsageError, match="belongs to adapter"):
        _refuse_run_id_mismatch(_Bundle(runs), RUN_ID, "snowflake", [TABLE])
    with pytest.raises(click.UsageError, match="different table set"):
        _refuse_run_id_mismatch(_Bundle(runs), RUN_ID, "duckdb", ["other"])


def test_scan_run_id_resume_applies_proposals_without_warehouse_reads(
    tmp_path: Path, monkeypatch
) -> None:
    """Evidence saved, proposals pending: the retry applies proposals, never re-scans."""
    notify_calls: list[int] = []
    orig_notify = scan_mod.notify_all
    monkeypatch.setattr(
        scan_mod, "notify_all", lambda *a, **k: notify_calls.append(1) or orig_notify(*a, **k)
    )
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID, notify=True)
    assert first.exit_code == 1, first.output
    assert "Failed to propose recommendations" in first.output
    assert len(_proposals(path)) == 0
    # The retry never runs the pipeline: warehouse reads would raise here.
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on resume"))
    second = _scan(tmp_path, path, "--run-id", RUN_ID, notify=True)
    assert second.exit_code == 0, second.output
    assert "Proposed 1 new" in second.output
    assert len(_proposals(path)) == 1
    attempts = _attempts(path, RUN_ID)
    # The resume finishes the stored attempt: no new attempt row.
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "saved"
    # The resumed table was already notified in its first attempt.
    assert len(notify_calls) == 1


def test_scan_run_id_resume_refuses_corrupt_stored_age(tmp_path: Path, monkeypatch) -> None:
    """An old store with a bool proven age: resume refuses it as corrupt, never downgrades.

    The store is built the way old code wrote it — a PRUNE card whose
    proven age is ``True`` — with evidence saved and proposals pending
    (a crash after the evidence step). A resume must refuse the stored
    evidence as corrupt instead of reading the age as unknown and
    letting the stale PRUNE verdict stand.
    """
    path = tmp_path / "rec.db"
    card = EvidenceCard(
        column=ColumnMetadata(
            name="a",
            table=TABLE,
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
            proven_age_ge_days=90,
            proven_checkpoint_as_of="2020-01-01",
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )
    rec = make_run_record(
        run_id=RUN_ID,
        table=TABLE,
        adapter="duckdb",
        evidence_cards=[card],
        total_columns=1,
    )
    services = open_sqlite_services(path)
    try:
        stored = services.runs.record_run(rec)
        assert services.runs.save_evidence(stored) == "saved"
    finally:
        services.close()
    # Rewrite the stored payload the way old code wrote it.
    conn = sqlite3.connect(path)
    try:
        row = conn.execute(
            "SELECT evidence_gzip FROM scan_evidence WHERE adapter = ? AND table_name = ?",
            ("duckdb", TABLE),
        ).fetchone()
        assert row is not None
        data = json.loads(gzip.decompress(bytes(row[0])).decode("utf-8"))
        data["evidence_cards"][0]["column"]["proven_age_ge_days"] = True
        conn.execute(
            "UPDATE scan_evidence SET evidence_gzip = ? WHERE adapter = ? AND table_name = ?",
            (
                sqlite3.Binary(gzip.compress(json.dumps(data).encode("utf-8"), mtime=0)),
                "duckdb",
                TABLE,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    # The retry must refuse the corrupt evidence: it rescans instead of
    # reading the age as unknown, and the warehouse read fails here.
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on resume"))
    resumed = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert resumed.exit_code == 1, resumed.output
    assert "is unreadable (corrupt:" in resumed.output
    assert "re-scanned" in resumed.output
    approved = StrictCliRunner().invoke(
        cli, ["approve", "--table", TABLE, "--column", "a", "--reason", "ok", "--store", str(path)]
    )
    assert approved.exit_code != 0, approved.output
    emitted = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert emitted.exit_code != 0, emitted.output
    assert "DROP" not in emitted.output


def test_scan_run_id_done_skips_and_does_not_rescan(tmp_path: Path, monkeypatch) -> None:
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 0, first.output
    assert len(_proposals(path)) == 1
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on done"))
    second = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    assert f"already recorded for run '{RUN_ID}'" in second.output
    assert "table(s) skipped" in second.output
    assert len(_proposals(path)) == 1
    assert len(_attempts(path, RUN_ID)) == 1


def test_scan_run_id_done_fixup_appends_step_row(tmp_path: Path, monkeypatch) -> None:
    """Ledger refreshed but the step row never landed: the retry appends it."""
    services = open_sqlite_services(tmp_path / "rec.db")
    try:
        rec = make_run_record(
            run_id=RUN_ID,
            table=TABLE,
            adapter="duckdb",
            evidence_cards=_result(TABLE).evidence_cards,
            total_columns=1,
        )
        stored = services.runs.record_run(rec)
        assert services.runs.save_evidence(stored) == "saved"
        status, _ = services.recommendations.apply_proposals(stored, rec.evidence_cards)
        assert status == "saved"
    finally:
        services.close()
    attempts = _attempts(tmp_path / "rec.db", RUN_ID)
    assert attempts[0].proposals_status == "pending"
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on fix-up"))
    result = _scan(tmp_path, tmp_path / "rec.db", "--run-id", RUN_ID)
    assert result.exit_code == 0, result.output
    assert f"already recorded for run '{RUN_ID}'" in result.output
    attempts = _attempts(tmp_path / "rec.db", RUN_ID)
    assert attempts[0].proposals_status == "saved"


def test_scan_run_id_skip_when_newer_run_stands(tmp_path: Path, monkeypatch) -> None:
    """An attempt superseded by a newer run's evidence is skipped, never rescanned."""
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output
    # A second attempt of the same run, recorded before the newer run lands.
    services = open_sqlite_services(path)
    try:
        rec = make_run_record(
            run_id=RUN_ID,
            table=TABLE,
            adapter="duckdb",
            evidence_cards=_result(TABLE).evidence_cards,
            total_columns=1,
        )
        second_attempt = services.runs.record_run(rec)
    finally:
        services.close()
    other = _scan(tmp_path, path, "--run-id", "run-2")
    assert other.exit_code == 0, other.output
    # Its evidence save lands after the newer run's: superseded.
    services = open_sqlite_services(path)
    try:
        assert services.runs.save_evidence(second_attempt) == "superseded"
    finally:
        services.close()
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on skip"))
    retry = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert retry.exit_code == 0, retry.output
    assert "a newer run stands" in retry.output
    assert "table(s) skipped" in retry.output
    # The newer run's recommendations stand; the skipped run applied none.
    assert len(_proposals(path)) == 1
    attempts = _attempts(path, RUN_ID)
    assert attempts[0].evidence_status == "superseded"


def test_scan_run_id_fresh_after_crash_and_pending(tmp_path: Path, monkeypatch) -> None:
    """A crash run and an evidence-pending run both rescan fresh."""
    calls = {"n": 0}

    def _counting(table):
        calls["n"] += 1
        return _result(table)

    _patch_pipeline_run(monkeypatch, _counting)
    # Separate stores: a newer different run having refreshed the
    # table would rightly skip the other job's retry.
    crash_path = tmp_path / "crash.db"
    services = open_sqlite_services(crash_path)
    try:
        services.runs.record_run(
            make_run_record(run_id="crashed", table=TABLE, adapter="duckdb", error="boom")
        )
    finally:
        services.close()
    crashed = _scan(tmp_path, crash_path, "--run-id", "crashed")
    assert crashed.exit_code == 0, crashed.output
    assert calls["n"] == 1
    assert len(_proposals(crash_path)) == 1
    pending_path = tmp_path / "pending.db"
    services = open_sqlite_services(pending_path)
    try:
        services.runs.record_run(make_run_record(run_id="pending", table=TABLE, adapter="duckdb"))
    finally:
        services.close()
    pending = _scan(tmp_path, pending_path, "--run-id", "pending")
    assert pending.exit_code == 0, pending.output
    assert calls["n"] == 2
    assert len(_proposals(pending_path)) == 1


def test_scan_resume_superseded_by_fresh_scan_keeps_newer(tmp_path: Path, monkeypatch) -> None:
    """Resume finishes the stored attempt: a fresh scan's KEEP is never rolled back."""
    from dataprune.services.scan_save import save_proposals_step as save_proposals_step_real

    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output

    save_calls = {"n": 0}

    def _interleaving(*args, **kwargs):
        save_calls["n"] += 1
        # The resume's call is the first to this name: the fresh path
        # goes through save_table_scan, not this name.
        if save_calls["n"] == 1:
            # A fresh scan lands between plan and save: it makes "a" KEEP.
            services = open_sqlite_services(path)
            try:
                keep_card = EvidenceCard(
                    column=ColumnMetadata(
                        name="a",
                        table=TABLE,
                        query_count=0,
                        created_date="2020-01-01",
                        data_type="VARCHAR",
                    ),
                    verdict=Verdict.KEEP,
                    checks=[],
                )
                fresh_rec = make_run_record(
                    run_id="run-fresh",
                    table=TABLE,
                    adapter="duckdb",
                    evidence_cards=[keep_card],
                    total_columns=1,
                )
                fresh = services.runs.record_run(fresh_rec)
                assert services.runs.save_evidence(fresh) == "saved"
                status, _ = save_proposals_step_real(
                    services.runs, services.recommendations, fresh, [keep_card]
                )
                assert status == "saved"
            finally:
                services.close()
        return save_proposals_step_real(*args, **kwargs)

    monkeypatch.setattr(service_scan_mod, "save_proposals_step", _interleaving)
    second = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    assert "superseded by a newer run" in second.output
    store = SqliteStore(path, read_only=True)
    try:
        rows = store.list(table=TABLE)
        assert len(rows) == 1 and rows[0].scan_verdict == "keep"
    finally:
        store.close()
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "superseded"


def test_scan_runs_export_after_resume(tmp_path: Path, monkeypatch) -> None:
    """A successful resume leaves one saved attempt that export accepts."""
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output
    second = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    exported = StrictCliRunner().invoke(
        cli, ["runs", "export", "--run-id", RUN_ID, "--store", str(path)]
    )
    assert exported.exit_code == 0, exported.output
    assert RUN_ID in exported.output


def test_scan_run_id_interrupted_job_retries(tmp_path: Path, monkeypatch) -> None:
    """A job interrupted before a later table's run row retries with the same config."""
    fail_t2 = {"on": True}

    def _behaviour(table):
        if table == "t2" and fail_t2["on"]:
            raise RuntimeError("t2 down")
        return _result(table)

    _patch_pipeline_run(monkeypatch, _behaviour)
    path = tmp_path / "rec.db"
    first = _scan_config(tmp_path, path, ["t1", "t2"], "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output
    fail_t2["on"] = False
    second = _scan_config(tmp_path, path, ["t1", "t2"], "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    assert "different table set" not in second.output
    assert f"already recorded for run '{RUN_ID}'" in second.output
    store = SqliteStore(path, read_only=True)
    try:
        assert len(store.list(table="t2")) == 1
    finally:
        store.close()


def test_scan_run_id_usage_failure_retry_converges(tmp_path: Path, monkeypatch) -> None:
    """A usage-source failure rescans: once the source recovers, the retry applies."""
    from dataprune.core.models import DataSourceFailure

    calls: list[str] = []

    def _behaviour(table):
        calls.append(table)
        result = _result(table)
        if len(calls) == 1:
            result.data_source_failures = [
                DataSourceFailure(check="usage", table=table, columns=["a"], cause="warehouse down")
            ]
        return result

    _patch_pipeline_run(monkeypatch, _behaviour)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output
    assert len(_proposals(path)) == 0
    attempts = _attempts(path, RUN_ID)
    assert attempts[0].proposals_status == "skipped"
    second = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    assert calls == [TABLE, TABLE]
    assert len(_proposals(path)) == 1


def test_scan_run_id_newer_attempt_resumes_and_moves_ledger(tmp_path: Path, monkeypatch) -> None:
    """An older attempt holding the ledger never makes the newer attempt done."""
    from dataprune.storage.contracts import RunKey

    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    services = open_sqlite_services(path)
    try:
        rec = make_run_record(
            run_id=RUN_ID,
            table=TABLE,
            adapter="duckdb",
            evidence_cards=_result(TABLE).evidence_cards,
            total_columns=1,
            evidence_fingerprint=_current_fingerprint(),
            dataprune_version=__version__,
            record_version=RUN_RECORD_VERSION,
        )
        stored = services.runs.record_run(rec)
        assert services.runs.save_evidence(stored) == "saved"
        status, _ = services.recommendations.apply_proposals(stored, rec.evidence_cards)
        assert status == "saved"
        services.runs.record_step(stored, "recommendations", "saved")
        # A newer attempt with saved evidence: it resumes and applies;
        # the ledger moves to it.
        newer = services.runs.record_run(rec)
        assert services.runs.save_evidence(newer) == "saved"
    finally:
        services.close()
    result = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert result.exit_code == 0, result.output
    assert f"already recorded for run '{RUN_ID}'" not in result.output
    attempts = _attempts(path, RUN_ID)
    assert [a.seq for a in attempts] == [newer.seq, stored.seq]
    assert attempts[0].proposals_status == "saved"
    assert attempts[1].proposals_status == "saved"
    services = open_sqlite_services(path, read_only=True)
    try:
        assert (
            services.recommendations.refreshed_run_seq(RunKey(RUN_ID, "duckdb", TABLE)) == newer.seq
        )
    finally:
        services.close()


def test_scan_run_id_done_fixup_repairs_failed_step(tmp_path: Path, monkeypatch) -> None:
    """A committed refresh whose step row failed converges, and emit accepts it."""
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    services = open_sqlite_services(path)
    try:
        rec = make_run_record(
            run_id=RUN_ID,
            table=TABLE,
            adapter="duckdb",
            evidence_cards=_result(TABLE).evidence_cards,
            total_columns=1,
        )
        stored = services.runs.record_run(rec)
        assert services.runs.save_evidence(stored) == "saved"
        status, _ = services.recommendations.apply_proposals(stored, rec.evidence_cards)
        assert status == "saved"
        services.runs.record_step(stored, "recommendations", "failed")
    finally:
        services.close()
    result = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert result.exit_code == 0, result.output
    attempts = _attempts(path, RUN_ID)
    assert attempts[0].proposals_status == "saved"
    emitted = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert emitted.exit_code == 0, emitted.output


def test_scan_resume_notifies_when_original_failed(tmp_path: Path, monkeypatch) -> None:
    """A resume retries the notification the original attempt failed to deliver."""
    notify_calls: list[str] = []
    notify_fail = {"on": True}
    orig_notify = scan_mod.notify_all

    def _notify(result, cfg, due, remedy_args=None):
        notify_calls.append("notify")
        if notify_fail["on"]:
            raise RuntimeError("webhook down")
        return orig_notify(result, cfg, due, remedy_args=remedy_args)

    monkeypatch.setattr(scan_mod, "notify_all", _notify)
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID, notify=True)
    assert first.exit_code == 1, first.output
    assert notify_calls == ["notify"]
    notify_fail["on"] = False
    second = _scan(tmp_path, path, "--run-id", RUN_ID, notify=True)
    assert second.exit_code == 0, second.output
    assert notify_calls == ["notify", "notify"]
    assert len(_proposals(path)) == 1


def test_scan_resume_does_not_notify_when_original_was_no_notify(
    tmp_path: Path, monkeypatch
) -> None:
    """A --no-notify original records no failure, so its resume does not notify."""
    notify_calls: list[str] = []
    orig_notify = scan_mod.notify_all
    monkeypatch.setattr(
        scan_mod,
        "notify_all",
        lambda *a, **k: notify_calls.append("notify") or orig_notify(*a, **k),
    )
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output
    second = _scan(tmp_path, path, "--run-id", RUN_ID, notify=True)
    assert second.exit_code == 0, second.output
    assert notify_calls == []
    assert len(_proposals(path)) == 1


def test_scan_same_key_apply_note(tmp_path: Path, monkeypatch) -> None:
    """A same-attempt repeat says already applied, not superseded by a newer run."""
    from dataprune.services.scan_save import RetryPlan

    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 0, first.output
    services = open_sqlite_services(path, read_only=True)
    try:
        [stored] = services.runs.runs_for_id(RUN_ID)
        evidence = services.runs.evidence_for_run(stored)
    finally:
        services.close()
    assert evidence is not None
    monkeypatch.setattr(
        service_scan_mod,
        "retry_plan",
        lambda *a, **k: RetryPlan(action="resume", stored=stored, evidence=evidence),
    )
    second = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    assert f"already applied for run '{RUN_ID}'" in second.output
    assert "superseded by a newer run" not in second.output
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "saved"


def test_scan_run_id_without_store_is_usage_error(tmp_path: Path, monkeypatch) -> None:
    """--run-id names a stored job: without a store it is a usage error."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    result = StrictCliRunner().invoke(
        cli, ["scan", "--adapter", "duckdb", "--table", "t1", "--run-id", RUN_ID, "--no-notify"]
    )
    assert result.exit_code == 2
    assert "--run-id needs a store" in result.output


def test_scan_dedupe_keeps_uncanonizable_names(tmp_path: Path, monkeypatch) -> None:
    """A name that fails to canonicalize is kept, so the loop fails it as today."""
    orig_canonical = table_identity.adapter_canonical_table_offline

    def _boom(adapter_name, table, options=None):
        if table in ("bad1", "bad2"):
            raise RuntimeError("cannot canonicalize")
        return orig_canonical(adapter_name, table, options)

    monkeypatch.setattr(table_identity, "adapter_canonical_table_offline", _boom)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    result = _scan_config(tmp_path, path, ["bad1", "bad2"])
    assert result.exit_code == 1, result.output
    assert "dropping duplicate table" not in result.output
    assert "Pipeline failed for table 'bad1'" in result.output
    assert "Pipeline failed for table 'bad2'" in result.output


def test_scan_dedupe_drops_duplicate_table(tmp_path: Path, monkeypatch) -> None:
    """The first listing wins; each dropped name prints one yellow warning."""
    calls: list[str] = []

    def _counting(table):
        calls.append(table)
        return _result(table)

    _patch_pipeline_run(monkeypatch, _counting)
    path = tmp_path / "rec.db"
    first = _scan_config(tmp_path, path, [TABLE, TABLE], "--run-id", RUN_ID)
    assert first.exit_code == 0, first.output
    assert calls == [TABLE]
    assert first.output.count(f"Warning: dropping duplicate table '{TABLE}'") == 1
    assert f"(already listed as '{TABLE}')" in first.output
    assert len(_proposals(path)) == 1
    # The retry sees the deduped set, so the refusal passes and the run is done.
    second = _scan_config(tmp_path, path, [TABLE, TABLE], "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    assert f"already recorded for run '{RUN_ID}'" in second.output
    assert calls == [TABLE]


def test_scan_run_id_rescans_when_config_changed_after_evidence_saved(
    tmp_path: Path, monkeypatch
) -> None:
    """Stored cards resume only under the inputs that produced them.

    The first attempt saves evidence with a PRUNE verdict for "a"
    and fails before its proposals land. The retry protects "a"
    in config: the stored PRUNE verdict must not apply. The table
    scans fresh, and the fresh KEEP verdict is what lands.
    """
    orig_apply = RecommendationService.apply_proposals
    apply_calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        apply_calls["n"] += 1
        if apply_calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    pipeline_calls: list[str] = []
    _patch_pipeline_by_protection(monkeypatch, pipeline_calls)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output
    assert pipeline_calls == [TABLE]
    assert len(_proposals(path)) == 0
    second = _scan_protecting_a(tmp_path, path, "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    # The retry read the warehouse again instead of resuming stored cards.
    assert pipeline_calls == [TABLE, TABLE]
    assert "scanning fresh instead of resuming" in second.output
    rows = _proposals(path)
    assert len(rows) == 1 and rows[0].scan_verdict == "keep"
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 2
    assert attempts[0].proposals_status == "saved"
    assert attempts[1].proposals_status == "failed"


def test_scan_run_id_resume_reports_stored_evidence_reuse(tmp_path: Path, monkeypatch) -> None:
    """A same-inputs retry resumes stored evidence and says so."""
    orig_apply = RecommendationService.apply_proposals
    apply_calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        apply_calls["n"] += 1
        if apply_calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert first.exit_code == 1, first.output
    # The retry never runs the pipeline: warehouse reads would raise here.
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on resume"))
    second = _scan(tmp_path, path, "--run-id", RUN_ID)
    assert second.exit_code == 0, second.output
    assert f"Resuming table '{TABLE}' from stored evidence" in second.output
    assert len(_proposals(path)) == 1
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "saved"


class _OptionsAdapter:
    """Adapter declaring one fingerprint-visible option."""

    option_specs = (OptionSpec(key="region"),)

    @classmethod
    def from_options(cls, options, table_name: str = ""):
        return cls()

    def canonical_table(self, table):
        return table

    def get_all_columns(self, table):
        return [SchemaColumn("a", Known("native"))]

    def get_column_usage(self, table, window_days):
        return [ColumnReport("a", table, Known(0), Known(date(2020, 1, 1)), Known("VARCHAR"))]

    def get_relation_name(self, table):
        return Unknown("no relation recorded for the table")

    def get_downstream_consumers(self, table, column):
        return Known([])

    def is_on_cleanup_list(self, table, column):
        return Known(False)

    def get_schema_warnings(self):
        return {}


def test_scan_run_id_resume_with_adapter_options_matches_stored_fingerprint(
    tmp_path: Path, monkeypatch
) -> None:
    """Save and retry fingerprints agree under non-empty adapter options.

    The stored record's fingerprint equals the shared helper's
    value for the retry's inputs, and the retry resumes. Either
    computation drifting alone breaks one of the two assertions.
    """
    monkeypatch.setitem(ADAPTER_REGISTRY, "optfake", _OptionsAdapter)
    orig_apply = RecommendationService.apply_proposals
    apply_calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        apply_calls["n"] += 1
        if apply_calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    config_dict = {
        "adapter": {"type": "optfake"},
        "tables": [{"name": TABLE}],
        "circuit_breaker": {"max_prune_fraction": 1.0},
    }
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(yaml.safe_dump(config_dict))
    path = tmp_path / "rec.db"
    scan_args = [
        "scan",
        "--config",
        str(config_path),
        "--no-notify",
        "--store",
        str(path),
        "--run-id",
        RUN_ID,
        "--adapter-option",
        "region=eu",
    ]
    first = StrictCliRunner().invoke(cli, scan_args)
    assert first.exit_code == 1, first.output
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    expected_cfg = DataPruneConfig.model_validate(config_dict)
    expected_cfg, _, _, _ = apply_lineage_guard_default(expected_cfg, "optfake")
    expected = evidence_fingerprint_for("optfake", TABLE, {"region": "eu"}, expected_cfg)
    assert attempts[0].record.evidence_fingerprint == expected
    # The retry never runs the pipeline: warehouse reads would raise here.
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on resume"))
    second = StrictCliRunner().invoke(cli, scan_args)
    assert second.exit_code == 0, second.output
    assert f"Resuming table '{TABLE}' from stored evidence" in second.output
    assert len(_attempts(path, RUN_ID)) == 1
    assert len(_proposals(path)) == 1


def test_scan_run_id_with_tampered_row_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A run row disagreeing with its record refuses the resume, with no traceback."""
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    args = [
        "scan",
        "--config",
        _config(tmp_path, [TABLE]),
        "--store",
        str(path),
        "--no-notify",
        "--run-id",
        RUN_ID,
    ]
    first = cli_runner.invoke(cli, args)
    assert_ok(first)
    conn = sqlite3.connect(path)
    try:
        conn.execute("UPDATE scan_runs SET prunable_count = 999")
        conn.commit()
    finally:
        conn.close()
    second = cli_runner.invoke(cli, args)
    assert_refused(second, code=2, message="has a corrupt stored run")
    assert "prunable_count" in second.stderr


def test_unknown_build_rescans_instead_of_resuming(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """With an unidentifiable build, --run-id rescans, never resumes."""
    monkeypatch.setattr(dataprune, "build_id", lambda *a, **k: None, raising=False)
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    args = [
        "scan",
        "--config",
        _config(tmp_path, [TABLE]),
        "--store",
        str(path),
        "--no-notify",
        "--run-id",
        RUN_ID,
    ]
    first = cli_runner.invoke(cli, args)
    assert_refused(first, message="Failed to propose recommendations")
    # A resume would reuse the stored attempt; a rescan runs the
    # pipeline again and notes that inputs changed.
    second = cli_runner.invoke(cli, args)
    assert_ok(second)
    text = " ".join(second.stdout.split())
    assert (
        "Inputs changed for table 't1' (run 'run-1'); "
        "scanning fresh instead of resuming stored evidence." in text
    )

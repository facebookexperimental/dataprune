# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan save-step and table-failure branches: exit code, step status, stream.

Each test drives the real CLI scan with one injected failure and
asserts the failure the scan records: the exit code, the stored
step status, and the stderr line. No test asserts full wording.
"""

from __future__ import annotations

import errno
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

import dataprune.cli.commands.scan as scan_mod
import dataprune.core.table_identity as table_identity
import dataprune.services.scan as service_scan_mod
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import AdapterError
from dataprune.cli.app import cli, open_sqlite_services
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService
from dataprune.storage.contracts import RunKey, StorageError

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


def _scan_args(tmp_path: Path, path: Path, *extra: str) -> list[str]:
    """Scan arguments for one table, through the resolved config and store."""
    return [
        "scan",
        "--config",
        _config(tmp_path, [TABLE]),
        "--store",
        str(path),
        "--no-notify",
        *extra,
    ]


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


def test_canonical_value_error_becomes_adapter_error_and_fails_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A canonical hook raising ValueError fails the table as an adapter error."""
    orig_canonical = table_identity.adapter_canonical_table_offline

    def _boom(adapter_name, table, options=None):
        if table == TABLE:
            raise ValueError("not a table name")
        return orig_canonical(adapter_name, table, options)

    monkeypatch.setattr(table_identity, "adapter_canonical_table_offline", _boom)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert result.exit_code == 1, result.stdout
    assert "Pipeline failed for table 't1'" in result.stderr
    assert "not a table name" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    assert _attempts(path, RUN_ID) == []


def test_stored_table_listing_failure_fails_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A store listing failure fails the table as a store-read adapter error."""

    def _locked(self, adapter=None):
        raise StorageError("store locked")

    monkeypatch.setattr(RecommendationService, "recommendation_tables", _locked)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path))
    assert result.exit_code == 1, result.stdout
    assert "Pipeline failed for table 't1'" in result.stderr
    assert "could not be read" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    assert _attempts(path, RUN_ID) == []


def _seed_failed_proposals(cli_runner, tmp_path: Path, path: Path, monkeypatch) -> None:
    """One scan whose proposals step fails: evidence saved, proposals failed."""
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    _patch_pipeline_run(monkeypatch, _result)
    first = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert first.exit_code == 1, first.stdout
    assert "Failed to propose recommendations" in first.stderr
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "failed"


def test_resume_proposals_failure_fails_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A resume whose proposals step fails reports the step and keeps it failed."""
    path = tmp_path / "rec.db"
    _seed_failed_proposals(cli_runner, tmp_path, path, monkeypatch)

    def _down(*args, **kwargs):
        raise RuntimeError("proposals store down")

    monkeypatch.setattr(service_scan_mod, "save_proposals_step", _down)
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on resume"))
    second = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert second.exit_code == 1, second.stdout
    assert "Failed to propose recommendations" in second.stderr
    assert "Traceback" not in second.stdout + second.stderr
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "failed"


def test_build_run_record_failure_fails_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A run-record build failure fails the table before anything is saved."""

    def _boom(self, *args, **kwargs):
        raise RuntimeError("record build down")

    monkeypatch.setattr(DataPrunePipeline, "build_run_record", _boom)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert result.exit_code == 1, result.stdout
    assert "Failed to record run for 't1'" in result.stderr
    assert "record build down" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    assert _attempts(path, RUN_ID) == []


def test_save_table_scan_failure_fails_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A run-row save failure fails the table before anything is saved."""

    def _down(*args, **kwargs):
        raise RuntimeError("save down")

    monkeypatch.setattr(service_scan_mod, "save_table_scan", _down)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert result.exit_code == 1, result.stdout
    assert "Failed to save run record for 't1'" in result.stderr
    assert "save down" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    assert _attempts(path, RUN_ID) == []


def test_proposals_outcome_failure_records_failed_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A proposals step failure records the step failed and fails the scan."""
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
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert result.exit_code == 1, result.stdout
    assert "Failed to propose recommendations" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "failed"
    assert len(_proposals(path)) == 0


def test_evidence_outcome_failure_records_failed_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """An evidence step failure records the step failed and fails the scan."""

    def _down(self, stored):
        raise RuntimeError("evidence store down")

    monkeypatch.setattr(RunService, "_save_evidence_in_log", _down)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert result.exit_code == 1, result.stdout
    assert "Failed to save evidence for 't1'" in result.stderr
    assert "evidence store down" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].evidence_status == "failed"


def test_done_fixup_failure_fails_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A failed done-fixup step-row append fails the table and keeps the step failed."""
    orig_record_step = RunService.record_step

    def _failing_recommendations_step(self, run, step, status):
        if step == "recommendations":
            raise RuntimeError("step row down")
        return orig_record_step(self, run, step, status)

    monkeypatch.setattr(RunService, "record_step", _failing_recommendations_step)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert first.exit_code == 1, first.stdout
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "failed"
    services = open_sqlite_services(path, read_only=True)
    try:
        assert (
            services.recommendations.refreshed_run_seq(RunKey(RUN_ID, "duckdb", TABLE))
            == attempts[0].seq
        )
    finally:
        services.close()
    # The retry plan is "done": the ledger names this attempt, so the
    # scan appends the step row instead of rescanning.
    _patch_pipeline_run(monkeypatch, RuntimeError("warehouse read on retry"))
    second = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert second.exit_code == 1, second.stdout
    assert "Failed to append the recommendations step for 't1'" in second.stderr
    assert "step row down" in second.stderr
    assert "Scan again." in second.stderr
    assert "Traceback" not in second.stdout + second.stderr
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "failed"


def _proposals(path: Path):
    store = SqliteStore(path, read_only=True)
    try:
        return store.list(table=TABLE)
    finally:
        store.close()


def test_unroundtrippable_record_fails_save_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A record the reader rejects fails the save with the field named, storing nothing."""

    def _bad(table: str) -> PipelineResult:
        res = _result(table)
        res.warnings = {"owner": 5}
        return res

    _patch_pipeline_run(monkeypatch, _bad)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert_refused(result, message="field 'warnings' is invalid")
    assert "Failed to save run record for 't1'" in result.stderr
    assert "This is a bug in DataPrune or a plugin and recurs on every scan" in result.stderr
    assert "Scan again" not in result.stderr
    assert (
        "run record not saved: a bug in DataPrune or a plugin "
        "(field 'warnings'); report it" in result.stderr
    )
    assert "scan again" not in result.stderr
    assert _attempts(path, RUN_ID) == []


def test_unroundtrippable_evidence_fails_save_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A payload the reader rejects fails the evidence save with the field named."""

    def _bad(table: str) -> PipelineResult:
        res = _result(table)
        res.evidence_cards[0].checks.append(
            GuardCheckDetail(guard="freshness", passed="yes", reason="stale", metadata={})
        )
        return res

    _patch_pipeline_run(monkeypatch, _bad)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path, "--run-id", RUN_ID))
    assert_refused(result, message="field 'evidence_cards' is invalid")
    assert "Failed to save evidence for 't1'" in result.stderr
    assert "This is a bug in DataPrune or a plugin and recurs on every scan" in result.stderr
    assert "Scan again" not in result.stderr
    assert (
        "evidence not saved: a bug in DataPrune or a plugin "
        "(field 'evidence_cards'); report it" in result.stderr
    )
    assert "scan again" not in result.stderr


class _ExplodingSchemaAdapter(DuckDBAdapter):
    """Schema provider that crashes the run in the discover stage."""

    def get_all_columns(self, table):
        raise RuntimeError("simulated provider crash mid-scan")


def _patch_save_table_scan_enospc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail crash-record saves with ENOSPC; successful saves pass through."""
    orig = scan_mod.save_table_scan

    def _guarded(runs, recs, rec, **kwargs):
        if rec.table == TABLE and rec.error:
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig(runs, recs, rec, **kwargs)

    monkeypatch.setattr(scan_mod, "save_table_scan", _guarded)


def _crash_with_failed_record(table: str):
    """A pipeline crash whose crash record failed with ENOSPC.

    A ``_patch_pipeline_run`` behaviour: the table is ignored.
    The real crash path attaches the record failure to the
    re-raised error (covered at the pipeline level); the scan
    services arm reads that attachment and warns.
    """
    from dataprune.core.runs import attach_crash_record_failure

    err = AdapterError("RuntimeError: simulated provider crash mid-scan")
    err.__cause__ = RuntimeError("simulated provider crash mid-scan")
    attach_crash_record_failure(err, OSError(errno.ENOSPC, "No space left on device"))
    return err


def _latest_record(path: Path):
    services = open_sqlite_services(path, read_only=True)
    try:
        latest = services.runs.latest_run("duckdb", TABLE)
    finally:
        services.close()
    assert latest is not None
    return latest.record


def test_crash_record_failure_through_sink_attaches_enospc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash record the save sink fails attaches ENOSPC to the crash."""
    from dataprune.core.runs import crash_record_failure

    _patch_save_table_scan_enospc(monkeypatch)
    sink = scan_mod._TableSaveSink(SimpleNamespace(runs=object(), recommendations=object()))
    pipe = DataPrunePipeline(
        usage_provider=DuckDBAdapter(table_name=TABLE),
        schema_provider=_ExplodingSchemaAdapter(table_name=TABLE),
        run_store=sink,
        config=DataPruneConfig(),
    )

    with pytest.raises(RuntimeError, match="simulated provider crash") as exc_info:
        pipe.run(TABLE)

    assert crash_record_failure(exc_info.value) == ("OSError: [Errno 28] No space left on device")


def test_crash_record_failure_warns_with_latest_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A crash whose record failed warns, naming the stored run emit uses."""
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    seeded = cli_runner.invoke(cli, _scan_args(tmp_path, path))
    assert_ok(seeded)
    seed = _latest_record(path)

    _patch_pipeline_run(monkeypatch, _crash_with_failed_record)
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path))

    assert_refused(result, code=1, message="Pipeline failed for table 't1'")
    expected = (
        "Warning: the crash of table 't1' was not recorded "
        "(OSError: [Errno 28] No space left on device); "
        f"the store's latest run for it is still {seed.run_id} "
        f"(recorded {seed.recorded_at}), so emit and evidence will use that run."
    )
    assert expected in result.stderr
    assert result.stderr.index("Pipeline failed for table 't1'") < result.stderr.index(
        "was not recorded"
    )
    assert _latest_record(path).run_id == seed.run_id


def test_crash_record_failure_without_stored_run_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A crash whose record failed warns that no stored run exists."""
    _patch_pipeline_run(monkeypatch, _crash_with_failed_record)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path))

    assert_refused(result, code=1, message="Pipeline failed for table 't1'")
    expected = (
        "Warning: the crash of table 't1' was not recorded "
        "(OSError: [Errno 28] No space left on device); "
        "the store holds no run for it."
    )
    assert expected in result.stderr
    assert result.stderr.index("Pipeline failed for table 't1'") < result.stderr.index(
        "was not recorded"
    )


def test_crash_record_failure_with_unreadable_latest_run_warns_bare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A crash whose record failed warns bare when the latest-run read fails."""
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    seed = cli_runner.invoke(cli, _scan_args(tmp_path, path))
    assert_ok(seed)

    def _unreadable(self, adapter, table):
        raise StorageError("store gone")

    monkeypatch.setattr(RunService, "latest_run", _unreadable)
    _patch_pipeline_run(monkeypatch, _crash_with_failed_record)
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path))

    assert_refused(result, code=1, message="Pipeline failed for table 't1'")
    expected = (
        "Warning: the crash of table 't1' was not recorded "
        "(OSError: [Errno 28] No space left on device)."
    )
    assert expected in result.stderr
    assert "the store holds no run" not in result.stderr


def test_successful_scan_has_no_crash_record_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A scan that saves its run prints no crash-record warning."""
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path))

    assert_ok(result)
    assert "was not recorded" not in result.stderr


def test_crash_without_record_failure_prints_no_crash_record_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A crash with no attached record failure prints no new warning."""
    _patch_pipeline_run(monkeypatch, lambda table: AdapterError("boom"))
    path = tmp_path / "rec.db"
    result = cli_runner.invoke(cli, _scan_args(tmp_path, path))

    assert_refused(result, code=1, message="Pipeline failed for table 't1'")
    assert "was not recorded" not in result.stderr


def test_read_only_scan_build_gets_no_crash_sink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read-only scan build leaves the pipeline with no crash sink.

    A crash then never reaches the save path, attaches no record
    failure, and so prints no unrecorded-crash warning.
    """
    from dataprune.core.runs import crash_record_failure

    calls = []
    orig = scan_mod.save_table_scan

    def _spy(runs, recs, rec, **kwargs):
        calls.append(rec)
        return orig(runs, recs, rec, **kwargs)

    monkeypatch.setattr(scan_mod, "save_table_scan", _spy)
    services = SimpleNamespace(recommendations=object())
    pipe = scan_mod._build_scan_pipeline(
        _ExplodingSchemaAdapter(table_name=TABLE),
        None,
        DataPruneConfig(),
        services,
        None,
        {},
        read_only=True,
    )

    assert pipe.run_store is None
    with pytest.raises(RuntimeError, match="simulated provider crash") as exc_info:
        pipe.run(TABLE)
    assert calls == []
    assert crash_record_failure(exc_info.value) is None

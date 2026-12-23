# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the record step — build_run_record plus save_table_scan, its pipeline wiring, and the CLI flag."""

from __future__ import annotations

import ast
import json
from dataclasses import replace

import pytest
from helpers import TESTS_DIR, _write_config
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli, open_sqlite_services
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import FunnelStage, PipelineResult
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RunRecord, new_run_id
from dataprune.services.scan_save import save_table_scan

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_result(table: str = "test_table", halted: bool = False) -> PipelineResult:
    return PipelineResult(
        table=table,
        total_columns=10,
        funnel=[
            FunnelStage(name="discovered", count=10, columns=["a", "b"]),
            FunnelStage(name="usage_passed", count=4, columns=["a"]),
            FunnelStage(name="final_prunable", count=2, columns=["a", "b"]),
        ],
        prunable=["col_a", "col_b"],
        kept=["col_c"],
        needs_review=["contact_email"],
        halted=halted,
        halt_reason="circuit breaker tripped: 60.0% > 30.0%" if halted else None,
    )


# ---------------------------------------------------------------------------
# RunRecord
# ---------------------------------------------------------------------------


def test_record_captures_every_required_field():
    result = _make_result()
    rec = RunRecord.from_result(result, run_id="run123", adapter="duckdb")

    assert rec.run_id == "run123"
    assert rec.table == "test_table"
    assert rec.adapter == "duckdb"
    assert rec.recorded_at  # ISO 8601, generated
    assert rec.funnel == {"discovered": 10, "usage_passed": 4, "final_prunable": 2}
    assert rec.prunable == ["col_a", "col_b"]
    assert rec.halted is False
    assert rec.halt_reason is None


def _from_dict_roundtrip(rec: RunRecord) -> RunRecord:
    """from_dict roundtrip: evidence-only fields (cards, stages, kept) travel
    via the evidence row, so from_dict drops them and the comparison restores them."""
    rebuilt = RunRecord.from_dict(rec.to_dict())
    return replace(
        rebuilt,
        evidence_cards=rec.evidence_cards,
        funnel_stages=rec.funnel_stages,
        kept=rec.kept,
    )


def test_record_roundtrips_through_dict():
    rec = RunRecord.from_result(_make_result(halted=True), run_id="r1", adapter="duckdb")
    assert _from_dict_roundtrip(rec) == rec


def test_v3_record_still_decodes():
    """A v3 row decodes; its retired file keys are dropped, never re-encoded."""
    data = {
        "run_id": "old",
        "recorded_at": "2026-08-12T00:00:00+00:00",
        "table": "test_table",
        "adapter": "duckdb",
        "funnel": {"discovered": 10},
        "prunable": ["a"],
        "record_version": 3,
        "keep_alive_file": "old.json",
        "keep_alive_file_existed": True,
        "keep_alive_fingerprint": "missing",
        "keep_alive_repo_type": "file",
        "keep_alive_location_digest": "digest",
        "matcher_context_digest": "digest",
    }
    rec = RunRecord.from_dict(data)
    assert rec.record_version == 3
    assert rec.table == "test_table"
    assert rec.prunable == ["a"]
    encoded = rec.to_dict()
    assert not [key for key in encoded if "keep_alive" in key or key == "matcher_context_digest"]


def test_older_build_refuses_v4_record(monkeypatch):
    """A build pinned at version 3 refuses a current record as too new."""
    import dataprune.core.runs as runs_mod
    from dataprune.core.runs import RunRecordTooNewError

    rec = RunRecord.from_result(_make_result(), run_id="r1", adapter="duckdb")
    assert rec.record_version == 4
    monkeypatch.setattr(runs_mod, "RUN_RECORD_VERSION", 3)
    with pytest.raises(RunRecordTooNewError):
        RunRecord.from_dict(rec.to_dict())


def test_record_does_not_alias_result_lists():
    """Mutating the result afterwards must not rewrite an already-built record."""
    result = _make_result()
    rec = RunRecord.from_result(result, run_id="r1", adapter="duckdb")
    result.prunable.append("col_z")
    assert rec.prunable == ["col_a", "col_b"]


def test_new_run_id_is_unique():
    assert new_run_id() != new_run_id()


# ---------------------------------------------------------------------------
# Pipeline wiring
# ---------------------------------------------------------------------------


def test_pipeline_module_imports_the_protocol_not_the_concrete_store():
    """Acceptance: pipeline.py must never name a concrete store."""
    repo_root = TESTS_DIR.parent
    source = (repo_root / "src" / "dataprune" / "core" / "pipeline.py").read_text()
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        is_runs_import = isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "dataprune.core.runs",
        )
        if is_runs_import or isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)  # type: ignore[attr-defined]

    assert "RunRecorder" in imported
    assert "JsonlTrackingStore" not in imported
    assert "JsonlTrackingStore" not in source


def test_recording_is_off_by_default(small_adapter):
    pipeline = DataPrunePipeline(
        usage_provider=small_adapter,
        schema_provider=small_adapter,
        config=DataPruneConfig(table="test_table"),
    )
    assert pipeline.run_store is None


def _save_built_record(services, pipeline, result):
    """Save a pipeline-built record through the services path."""
    outcome = save_table_scan(
        services.runs,
        services.recommendations,
        pipeline.build_run_record(result),
    )
    assert outcome.failed_step is None, outcome.error
    return outcome


def test_built_record_saved_through_services(tmp_path, small_adapter):
    pipeline = DataPrunePipeline(
        usage_provider=small_adapter,
        schema_provider=small_adapter,
        config=DataPruneConfig(table="test_table", adapter={"type": "duckdb"}),
        run_id="fixed-run",
    )
    services = open_sqlite_services(tmp_path / "rec.db")
    try:
        _save_built_record(services, pipeline, pipeline.run("test_table"))
        stored = services.runs.latest_run("duckdb", "test_table")
    finally:
        services.close()
    assert stored is not None
    assert stored.record.run_id == "fixed-run"
    assert stored.record.table == "test_table"
    assert stored.record.adapter == "duckdb"
    assert stored.record.funnel["discovered"] > 0


def test_one_run_id_is_shared_across_tables(tmp_path, small_adapter):
    pipeline = DataPrunePipeline(
        usage_provider=small_adapter,
        schema_provider=small_adapter,
        config=DataPruneConfig(table="test_table"),
    )
    services = open_sqlite_services(tmp_path / "rec.db")
    try:
        for table in ("test_table", "other_table"):
            _save_built_record(services, pipeline, pipeline.run(table))
        run_ids = set()
        tables = set()
        for table in ("test_table", "other_table"):
            stored = services.runs.latest_run("duckdb", table)
            assert stored is not None
            run_ids.add(stored.record.run_id)
            tables.add(stored.record.table)
    finally:
        services.close()
    assert len(run_ids) == 1
    assert tables == {"test_table", "other_table"}


def test_caller_owns_recording(tmp_path, small_adapter):
    """Recording is owned by the caller (cli/app.py), not the pipeline.

    Running alone writes nothing — the caller decides when to save.
    When the caller saves, grouping stays intact: same run_id,
    distinct tables.
    """
    cfg = DataPruneConfig(tables=[{"name": "test_table"}, {"name": "other_table"}])
    pipeline = DataPrunePipeline(
        usage_provider=small_adapter,
        schema_provider=small_adapter,
        config=cfg,
    )
    services = open_sqlite_services(tmp_path / "rec.db")
    try:
        results = [pipeline.run(table) for table in ("test_table", "other_table")]
        for table in ("test_table", "other_table"):
            assert services.runs.latest_run("duckdb", table) is None
        assert {r.table for r in results} == {"test_table", "other_table"}
        for result in results:
            _save_built_record(services, pipeline, result)
        run_ids = set()
        tables = set()
        for table in ("test_table", "other_table"):
            stored = services.runs.latest_run("duckdb", table)
            assert stored is not None
            run_ids.add(stored.record.run_id)
            tables.add(stored.record.table)
    finally:
        services.close()
    assert tables == {"test_table", "other_table"}
    assert len(run_ids) == 1


# ---------------------------------------------------------------------------
# Acceptance: a halted run is still recorded
# ---------------------------------------------------------------------------


def test_halted_run_is_still_recorded(tmp_path, small_adapter):
    cfg = DataPruneConfig(table="test_table")
    cfg.circuit_breaker.enabled = True
    cfg.circuit_breaker.max_prune_fraction = 0.0  # trip on any prunable column
    pipeline = DataPrunePipeline(
        usage_provider=small_adapter,
        schema_provider=small_adapter,
        config=cfg,
    )
    result = pipeline.run("test_table")
    assert result.halted is True
    services = open_sqlite_services(tmp_path / "rec.db")
    try:
        _save_built_record(services, pipeline, result)
        stored = services.runs.latest_run("duckdb", "test_table")
    finally:
        services.close()
    assert stored is not None
    assert stored.record.halted is True
    assert stored.record.halt_reason
    assert "circuit_breaker_tripped" in stored.record.funnel


# ---------------------------------------------------------------------------
# Blocking defect: run record must distinguish "checked" vs "never checked"
# ---------------------------------------------------------------------------


def test_record_distinguishes_not_evaluated_guard():
    """A record from a run where lineage was NOT EVALUATED must be byte-distinct
    from one where lineage ran.

    With lineage service down, guard reports '500 cols unchecked'
    and persisted record was BYTE IDENTICAL to a healthy run. Lineage
    defaults OFF and every DuckDB scan yields warnings['lineage'], so every
    record silently dropped that fact. The tracking store is the durable audit
    trail and the emitter reads these records — unchecked must not be treated
    as cleared.

    Design choice (c) both — structural flag plus message:
    * warnings dict keeps reason text for audit.
    * not_evaluated list is stable flag for emitter (membership check without
      parsing prose).
    Records without the new fields read back via leniency as empty.
    """
    base_result = _make_result("test_table")

    # Healthy run — no warnings, guard evaluated
    healthy = PipelineResult(
        table=base_result.table,
        total_columns=base_result.total_columns,
        funnel=base_result.funnel,
        prunable=base_result.prunable,
        kept=base_result.kept,
        needs_review=base_result.needs_review,
        halted=False,
        warnings={},
        guard_metadata={
            "lineage": {"enabled": True, "evaluated": True},
            "keep_alive": {"enabled": True, "evaluated": True},
        },
    )
    rec_healthy = RunRecord.from_result(healthy, run_id="run1", adapter="duckdb")

    # Degraded run — lineage NOT EVALUATED (service down or disabled OFF)
    degraded = PipelineResult(
        table=base_result.table,
        total_columns=base_result.total_columns,
        funnel=base_result.funnel,
        prunable=base_result.prunable,
        kept=base_result.kept,
        needs_review=base_result.needs_review,
        halted=False,
        warnings={
            "lineage": "lineage guard disabled — no real lineage source; lineage NOT EVALUATED",
        },
        guard_metadata={
            "lineage": {"enabled": False, "evaluated": False},
            "keep_alive": {"enabled": True, "evaluated": True},
        },
    )
    rec_degraded = RunRecord.from_result(degraded, run_id="run1", adapter="duckdb")

    # Must be distinguishable — both via structured field and full dict
    assert rec_healthy.warnings == {}
    assert rec_degraded.warnings != {}
    assert "lineage" in rec_degraded.warnings
    assert "lineage" in rec_degraded.not_evaluated
    assert "lineage" not in rec_healthy.not_evaluated

    # Byte-distinct on disk (JSONL) — the original bug was BYTE IDENTICAL
    json_healthy = json.dumps(rec_healthy.to_dict(), sort_keys=True)
    json_degraded = json.dumps(rec_degraded.to_dict(), sort_keys=True)
    assert json_healthy != json_degraded

    # Round-trips preserve the distinction
    assert _from_dict_roundtrip(rec_healthy) == rec_healthy
    assert _from_dict_roundtrip(rec_degraded) == rec_degraded

    # Record without new fields — leniency: defaults to empty, not crash
    old_dict = {
        "run_id": "old",
        "recorded_at": "2026-08-12T00:00:00+00:00",
        "table": "test_table",
        "adapter": "duckdb",
        "funnel": {"discovered": 10},
        "prunable": ["a"],
        "record_version": 1,
    }
    rec_old = RunRecord.from_dict(old_dict)
    assert rec_old.warnings == {}
    assert rec_old.not_evaluated == []
    assert rec_old.record_version == 1

    # The record version itself is required, not defaulted.
    missing_version = {k: v for k, v in old_dict.items() if k != "record_version"}
    with pytest.raises(TypeError, match="record_version is required"):
        RunRecord.from_dict(missing_version)


def test_record_missing_evaluated_flag_is_not_evaluated():
    """Guard metadata without the evaluated flag counts as not evaluated."""
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
        prunable=["a"],
        guard_metadata={"usage": {"enabled": True}},
    )
    rec = RunRecord.from_result(result, run_id="r", adapter="fake")
    assert rec.not_evaluated == ["usage"]


def test_record_missing_evaluated_flag_clears_cleanup_path():
    """A guard without the evaluated flag does not vouch for the cleanup path."""
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
        prunable=["a"],
        guard_metadata={"cleanup_list": {}},
    )
    rec = RunRecord.from_result(
        result,
        run_id="r",
        adapter="fake",
        cleanup_list_path="lists/cleanup",
    )
    assert rec.cleanup_list_path is None


def test_record_with_provider_error_also_not_evaluated():
    """Provider errors (e.g. keep_alive get_tags failed) also count as not fully evaluated.

    The emitter must not treat columns as cleared when keep-alive check errored.
    """
    result = _make_result()
    result.warnings = {
        "keep_alive": "keep-alive provider not wired — guard enabled but allows all",
        "keep_alive_provider_errors": "1 provider error(s): get_keep_alive_tags failed",
    }
    # not_evaluated comes from the structural flag each guard sets, not from
    # warning-key parsing: a guard that ran fine but printed an
    # advisory must stay evaluated, and a disabled guard must not be assumed
    # to have run. An unwired keep-alive provider allows every column through
    # without checking, so it reports evaluated=False.
    result.guard_metadata = {
        "keep_alive": {"enabled": True, "evaluated": False},
        "lineage": {"enabled": False, "evaluated": False},
    }
    rec = RunRecord.from_result(result, run_id="r1", adapter="duckdb")
    assert "keep_alive" in rec.not_evaluated
    # Both warning keys preserved for audit
    assert "keep_alive" in rec.warnings
    assert "keep_alive_provider_errors" in rec.warnings


def test_from_dict_rejects_wrong_types_for_new_and_old_string_fields(tmp_path):
    """from_dict must validate table/adapter/run_id/timestamp, not just funnel/prunable.

    Previously {"table": ["not","a","string"]} round-tripped.
    """
    base = RunRecord.from_result(_make_result(), run_id="r1", adapter="duckdb").to_dict()

    for field in ("table", "adapter", "run_id", "recorded_at"):
        bad = dict(base)
        bad[field] = ["not", "a", "string"]
        with pytest.raises(TypeError, match=field):
            RunRecord.from_dict(bad)

    # New fields also validated
    bad_warnings = dict(base)
    bad_warnings["warnings"] = ["not", "a", "dict"]
    with pytest.raises(TypeError, match="warnings"):
        RunRecord.from_dict(bad_warnings)

    bad_not_eval = dict(base)
    bad_not_eval["not_evaluated"] = "not a list"
    with pytest.raises(TypeError, match="not_evaluated"):
        RunRecord.from_dict(bad_not_eval)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_without_a_store_records_nothing(tmp_path):
    cfg_path = _write_config(tmp_path)
    result = StrictCliRunner().invoke(cli, ["scan", "--config", str(cfg_path), "--no-notify"])
    assert result.exit_code == 0, result.output
    assert not list(tmp_path.glob("*.db"))


def test_cli_store_flag_records_the_run(tmp_path):
    from store_harness import SqliteStore

    cfg_path = _write_config(tmp_path)
    out = tmp_path / "rec.db"
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(cfg_path), "--store", str(out)],
    )
    assert result.exit_code == 0, result.output

    store = SqliteStore(out, read_only=True)
    try:
        stored = store.latest_run("duckdb", "test_table")
        assert stored is not None
        assert stored.record.table == "test_table"
        assert stored.record.adapter == "duckdb"
        assert stored.record.funnel
    finally:
        store.close()


def test_cli_no_notify_skips_notification_but_still_records(tmp_path):
    """Acceptance: the two must be independent."""
    from store_harness import SqliteStore

    cfg_path = _write_config(tmp_path)
    out = tmp_path / "rec.db"
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(cfg_path), "--no-notify", "--store", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert "skipping notifications" in result.output
    assert "[notify:stdout]" not in result.output
    store = SqliteStore(out, read_only=True)
    try:
        assert store.latest_run("duckdb", "test_table") is not None
    finally:
        store.close()


def test_cli_records_a_halted_run_and_still_exits_4(tmp_path):
    from store_harness import SqliteStore

    cfg_path = _write_config(tmp_path)
    cfg_path.write_text(
        cfg_path.read_text().replace("max_prune_fraction: 0.99", "max_prune_fraction: 0.0"),
    )
    out = tmp_path / "rec.db"
    result = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(cfg_path), "--no-notify", "--store", str(out)],
    )
    assert result.exit_code == 4, result.output

    store = SqliteStore(out, read_only=True)
    try:
        stored = store.latest_run("duckdb", "test_table")
        assert stored is not None
        assert stored.record.halted is True
        assert stored.record.halt_reason
    finally:
        store.close()


def test_cli_survives_a_failing_store(tmp_path, monkeypatch):
    """A store failure fails the scan: emit would read the previous run."""
    from dataprune.services.runs import RunService

    def _boom(self, rec):
        raise OSError("disk on fire")

    monkeypatch.setattr(RunService, "record_run", _boom)
    cfg_path = _write_config(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg_path),
            "--no-notify",
            "--store",
            str(tmp_path / "rec.db"),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Failed to save run record" in result.output
    assert "previous run" in result.output


def test_cli_records_across_successive_scans(tmp_path):
    from store_harness import SqliteStore

    cfg_path = _write_config(tmp_path)
    out = tmp_path / "rec.db"
    runner = StrictCliRunner()
    for _ in range(3):
        res = runner.invoke(
            cli,
            ["scan", "--config", str(cfg_path), "--no-notify", "--store", str(out)],
        )
        assert res.exit_code == 0, res.output

    store = SqliteStore(out, read_only=True)
    try:
        runs = store.list_runs()
        assert len(runs) == 3
        assert len({r.record.run_id for r in runs}) == 3  # distinct invocations
    finally:
        store.close()


def test_store_run_errors_derive_from_the_internal_base() -> None:
    """Stored-run, record and evidence errors are internal errors, never ValueErrors."""
    from dataprune.core.runs import (
        EvidenceTooNewError,
        EvidenceUndecodableError,
        RecordInvalidError,
        StoredRunError,
    )
    from dataprune.errors import DataPruneError

    for error in (
        StoredRunError,
        RecordInvalidError,
        EvidenceUndecodableError,
        EvidenceTooNewError,
    ):
        assert issubclass(error, DataPruneError)
        assert not issubclass(error, ValueError)

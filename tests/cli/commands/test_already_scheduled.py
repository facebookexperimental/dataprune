# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""ALREADY_SCHEDULED verdict for columns the cleanup list already covers.

A column the cleanup-list guard finds on the list is being removed
already: it gets its own verdict, distinct from KEEP, and is excluded
from prune candidates, review proposals, and emit output.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from guard_contexts import make_guard_context
from helpers import make_column
from rich.console import Console

from dataprune.adapters.protocols import Known, SourceValue
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.models import ColumnMetadata, PipelineResult, Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RunRecord


def _col(name: str, table: str = "t") -> ColumnMetadata:
    return make_column(name, table=table, age_days=100)


class _CleanupList:
    """Offline cleanup-list provider with a configured list path."""

    config_path = "lists/cleanup"

    def __init__(self, cleaned: set[str], entries: bool = True) -> None:
        self._cleaned = {c.casefold() for c in cleaned}
        self._entries = entries

    def is_on_cleanup_list(self, table: str, column: str) -> bool:
        return column.casefold() in self._cleaned

    def get_cleanup_list_version(self, table: str, column: str) -> str:
        return "v3"

    def covers_table(self, table: str) -> bool:
        return self._entries

    def coverage_warning(self, table: str) -> str | None:
        return None


class _FailingLookup(_CleanupList):
    def is_on_cleanup_list(self, table: str, column: str) -> bool:
        raise RuntimeError("config unreachable")


class _PipelineCleanupList(_CleanupList):
    """The cleanup list as an adapter answers the pipeline: typed values."""

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(super().is_on_cleanup_list(table, column))

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Known(super().get_cleanup_list_version(table, column))

    def covers_table(self, table: str) -> SourceValue[bool]:
        return Known(super().covers_table(table))


def _guard_config(**kwargs) -> CleanupListGuardConfig:
    kwargs.setdefault("enabled", True)
    return CleanupListGuardConfig(**kwargs)


def test_guard_reports_list_path_for_covered_provider_hit():
    guard = CleanupListGuard()
    cols = [_col("c_list"), _col("c_other")]
    result = guard.run(
        cols,
        _guard_config(),
        context=make_guard_context(cleanup_list_provider=_CleanupList({"c_list"})),
    )
    assert [c.name for c in result.failed] == ["c_list"]
    assert result.metadata["already_cleaned_source"] == {"t\x00c_list": "lists/cleanup"}


def test_guard_manual_hit_on_covered_table_names_manual_list():
    guard = CleanupListGuard()
    cols = [_col("c_manual"), _col("c_other")]
    result = guard.run(
        cols,
        _guard_config(columns=["c_manual"]),
        context=make_guard_context(cleanup_list_provider=_CleanupList(set())),
    )
    assert [c.name for c in result.failed] == ["c_manual"]
    assert result.metadata["already_cleaned_source"] == {"t\x00c_manual": "manual list"}


def test_guard_uncovered_manual_hit_carries_no_source():
    guard = CleanupListGuard()
    cols = [_col("c_manual", "uncovered"), _col("c_other", "uncovered")]
    result = guard.run(
        cols,
        _guard_config(columns=["c_manual"]),
        context=make_guard_context(cleanup_list_provider=_CleanupList(set(), entries=False)),
    )
    assert result.metadata["applicable"] is False
    assert [c.name for c in result.failed] == ["c_manual"]
    assert result.metadata.get("already_cleaned_source") == {}


def test_guard_provider_error_carries_no_source():
    guard = CleanupListGuard()
    result = guard.run(
        [_col("c_err")],
        _guard_config(),
        context=make_guard_context(cleanup_list_provider=_FailingLookup(set())),
    )
    # Fail-closed: blocked, but not scheduled — the check never ran.
    assert [c.name for c in result.failed] == ["c_err"]
    assert result.metadata.get("already_cleaned_source") == {}
    assert result.metadata["evaluated_per_column"] == {"c_err": False}


def _scheduled_pipeline(provider, table: str = "t", **guard_kwargs) -> DataPrunePipeline:
    config = DataPruneConfig(table=table)
    config.keep_alive_guard.enabled = False
    config.column_kind_guard.enabled = False
    config.lineage_guard.enabled = False
    config.pii_guard.enabled = False
    config.cleanup_list_guard.enabled = True
    for key, value in guard_kwargs.items():
        setattr(config.cleanup_list_guard, key, value)
    mock_schema = MagicMock()
    mock_schema.get_all_columns.return_value = []
    mock_usage = MagicMock()
    mock_usage.get_column_usage.return_value = []
    # A bare Mock answers every capability probe: declare classic usage.
    mock_usage.usage_is_static_lineage_only = None
    mock_usage.usage_review_reason = None
    return DataPrunePipeline(
        usage_provider=mock_usage,
        schema_provider=mock_schema,
        cleanup_list_provider=provider,
        config=config,
    )


def _validate(pipeline, cols, total_count):
    """Validate hand-built columns with an explicit breaker denominator."""
    import dataclasses

    from dataprune.core.pipeline import Discovery

    discovery = Discovery(
        table=cols[0].table if cols else "t",
        all_columns=tuple(c.name for c in cols),
        columns=tuple(cols),
    )
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    context = dataclasses.replace(context, total_columns=total_count)
    return pipeline.validate(discovery, context, review_failure, static_failure)


def _evidence_cards(pipeline, validation):
    """Build evidence cards from a Validation (tuples converted to lists)."""
    return pipeline.build_evidence(
        list(validation.prunable),
        list(validation.kept),
        list(validation.needs_review),
        dict(validation.guard_results),
        {name: list(values) for name, values in validation.downstream_map.items()},
        dict(validation.owner_team_map),
        validation.halted,
        already_scheduled=list(validation.already_scheduled),
    )


def test_pipeline_partitions_scheduled_from_kept_and_prunable():
    pipeline = _scheduled_pipeline(_PipelineCleanupList({"c_list"}), columns=["c_manual"])
    cols = [_col("c_list"), _col("c_manual"), _col("c_prune")]
    validation = _validate(pipeline, cols, 10)
    assert sorted(c.name for c in validation.already_scheduled) == [
        "c_list",
        "c_manual",
    ]
    assert validation.kept == ()
    assert [c.name for c in validation.prunable] == ["c_prune"]


def test_pipeline_uncovered_manual_hit_stays_kept():
    pipeline = _scheduled_pipeline(
        _PipelineCleanupList(set(), entries=False),
        table="uncovered",
        columns=["c_manual"],
    )
    cols = [_col("c_manual", "uncovered"), _col("c_other", "uncovered")]
    validation = _validate(pipeline, cols, 10)
    assert validation.already_scheduled == ()
    assert [c.name for c in validation.kept] == ["c_manual"]


def test_pipeline_scheduled_verdict_and_funnel_counts():
    pipeline = _scheduled_pipeline(_PipelineCleanupList({"c_list"}), columns=["c_manual"])
    cols = [_col("c_list"), _col("c_manual"), _col("c_prune")]
    validation = _validate(pipeline, cols, 10)
    cards = _evidence_cards(pipeline, validation)
    verdicts = {card.column.name: card.verdict for card in cards}
    assert verdicts["c_list"] is Verdict.ALREADY_SCHEDULED
    assert verdicts["c_manual"] is Verdict.ALREADY_SCHEDULED
    assert verdicts["c_prune"] is Verdict.PRUNE
    stage = next(f for f in validation.funnel if f.name == "already_scheduled")
    assert stage.count == 2
    assert sorted(stage.columns) == ["c_list", "c_manual"]


def test_breaker_ignores_scheduled_columns():
    scheduled = {f"s{i}" for i in range(8)}
    pipeline = _scheduled_pipeline(_PipelineCleanupList(scheduled))
    cols = [_col(name) for name in sorted(scheduled)] + [_col("c_prune")]
    validation = _validate(pipeline, cols, 9)
    # 1/9 prunable: no halt. Had the 8 scheduled counted, 9/9 would trip.
    assert validation.halted is False
    assert [c.name for c in validation.prunable] == ["c_prune"]
    assert len(validation.already_scheduled) == 8


def test_record_round_trip_carries_scheduled_verdict():
    result = PipelineResult(
        table="t",
        total_columns=3,
        prunable=["c_prune"],
        kept=[],
        needs_review=[],
        already_scheduled=["c_list", "c_manual"],
        already_scheduled_sources={
            "c_list": "lists/cleanup",
            "c_manual": "manual list",
        },
        guard_metadata={
            "cleanup_list": {
                "enabled": True,
                "evaluated": True,
            }
        },
    )
    rec = RunRecord.from_result(result, run_id="r1", adapter="duckdb")
    assert rec.already_scheduled == ["c_list", "c_manual"]
    assert rec.already_scheduled_sources == {
        "c_list": "lists/cleanup",
        "c_manual": "manual list",
    }
    clone = RunRecord.from_dict(rec.to_dict())
    assert clone.already_scheduled == ["c_list", "c_manual"]
    assert clone.already_scheduled_sources == {
        "c_list": "lists/cleanup",
        "c_manual": "manual list",
    }


def _scheduled_result():
    """PipelineResult with one list-hit and one manual-hit scheduled column."""
    from dataprune.core.models import PipelineResult

    pipeline = _scheduled_pipeline(_PipelineCleanupList({"c_list"}), columns=["c_manual"])
    cols = [_col("c_list"), _col("c_manual"), _col("c_prune")]
    validation = _validate(pipeline, cols, 10)
    cards = _evidence_cards(pipeline, validation)
    return PipelineResult(
        table="t",
        total_columns=10,
        funnel=list(validation.funnel),
        evidence_cards=cards,
        prunable=[c.name for c in validation.prunable],
        kept=[c.name for c in validation.kept],
        needs_review=[c.name for c in validation.needs_review],
        already_scheduled=[c.name for c in validation.already_scheduled],
        already_scheduled_sources=dict(validation.already_scheduled_sources),
        halted=validation.halted,
        warnings=dict(validation.warnings),
        guard_metadata=dict(validation.guard_metadata),
    )


def test_card_decision_names_scheduled_source():
    from dataprune.core.evidence import format_single_card_markdown

    result = _scheduled_result()
    by_name = {card.column.name: card for card in result.evidence_cards}
    list_text = format_single_card_markdown(by_name["c_list"], result)
    assert "ALREADY SCHEDULED" in list_text
    assert "already scheduled for removal" in list_text
    assert "lists/cleanup" in list_text
    manual_text = format_single_card_markdown(by_name["c_manual"], result)
    assert "ALREADY SCHEDULED" in manual_text
    assert "manual list" in manual_text


def test_report_has_scheduled_section():
    from dataprune.core.evidence import generate_markdown_report

    md = generate_markdown_report(_scheduled_result())
    assert "## Already Scheduled (2)" in md
    assert "c_list" in md
    assert "c_manual" in md
    assert "lists/cleanup" in md
    assert "manual list" in md


def test_console_counts_scheduled_separately():
    import contextlib
    import io

    from dataprune.core.evidence import render_funnel_console

    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_funnel_console(_scheduled_result()):
            console.print(part)
    out = buf.getvalue()
    assert "Already Scheduled" in out
    assert "scheduled=2" in out
    assert "lists/cleanup" in out


def _store_at(tmp_path):
    from store_harness import SqliteStore

    return SqliteStore(tmp_path / "rec.db")


def test_store_does_not_propose_scheduled_columns(tmp_path):
    store = _store_at(tmp_path)
    try:
        recs = store.record_observation(
            "duckdb",
            "t",
            {"c_new": "INT", "c_prune": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
            verdicts={"c_new": "already_scheduled", "c_prune": "prune"},
        )
        assert [r.column for r in recs] == ["c_prune"]
        assert store.get("duckdb", "t", "c_new") is None
    finally:
        store.close()


def test_store_refreshes_verdict_for_known_scheduled_column(tmp_path):
    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
        )
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.scan_verdict == "already_scheduled"
        assert rec.generation == 0
        # A verdict refresh is observant, not decisive: no new event.
        assert len(rec.events) == 1
    finally:
        store.close()


def test_store_supersedes_approval_on_scheduled_verdict(tmp_path):
    from dataprune.core.recommendations import DecisionAction, RecommendationState

    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
        )
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
        assert any(
            e.action == DecisionAction.PROPOSE and "already_scheduled" in (e.reason or "")
            for e in rec.events
        )
    finally:
        store.close()


def test_approved_columns_withhold_scheduled_despite_force(tmp_path):
    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
        )
        # A force approval after the scheduled verdict still must not emit:
        # the removal is already scheduled, so a second instruction would
        # duplicate in-flight work.
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="override", force=True)
        assert store.approved_columns("duckdb", "t", include_emitted=True) == []
    finally:
        store.close()


def _approve(store_path, column, *extra, table="t"):
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    return StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            table,
            "--column",
            column,
            "--reason",
            "ok",
            "--store",
            str(store_path),
            *extra,
        ],
    )


def _scheduled_row(store_path, column="c", source="lists/cleanup"):
    store = _store_at(store_path.parent)
    try:
        store.propose(
            "duckdb", "t", column, schema_fingerprint="fp", run_id="run1", verdict="prune"
        )
        store.record_observation(
            "duckdb",
            "t",
            {column: "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={column: "already_scheduled"},
            scheduled_sources={column: source},
        )
    finally:
        store.close()


def test_approve_refused_while_scheduled(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    store_path = tmp_path / "rec.db"
    _scheduled_row(store_path)
    for extra in ([], ["--force"]):
        out = _approve(store_path, "c", *extra)
        assert out.exit_code != 0, out.output
        assert "ALREADY_SCHEDULED" in out.output
        assert "lists/cleanup" in out.output
    store = _store_at(tmp_path)
    try:
        from dataprune.core.recommendations import RecommendationState

        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
    finally:
        store.close()


@pytest.mark.parametrize("source", ["tags[a]\x1b", "a[/x]\x1b", "[bold]x[/bold]\x1b"])
def test_approve_refused_while_scheduled_escapes_hostile_fields(tmp_path, monkeypatch, source):
    """The scheduled refusal names the column and the list source literally."""
    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    store_path = tmp_path / "rec.db"
    _scheduled_row(store_path, column="a[/x]b", source=source)
    out = _approve(store_path, "a[/x]b")
    assert out.exit_code != 0, out.output
    assert "duckdb.t.a[/x]b" in out.output
    assert source.replace("\x1b", "\\u001b") in out.output
    assert "\x1b" not in out.output


def test_reopen_then_approve_refused_while_scheduled(tmp_path, monkeypatch):
    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "c", actor="u", action="reject", reason="no")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
            scheduled_sources={"c": "manual list"},
        )
    finally:
        store.close()
    reopened = StrictCliRunner().invoke(
        cli,
        [
            "reopen",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "again",
            "--store",
            str(store_path),
        ],
    )
    assert reopened.exit_code == 0, reopened.output
    out = _approve(store_path, "c")
    assert out.exit_code != 0, out.output
    assert "ALREADY_SCHEDULED" in out.output


def test_verdict_leaving_scheduled_supersedes_approval(tmp_path):
    from dataprune.core.recommendations import DecisionAction, RecommendationState

    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
        )
        # API-level approval while scheduled (the CLI refuses this): the
        # approval must not survive the verdict leaving scheduled.
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok", force=True)
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run3",
            verdicts={"c": "prune"},
        )
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
        assert any(
            e.action == DecisionAction.PROPOSE and "already_scheduled" in (e.reason or "")
            for e in rec.events
        )
    finally:
        store.close()


@pytest.mark.parametrize("column", ["tags[a]\x1b", "a[/x]\x1b", "[bold]x[/bold]\x1b"])
def test_revocation_line_for_scheduled_supersede_escapes_hostile_column(column, capsys):
    """A scheduled supersede of a hostile column prints literally, no crash."""
    from dataclasses import replace

    from dataprune.cli.commands.scan import _print_scan_note, _revocation_lines
    from dataprune.core.recommendations import Recommendation, RecommendationState
    from dataprune.services.scan import revoked_approvals

    before = Recommendation(
        id="a",
        adapter="duckdb",
        table="t",
        column=column,
        schema_fingerprint="fp",
        generation=0,
        state=RecommendationState.APPROVED,
        run_id="run1",
        scan_verdict="prune",
    )
    after = replace(
        before,
        state=RecommendationState.PROPOSED,
        scan_verdict="already_scheduled",
        scan_verdict_blockers=["cleanup_list"],
    )
    lines = _revocation_lines(revoked_approvals({column: before}, [after]))
    assert len(lines) == 1
    _print_scan_note(lines[0])
    out = capsys.readouterr().err
    shown = column.replace("\x1b", "\\u001b")
    assert f"Approval revoked for {shown}:" in out
    assert "-> already_scheduled" in out
    assert "\x1b" not in out


def test_new_generation_skipped_for_scheduled(tmp_path):
    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
        )
        recs = store.record_observation(
            "duckdb",
            "t",
            {"c": "TEXT"},
            schema_fingerprint="fp2",
            run_id="run3",
            verdicts={"c": "already_scheduled"},
        )
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.generation == 0
        assert rec.scan_verdict == "already_scheduled"
        assert rec.last_seen_run_id == "run3"
        assert len(rec.events) == 1
        assert [(r.column, r.generation) for r in recs] == [("c", 0)]
    finally:
        store.close()


def test_propose_records_scheduled_source(tmp_path):
    from store_harness import SqliteStore

    store = SqliteStore(tmp_path / "rec.db")
    try:
        for column in ("c_list", "c_manual"):
            store.propose(
                "duckdb",
                "t",
                column,
                schema_fingerprint="fp",
                run_id="run0",
                verdict="prune",
            )
        pipeline = _scheduled_pipeline(_PipelineCleanupList({"c_list"}), columns=["c_manual"])
        result = _scheduled_result()
        # The store path requires full-card coverage: the fixture's
        # total is a breaker denominator, not the inventory, so
        # align it before building the record.
        import dataclasses

        result = dataclasses.replace(result, total_columns=len(result.evidence_cards))
        rec = pipeline.build_run_record(result)
        stored = store.record_run(rec)
        assert store.save_evidence(stored) == "saved"
        store.save_proposals(stored, result.evidence_cards)
        listed = store.get("duckdb", "t", "c_list")
        manual = store.get("duckdb", "t", "c_manual")
        assert listed is not None and listed.scan_scheduled_source == "lists/cleanup"
        assert manual is not None and manual.scan_scheduled_source == "manual list"
    finally:
        store.close()


def test_hold_remove_silent_for_scheduled_approval(tmp_path, monkeypatch):
    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "c", actor="u", action="keep_alive", reason="hold")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
        )
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok", force=True)
    finally:
        store.close()
    out = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--store",
            str(store_path),
            "--reason",
            "hold over",
        ],
    )
    assert out.exit_code == 0, out.output
    assert "will be emitted" not in out.output
    assert "ALREADY_SCHEDULED" in out.output


class _NoCoverageProvider:
    """Cleanup-list answers without table-coverage reporting."""

    config_path = "lists/unverified"

    def __init__(self, cleaned: set[str]) -> None:
        self._cleaned = {c.casefold() for c in cleaned}

    def is_on_cleanup_list(self, table: str, column: str) -> bool:
        return column.casefold() in self._cleaned

    def get_cleanup_list_version(self, table: str, column: str) -> str:
        return "v3"


class _ErroringCoverage(_CleanupList):
    def covers_table(self, table: str) -> bool:
        raise RuntimeError("coverage backend down")


class _VersionBlind(_CleanupList):
    def get_cleanup_list_version(self, table: str, column: str) -> str:
        raise RuntimeError("version backend down")


def test_unverified_manual_hit_labels_coverage_not_verified():
    guard = CleanupListGuard()
    cols = [_col("c_manual")]
    result = guard.run(
        cols,
        _guard_config(columns=["c_manual"]),
        context=make_guard_context(cleanup_list_provider=None),
    )
    assert [c.name for c in result.failed] == ["c_manual"]
    assert result.metadata["already_cleaned_source"] == {
        "t\x00c_manual": "manual list; coverage not verified"
    }
    assert "manual list; coverage not verified" in result.reasons["c_manual"]


def test_provider_without_coverage_api_labels_manual_unverified():
    guard = CleanupListGuard()
    result = guard.run(
        [_col("c_manual")],
        _guard_config(columns=["c_manual"]),
        context=make_guard_context(cleanup_list_provider=_NoCoverageProvider(set())),
    )
    assert result.metadata["already_cleaned_source"] == {
        "t\x00c_manual": "manual list; coverage not verified"
    }


def test_coverage_error_labels_manual_unverified():
    guard = CleanupListGuard()
    result = guard.run(
        [_col("c_manual")],
        _guard_config(columns=["c_manual"]),
        context=make_guard_context(cleanup_list_provider=_ErroringCoverage(set())),
    )
    assert result.metadata["already_cleaned_source"] == {
        "t\x00c_manual": "manual list; coverage not verified"
    }


def test_provider_hit_without_coverage_api_uses_list_path():
    guard = CleanupListGuard()
    result = guard.run(
        [_col("c_list")],
        _guard_config(),
        context=make_guard_context(cleanup_list_provider=_NoCoverageProvider({"c_list"})),
    )
    assert [c.name for c in result.failed] == ["c_list"]
    assert result.metadata["already_cleaned_source"] == {"t\x00c_list": "lists/unverified"}


def test_version_unknown_hit_is_scheduled():
    guard = CleanupListGuard()
    result = guard.run(
        [_col("c_list")],
        _guard_config(),
        context=make_guard_context(cleanup_list_provider=_VersionBlind({"c_list"})),
    )
    assert [c.name for c in result.failed] == ["c_list"]
    assert result.metadata["already_cleaned_source"] == {"t\x00c_list": "lists/cleanup"}
    assert "version unknown" in result.reasons["c_list"]
    assert result.metadata["evaluated_per_column"] == {"c_list": True}


class _MixedCoverage:
    config_path = "lists/mixed"

    def covers_table(self, table: str) -> SourceValue[bool]:
        return Known(table == "covered")

    def coverage_warning(self, table: str) -> str | None:
        return None

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(table == "covered" and column == "hit")

    def get_cleanup_list_version(self, table: str, column: str) -> SourceValue[str]:
        return Known("v1")


def test_scheduled_approval_chain_never_emits(tmp_path, monkeypatch):
    """End to end: refused approval can't become a later DROP.

    Approve while scheduled is refused; after the entry leaves the
    list the rescan finds prune with no standing approval, so emit
    withholds.
    """

    import json

    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "demo.yml"
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "rec.db"
    base_config = "\n".join(
        [
            "adapter: {type: duckdb}",
            "table: synthetic_wide_table",
            "keep_alive_guard:",
            "  enabled: true",
            "cleanup_list_guard:",
            "  enabled: true",
            "  columns: CLEANED",
            "usage_guard:",
            "  max_queries: 2",
            "  window_days: 30",
            "recency_guard:",
            "  min_age_days: 90",
            "lineage_guard:",
            "  enabled: true",
            "critical_guard:",
            "  protected_columns: [user_id, account_id, id]",
            '  protected_patterns: [".*_id$", ".*pii.*", ".*password.*", ".*secret.*"]',
            "pii_guard:",
            "  enabled: true",
            "circuit_breaker:",
            "  enabled: true",
            "  max_prune_fraction: 0.5",
            "notification:",
            "  type: stdout",
        ]
    )

    def _scan(cleaned: str):
        cfg.write_text(base_config.replace("CLEANED", cleaned))
        out = StrictCliRunner().invoke(
            cli,
            [
                "scan",
                "--config",
                str(cfg),
                "--no-notify",
                "--max-prune-fraction",
                "0.5",
                "--store",
                str(store),
            ],
        )
        assert out.exit_code == 0, out.output
        exported = StrictCliRunner().invoke(
            cli,
            [
                "runs",
                "export",
                "--store",
                str(store),
                "--output",
                str(track),
            ],
        )
        assert exported.exit_code == 0, exported.output

    _scan("[]")
    first = json.loads([ln for ln in track.read_text().splitlines() if ln.strip()][0])
    assert "deleted_at" in first["prunable"]
    _scan("[deleted_at]")
    refused = _approve(store, "deleted_at", table="synthetic_wide_table")
    assert refused.exit_code != 0, refused.output
    assert "ALREADY_SCHEDULED" in refused.output
    _scan("[]")
    lines = [ln for ln in track.read_text().splitlines() if ln.strip()]
    rec = json.loads(lines[-1])
    assert "deleted_at" in rec["prunable"]
    emitted = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
        ],
    )
    assert 'DROP COLUMN "deleted_at"' not in emitted.output


def test_split_keys_on_table_and_column():
    pipeline = _scheduled_pipeline(_MixedCoverage(), columns=["hit"])
    cols = [_col("hit", "covered"), _col("hit", "plain")]
    validation = _validate(pipeline, cols, 10)
    assert [(c.table, c.name) for c in validation.already_scheduled] == [("covered", "hit")]
    assert [(c.table, c.name) for c in validation.kept] == [("plain", "hit")]


def test_reappeared_scheduled_gets_new_generation(tmp_path):
    """A dropped column re-added while on the list must not reuse its old row."""
    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted")
        store.record_observation(
            "duckdb", "t", {"y": "INT"}, schema_fingerprint="fp", run_id="run2"
        )
        recs = store.record_observation(
            "duckdb",
            "t",
            {"x": "INT", "y": "INT"},
            schema_fingerprint="fp",
            run_id="run3",
            verdicts={"x": "already_scheduled"},
            scheduled_sources={"x": "lists/cleanup"},
        )
        rec = store.get("duckdb", "t", "x")
        assert rec is not None
        assert rec.generation == 1
        assert rec.scan_verdict == "already_scheduled"
        assert [r.column for r in recs] == ["y"]
    finally:
        store.close()


def test_readded_column_never_reemits_without_approval(tmp_path, monkeypatch):
    """End to end: re-added-while-scheduled never inherits the old EMIT."""

    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted")
        store.record_observation(
            "duckdb", "t", {"y": "INT"}, schema_fingerprint="fp", run_id="run2"
        )
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT", "y": "INT"},
            schema_fingerprint="fp",
            run_id="run3",
            verdicts={"x": "already_scheduled"},
            scheduled_sources={"x": "lists/cleanup"},
        )
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT", "y": "INT"},
            schema_fingerprint="fp",
            run_id="run4",
            verdicts={"x": "prune"},
        )
    finally:
        store.close()
    from helpers import seed_run

    seed_run(
        store_path,
        RunRecord(
            run_id="run4",
            recorded_at="2026-09-10T00:00:00+00:00",
            table="t",
            adapter="duckdb",
            funnel={"discovered": 2, "final_prunable": 1},
            prunable=["x"],
            kept=["y"],
            halted=False,
            halt_reason=None,
            warnings={},
            not_evaluated=[],
        ),
    )
    for extra in ([], ["--include-emitted"]):
        emitted = StrictCliRunner().invoke(
            cli,
            [
                "emit",
                "--format",
                "ddl",
                "--store",
                str(store_path),
                *extra,
            ],
        )
        assert 'DROP COLUMN "x"' not in emitted.output
        assert "Already emitted" not in emitted.output


def _init_race(ready, go) -> None:
    """Share the start gate with pool workers via the pool initializer."""
    global _RACE_READY, _RACE_GO
    _RACE_READY = ready
    _RACE_GO = go


def _race_open_worker(path_str: str) -> bool:
    """Open a store the instant all racers are ready."""
    import os

    from store_harness import SqliteStore

    assert _RACE_READY is not None and _RACE_GO is not None
    _RACE_READY.put(os.getpid())
    assert _RACE_GO.wait(timeout=60)
    store = SqliteStore(path_str)
    try:
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run9",
            verdicts={"c": "prune"},
        )
    finally:
        store.close()
    return True


def test_concurrent_fresh_open_race(tmp_path):
    import multiprocessing

    for trial in range(5):
        path = tmp_path / f"fresh-{trial}.db"
        # No file: every racer takes the fresh-create path at once.
        # Spawn, never fork: fork with live threads warns and can
        # deadlock the child. Workers are module-level for re-import.
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Queue()
        go = ctx.Event()
        with ctx.Pool(8, initializer=_init_race, initargs=(ready, go)) as pool:
            pending = pool.map_async(_race_open_worker, [str(path)] * 8)
            for _ in range(8):
                assert ready.get(timeout=60)
            go.set()
            assert pending.get(timeout=120) == [True] * 8


def test_scheduled_arrival_with_schema_change_supersedes(tmp_path):
    from dataprune.core.recommendations import DecisionAction, RecommendationState

    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "TEXT"},
            schema_fingerprint="fp2",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
            scheduled_sources={"c": "lists/cleanup"},
        )
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED
        assert any(
            e.action == DecisionAction.PROPOSE and "already_scheduled" in (e.reason or "")
            for e in rec.events
        )
    finally:
        store.close()


def test_scheduled_refusal_precedes_hold_refusal(tmp_path, monkeypatch):
    from store_harness import SqliteStore
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli

    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "c", actor="u", action="keep_alive", reason="hold")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "already_scheduled"},
            scheduled_sources={"c": "lists/cleanup"},
        )
    finally:
        store.close()
    out = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "ok",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code != 0, out.output
    assert "ALREADY_SCHEDULED" in out.output
    assert "Re-run with --force" not in out.output


def test_approve_refusal_matches_withholding_case(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "sched_tester")
    store_path = tmp_path / "rec.db"
    store = _store_at(tmp_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"c": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"c": "Already_Scheduled"},
        )
    finally:
        store.close()
    out = _approve(store_path, "c")
    assert out.exit_code != 0, out.output
    assert "ALREADY_SCHEDULED" in out.output


def test_revocation_line_for_leaving_scheduled():
    from dataclasses import replace

    from dataprune.cli.commands.scan import _revocation_lines
    from dataprune.core.recommendations import Recommendation, RecommendationState
    from dataprune.services.scan import revoked_approvals

    before = Recommendation(
        id="a",
        adapter="duckdb",
        table="t",
        column="c",
        schema_fingerprint="fp",
        generation=0,
        state=RecommendationState.APPROVED,
        run_id="run1",
        scan_verdict="already_scheduled",
    )
    after = replace(before, state=RecommendationState.PROPOSED, scan_verdict="prune")
    lines = _revocation_lines(revoked_approvals({"c": before}, [after]))
    assert len(lines) == 1
    assert "already_scheduled -> prune" in lines[0]


def test_validate_returns_scheduled_sources():
    pipeline = _scheduled_pipeline(_PipelineCleanupList({"c_list"}), columns=["c_manual"])
    cols = [_col("c_list"), _col("c_manual"), _col("c_prune")]
    validation = _validate(pipeline, cols, 10)
    assert validation.already_scheduled_sources == {
        "c_list": "lists/cleanup",
        "c_manual": "manual list",
    }


def test_record_without_scheduled_reads_back():
    clone = RunRecord.from_dict(
        {
            "run_id": "r0",
            "recorded_at": "2026-01-01T00:00:00+00:00",
            "table": "t",
            "adapter": "duckdb",
            "funnel": {"discovered": 2},
            "prunable": ["c_prune"],
            "record_version": 1,
        }
    )
    assert clone.already_scheduled == []
    assert clone.already_scheduled_sources == {}

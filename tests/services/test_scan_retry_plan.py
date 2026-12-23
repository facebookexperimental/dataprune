# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""retry_plan per run state, and the ledger under 4-process races.

The retry plan is fail-closed: only saved, bound, non-crashed
evidence resumes, and only under the verdict inputs that
produced it. Anything else rescans, except a superseded
evidence (skip) and a refreshed key (done).
"""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import pytest
from fakes_storage import FakeDecisionRepo, FakeRunRepo
from helpers import make_run_record

from dataprune import __version__
from dataprune.core.models import ColumnMetadata, EvidenceCard, FunnelStage, PipelineResult, Verdict
from dataprune.core.runs import RUN_RECORD_VERSION, EvidencePayload, RunRecord
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService
from dataprune.services.scan_save import retry_plan, save_table_scan
from dataprune.storage.contracts import RunKey

TABLE = "t"
ADAPTER = "duckdb"
RUN_ID = "run1"
# Stands for the current scan's evidence fingerprint: stored
# attempts carry it by default, so they read as current inputs.
CURRENT_FINGERPRINT = "fingerprint-current"


def _card(name: str = "a") -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table=TABLE, query_count=0, created_date="2020-01-01", data_type="VARCHAR"
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )


def _services(run_repo=None, decision_repo=None):
    run_repo = run_repo or FakeRunRepo()
    decision_repo = decision_repo or FakeDecisionRepo()
    return (
        RunService(run_repo, run_repo),
        RecommendationService(decision_repo),
        run_repo,
        decision_repo,
    )


def _rec(
    run_id: str = RUN_ID, *, table: str = TABLE, adapter: str = ADAPTER, **overrides
) -> RunRecord:
    fields: dict[str, object] = {
        "evidence_fingerprint": CURRENT_FINGERPRINT,
        "dataprune_version": __version__,
        "record_version": RUN_RECORD_VERSION,
    }
    fields.update(overrides)
    return make_run_record(
        run_id=run_id,
        table=table,
        adapter=adapter,
        evidence_cards=[_card()],
        total_columns=1,
        **fields,
    )


def _plan(runs, recs, fingerprint: str = CURRENT_FINGERPRINT):
    return retry_plan(runs, recs, RUN_ID, ADAPTER, TABLE, current_fingerprint=fingerprint)


def test_retry_plan_no_attempt_rescans() -> None:
    runs, recs, _, _ = _services()
    plan = _plan(runs, recs)
    assert plan.action == "rescan"
    assert plan.stored is None and plan.evidence is None


def test_retry_plan_crashed_rescans() -> None:
    runs, recs, run_repo, _ = _services()
    stored = runs.record_run(_rec(error="boom", failed_stage="discover"))
    # Even with saved, bound evidence and a saved proposals step, a
    # crash run never resumes: this isolates the crash check (the
    # saved, skipped, and usage checks alone would resume it).
    run_repo.append_evidence(
        stored,
        EvidencePayload(run_id=RUN_ID, table=TABLE, adapter=ADAPTER, evidence_cards=[_card()]),
    )
    runs.record_step(stored, "recommendations", "saved")
    assert runs.evidence_for_run(stored) is not None
    plan = _plan(runs, recs)
    assert plan.action == "rescan"


def test_retry_plan_evidence_pending_rescans() -> None:
    runs, recs, _, _ = _services()
    runs.record_run(_rec())
    plan = _plan(runs, recs)
    assert plan.action == "rescan"


def test_retry_plan_unbound_evidence_rescans() -> None:
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec())
    # A step row saying saved, but no payload bound to this attempt:
    # corrupt, never a resume.
    runs.record_step(stored, "evidence", "saved")
    assert runs.evidence_for_run(stored) is None
    plan = _plan(runs, recs)
    assert plan.action == "rescan"


def test_retry_plan_saved_evidence_resumes() -> None:
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "resume"
    assert plan.stored is not None and plan.stored.seq == stored.seq
    assert plan.evidence is not None
    assert [c.column.name for c in plan.evidence.payload.evidence_cards] == ["a"]


def test_retry_plan_superseded_evidence_skips() -> None:
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec())
    # An attempt whose own evidence save was superseded by a newer run.
    runs.record_step(stored, "evidence", "superseded")
    plan = _plan(runs, recs)
    assert plan.action == "skip"
    assert plan.stored is not None and plan.stored.seq == stored.seq


def test_retry_plan_refreshed_key_is_done() -> None:
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    status, _ = recs.apply_proposals(stored, [_card()])
    assert status == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "done"
    assert plan.stored is not None and plan.stored.seq == stored.seq


def test_retry_plan_done_with_pending_step() -> None:
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    # The ledger says refreshed, but the step row never landed:
    # done, with a pending step for the caller to fix up.
    status, _ = recs.apply_proposals(stored, [_card()])
    assert status == "saved"
    assert stored.proposals_status == "pending"
    plan = _plan(runs, recs)
    assert plan.action == "done"
    assert plan.stored is not None and plan.stored.proposals_status == "pending"


def test_retry_plan_skipped_recommendations_rescans() -> None:
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    runs.record_step(stored, "recommendations", "skipped")
    # A skipped step never converges by resuming: the resume would skip again.
    plan = _plan(runs, recs)
    assert plan.action == "rescan"


def test_retry_plan_usage_failure_rescans() -> None:
    from dataprune.core.models import DataSourceFailure

    runs, recs, _, _ = _services()
    stored = runs.record_run(
        _rec(
            data_source_failures=[
                DataSourceFailure(check="usage", table=TABLE, columns=["a"], cause="warehouse down")
            ]
        )
    )
    assert runs.save_evidence(stored) == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "rescan"


def test_retry_plan_non_usage_failure_resumes() -> None:
    from dataprune.core.models import DataSourceFailure

    runs, recs, _, _ = _services()
    stored = runs.record_run(
        _rec(
            data_source_failures=[
                DataSourceFailure(check="lineage", table=TABLE, columns=["a"], cause="lineage down")
            ]
        )
    )
    assert runs.save_evidence(stored) == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "resume"


def test_retry_plan_fingerprint_mismatch_rescans() -> None:
    """Saved evidence from other verdict inputs rescans, never resumes."""
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec(evidence_fingerprint="fingerprint-stale"))
    assert runs.save_evidence(stored) == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "rescan"
    assert plan.inputs_changed is True
    assert plan.stored is not None and plan.stored.seq == stored.seq
    assert plan.evidence is None


def test_retry_plan_missing_fingerprint_rescans() -> None:
    """An attempt without a fingerprint cannot prove its inputs: rescan."""
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec(evidence_fingerprint=None))
    assert runs.save_evidence(stored) == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "rescan"
    assert plan.inputs_changed is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"dataprune_version": "0.0.0"},
        {"dataprune_version": None},
        {"record_version": RUN_RECORD_VERSION + 1},
    ],
)
def test_retry_plan_version_mismatch_rescans(overrides) -> None:
    """A version mismatch rescans even when the fingerprint matches."""
    runs, recs, run_repo, _ = _services()
    stored = runs.record_run(_rec(**overrides))
    # Append at the storage layer: a record version this build
    # does not write still arrives with saved, bound evidence
    # when a newer build wrote the store.
    run_repo.append_evidence(
        stored,
        EvidencePayload(run_id=RUN_ID, table=TABLE, adapter=ADAPTER, evidence_cards=[_card()]),
    )
    assert runs.evidence_for_run(stored) is not None
    plan = _plan(runs, recs)
    assert plan.action == "rescan"
    assert plan.inputs_changed is True


def test_retry_plan_stale_inputs_still_done_when_refreshed() -> None:
    """A refreshed key stays done: changed inputs never reopen a finished job."""
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec(evidence_fingerprint="fingerprint-stale"))
    assert runs.save_evidence(stored) == "saved"
    status, _ = recs.apply_proposals(stored, [_card()])
    assert status == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "done"
    assert plan.inputs_changed is False
    assert plan.stored is not None and plan.stored.seq == stored.seq


def test_refreshed_run_seq() -> None:
    runs, recs, _, _ = _services()
    key = RunKey(RUN_ID, ADAPTER, TABLE)
    assert recs.refreshed_run_seq(key) is None
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    status, _ = recs.apply_proposals(stored, [_card()])
    assert status == "saved"
    assert recs.refreshed_run_seq(key) == stored.seq


def test_retry_plan_older_holds_ledger_newest_bare_rescans() -> None:
    """An older attempt holding the ledger never makes a bare newer attempt done."""
    runs, recs, _, _ = _services()
    first = runs.record_run(_rec())
    assert runs.save_evidence(first) == "saved"
    status, _ = recs.apply_proposals(first, [_card()])
    assert status == "saved"
    runs.record_step(first, "recommendations", "saved")
    # A newer attempt that died as a bare run row: the plan rescans, never done.
    runs.record_run(_rec())
    plan = _plan(runs, recs)
    assert plan.action == "rescan"


def test_retry_plan_older_holds_ledger_newest_resumes() -> None:
    """A newer attempt with saved evidence resumes, and the ledger moves to it."""
    runs, recs, _, _ = _services()
    first = runs.record_run(_rec())
    assert runs.save_evidence(first) == "saved"
    status, _ = recs.apply_proposals(first, [_card()])
    assert status == "saved"
    runs.record_step(first, "recommendations", "saved")
    newest = runs.record_run(_rec())
    assert runs.save_evidence(newest) == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "resume"
    assert plan.stored is not None and plan.stored.seq == newest.seq
    assert plan.evidence is not None


def test_retry_plan_newer_different_run_skips() -> None:
    """A newer different run having refreshed means skip, even with bound evidence."""
    runs, recs, _, _ = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    newer = runs.record_run(_rec(run_id="run2"))
    assert runs.save_evidence(newer) == "saved"
    status, _ = recs.apply_proposals(newer, [_card()])
    assert status == "saved"
    plan = _plan(runs, recs)
    assert plan.action == "skip"
    assert plan.stored is not None and plan.stored.seq == stored.seq


def test_retry_plan_ignores_other_table_and_adapter() -> None:
    runs, recs, _, _ = _services()
    runs.record_run(_rec(table="other"))
    runs.record_run(_rec(table=TABLE, adapter="snowflake"))
    plan = _plan(runs, recs)
    assert plan.action == "rescan"


def test_recommendations_refreshed_service() -> None:
    runs, recs, _, _ = _services()
    key = RunKey(RUN_ID, ADAPTER, TABLE)
    assert recs.recommendations_refreshed(key) is False
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    status, _ = recs.apply_proposals(stored, [_card()])
    assert status == "saved"
    assert recs.recommendations_refreshed(key) is True
    assert recs.recommendations_refreshed(RunKey("other", ADAPTER, TABLE)) is False


def _race_record() -> RunRecord:
    return make_run_record(
        run_id="race",
        table=TABLE,
        adapter=ADAPTER,
        evidence_cards=[_card()],
        total_columns=1,
    )


def _race_child(path: str, queue: mp.Queue, barrier: mp.Barrier) -> None:
    from dataprune.cli.app import open_sqlite_services

    # Generous lock wait: under load, four contenders queueing on the
    # same store can wait well past a few seconds for the lock.
    services = open_sqlite_services(path, busy_timeout_seconds=60)
    try:
        # Start barrier: every child opens its services first, then
        # all four enter the save together, so the race is simultaneous
        # instead of staggered by spawn order and load.
        barrier.wait(timeout=120)
        outcome = save_table_scan(services.runs, services.recommendations, _race_record())
        queue.put(("ok", outcome.failed_step, outcome.superseded))
    except Exception as exc:  # noqa: BLE001 - the child reports, never raises
        queue.put(("error", type(exc).__name__, str(exc)))
    finally:
        services.close()


def test_ledger_idempotent_under_four_process_races(tmp_path: Path, monkeypatch) -> None:
    """Four concurrent saves of one key: one ledger row, one recommendation.

    Losers may report superseded or a save failure, depending on
    when they check: the test asserts only the store state, never
    the losers' outcomes. Convergence: one final retry plus emit
    succeeds, using the newest attempt's evidence, with the
    ledger at the newest applied seq.
    """
    path = tmp_path / "race.db"
    # Spawn, never fork: fork with live threads (a full suite always has
    # some) warns and can deadlock the child. The worker is module-level
    # so the spawned child re-imports it by name.
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    barrier = ctx.Barrier(4)
    workers = [ctx.Process(target=_race_child, args=(str(path), queue, barrier)) for _ in range(4)]
    for worker in workers:
        worker.start()
    # Polling join with a generous shared deadline: spawning and
    # importing under load can push a worker well past a fixed
    # 60 s join, and a missed join would fail a race that
    # converged.
    deadline = time.monotonic() + 300
    for worker in workers:
        while worker.is_alive() and time.monotonic() < deadline:
            worker.join(timeout=5)
        assert not worker.is_alive()
    outcomes = [queue.get_nowait() for _ in range(4)]
    assert any(kind == "ok" and failed is None for kind, failed, _ in outcomes), outcomes
    from store_harness import SqliteStore

    from dataprune.cli.app import open_sqlite_services

    services = open_sqlite_services(path, read_only=True)
    try:
        assert (
            services.recommendations.recommendations_refreshed(RunKey("race", ADAPTER, TABLE))
            is True
        )
    finally:
        services.close()
    store = SqliteStore(path, read_only=True)
    try:
        assert len(store.list(table=TABLE)) == 1
    finally:
        store.close()

    # One final retry converges, whatever the interleaving was:
    # the newest attempt applies (or is already done), and emit
    # reads the newest attempt's evidence.
    import yaml
    from strict_cli_runner import StrictCliRunner

    from dataprune.cli.app import cli
    from dataprune.core.pipeline import DataPrunePipeline

    def _run(self, table, clock=None):
        return PipelineResult(
            table=table,
            total_columns=1,
            funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
            evidence_cards=[_card()],
            prunable=["a"],
            kept=[],
            needs_review=[],
            halted=False,
        )

    monkeypatch.setattr(DataPrunePipeline, "run", _run)
    config = tmp_path / "dataprune.yml"
    config.write_text(yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": TABLE}]}))
    retry = StrictCliRunner().invoke(
        cli,
        ["scan", "--config", str(config), "--no-notify", "--store", str(path), "--run-id", "race"],
    )
    assert retry.exit_code == 0, retry.output
    services = open_sqlite_services(path, read_only=True)
    try:
        attempts = services.runs.runs_for_id("race")
        newest = max(attempts, key=lambda stored: stored.seq)
        assert newest.proposals_status == "saved"
        assert (
            services.recommendations.refreshed_run_seq(RunKey("race", ADAPTER, TABLE)) == newest.seq
        )
    finally:
        services.close()
    store = SqliteStore(path, read_only=True)
    try:
        assert len(store.list(table=TABLE)) == 1
    finally:
        store.close()
    emitted = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert emitted.exit_code == 0, emitted.output

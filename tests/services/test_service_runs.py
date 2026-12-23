# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""RunService over the in-memory fakes."""

from __future__ import annotations

import sqlite3

import pytest
from fakes_storage import FakeRunRepo
from helpers import make_run_record

from dataprune.core.runs import (
    RUN_RECORD_VERSION,
    RUN_STEP_FAILED,
    RUN_STEP_PENDING,
    RUN_STEP_SAVED,
    RUN_STEP_SKIPPED,
    RUN_STEP_SUPERSEDED,
    EvidencePayload,
    StoredRun,
    StoredRunError,
)
from dataprune.services.runs import RunService
from dataprune.storage.contracts import StoreBusyError, StoreUnavailableError


def _service(repo: FakeRunRepo | None = None) -> RunService:
    repo = repo or FakeRunRepo()
    return RunService(repo, repo)


def _payload(run_id: str = "run1", table: str = "t", adapter: str = "duckdb") -> EvidencePayload:
    return EvidencePayload(
        run_id=run_id,
        table=table,
        adapter=adapter,
        evidence_cards=[],
        funnel_stages=[],
        kept=[],
    )


def test_record_run_appends_with_pending_steps() -> None:
    service = _service()
    stored = service.record_run(make_run_record(run_id="run1"))
    assert stored.seq == 1 and stored.attempt == 1
    assert (stored.evidence_status, stored.proposals_status) == (
        RUN_STEP_PENDING,
        RUN_STEP_PENDING,
    )
    again = service.record_run(make_run_record(run_id="run1"))
    assert again.seq == 2 and again.attempt == 2


def test_record_run_crash_writes_skipped_steps() -> None:
    service = _service()
    rec = make_run_record(run_id="run1")
    rec.error = "boom"
    stored = service.record_run(rec)
    assert (stored.evidence_status, stored.proposals_status) == (
        RUN_STEP_SKIPPED,
        RUN_STEP_SKIPPED,
    )


def test_save_evidence_saved_and_superseded() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    first = service.record_run(
        make_run_record(run_id="run1", record_version=RUN_RECORD_VERSION, kept=["a"])
    )
    assert service.save_evidence(first) == RUN_STEP_SAVED
    second = service.record_run(
        make_run_record(run_id="run2", record_version=RUN_RECORD_VERSION, kept=["a"])
    )
    assert service.save_evidence(second) == RUN_STEP_SAVED
    assert service.evidence_for_run(first) is None
    assert service.evidence_for_run(second).payload.run_id == "run2"
    assert service.save_evidence(first) == RUN_STEP_SUPERSEDED


def test_save_evidence_skipped_for_crash_and_empty() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    crash = make_run_record(run_id="run1")
    crash.error = "boom"
    stored = service.record_run(crash)
    assert service.save_evidence(stored) == RUN_STEP_SKIPPED
    assert service.latest_run("duckdb", "t").evidence_status == RUN_STEP_SKIPPED
    empty = service.record_run(make_run_record(run_id="run2", total_columns=0))
    assert service.save_evidence(empty) == RUN_STEP_SKIPPED


def test_save_evidence_without_cards_raises() -> None:
    service = _service()
    stored = service.record_run(
        make_run_record(run_id="run1", record_version=RUN_RECORD_VERSION, total_columns=5)
    )
    with pytest.raises(StoredRunError, match="needs the run's cards"):
        service.save_evidence(stored)


def test_save_evidence_failure_marks_step_failed() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    stored = service.record_run(
        make_run_record(run_id="run1", record_version=RUN_RECORD_VERSION, kept=["a"])
    )
    repo.fail_once = StoreUnavailableError("disk I/O error")
    with pytest.raises(StoreUnavailableError):
        service.save_evidence(stored)
    assert service.latest_run("duckdb", "t").evidence_status == RUN_STEP_FAILED


def test_save_evidence_busy_skips_mark_step() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    stored = service.record_run(
        make_run_record(run_id="run1", record_version=RUN_RECORD_VERSION, kept=["a"])
    )
    repo.fail_once = StoreBusyError("database is locked")
    with pytest.raises(StoreBusyError):
        service.save_evidence(stored)
    assert service.latest_run("duckdb", "t").evidence_status == RUN_STEP_PENDING


def test_mark_step_best_effort() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    stored = service.record_run(make_run_record(run_id="run1"))
    service.mark_step(stored, "evidence")
    assert service.latest_run("duckdb", "t").evidence_status == RUN_STEP_FAILED
    service.mark_step(stored, "evidence", RUN_STEP_SAVED)
    assert service.latest_run("duckdb", "t").evidence_status == RUN_STEP_SAVED
    repo.fail_with = StoreUnavailableError("disk I/O error")
    service.mark_step(stored, "recommendations")
    repo.fail_with = None
    assert service.latest_run("duckdb", "t").proposals_status == RUN_STEP_PENDING


def test_record_step_raises() -> None:
    """record_step is the raising step write: a failure reaches the caller."""
    repo = FakeRunRepo()
    service = _service(repo)
    stored = service.record_run(make_run_record(run_id="run1"))
    error = StoreUnavailableError("disk I/O error")
    repo.fail_with = error
    with pytest.raises(StoreUnavailableError) as excinfo:
        service.record_step(stored, "evidence", RUN_STEP_SAVED)
    assert excinfo.value is error
    repo.fail_with = None
    assert service.latest_run("duckdb", "t").evidence_status == RUN_STEP_PENDING


def test_reads_delegate() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    first = service.record_run(make_run_record(run_id="run1", table="b"))
    service.record_run(make_run_record(run_id="run1", table="a"))
    service.record_run(make_run_record(run_id="run2", table="a"))
    assert service.latest_run("duckdb", "a") is not None
    assert service.run_by_id("run1", table="a") is not None
    assert len(service.runs_for_id("run1")) == 2
    assert len(service.list_runs()) == 3
    assert service.run_tables() == ["a", "b"]
    assert service.evidence_for_run(first) is None


def test_record_run_propagates_storage_error() -> None:
    repo = FakeRunRepo()
    error = StoreUnavailableError("disk I/O error")
    repo.fail_with = error
    with pytest.raises(StoreUnavailableError) as excinfo:
        _service(repo).record_run(make_run_record(run_id="run1"))
    assert excinfo.value is error


def test_service_reraises_wrapped_storage_errors() -> None:
    """RunService re-raises a wrapped storage error, not the wrapped cause."""
    repo = FakeRunRepo()
    stored = _service(repo).record_run(
        make_run_record(run_id="run1", record_version=RUN_RECORD_VERSION, kept=["a"])
    )
    wrapped = sqlite3.OperationalError("database is locked")
    error = StoreBusyError(wrapped)
    assert error.wrapped is wrapped
    repo.fail_with = error
    service = _service(repo)
    for call in (
        lambda: service.record_run(make_run_record(run_id="run2")),
        lambda: service.save_evidence(stored),
        lambda: service.latest_run("duckdb", "t"),
        lambda: service.list_runs(),
        lambda: service.evidence_for_run(stored),
    ):
        with pytest.raises(StoreBusyError) as excinfo:
            call()
        assert excinfo.value is error


def test_require_prior_step() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    stored = service.record_run(
        make_run_record(run_id="run1", record_version=RUN_RECORD_VERSION, kept=["a"])
    )
    # Evidence still pending: recommendations must wait.
    with pytest.raises(StoredRunError, match="evidence step"):
        service.require_prior_step(stored, "recommendations")
    assert service.save_evidence(stored) == RUN_STEP_SAVED
    # A fresh read sees the saved evidence step even though the
    # caller's copy still says pending.
    assert stored.evidence_status == RUN_STEP_PENDING
    fresh = service.require_prior_step(stored, "recommendations")
    assert fresh.evidence_status == RUN_STEP_SAVED
    assert fresh.seq == stored.seq


def test_require_prior_step_missing_run() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    stored = service.record_run(make_run_record(run_id="run1"))
    ghost = StoredRun(
        seq=999,
        record=stored.record,
        attempt=1,
        evidence_status=RUN_STEP_PENDING,
        proposals_status=RUN_STEP_PENDING,
    )
    with pytest.raises(StoredRunError, match="no stored run with seq 999"):
        service.require_prior_step(ghost, "recommendations")

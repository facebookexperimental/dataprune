# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""save_table_scan and save_proposals_step over separate fakes.

The run service and the recommendation service run over independent
fake repos: saving a table scan must not couple them.
"""

from __future__ import annotations

import pytest
from fakes_storage import FakeDecisionRepo, FakeRunRepo
from helpers import make_run_record

from dataprune.core.models import ColumnMetadata, DataSourceFailure, EvidenceCard, Verdict
from dataprune.core.runs import StoredRunError
from dataprune.services.recommendations import RecommendationService
from dataprune.services.runs import RunService
from dataprune.services.scan_save import TableSaveOutcome, save_proposals_step, save_table_scan
from dataprune.storage.contracts import RunKey, StoreBusyError, StoreUnavailableError


def _card(name: str = "a") -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table="t", query_count=0, created_date="2020-01-01", data_type="VARCHAR"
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


def _rec(run_id="run1", *, cards=None, total_columns=1, **overrides):
    return make_run_record(
        run_id=run_id,
        evidence_cards=list(cards if cards is not None else [_card()]),
        total_columns=total_columns,
        **overrides,
    )


def test_save_table_scan_over_separate_fakes() -> None:
    """Rule 2: the run and decision fakes stay independent."""
    runs, recs, run_repo, decision_repo = _services()
    outcome = save_table_scan(runs, recs, _rec())
    assert outcome.failed_step is None
    assert outcome.proposals is not None and [r.column for r in outcome.proposals] == ["a"]
    assert run_repo.run_by_seq(outcome.run.seq).proposals_status == "saved"
    with decision_repo.transaction(write=False) as tx:
        assert tx.recommendations_refreshed(RunKey("run1", "duckdb", "t")) is True
        assert len(tx.recommendations()) == 1


def test_save_table_scan_twice_newer_attempt_applies() -> None:
    """Ledger: a newer attempt of the same key applies; the ledger moves to it."""
    runs, recs, run_repo, decision_repo = _services()
    rec = _rec()
    first = save_table_scan(runs, recs, rec)
    second = save_table_scan(runs, recs, rec)
    assert first.failed_step is None and second.failed_step is None
    assert second.run.seq != first.run.seq
    assert second.run.attempt == 2
    assert second.superseded is False
    assert second.proposals is not None
    assert run_repo.run_by_seq(second.run.seq).proposals_status == "saved"
    with decision_repo.transaction(write=False) as tx:
        assert len(tx.recommendations()) == 1
        # The ledger moved to the newer attempt's seq: the first is superseded.
        assert tx.refreshed_by_newer_run("duckdb", "t", first.run.seq) is True
        assert tx.refreshed_by_newer_run("duckdb", "t", second.run.seq) is False
        assert tx.refreshed_run_seq(RunKey("run1", "duckdb", "t")) == second.run.seq


def test_save_proposals_step_twice_same_attempt_keeps_saved() -> None:
    """Ledger: re-saving the same attempt never downgrades its saved step."""
    runs, recs, run_repo, decision_repo = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    first_status, first = save_proposals_step(runs, recs, stored, [_card()])
    second_status, second = save_proposals_step(runs, recs, stored, [_card()])
    assert (first_status, second_status) == ("saved", "superseded")
    assert first is not None
    assert second is None
    assert run_repo._runs[stored.seq]["steps"]["recommendations"] == ["saved"]
    with decision_repo.transaction(write=False) as tx:
        assert len(tx.recommendations()) == 1


def test_save_proposals_step_repairs_failed_step() -> None:
    """Ledger: an already-applied attempt with a failed step row gets it repaired."""
    runs, recs, run_repo, decision_repo = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    # The apply committed (ledger set) but the step-row write failed.
    status, _ = recs.apply_proposals(stored, [_card()])
    assert status == "saved"
    runs.record_step(stored, "recommendations", "failed")
    assert run_repo.run_by_seq(stored.seq).proposals_status == "failed"
    status, result = save_proposals_step(runs, recs, stored, [_card()])
    assert (status, result) == ("superseded", None)
    assert run_repo._runs[stored.seq]["steps"]["recommendations"] == ["failed", "saved"]
    assert run_repo.run_by_seq(stored.seq).proposals_status == "saved"
    with decision_repo.transaction(write=False) as tx:
        assert len(tx.recommendations()) == 1


def test_save_table_scan_evidence_storage_error_marks_failed(monkeypatch) -> None:
    runs, recs, run_repo, _ = _services()
    error = StoreUnavailableError("disk I/O error")

    def _fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(run_repo, "append_evidence", _fail)
    outcome = save_table_scan(runs, recs, _rec())
    assert isinstance(outcome, TableSaveOutcome)
    assert outcome.failed_step == "evidence"
    assert outcome.proposals is None
    assert outcome.error is error
    assert run_repo.run_by_seq(outcome.run.seq).evidence_status == "failed"
    assert run_repo.run_by_seq(outcome.run.seq).proposals_status == "pending"


def test_save_table_scan_evidence_caller_error_leaves_step_pending() -> None:
    """A StoredRunError stops the scan without marking the step failed."""
    runs, recs, run_repo, _ = _services()
    rec = _rec(cards=[], total_columns=1)
    outcome = save_table_scan(runs, recs, rec)
    assert outcome.failed_step == "evidence"
    assert isinstance(outcome.error, StoredRunError)
    assert run_repo.run_by_seq(outcome.run.seq).evidence_status == "pending"


def test_save_table_scan_proposals_storage_error_marks_failed() -> None:
    runs, recs, run_repo, decision_repo = _services()
    error = StoreUnavailableError("disk I/O error")
    decision_repo.fail_with = error
    outcome = save_table_scan(runs, recs, _rec())
    assert outcome.failed_step == "recommendations"
    assert outcome.error is error
    assert run_repo.run_by_seq(outcome.run.seq).evidence_status == "saved"
    assert run_repo.run_by_seq(outcome.run.seq).proposals_status == "failed"
    decision_repo.fail_with = None
    with decision_repo.transaction(write=False) as tx:
        assert tx.recommendations() == []


def test_save_table_scan_proposals_caller_error_leaves_step_pending() -> None:
    """Short cards stop the scan at the recommendations step, unmarked."""
    runs, recs, run_repo, _ = _services()
    rec = _rec(cards=[_card()], total_columns=2)
    outcome = save_table_scan(runs, recs, rec)
    assert outcome.failed_step == "recommendations"
    assert isinstance(outcome.error, StoredRunError)
    assert run_repo.run_by_seq(outcome.run.seq).evidence_status == "saved"
    assert run_repo.run_by_seq(outcome.run.seq).proposals_status == "pending"


def test_save_table_scan_propose_false_skips_recommendations() -> None:
    runs, recs, run_repo, decision_repo = _services()
    outcome = save_table_scan(runs, recs, _rec(), propose=False)
    assert outcome.failed_step is None
    assert outcome.proposals is None
    assert run_repo.run_by_seq(outcome.run.seq).evidence_status == "saved"
    assert run_repo.run_by_seq(outcome.run.seq).proposals_status == "pending"
    with decision_repo.transaction(write=False) as tx:
        assert tx.recommendations() == []


def test_save_proposals_step_busy_does_not_mark() -> None:
    runs, recs, run_repo, decision_repo = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    busy = StoreBusyError("busy")
    decision_repo.fail_with = busy
    with pytest.raises(StoreBusyError) as excinfo:
        save_proposals_step(runs, recs, stored, [_card()])
    assert excinfo.value is busy
    assert run_repo.run_by_seq(stored.seq).proposals_status == "pending"


def test_save_proposals_step_row_busy_reraises_unmarked(monkeypatch) -> None:
    """A busy step-row write re-raises unmarked: proposals stand, step pending."""
    runs, recs, run_repo, decision_repo = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    busy = StoreBusyError("busy")

    def _fail_busy(*args, **kwargs):
        raise busy

    monkeypatch.setattr(runs, "record_step", _fail_busy)
    with pytest.raises(StoreBusyError) as excinfo:
        save_proposals_step(runs, recs, stored, [_card()])
    assert excinfo.value is busy
    assert run_repo.run_by_seq(stored.seq).proposals_status == "pending"
    with decision_repo.transaction(write=False) as tx:
        assert len(tx.recommendations()) == 1


def test_save_proposals_step_row_io_error_marks_failed(monkeypatch) -> None:
    """A failed step-row write marks the step failed and re-raises."""
    runs, recs, run_repo, decision_repo = _services()
    stored = runs.record_run(_rec())
    assert runs.save_evidence(stored) == "saved"
    error = StoreUnavailableError("disk I/O error")

    def _fail_disk(*args, **kwargs):
        raise error

    monkeypatch.setattr(runs, "record_step", _fail_disk)
    with pytest.raises(StoreUnavailableError) as excinfo:
        save_proposals_step(runs, recs, stored, [_card()])
    assert excinfo.value is error
    assert run_repo.run_by_seq(stored.seq).proposals_status == "failed"
    with decision_repo.transaction(write=False) as tx:
        assert len(tx.recommendations()) == 1


def test_save_table_scan_superseded_outcome(monkeypatch) -> None:
    """A newer run's refresh surfaces as outcome.superseded, with no re-read."""
    runs, recs, run_repo, decision_repo = _services()

    def _superseded(self, run, cards, **kwargs):
        return "superseded", None

    monkeypatch.setattr(RecommendationService, "apply_proposals", _superseded)
    outcome = save_table_scan(runs, recs, _rec())
    assert outcome.failed_step is None
    assert outcome.proposals is None
    assert outcome.superseded is True
    assert run_repo.run_by_seq(outcome.run.seq).proposals_status == "superseded"


def test_save_table_scan_crash_run_skips_both_steps() -> None:
    runs, recs, run_repo, decision_repo = _services()
    # A crash record carries no cards: a crash rec with cards is not a
    # shape a scan produces.
    rec = _rec(cards=[], error="boom")
    outcome = save_table_scan(runs, recs, rec)
    assert outcome.failed_step is None
    assert outcome.proposals is None
    stored = run_repo.run_by_seq(outcome.run.seq)
    assert (stored.evidence_status, stored.proposals_status) == ("skipped", "skipped")
    with decision_repo.transaction(write=False) as tx:
        assert tx.recommendations() == []


def test_save_table_scan_usage_failure_skips_recommendations() -> None:
    runs, recs, run_repo, decision_repo = _services()
    rec = _rec(data_source_failures=[DataSourceFailure(check="usage", table="t")])
    outcome = save_table_scan(runs, recs, rec)
    assert outcome.failed_step is None
    assert outcome.proposals is None
    assert run_repo.run_by_seq(outcome.run.seq).proposals_status == "skipped"
    with decision_repo.transaction(write=False) as tx:
        assert tx.recommendations() == []

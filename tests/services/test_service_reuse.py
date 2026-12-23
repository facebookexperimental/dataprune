# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""RunService.latest_reusable over the in-memory fakes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fakes_storage import FakeDecisionRepo, FakeRunRepo
from helpers import make_run_record

from dataprune import __version__
from dataprune.core.evidence import format_age_span, scan_age_seconds
from dataprune.core.models import DataSourceFailure
from dataprune.core.runs import (
    RUN_RECORD_VERSION,
    EvidenceUndecodableError,
    RunRecordTooNewError,
    StoredRun,
    compute_evidence_fingerprint,
)
from dataprune.services.runs import ReuseExpectations, RunService

ADAPTER = "duckdb"
TABLE = "t"


def _service(repo=None):
    repo = repo or FakeRunRepo()
    return RunService(repo, repo)


def _expect(**overrides):
    values = {
        "dataprune_version": __version__,
        "adapter_options": {},
        "config_values": {},
        "max_age": timedelta(hours=24),
    }
    values.update(overrides)
    return ReuseExpectations(**values)


def _fingerprint(*, table=TABLE, adapter=ADAPTER):
    return compute_evidence_fingerprint(
        adapter=adapter, table=table, adapter_options={}, config_values={}
    )


def _now_iso():
    return datetime.now(UTC).isoformat()


def _seed(service, rec, *, save=True):
    stored = service.record_run(rec)
    if save:
        assert service.save_evidence(stored) == "saved"
    return stored


def _rec(**overrides):
    fields = {
        "table": TABLE,
        "adapter": ADAPTER,
        "recorded_at": _now_iso(),
        "record_version": RUN_RECORD_VERSION,
        "dataprune_version": __version__,
        "evidence_fingerprint": _fingerprint(),
        "evidence_cards": [],
        "kept": ["a"],
    }
    fields.update(overrides)
    return make_run_record(**fields)


def test_latest_reusable_happy_path() -> None:
    service = _service()
    _seed(service, _rec())
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is None
    assert decision.run is not None
    assert decision.evidence is not None
    assert decision.evidence.payload.run_id == "run1"


def test_latest_reusable_no_run() -> None:
    decision = _service().latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "no_run"
    assert decision.refusal.run is None


def test_latest_reusable_crashed() -> None:
    service = _service()
    _seed(service, _rec(error="boom", failed_stage="scan"))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "crashed"
    assert decision.refusal.detail == {"stage": "scan", "error": "boom"}


def test_latest_reusable_record_version_older() -> None:
    repo = FakeRunRepo()
    service = _service(repo)
    # An older record was written by another build;
    # save_evidence enforces the current version, so seed it
    # through the repo directly.
    version = RUN_RECORD_VERSION - 1
    repo.append_run(_rec(record_version=version))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "record_version_older"
    assert decision.refusal.detail["record_version"] == str(version)
    assert decision.refusal.detail["supported"] == str(RUN_RECORD_VERSION)


def test_latest_reusable_record_version_newer_raises() -> None:
    """A newer in-memory record raises instead of refusing to fall back."""
    repo = FakeRunRepo()
    service = _service(repo)
    repo.append_run(_rec(record_version=RUN_RECORD_VERSION + 1))
    with pytest.raises(RunRecordTooNewError, match="written by a newer DataPrune"):
        service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())


def test_latest_reusable_halted() -> None:
    service = _service()
    _seed(service, _rec(halted=True, halt_reason="breaker"))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "halted"
    assert decision.refusal.detail == {"reason": "breaker"}


def test_latest_reusable_data_source_failures() -> None:
    service = _service()
    _seed(
        service,
        _rec(
            data_source_failures=[
                DataSourceFailure(
                    check="usage",
                    table=TABLE,
                    columns=["col_a"],
                    cause="boom",
                    column_count=1,
                    cause_count=1,
                )
            ]
        ),
    )
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "data_source_failures"
    assert decision.refusal.detail == {"checks": "usage"}


def test_latest_reusable_version_mismatch() -> None:
    service = _service()
    _seed(service, _rec(dataprune_version="9.9.9"))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "version_mismatch"
    assert decision.refusal.detail == {"dataprune_version": "9.9.9", "build": __version__}


def test_latest_reusable_fingerprint_mismatch() -> None:
    service = _service()
    _seed(service, _rec(evidence_fingerprint="deadbeef"))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "fingerprint_mismatch"


def test_latest_reusable_unparsable_recorded_at() -> None:
    service = _service()
    _seed(service, _rec(recorded_at="not-a-date"))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "unparsable_recorded_at"


def test_latest_reusable_reuse_disabled() -> None:
    service = _service()
    _seed(service, _rec())
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect(max_age=timedelta(0)))
    assert decision.refusal is not None
    assert decision.refusal.kind == "reuse_disabled"


def test_latest_reusable_too_old() -> None:
    service = _service()
    _seed(service, _rec(recorded_at="2020-01-01T00:00:00+00:00"))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "too_old"
    assert decision.refusal.detail["age"] != ""


def test_latest_reusable_evidence_not_saved() -> None:
    service = _service()
    _seed(service, _rec(), save=False)
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "evidence_not_saved"
    assert decision.refusal.detail == {"status": "pending"}


class _StubQuery:
    def __init__(self, *, run=None, evidence=None, error=None):
        self._run = run
        self._evidence = evidence
        self._error = error

    def latest_run(self, adapter, table):
        return self._run

    def evidence_for_run(self, run):
        if self._error is not None:
            raise self._error
        return self._evidence


def _stub_service(*, run=None, evidence=None, error=None):
    return RunService(FakeRunRepo(), _StubQuery(run=run, evidence=evidence, error=error))


def _stored_run(rec, *, evidence_status="saved"):
    return StoredRun(
        seq=1,
        record=rec,
        attempt=1,
        evidence_status=evidence_status,
        proposals_status="saved",
    )


def test_latest_reusable_evidence_missing() -> None:
    service = _stub_service(run=_stored_run(_rec()), evidence=None)
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "evidence_missing"


def test_latest_reusable_evidence_undecodable() -> None:
    service = _stub_service(
        run=_stored_run(_rec()), error=EvidenceUndecodableError("corrupt payload")
    )
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "evidence_undecodable"
    assert "corrupt payload" in decision.refusal.detail["error"]


def test_latest_reusable_newest_across_spellings_wins() -> None:
    service = _service()
    _seed(service, _rec(table="t", run_id="run-old"))
    _seed(
        service,
        _rec(
            table="CANON",
            run_id="run-new",
            evidence_fingerprint=_fingerprint(table="CANON"),
        ),
    )
    decision = service.latest_reusable(ADAPTER, {"t", "CANON"}, expect=_expect())
    assert decision.refusal is None
    assert decision.run is not None
    assert decision.run.record.run_id == "run-new"


def test_latest_reusable_fingerprint_uses_candidate_table() -> None:
    # The fingerprint is table-sensitive: a run stored under the
    # canonical spelling matches the fingerprint for that spelling,
    # not for the requested one.
    service = _service()
    _seed(
        service,
        _rec(
            table="CANON",
            run_id="run1",
            evidence_fingerprint=_fingerprint(table="CANON"),
        ),
    )
    decision = service.latest_reusable(ADAPTER, {"t", "CANON"}, expect=_expect())
    assert decision.refusal is None


def test_latest_reusable_too_old_age_span() -> None:
    service = _service()
    _seed(service, _rec(recorded_at="2020-01-01T00:00:00+00:00"))
    # One instant for both reads: the rendered age in days increments
    # at UTC midnight, so a second clock read here could name the
    # next day.
    now = datetime.now(UTC)
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect(), now=now)
    assert decision.refusal is not None
    age = scan_age_seconds("2020-01-01T00:00:00+00:00", now=now)
    assert age is not None
    assert decision.refusal.detail["age"] == format_age_span(age)


def test_latest_reusable_rejects_missing_fingerprint() -> None:
    service = _service()
    _seed(service, _rec(evidence_fingerprint=None))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect())
    assert decision.refusal is not None
    assert decision.refusal.kind == "fingerprint_mismatch"


def test_latest_by_column_returns_newest_generation() -> None:
    from dataprune.core.recommendations import (
        DecisionAction,
        DecisionOrigin,
        RecommendationState,
    )
    from dataprune.services.recommendations import RecommendationService
    from dataprune.storage.contracts import NewDecisionEvent, NewRecommendation

    repo = FakeDecisionRepo()
    service = RecommendationService(repo)
    for generation, fingerprint in ((0, "fp-old"), (1, "fp-new")):
        with repo.transaction(write=True) as tx:
            rec = tx.insert_recommendation(
                NewRecommendation(
                    adapter=ADAPTER,
                    table=TABLE,
                    column="c",
                    schema_fingerprint=fingerprint,
                    generation=generation,
                    run_id="run1",
                    candidate_commit=None,
                    created_at="2026-01-01T00:00:00",
                    last_seen_run_id="run1",
                    scan_verdict=None,
                    scan_verdict_blockers=None,
                    scan_scheduled_source=None,
                )
            )
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="system",
                    recorded_at="2026-01-01T00:00:00",
                    action=DecisionAction.PROPOSE,
                    reason=None,
                    prev_state=None,
                    new_state=RecommendationState.PROPOSED,
                    expires_at=None,
                    origin=DecisionOrigin.SCAN,
                ),
            )
    latest = service.latest_by_column(ADAPTER, TABLE)
    assert latest["c"].schema_fingerprint == "fp-new"
    assert latest["c"].generation == 1


def test_latest_reusable_refuses_future_recorded_at() -> None:
    service = _service()
    now = datetime.now(UTC)
    ahead = (now + timedelta(hours=1)).isoformat()
    _seed(service, _rec(recorded_at=ahead))
    decision = service.latest_reusable(ADAPTER, {TABLE}, expect=_expect(), now=now)
    assert decision.refusal is not None
    assert decision.refusal.kind == "future_recorded_at"
    assert decision.refusal.detail["ahead"] == "1h 0m"

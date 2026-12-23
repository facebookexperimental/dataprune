# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""RecommendationService over the in-memory fakes.

Hypothesis is not a project dependency, so the properties are pinned
deterministically: the state matrix enumerates every state, and the
verdict matrix enumerates every withholding combination.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest
from fakes_storage import FakeDecisionRepo, FakeRunRepo
from helpers import make_run_record

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.protocols import Known
from dataprune.core.expiry import PastExpiryError
from dataprune.core.models import ColumnMetadata, DataSourceFailure, EvidenceCard, Verdict
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionOrigin,
    IllegalTransitionError,
    Recommendation,
    RecommendationNotFoundError,
    RecommendationState,
    UnevaluatedAcknowledgement,
    schema_fingerprint_for_table,
)
from dataprune.core.runs import StoredRunError
from dataprune.services.errors import DecisionRecordedUnconfirmedError
from dataprune.services.recommendations import (
    DecisionCommand,
    RecommendationRef,
    RecommendationService,
)
from dataprune.services.runs import RunService
from dataprune.storage.contracts import (
    NewDecisionEvent,
    NewRecommendation,
    RunKey,
    StaleVersionError,
    StoreBusyError,
    StoreIntegrityError,
    StoreUnavailableError,
)

ADAPTER = "snow"
TABLE = "t"
FP = "fp"
RUN = "run-1"
NOW = "2026-01-01T00:00:00"


def _seed(
    repo: FakeDecisionRepo,
    column: str,
    *,
    adapter: str = ADAPTER,
    table: str = TABLE,
    fingerprint: str = FP,
    generation: int = 0,
    state: RecommendationState = RecommendationState.PROPOSED,
    verdict: str | None = None,
    scheduled_source: str | None = None,
    absent_since: str | None = None,
    last_force: bool = False,
    relation_name: str | None = None,
    chain: (
        list[
            tuple[DecisionAction, RecommendationState, bool]
            | tuple[DecisionAction, RecommendationState, bool, str | None]
        ]
        | None
    ) = None,
) -> Recommendation:
    """Seed one recommendation folded to ``state`` via its natural chain.

    ``chain`` overrides the natural chain with an explicit event
    sequence after the PROPOSE event, for histories no single
    decision reaches. Entries are ``(action, new_state, force)``
    or ``(action, new_state, force, expires_at)``.
    """
    with repo.transaction(write=True) as tx:
        rec = tx.insert_recommendation(
            NewRecommendation(
                adapter=adapter,
                table=table,
                column=column,
                schema_fingerprint=fingerprint,
                generation=generation,
                run_id=RUN,
                candidate_commit=None,
                created_at=NOW,
                last_seen_run_id=RUN,
                scan_verdict=verdict,
                scan_verdict_blockers=None,
                scan_scheduled_source=scheduled_source,
                relation_name=relation_name,
            )
        )
        tx.append_event(
            rec.id,
            NewDecisionEvent(
                actor="system",
                recorded_at=NOW,
                action=DecisionAction.PROPOSE,
                reason=None,
                prev_state=None,
                new_state=RecommendationState.PROPOSED,
                expires_at=None,
                origin=DecisionOrigin.SCAN,
            ),
        )
        if chain is None:
            chain = []
            if state == RecommendationState.APPROVED:
                chain = [(DecisionAction.APPROVE, RecommendationState.APPROVED, last_force)]
            elif state == RecommendationState.REJECTED:
                chain = [(DecisionAction.REJECT, RecommendationState.REJECTED, False)]
            elif state == RecommendationState.EMITTED:
                chain = [
                    (DecisionAction.APPROVE, RecommendationState.APPROVED, False),
                    (DecisionAction.EMIT, RecommendationState.EMITTED, False),
                ]
        prev = RecommendationState.PROPOSED
        for item in chain:
            action, new_state, force = item[0], item[1], item[2]
            expires_at = item[3] if len(item) == 4 else None
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="owner",
                    recorded_at=NOW,
                    action=action,
                    reason="seed",
                    prev_state=prev,
                    new_state=new_state,
                    expires_at=expires_at,
                    force=force,
                    origin=DecisionOrigin.HUMAN,
                ),
            )
            prev = new_state
        if absent_since is not None:
            tx.mark_absent(adapter, table, column, absent_since)
    service = RecommendationService(repo)
    seeded = service.get(adapter, table, column, fingerprint)
    assert seeded is not None
    return seeded


def _service(repo: FakeDecisionRepo | None = None) -> RecommendationService:
    return RecommendationService(repo or FakeDecisionRepo())


def test_get_latest_and_fingerprint() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", fingerprint="fp-a", generation=0)
    _seed(repo, "c", fingerprint="fp-b", generation=1)
    service = _service(repo)
    assert service.get(ADAPTER, TABLE, "c").generation == 1
    assert service.get(ADAPTER, TABLE, "c", "fp-a") is not None
    assert service.get(ADAPTER, TABLE, "c", "fp-a").generation == 0
    assert service.get(ADAPTER, TABLE, "c", "fp-missing") is None
    assert service.get("other", TABLE, "c") is None
    assert service.get(ADAPTER, TABLE, "missing") is None


def test_get_state_folds_from_last_event() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", state=RecommendationState.APPROVED)
    rec = _service(repo).get(ADAPTER, TABLE, "c")
    assert rec is not None
    assert rec.state == RecommendationState.APPROVED
    assert [e.action for e in rec.events] == [
        DecisionAction.PROPOSE,
        DecisionAction.APPROVE,
    ]


def test_list_filters_and_order() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "b-col", table="b", state=RecommendationState.APPROVED)
    _seed(repo, "a-col", table="a", state=RecommendationState.PROPOSED)
    _seed(repo, "a-col", table="a", fingerprint="fp-2", generation=1)
    _seed(repo, "other-col", adapter="duckdb", table="a")
    service = _service(repo)
    listed = service.list()
    assert [(r.table, r.column, r.generation) for r in listed] == [
        ("a", "a-col", 0),
        ("a", "a-col", 1),
        ("a", "other-col", 0),
        ("b", "b-col", 0),
    ]
    assert [r.column for r in service.list(adapter="duckdb")] == ["other-col"]
    assert {r.column for r in service.list(table="b")} == {"b-col"}
    assert {r.column for r in service.list(state=RecommendationState.APPROVED)} == {"b-col"}
    assert {r.column for r in service.list(state=" approved ")} == {"b-col"}
    with pytest.raises(ValueError, match="unknown recommendation state"):
        service.list(state="bogus")


def test_events_across_generations_oldest_first() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", generation=0)
    _seed(repo, "c", fingerprint="fp-2", generation=1, state=RecommendationState.APPROVED)
    events = _service(repo).events(ADAPTER, TABLE, "c")
    assert [(e.action, e.seq) for e in events] == [
        (DecisionAction.PROPOSE, 1),
        (DecisionAction.PROPOSE, 2),
        (DecisionAction.APPROVE, 3),
    ]
    assert _service(repo).events(ADAPTER, TABLE, "missing") == []


@pytest.mark.parametrize("state", list(RecommendationState))
def test_approved_columns_state_matrix(state: RecommendationState) -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", state=state)
    service = _service(repo)
    assert service.approved_columns(ADAPTER, TABLE) == (
        ["c"] if state == RecommendationState.APPROVED else []
    )
    assert service.approved_columns(ADAPTER, TABLE, include_emitted=True) == (
        ["c"] if state in (RecommendationState.APPROVED, RecommendationState.EMITTED) else []
    )


def test_approved_columns_absent_and_fingerprint() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "absent", state=RecommendationState.APPROVED, absent_since="run-0")
    _seed(repo, "other-fp", state=RecommendationState.APPROVED, fingerprint="fp-2")
    _seed(repo, "kept", state=RecommendationState.APPROVED)
    service = _service(repo)
    assert service.approved_columns(ADAPTER, TABLE) == ["kept", "other-fp"]
    assert service.approved_columns(ADAPTER, TABLE, schema_fingerprint=FP) == ["kept"]
    assert service.approved_columns(ADAPTER, TABLE, schema_fingerprint="fp-2") == ["other-fp"]


def test_approved_columns_keep_verdict() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "withheld", state=RecommendationState.APPROVED, verdict="keep")
    _seed(
        repo,
        "force-approved",
        state=RecommendationState.APPROVED,
        verdict=" Keep ",
        last_force=True,
    )
    _seed(
        repo,
        "withheld-emitted",
        state=RecommendationState.EMITTED,
        verdict="keep",
    )
    _seed(repo, "prune-verdict", state=RecommendationState.APPROVED, verdict="prune")
    service = _service(repo)
    assert service.approved_columns(ADAPTER, TABLE) == ["force-approved", "prune-verdict"]
    assert service.approved_columns(ADAPTER, TABLE, include_emitted=True) == [
        "force-approved",
        "prune-verdict",
    ]


def test_approved_columns_keep_verdict_survives_reapproval_without_force() -> None:
    """A force approval is spent: reject + plain re-approve still withholds."""
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        verdict="keep",
        chain=[
            (DecisionAction.APPROVE, RecommendationState.APPROVED, True),
            (DecisionAction.REJECT, RecommendationState.REJECTED, False),
            (DecisionAction.APPROVE, RecommendationState.APPROVED, False),
        ],
    )
    assert _service(repo).approved_columns(ADAPTER, TABLE) == []


def test_approved_columns_keep_verdict_case_and_whitespace() -> None:
    """KEEP verdicts withhold in every case and whitespace form."""
    repo = FakeDecisionRepo()
    _seed(repo, "upper", state=RecommendationState.APPROVED, verdict="Keep")
    _seed(repo, "padded", state=RecommendationState.APPROVED, verdict=" keep ")
    _seed(repo, "plain", state=RecommendationState.APPROVED, verdict="keep")
    assert _service(repo).approved_columns(ADAPTER, TABLE) == []


def test_approved_columns_scheduled_verdict_has_no_force_carve_out() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "scheduled",
        state=RecommendationState.APPROVED,
        verdict="already_scheduled",
        scheduled_source="cleanup-list",
        last_force=True,
    )
    _seed(
        repo,
        "scheduled-emitted",
        state=RecommendationState.EMITTED,
        verdict="already_scheduled",
    )
    service = _service(repo)
    assert service.approved_columns(ADAPTER, TABLE) == []
    assert service.approved_columns(ADAPTER, TABLE, include_emitted=True) == []


def test_approved_columns_latest_generation_wins() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "superseded", generation=0, state=RecommendationState.APPROVED)
    _seed(repo, "superseded", fingerprint="fp-2", generation=1, state=RecommendationState.PROPOSED)
    _seed(repo, "promoted", generation=0, state=RecommendationState.PROPOSED)
    _seed(repo, "promoted", fingerprint="fp-2", generation=1, state=RecommendationState.APPROVED)
    assert _service(repo).approved_columns(ADAPTER, TABLE) == ["promoted"]


@pytest.mark.parametrize(
    "error",
    [StoreBusyError("database is locked"), StoreUnavailableError("disk I/O error")],
)
def test_read_errors_propagate_as_storage_errors(error: Exception) -> None:
    service = _service(FakeDecisionRepo(fail_with=error))
    with pytest.raises(type(error), match=str(error)) as excinfo:
        service.get(ADAPTER, TABLE, "c")
    assert excinfo.value is error


def test_service_reraises_wrapped_storage_error_not_the_wrapped_cause() -> None:
    """A service that unwrapped its own errors fails this: the wrapped cause must not escape."""
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    wrapped = sqlite3.OperationalError("database is locked")
    error = StoreBusyError(wrapped)
    assert error.wrapped is wrapped
    repo.fail_with = error
    service = _service(repo)
    with pytest.raises(StoreBusyError) as excinfo:
        service.get(ADAPTER, TABLE, "c")
    assert excinfo.value is error
    with pytest.raises(StoreBusyError) as excinfo:
        service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    assert excinfo.value is error
    with pytest.raises(StoreBusyError) as excinfo:
        service.record_emit_once(
            ADAPTER, TABLE, "c", actor="u", reason="emitted ddl", run_id="run1"
        )
    assert excinfo.value is error


def test_fake_write_transaction_rolls_back() -> None:
    repo = FakeDecisionRepo()
    with pytest.raises(RuntimeError, match="boom"), repo.transaction(write=True) as tx:
        tx.insert_recommendation(
            NewRecommendation(
                adapter=ADAPTER,
                table=TABLE,
                column="c",
                schema_fingerprint=FP,
                generation=0,
                run_id=RUN,
                candidate_commit=None,
                created_at=NOW,
                last_seen_run_id=RUN,
                scan_verdict=None,
                scan_verdict_blockers=None,
                scan_scheduled_source=None,
            )
        )
        raise RuntimeError("boom")
    assert _service(repo).list() == []
    with repo.transaction(write=True) as tx:
        tx.insert_recommendation(
            NewRecommendation(
                adapter=ADAPTER,
                table=TABLE,
                column="c",
                schema_fingerprint=FP,
                generation=0,
                run_id=RUN,
                candidate_commit=None,
                created_at=NOW,
                last_seen_run_id=RUN,
                scan_verdict=None,
                scan_verdict_blockers=None,
                scan_scheduled_source=None,
            )
        )
    assert [r.column for r in _service(repo).list()] == ["c"]


def test_fake_duplicate_insert_matches_backend_shape() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    with (
        repo.transaction(write=True) as tx,
        pytest.raises(StoreIntegrityError) as excinfo,
    ):
        tx.insert_recommendation(
            NewRecommendation(
                adapter=ADAPTER,
                table=TABLE,
                column="c",
                schema_fingerprint=FP,
                generation=0,
                run_id=RUN,
                candidate_commit=None,
                created_at=NOW,
                last_seen_run_id=RUN,
                scan_verdict=None,
                scan_verdict_blockers=None,
                scan_scheduled_source=None,
            )
        )
    assert isinstance(excinfo.value.wrapped, sqlite3.IntegrityError)


def test_fake_append_event_version_check() -> None:
    repo = FakeDecisionRepo()
    rec = _seed(repo, "c")
    with repo.transaction(write=True) as tx:
        with pytest.raises(StaleVersionError):
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="owner",
                    recorded_at=NOW,
                    action=DecisionAction.APPROVE,
                    reason="seed",
                    prev_state=RecommendationState.PROPOSED,
                    new_state=RecommendationState.APPROVED,
                    expires_at=None,
                    origin=DecisionOrigin.HUMAN,
                ),
                expected_version=99,
            )
        tx.append_event(
            rec.id,
            NewDecisionEvent(
                actor="owner",
                recorded_at=NOW,
                action=DecisionAction.APPROVE,
                reason="seed",
                prev_state=RecommendationState.PROPOSED,
                new_state=RecommendationState.APPROVED,
                expires_at=None,
                origin=DecisionOrigin.HUMAN,
            ),
            expected_version=1,
        )
    assert _service(repo).get(ADAPTER, TABLE, "c").state == RecommendationState.APPROVED


def test_record_decision_approve_appends_event() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    rec = _service(repo).record_decision(
        ADAPTER, TABLE, "c", actor="owner", action="approve", reason="looks dead"
    )
    assert rec.state == RecommendationState.APPROVED
    assert len(rec.events) == 2
    event = rec.events[-1]
    assert (event.actor, event.action, event.reason) == (
        "owner",
        DecisionAction.APPROVE,
        "looks dead",
    )
    assert event.prev_state == RecommendationState.PROPOSED
    assert event.new_state == RecommendationState.APPROVED
    assert event.force is False


def test_record_decision_validates_actor_reason_and_action() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    service = _service(repo)
    with pytest.raises(ValueError, match="resolved actor"):
        service.record_decision(ADAPTER, TABLE, "c", actor="  ", action="approve", reason="ok")
    with pytest.raises(ValueError, match="requires a reason"):
        service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="  ")
    with pytest.raises(ValueError, match="propose is not a decision"):
        service.record_decision(ADAPTER, TABLE, "c", actor="u", action="propose", reason="ok")
    with pytest.raises(ValueError, match="unknown decision action"):
        service.record_decision(ADAPTER, TABLE, "c", actor="u", action="bogus", reason="ok")
    assert _service(repo).get(ADAPTER, TABLE, "c").state == RecommendationState.PROPOSED


def test_record_decision_unknown_column_and_illegal_transition() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    with pytest.raises(RecommendationNotFoundError, match="scan first"):
        service.record_decision(ADAPTER, TABLE, "missing", actor="u", action="approve", reason="ok")
    _seed(repo, "c", state=RecommendationState.APPROVED)
    with pytest.raises(IllegalTransitionError, match="cannot approve .* from approved"):
        service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    _seed(repo, "d")
    with pytest.raises(IllegalTransitionError, match="cannot emit .* from proposed"):
        service.record_decision(ADAPTER, TABLE, "d", actor="u", action="emit", reason="ok")


def test_record_decision_absent_column_refuses_approve_and_emit() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", state=RecommendationState.APPROVED, absent_since="run-0")
    service = _service(repo)
    with pytest.raises(IllegalTransitionError, match="not in latest scan"):
        service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    with pytest.raises(IllegalTransitionError, match="not in latest scan"):
        service.record_decision(ADAPTER, TABLE, "c", actor="u", action="emit", reason="ok")
    rejected = service.record_decision(
        ADAPTER, TABLE, "c", actor="u", action="reject", reason="hold on"
    )
    assert rejected.state == RecommendationState.REJECTED


def test_record_decision_keep_alive_expiry_rules() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    service = _service(repo)
    with pytest.raises(PastExpiryError, match="already in the past"):
        service.record_decision(
            ADAPTER,
            TABLE,
            "c",
            actor="u",
            action="keep_alive",
            reason="hold",
            expires_at="2000-01-01",
        )
    held = service.record_decision(
        ADAPTER,
        TABLE,
        "c",
        actor="u",
        action="keep_alive",
        reason="hold",
        expires_at="2099-01-01T00:00:00Z",
    )
    assert held.state == RecommendationState.REJECTED
    assert held.events[-1].expires_at == "2099-01-01T00:00:00+00:00"
    permanent = service.record_decision(
        ADAPTER, TABLE, "c", actor="u", action="keep_alive", reason="hold"
    )
    assert permanent.state == RecommendationState.REJECTED
    assert permanent.events[-1].expires_at is None


def test_record_decision_lift_keeps_live_reject() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    service = _service(repo)
    service.record_decision(
        ADAPTER, TABLE, "c", actor="u", action="reject", reason="snooze", expires_at="2099-01-01"
    )
    lifted = service.record_decision(ADAPTER, TABLE, "c", actor="u", action="lift", reason="lift")
    assert lifted.state == RecommendationState.REJECTED
    repo2 = FakeDecisionRepo()
    _seed(repo2, "c")
    service2 = _service(repo2)
    service2.record_decision(ADAPTER, TABLE, "c", actor="u", action="keep_alive", reason="hold")
    lifted2 = service2.record_decision(ADAPTER, TABLE, "c", actor="u", action="lift", reason="lift")
    assert lifted2.state == RecommendationState.PROPOSED


def test_record_decision_reopen_and_force() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", state=RecommendationState.APPROVED)
    service = _service(repo)
    reopened = service.record_decision(
        ADAPTER, TABLE, "c", actor="u", action="reopen", reason="pull back"
    )
    assert reopened.state == RecommendationState.PROPOSED
    forced = service.record_decision(
        ADAPTER, TABLE, "c", actor="u", action="approve", reason="override", force=True
    )
    assert forced.state == RecommendationState.APPROVED
    assert forced.events[-1].force is True


def test_record_decision_strips_actor_and_reason() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    rec = _service(repo).record_decision(
        ADAPTER, TABLE, "c", actor="  owner  ", action="approve", reason="  looks dead  "
    )
    assert rec.events[-1].actor == "owner"
    assert rec.events[-1].reason == "looks dead"


def test_record_decision_action_case_insensitive() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    rec = _service(repo).record_decision(
        ADAPTER, TABLE, "c", actor="u", action=" APPROVE ", reason="ok"
    )
    assert rec.state == RecommendationState.APPROVED
    assert rec.events[-1].action == DecisionAction.APPROVE


def test_record_decision_propagates_storage_error() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    error = StoreUnavailableError("disk I/O error")
    repo.fail_with = error
    with pytest.raises(StoreUnavailableError) as excinfo:
        _service(repo).record_decision(
            ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok"
        )
    assert excinfo.value is error


def test_record_decision_busy_read_back_reports_recorded() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    repo.fail_next(2, StoreBusyError("database is locked"))
    with pytest.raises(DecisionRecordedUnconfirmedError, match="reading it back failed"):
        _service(repo).record_decision(
            ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok"
        )
    assert _service(repo).get(ADAPTER, TABLE, "c").state == RecommendationState.APPROVED


def test_record_decision_nonbusy_read_back_propagates() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    error = StoreUnavailableError("disk I/O error")
    repo.fail_next(2, error)
    with pytest.raises(StoreUnavailableError) as excinfo:
        _service(repo).record_decision(
            ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok"
        )
    assert excinfo.value is error
    assert _service(repo).get(ADAPTER, TABLE, "c").state == RecommendationState.APPROVED


def test_record_emit_once_records_dedupes_and_reopens() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", state=RecommendationState.APPROVED)
    service = _service(repo)
    recorded = service.record_emit_once(
        ADAPTER, TABLE, "c", actor="u", reason="emitted ddl", run_id="run1"
    )
    assert recorded is not None and recorded.state == RecommendationState.EMITTED
    assert [e.action for e in recorded.events].count(DecisionAction.EMIT) == 1
    assert recorded.events[-1].reason == "emitted ddl for run run1"
    assert (
        service.record_emit_once(
            ADAPTER, TABLE, "c", actor="u", reason="emitted ddl", run_id="run1"
        )
        is None
    )
    assert len(service.get(ADAPTER, TABLE, "c").events) == 3
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="reopen", reason="pull back")
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    recorded2 = service.record_emit_once(
        ADAPTER, TABLE, "c", actor="u", reason="emitted ddl", run_id="run1"
    )
    assert recorded2 is not None and recorded2.state == RecommendationState.EMITTED
    assert [e.action for e in recorded2.events].count(DecisionAction.EMIT) == 2


def test_record_emit_once_other_run_records_again_and_proposed_refuses() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c", state=RecommendationState.APPROVED)
    service = _service(repo)
    service.record_emit_once(ADAPTER, TABLE, "c", actor="u", reason="emitted ddl", run_id="run1")
    second = service.record_emit_once(
        ADAPTER, TABLE, "c", actor="u", reason="emitted ddl", run_id="run2"
    )
    assert second is not None and second.state == RecommendationState.EMITTED
    assert [e.action for e in second.events].count(DecisionAction.EMIT) == 2
    _seed(repo, "d")
    with pytest.raises(IllegalTransitionError, match="cannot emit .* from proposed"):
        service.record_emit_once(
            ADAPTER, TABLE, "d", actor="u", reason="emitted ddl", run_id="run1"
        )


def test_note_reject_expired_returns_to_review_and_idempotent() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    service = _service(repo)
    noted = service.note_reject_expired(ADAPTER, TABLE, "c")
    assert noted is not None and noted.state == RecommendationState.PROPOSED
    assert noted.events[-1].action == DecisionAction.PROPOSE
    assert noted.events[-1].reason == "reject expired on 2000-01-01; column re-enters review"
    assert len(service.get(ADAPTER, TABLE, "c").events) == 3
    again = service.note_reject_expired(ADAPTER, TABLE, "c")
    assert again is not None and len(again.events) == 3


def test_note_reject_expired_custom_reason() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    noted = _service(repo).note_reject_expired(ADAPTER, TABLE, "c", reason="custom")
    assert noted is not None and noted.events[-1].reason == "custom"


def test_note_keep_alive_expired_returns_to_review_and_idempotent() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    service = _service(repo)
    noted = service.note_keep_alive_expired(ADAPTER, TABLE, "c")
    assert noted is not None and noted.state == RecommendationState.PROPOSED
    assert noted.events[-1].reason == "keep-alive expired on 2000-01-01; column re-enters review"
    again = service.note_keep_alive_expired(ADAPTER, TABLE, "c")
    assert again is not None and len(again.events) == 3


def test_note_keep_alive_expired_credits_resumed_reject() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-06-01"),
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2000-01-01"),
        ],
    )
    noted = _service(repo).note_keep_alive_expired(ADAPTER, TABLE, "c")
    assert noted is not None and noted.state == RecommendationState.PROPOSED
    assert noted.events[-1].reason == "reject expired on 2000-06-01; column re-enters review"


def test_note_expiry_noops() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    assert service.note_reject_expired(ADAPTER, TABLE, "missing") is None
    assert service.note_keep_alive_expired(ADAPTER, TABLE, "missing") is None
    _seed(repo, "proposed")
    assert len(service.note_reject_expired(ADAPTER, TABLE, "proposed").events) == 1
    # Future expiry: nothing to note.
    _seed(
        repo,
        "future",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2099-01-01")],
    )
    assert len(service.note_reject_expired(ADAPTER, TABLE, "future").events) == 2
    # Expired reject under a live hold stays held.
    _seed(
        repo,
        "held",
        chain=[
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-01-01"),
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2099-01-01"),
        ],
    )
    assert len(service.note_reject_expired(ADAPTER, TABLE, "held").events) == 3
    # Hold expired but a live reject resumes: the column stays rejected.
    _seed(
        repo,
        "resumed",
        chain=[
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, "2099-01-01"),
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2000-01-01"),
        ],
    )
    assert len(service.note_keep_alive_expired(ADAPTER, TABLE, "resumed").events) == 3


def test_note_expiry_propagates_storage_error() -> None:
    repo = FakeDecisionRepo()
    error = StoreUnavailableError("disk I/O error")
    repo.fail_with = error
    with pytest.raises(StoreUnavailableError) as excinfo:
        _service(repo).note_reject_expired(ADAPTER, TABLE, "c")
    assert excinfo.value is error


def test_expiry_and_ack_methods_reraise_wrapped_storage_errors() -> None:
    """Expiry and ack methods re-raise a wrapped storage error, not the wrapped cause."""
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    wrapped = sqlite3.OperationalError("database is locked")
    error = StoreBusyError(wrapped)
    assert error.wrapped is wrapped
    repo.fail_with = error
    service = _service(repo)
    for call in (
        lambda: service.note_reject_expired(ADAPTER, TABLE, "c"),
        lambda: service.note_keep_alive_expired(ADAPTER, TABLE, "c"),
        lambda: service.record_unevaluated_acknowledgement(_ack()),
        lambda: service.unevaluated_acknowledgements(),
    ):
        with pytest.raises(StoreBusyError) as excinfo:
            call()
        assert excinfo.value is error


def _ack(**overrides) -> UnevaluatedAcknowledgement:
    values: dict = {
        "guard": "usage",
        "reason": "accepted",
        "actor": "u",
        "run_id": "run1",
        "adapter": ADAPTER,
        "table": TABLE,
        "columns": ["c"],
    }
    values.update(overrides)
    return UnevaluatedAcknowledgement(**values)


def test_record_unevaluated_acknowledgement_round_trip() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "c")
    service = _service(repo)
    stored = service.record_unevaluated_acknowledgement(
        _ack(columns=[" b ", "a", "b"], max_decision_seq=999)
    )
    assert stored.columns == [" b ", "a", "b"]
    assert stored.max_decision_seq == 1
    assert stored.recorded_at != ""
    assert service.unevaluated_acknowledgements() == [stored]
    assert service.unevaluated_acknowledgements(adapter="other") == []
    assert service.unevaluated_acknowledgements(run_id="run1") == [stored]
    assert service.unevaluated_acknowledgements(run_id="other") == []


@pytest.mark.parametrize(
    "override",
    [
        {"guard": "  "},
        {"reason": "  "},
        {"reason": "x" * 501},
        {"reason": "�\ud800"},
        {"actor": "  "},
        {"run_id": "  "},
        {"adapter": "  "},
        {"table": "  "},
        {"columns": []},
        {"columns": ["  ", ""]},
    ],
)
def test_record_unevaluated_acknowledgement_validates(override: dict) -> None:
    with pytest.raises(ValueError):
        _service(FakeDecisionRepo()).record_unevaluated_acknowledgement(_ack(**override))


def _observe(service, repo, columns, **kwargs):
    return service.record_observation(
        ADAPTER, TABLE, columns, schema_fingerprint=kwargs.pop("fingerprint", FP), **kwargs
    )


def test_propose_touch_vs_new_generation_and_counts() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    first = _observe(service, repo, {"a": "INT", "b": "INT"}, run_id="run1")
    assert (first.new_count, first.unchanged_count) == (2, 0)
    assert [r.generation for r in first] == [0, 0]
    rescan = _observe(service, repo, {"a": "INT", "b": "INT"}, run_id="run2")
    assert (rescan.new_count, rescan.unchanged_count) == (0, 2)
    assert [r.last_seen_run_id for r in rescan] == ["run2", "run2"]
    regened = _observe(service, repo, {"a": "INT", "b": "INT"}, run_id="run3", fingerprint="fp2")
    assert (regened.new_count, regened.unchanged_count) == (2, 0)
    assert [r.generation for r in regened] == [1, 1]


def test_propose_live_hold_and_rejection_carry_approvals_never_carry() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"h": "INT", "r": "INT", "a": "INT"}, run_id="run1")
    service.record_decision(
        ADAPTER, TABLE, "h", actor="u", action="keep_alive", reason="hold", expires_at="2099-01-01"
    )
    service.record_decision(
        ADAPTER, TABLE, "r", actor="u", action="reject", reason="wait", expires_at="2099-01-01"
    )
    service.record_decision(ADAPTER, TABLE, "a", actor="u", action="approve", reason="ok")
    regened = _observe(
        service, repo, {"h": "INT", "r": "INT", "a": "INT"}, run_id="run2", fingerprint="fp2"
    )
    by_col = {r.column: r for r in regened}
    assert by_col["h"].state == RecommendationState.REJECTED
    assert any(
        e.action == DecisionAction.KEEP_ALIVE and "carried from gen 0" in (e.reason or "")
        for e in by_col["h"].events
    )
    assert by_col["r"].state == RecommendationState.REJECTED
    assert any(
        e.action == DecisionAction.REJECT and "carried from gen 0" in (e.reason or "")
        for e in by_col["r"].events
    )
    assert by_col["a"].state == RecommendationState.PROPOSED
    assert all(e.action != DecisionAction.APPROVE for e in by_col["a"].events)


def test_propose_readded_column_carries_only_live_hold() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"h": "INT", "r": "INT"}, run_id="run1")
    service.record_decision(
        ADAPTER, TABLE, "h", actor="u", action="keep_alive", reason="hold", expires_at="2099-01-01"
    )
    service.record_decision(
        ADAPTER, TABLE, "r", actor="u", action="reject", reason="wait", expires_at="2099-01-01"
    )
    _observe(service, repo, {}, run_id="run2")
    assert service.get(ADAPTER, TABLE, "h").absent_since_run_id == "run2"
    assert service.get(ADAPTER, TABLE, "r").absent_since_run_id == "run2"
    readded = _observe(service, repo, {"h": "INT", "r": "INT"}, run_id="run3")
    by_col = {r.column: r for r in readded}
    assert by_col["h"].generation == 1
    assert by_col["h"].state == RecommendationState.REJECTED
    assert any(
        e.action == DecisionAction.KEEP_ALIVE and "carried from gen 0" in (e.reason or "")
        for e in by_col["h"].events
    )
    assert by_col["r"].generation == 1
    assert by_col["r"].state == RecommendationState.PROPOSED
    assert [e.action for e in by_col["r"].events] == [DecisionAction.PROPOSE]


def test_propose_scheduled_columns_never_proposed() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    assert (
        _observe(
            service,
            repo,
            {"c": "INT"},
            run_id="run1",
            verdicts={"c": "already_scheduled"},
            scheduled_sources={"c": "cleanup-list"},
        )
        == []
    )
    assert service.get(ADAPTER, TABLE, "c") is None
    _observe(service, repo, {"c": "INT"}, run_id="run2", verdicts={"c": "prune"})
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run3",
        verdicts={"c": "already_scheduled"},
        scheduled_sources={"c": "cleanup-list"},
    )
    assert len(refreshed) == 1 and refreshed[0].generation == 0
    assert refreshed[0].scan_verdict == "already_scheduled"
    assert refreshed[0].scan_scheduled_source == "cleanup-list"
    assert (refreshed.new_count, refreshed.unchanged_count) == (0, 1)


def test_propose_scheduled_supersede_returns_post_write_version() -> None:
    """A scheduled rescan superseding an approval returns the post-append version."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "prune"})
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    # A rescan with a changed schema and an already_scheduled verdict
    # supersedes the approval: the supersede appends one event.
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        fingerprint="fp2",
        verdicts={"c": "already_scheduled"},
        scheduled_sources={"c": "cleanup-list"},
    )
    assert len(refreshed) == 1
    assert refreshed[0].state == RecommendationState.PROPOSED
    stored = service.get(ADAPTER, TABLE, "c")
    assert stored is not None
    assert refreshed[0].version == stored.version == 3
    # The returned version works as `expected`: the expected check
    # passes (a stale version would raise StaleVersionError first),
    # and the scheduled gate then refuses, as it should.
    from dataprune.services.errors import DecisionRefusedError

    with pytest.raises(DecisionRefusedError) as excinfo:
        service.decide(
            DecisionCommand(
                table=TABLE,
                column="c",
                action=DecisionAction.APPROVE,
                actor="u",
                reason="ok2",
                adapter=ADAPTER,
                expected=RecommendationRef(refreshed[0].id, refreshed[0].version),
            )
        )
    assert excinfo.value.kind == "scheduled"


def test_unsafe_name_blocker_supersedes_approved_row() -> None:
    """A newly appearing unsafe_name blocker resets an APPROVED row."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "keep"})
    service.record_decision(
        ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok", force=True
    )
    assert service.get(ADAPTER, TABLE, "c").state == RecommendationState.APPROVED
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "keep"},
        verdict_blockers={"c": ["unsafe_name"]},
    )
    assert refreshed[0].state == RecommendationState.PROPOSED
    assert "unsafe_name" in refreshed[0].events[-1].reason


def test_unsafe_name_blocker_leaves_emitted_row_alone() -> None:
    """The supersede touches APPROVED rows only, never EMITTED ones."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "prune"})
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="emit", reason="ok")
    assert service.get(ADAPTER, TABLE, "c").state == RecommendationState.EMITTED
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "keep"},
        verdict_blockers={"c": ["unsafe_name"]},
    )
    assert refreshed[0].state == RecommendationState.EMITTED
    assert refreshed[0].scan_verdict == "keep"
    assert "unsafe_name" in (refreshed[0].scan_verdict_blockers or [])


def test_unsafe_name_blocker_on_proposed_row_changes_nothing() -> None:
    """A blocker arriving on a PROPOSED row adds no supersede event."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "prune"})
    before = service.get(ADAPTER, TABLE, "c")
    assert before is not None
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "keep"},
        verdict_blockers={"c": ["unsafe_name"]},
    )
    assert refreshed[0].state == RecommendationState.PROPOSED
    assert refreshed[0].version == before.version
    assert "unsafe_name" in (refreshed[0].scan_verdict_blockers or [])


def test_hidden_name_blocker_supersedes_approved_row() -> None:
    """A newly appearing hidden_name blocker resets an APPROVED row."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "prune"})
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    assert service.get(ADAPTER, TABLE, "c").state == RecommendationState.APPROVED
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "review"},
        verdict_blockers={"c": ["hidden_name"]},
    )
    assert refreshed[0].state == RecommendationState.PROPOSED
    assert "hidden_name" in refreshed[0].events[-1].reason


def test_hidden_name_blocker_leaves_emitted_row_alone() -> None:
    """The hidden_name supersede touches APPROVED rows only, never EMITTED ones."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "prune"})
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="emit", reason="ok")
    assert service.get(ADAPTER, TABLE, "c").state == RecommendationState.EMITTED
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "review"},
        verdict_blockers={"c": ["hidden_name"]},
    )
    assert refreshed[0].state == RecommendationState.EMITTED
    assert refreshed[0].scan_verdict == "review"
    assert "hidden_name" in (refreshed[0].scan_verdict_blockers or [])


def test_hidden_name_blocker_on_proposed_row_changes_nothing() -> None:
    """A blocker arriving on a PROPOSED row adds no supersede event."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "prune"})
    before = service.get(ADAPTER, TABLE, "c")
    assert before is not None
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "review"},
        verdict_blockers={"c": ["hidden_name"]},
    )
    assert refreshed[0].state == RecommendationState.PROPOSED
    assert refreshed[0].version == before.version
    assert "hidden_name" in (refreshed[0].scan_verdict_blockers or [])


def test_hidden_name_blocker_already_present_does_not_supersede_again() -> None:
    """A re-scan with the blocker already present resets nothing."""
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run1",
        verdicts={"c": "review"},
        verdict_blockers={"c": ["hidden_name"]},
    )
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    before = service.get(ADAPTER, TABLE, "c")
    assert before is not None and before.state == RecommendationState.APPROVED
    refreshed = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "review"},
        verdict_blockers={"c": ["hidden_name"]},
    )
    assert refreshed[0].state == RecommendationState.APPROVED
    assert refreshed[0].version == before.version


def test_propose_no_refresh_keeps_stored_verdict() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"c": "INT"}, run_id="run1", verdicts={"c": "prune"})
    service.record_decision(ADAPTER, TABLE, "c", actor="u", action="approve", reason="ok")
    kept = _observe(
        service,
        repo,
        {"c": "INT"},
        run_id="run2",
        verdicts={"c": "keep"},
        no_refresh={"c"},
    )
    assert kept[0].scan_verdict == "prune"
    assert kept[0].state == RecommendationState.APPROVED
    assert kept[0].last_seen_run_id == "run2"
    fresh = _observe(
        service,
        repo,
        {"d": "INT"},
        run_id="run3",
        verdicts={"d": "keep"},
        no_refresh={"d"},
    )
    assert fresh[0].scan_verdict == "keep"


def test_propose_absence_marks() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"a": "INT", "b": "INT"}, run_id="run1")
    _observe(service, repo, {"a": "INT"}, run_id="run2")
    assert service.get(ADAPTER, TABLE, "b").absent_since_run_id == "run2"
    readded = _observe(service, repo, {"a": "INT", "b": "INT"}, run_id="run3")
    by_col = {r.column: r for r in readded}
    assert by_col["b"].generation == 1
    assert by_col["b"].absent_since_run_id is None
    assert (readded.new_count, readded.unchanged_count) == (1, 1)
    _observe(service, repo, {"a": "INT"}, run_id="run4")
    assert service.get(ADAPTER, TABLE, "b").absent_since_run_id == "run4"


def test_propose_empty_run_id_absence_clears_on_reappearance() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    _observe(service, repo, {"a": "INT", "b": "INT"}, run_id="run1")
    with pytest.raises(ValueError, match="non-blank"):
        _observe(service, repo, {"a": "INT"}, run_id="")
    assert service.get(ADAPTER, TABLE, "b").absent_since_run_id is None
    _observe(service, repo, {"a": "INT"}, run_id="run2")
    readded = _observe(service, repo, {"a": "INT", "b": "INT"}, run_id="run3")
    assert {r.column: r.generation for r in readded}["b"] == 1
    assert service.get(ADAPTER, TABLE, "b").absent_since_run_id is None


def _run_stored(
    run_id: str, *, repo: FakeRunRepo | None = None, cards, total_columns: int = 1, **overrides
):
    """A StoredRun recorded in ``repo`` (a fresh one by default)."""
    rec = make_run_record(
        run_id=run_id, evidence_cards=list(cards), total_columns=total_columns, **overrides
    )
    repo = repo or FakeRunRepo()
    return RunService(repo, repo).record_run(rec)


def _apply_card(name: str = "a"):
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table=TABLE, query_count=0, created_date="2020-01-01", data_type="VARCHAR"
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )


def test_apply_proposals_saved_writes_ledger() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    stored = _run_stored("run1", cards=[_apply_card()])
    status, result = service.apply_proposals(stored, [_apply_card()])
    assert status == "saved"
    assert result is not None and [r.column for r in result] == ["a"]
    with repo.transaction(write=False) as tx:
        assert tx.recommendations_refreshed(RunKey("run1", "duckdb", TABLE)) is True


def test_apply_proposals_skipped_for_crash_run() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    stored = _run_stored("run1", cards=[_apply_card()], error="boom")
    assert service.apply_proposals(stored, [_apply_card()]) == ("skipped", None)
    with repo.transaction(write=False) as tx:
        assert tx.recommendations() == []


def test_apply_proposals_skipped_for_usage_failure() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    stored = _run_stored(
        "run1",
        cards=[_apply_card()],
        data_source_failures=[DataSourceFailure(check="usage", table=TABLE)],
    )
    assert service.apply_proposals(stored, [_apply_card()]) == ("skipped", None)
    with repo.transaction(write=False) as tx:
        assert tx.recommendations() == []


class _RelationAdapter:
    """Adapter declaring a relation lookup, for the unanswered-lookup tests."""

    @classmethod
    def get_relation_name(cls, table):
        return Known("warehouse.physical_orders")


def _seeded_place(repo, *, known: str | None, unknown: str | None) -> None:
    fingerprint = schema_fingerprint_for_table({"a": "VARCHAR", "b": "VARCHAR"})
    if known is not None:
        _seed(
            repo,
            known,
            adapter="relation_probe",
            fingerprint=fingerprint,
            state=RecommendationState.APPROVED,
            relation_name="warehouse.physical_orders",
        )
    if unknown is not None:
        _seed(
            repo,
            unknown,
            adapter="relation_probe",
            fingerprint=fingerprint,
            relation_name=None,
        )


def test_apply_proposals_skipped_for_unanswered_relation_after_known_place(
    monkeypatch,
) -> None:
    """A None relation after a known place skips the refresh, keeping the approval."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "relation_probe", _RelationAdapter)
    repo = FakeDecisionRepo()
    service = _service(repo)
    _seeded_place(repo, known="a", unknown=None)
    run_repo = FakeRunRepo()
    stored = _run_stored(
        "run2",
        repo=run_repo,
        cards=[_apply_card("a")],
        adapter="relation_probe",
        relation_name=None,
    )
    assert service.apply_proposals(stored, [_apply_card("a")]) == ("skipped", None)
    rec = service.get("relation_probe", TABLE, "a")
    assert rec is not None
    assert rec.state == RecommendationState.APPROVED
    assert rec.generation == 0
    assert rec.last_seen_run_id == RUN


def test_apply_proposals_skips_when_any_column_has_a_known_place(monkeypatch) -> None:
    """Mixed stored places skip the whole refresh, not just the known column."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "relation_probe", _RelationAdapter)
    repo = FakeDecisionRepo()
    service = _service(repo)
    _seeded_place(repo, known="a", unknown="b")
    run_repo = FakeRunRepo()
    stored = _run_stored(
        "run2",
        repo=run_repo,
        cards=[_apply_card("a"), _apply_card("b")],
        total_columns=2,
        adapter="relation_probe",
        relation_name=None,
    )
    assert service.apply_proposals(stored, [_apply_card("a"), _apply_card("b")]) == (
        "skipped",
        None,
    )
    rec = service.get("relation_probe", TABLE, "a")
    assert rec is not None
    assert rec.state == RecommendationState.APPROVED
    assert rec.generation == 0
    assert rec.last_seen_run_id == RUN


def test_apply_proposals_refreshes_when_adapter_drops_relation_hook(
    monkeypatch,
) -> None:
    """Without a declared lookup the scan name is the target: a None relation refreshes.

    The refresh opens a new generation, as a place change does: the
    stored place is known and the new run records none. What must
    not happen is a skip that leaves the row frozen at the old run.
    """
    monkeypatch.setitem(ADAPTER_REGISTRY, "relation_probe", _RelationAdapter)
    monkeypatch.delattr(_RelationAdapter, "get_relation_name", raising=False)
    repo = FakeDecisionRepo()
    service = _service(repo)
    _seeded_place(repo, known="a", unknown=None)
    run_repo = FakeRunRepo()
    stored = _run_stored(
        "run2",
        repo=run_repo,
        cards=[_apply_card("a")],
        adapter="relation_probe",
        relation_name=None,
    )
    status, _result = service.apply_proposals(stored, [_apply_card("a")])
    assert status == "saved"
    rec = service.get("relation_probe", TABLE, "a")
    assert rec is not None
    assert rec.state == RecommendationState.PROPOSED
    assert rec.generation == 1
    assert rec.last_seen_run_id == "run2"


def test_apply_proposals_superseded_when_newer_run_refreshed() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    run_repo = FakeRunRepo()
    old_stored = _run_stored("run1", repo=run_repo, cards=[_apply_card()])
    new_stored = _run_stored("run2", repo=run_repo, cards=[_apply_card()])
    assert old_stored.seq < new_stored.seq
    assert service.apply_proposals(new_stored, [_apply_card()])[0] == "saved"
    assert service.apply_proposals(old_stored, [_apply_card()]) == ("superseded", None)


def test_apply_proposals_same_attempt_twice_is_already_applied() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    stored = _run_stored("run1", cards=[_apply_card()])
    first_status, first_result = service.apply_proposals(stored, [_apply_card()])
    second_status, second_result = service.apply_proposals(stored, [_apply_card()])
    assert (first_status, second_status) == ("saved", "superseded")
    assert first_result is not None
    assert second_result is None
    with repo.transaction(write=False) as tx:
        assert len(tx.recommendations()) == 1


def test_apply_proposals_newer_attempt_moves_ledger() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    run_repo = FakeRunRepo()
    first = _run_stored("run1", repo=run_repo, cards=[_apply_card()])
    assert service.apply_proposals(first, [_apply_card()])[0] == "saved"
    second = _run_stored("run1", repo=run_repo, cards=[_apply_card(name="b")])
    assert service.apply_proposals(second, [_apply_card(name="b")])[0] == "saved"
    with repo.transaction(write=False) as tx:
        assert tx.refreshed_run_seq(RunKey("run1", "duckdb", TABLE)) == second.seq
        assert {r.column for r in tx.recommendations()} == {"a", "b"}
    # An older attempt arriving later is superseded by the newer one.
    assert service.apply_proposals(first, [_apply_card()])[0] == "superseded"


def test_apply_proposals_short_cards_raise() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    stored = _run_stored("run1", cards=[], total_columns=1)
    with pytest.raises(StoredRunError, match="full cards"):
        service.apply_proposals(stored, [])
    with repo.transaction(write=False) as tx:
        assert tx.recommendations_refreshed(RunKey("run1", "duckdb", TABLE)) is False


def test_apply_proposals_propagates_wrapped_storage_error() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    busy = StoreBusyError("busy")
    busy.wrapped = sqlite3.OperationalError("database is locked")
    repo.fail_with = busy
    stored = _run_stored("run1", cards=[_apply_card()])
    with pytest.raises(StoreBusyError) as excinfo:
        service.apply_proposals(stored, [_apply_card()])
    assert excinfo.value is busy


def _emit_record(columns: list[str], *, needs_review: list[str] | None = None):
    return make_run_record(
        columns,
        table=TABLE,
        adapter=ADAPTER,
        run_id=RUN,
        needs_review=needs_review or [],
    )


def test_select_for_emit_approves_unwithheld() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "a", state=RecommendationState.APPROVED)
    _seed(repo, "b")
    selection = _service(repo).select_for_emit(
        _emit_record(["a", "b"]), schema_fingerprint=None, include_emitted=True
    )
    assert list(selection.approved) == ["a"]
    assert selection.kept_on_request == {}
    assert selection.keep == set()
    assert selection.scheduled == set()
    assert selection.rejected == {}
    assert selection.approved_keep == []
    assert selection.emit_record.prunable == ["a", "b"]


def test_select_for_emit_withholds_keep_and_scheduled_verdicts() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "k", state=RecommendationState.APPROVED, verdict="keep")
    _seed(repo, "s", state=RecommendationState.APPROVED, verdict="already_scheduled")
    _seed(repo, "a", state=RecommendationState.APPROVED)
    selection = _service(repo).select_for_emit(
        _emit_record(["k", "s", "a"]), schema_fingerprint=None, include_emitted=True
    )
    assert list(selection.approved) == ["a"]
    assert selection.keep == {"k"}
    assert selection.scheduled == {"s"}
    assert selection.emit_record.prunable == ["k", "s", "a"]


def test_select_for_emit_withholds_live_decision_hold() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "h",
        state=RecommendationState.PROPOSED,
        chain=[(DecisionAction.KEEP_ALIVE, RecommendationState.PROPOSED, False, "2099-01-01")],
    )
    selection = _service(repo).select_for_emit(
        _emit_record(["h"]), schema_fingerprint=None, include_emitted=True
    )
    assert selection.approved == []
    assert selection.kept_on_request["h"].startswith("keep-alive hold by owner: 'seed'")
    assert selection.emit_record.prunable == []


def test_select_for_emit_withholds_absent_columns() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "a", state=RecommendationState.APPROVED, absent_since="run-old")
    _seed(repo, "e", state=RecommendationState.EMITTED, absent_since="run-old")
    selection = _service(repo).select_for_emit(
        _emit_record(["a", "e"]), schema_fingerprint=None, include_emitted=True
    )
    assert list(selection.approved) == []
    assert "absent since run run-old" in selection.kept_on_request["a"]
    assert "withheld until it reappears" in selection.kept_on_request["a"]
    assert "treated as removed" in selection.kept_on_request["e"]
    assert selection.emit_record.prunable == []


def test_select_for_emit_reports_operative_rejections() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "r",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2099-01-01")],
    )
    _seed(
        repo,
        "e",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    selection = _service(repo).select_for_emit(
        _emit_record(["r", "e"]), schema_fingerprint=None, include_emitted=True
    )
    assert selection.rejected == {"r": "2099-01-01"}


def test_select_for_emit_reports_approved_keep_outside_candidates() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "outside", state=RecommendationState.APPROVED, verdict="keep")
    _seed(repo, "inside", state=RecommendationState.APPROVED, verdict="keep")
    selection = _service(repo).select_for_emit(
        _emit_record(["inside"]), schema_fingerprint=None, include_emitted=True
    )
    assert list(selection.approved_keep) == ["outside"]
    assert selection.keep == {"outside", "inside"}


def test_select_for_emit_include_emitted_and_fingerprint() -> None:
    repo = FakeDecisionRepo()
    _seed(repo, "e", state=RecommendationState.EMITTED)
    _seed(repo, "f", state=RecommendationState.APPROVED, fingerprint="fp-other")
    _seed(repo, "a", state=RecommendationState.APPROVED)
    service = _service(repo)
    record = _emit_record(["e", "f", "a"])
    assert list(
        service.select_for_emit(record, schema_fingerprint=None, include_emitted=True).approved
    ) == ["a", "e", "f"]
    assert list(
        service.select_for_emit(record, schema_fingerprint=None, include_emitted=False).approved
    ) == ["a", "f"]
    assert list(
        service.select_for_emit(record, schema_fingerprint=FP, include_emitted=True).approved
    ) == ["a", "e"]


def _state_of(repo, column: str):
    return _service(repo).get(ADAPTER, TABLE, column).state


def test_reenter_expired_keep_alives_returns_to_review() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    outcome = _service(repo).reenter_expired_keep_alives(ADAPTER, TABLE, ["c"])
    assert outcome.reentered == 1
    assert outcome.reject_credited == 0
    assert _state_of(repo, "c") == RecommendationState.PROPOSED


def test_reenter_expired_rejections_return_to_review() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    outcome = _service(repo).reenter_expired_rejections(ADAPTER, TABLE, ["c"])
    assert outcome.reject_credited == 1
    assert outcome.notes == []
    assert _state_of(repo, "c") == RecommendationState.PROPOSED


def test_reenter_expired_keep_alives_credits_resumed_reject() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-06-01"),
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2000-01-01"),
        ],
    )
    outcome = _service(repo).reenter_expired_keep_alives(ADAPTER, TABLE, ["c"])
    assert outcome.reentered == 0
    assert outcome.reject_credited == 1


def test_reenter_expired_rejections_live_hold_notes_without_reentering() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2099-01-01"),
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-01-01"),
        ],
    )
    outcome = _service(repo).reenter_expired_rejections(ADAPTER, TABLE, ["c"])
    assert outcome.reject_credited == 0
    assert len(outcome.notes) == 1
    note = outcome.notes[0]
    assert note.column == "c" and note.kind == "live-hold"
    assert note.owner == "owner" and note.expires_at == "2099-01-01"
    assert _state_of(repo, "c") == RecommendationState.REJECTED


def test_reenter_expired_rejections_deduplicates_columns() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    outcome = _service(repo).reenter_expired_rejections(ADAPTER, TABLE, ["c", "c"])
    assert outcome.reject_credited == 1


def test_reenter_expired_keep_alives_deduplicates_columns() -> None:
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2000-01-01")],
    )
    outcome = _service(repo).reenter_expired_keep_alives(ADAPTER, TABLE, ["c", "c"])
    assert outcome.reentered == 1
    assert outcome.reject_credited == 0


def test_reenter_keep_alives_skips_storage_check_error(monkeypatch) -> None:
    service = _service()

    def _busy(*args, **kwargs):
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(service, "get", _busy)
    outcome = service.reenter_expired_keep_alives(ADAPTER, TABLE, ["c"])
    assert outcome.reentered == 0
    assert outcome.reject_credited == 0


def test_propose_rejects_reason_kwarg() -> None:
    service = _service()
    with pytest.raises(TypeError, match="reason"):
        service.propose(ADAPTER, TABLE, "c", schema_fingerprint=FP, run_id=RUN, reason="x")


def test_note_keep_alive_expired_judges_at_now() -> None:
    from datetime import UTC, datetime

    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2026-06-01")],
    )
    service = _service(repo)
    before = datetime(2026, 1, 1, tzinfo=UTC)
    current = service.note_keep_alive_expired(ADAPTER, TABLE, "c", now=before)
    assert current is not None and current.state == RecommendationState.REJECTED
    after = datetime(2027, 1, 1, tzinfo=UTC)
    noted = service.note_keep_alive_expired(ADAPTER, TABLE, "c", now=after)
    assert noted is not None and noted.state == RecommendationState.PROPOSED
    assert noted.events[-1].action == DecisionAction.PROPOSE


def test_note_reject_expired_judges_at_now() -> None:
    from datetime import UTC, datetime

    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.REJECT, RecommendationState.REJECTED, False, "2026-06-01")],
    )
    service = _service(repo)
    before = datetime(2026, 1, 1, tzinfo=UTC)
    current = service.note_reject_expired(ADAPTER, TABLE, "c", now=before)
    assert current is not None and current.state == RecommendationState.REJECTED
    after = datetime(2027, 1, 1, tzinfo=UTC)
    noted = service.note_reject_expired(ADAPTER, TABLE, "c", now=after)
    assert noted is not None and noted.state == RecommendationState.PROPOSED
    assert noted.events[-1].action == DecisionAction.PROPOSE


def test_live_hold_over_expired_reject_judges_at_now() -> None:
    from datetime import UTC, datetime

    from dataprune.services.recommendation_types import _live_hold_over_expired_reject

    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, "2099-01-01"),
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, "2026-06-01"),
        ],
    )
    rec = _service(repo).get(ADAPTER, TABLE, "c")
    assert _live_hold_over_expired_reject(rec, now=datetime(2026, 1, 1, tzinfo=UTC)) is None
    hold = _live_hold_over_expired_reject(rec, now=datetime(2027, 1, 1, tzinfo=UTC))
    assert hold is not None and hold.expires_at == "2099-01-01"


_SCAN_NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
_SPLIT_EXPIRY = datetime(2027, 6, 1, 12, 0, tzinfo=UTC).isoformat()
_PAST_EXPIRY = "2025-01-01"


def _expiry_notes(rec) -> list:
    """Expiry-origin re-entry notes on a recommendation."""
    return [
        event
        for event in rec.events
        if event.origin == DecisionOrigin.EXPIRY and event.action == DecisionAction.PROPOSE
    ]


def test_reentry_pin_reject_under_scan_live_hold(fixed_clock) -> None:
    """An expired reject under a scan-live hold stays held: no note.

    The scan instant falls between the reject's expiry and the
    hold's, while both lapsed on the live clock (2098). Judging
    the hold on the live clock would note the column back to
    review while it is still protected at the scan instant.
    """
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, _SPLIT_EXPIRY),
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, _PAST_EXPIRY),
        ],
    )
    current = _service(repo).note_reject_expired(ADAPTER, TABLE, "c", now=_SCAN_NOW)
    assert current is not None and current.state == RecommendationState.REJECTED
    assert _expiry_notes(current) == []


def test_reentry_pin_longer_scan_live_hold(fixed_clock) -> None:
    """A longer scan-live hold stands while a shorter one lapses: no note.

    The last hold expired before the scan instant, but an older
    longer hold is still live at it (lapsed on the live clock).
    Judging the longer hold on the live clock would note the
    column back to review.
    """
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, _SPLIT_EXPIRY),
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, _PAST_EXPIRY),
        ],
    )
    current = _service(repo).note_keep_alive_expired(ADAPTER, TABLE, "c", now=_SCAN_NOW)
    assert current is not None and current.state == RecommendationState.REJECTED
    assert _expiry_notes(current) == []


def test_reentry_pin_resumed_scan_live_reject(fixed_clock) -> None:
    """A scan-live reject resumes when its hold lapses: no note.

    The hold expired before the scan instant; the older reject is
    still live at it (lapsed on the live clock), so the column
    stays rejected. Judging the resumed reject on the live clock
    would note it back to review.
    """
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, _SPLIT_EXPIRY),
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, _PAST_EXPIRY),
        ],
    )
    current = _service(repo).note_keep_alive_expired(ADAPTER, TABLE, "c", now=_SCAN_NOW)
    assert current is not None and current.state == RecommendationState.REJECTED
    assert _expiry_notes(current) == []


def test_reentry_pin_live_hold_note_at_scan(fixed_clock) -> None:
    """The live-hold note names the hold that is live at the scan instant."""
    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[
            (DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, _SPLIT_EXPIRY),
            (DecisionAction.REJECT, RecommendationState.REJECTED, False, _PAST_EXPIRY),
        ],
    )
    outcome = _service(repo).reenter_expired_rejections(ADAPTER, TABLE, ["c"], now=_SCAN_NOW)
    assert outcome.reject_credited == 0
    assert len(outcome.notes) == 1
    (note,) = outcome.notes
    assert note.column == "c" and note.kind == "live-hold"
    assert note.owner == "owner" and note.expires_at == _SPLIT_EXPIRY
    assert _service(repo).get(ADAPTER, TABLE, "c").state == RecommendationState.REJECTED


def test_reentry_pin_recheck_judges_at_scan(fixed_clock, monkeypatch) -> None:
    """The in-transaction re-check judges a concurrent hold at the scan instant.

    Seam (test-only): the engine's expiry check is wrapped so its
    first call — the plain-read check, which finds a note due —
    appends a concurrent hold after returning. The re-check under
    the write lock then sees a hold that is live at the scan
    instant but lapsed on the live clock, and must record no note.
    """
    from dataprune.services.recommendation_expiry import ExpiryEngine

    repo = FakeDecisionRepo()
    _seed(
        repo,
        "c",
        chain=[(DecisionAction.KEEP_ALIVE, RecommendationState.REJECTED, False, _PAST_EXPIRY)],
    )
    service = _service(repo)
    rec = service.get(ADAPTER, TABLE, "c")
    assert rec is not None
    real_needed = ExpiryEngine._expiry_note_needed
    seen: list = []

    def _spying(self, current, *, action, marker, now=None):
        out = real_needed(self, current, action=action, marker=marker, now=now)
        seen.append(now)
        if len(seen) == 1:
            with repo.transaction(write=True) as tx:
                tx.append_event(
                    rec.id,
                    NewDecisionEvent(
                        actor="owner",
                        recorded_at=NOW,
                        action=DecisionAction.KEEP_ALIVE,
                        reason="concurrent hold",
                        prev_state=RecommendationState.REJECTED,
                        new_state=RecommendationState.REJECTED,
                        expires_at=_SPLIT_EXPIRY,
                        origin=DecisionOrigin.HUMAN,
                    ),
                )
        return out

    monkeypatch.setattr(ExpiryEngine, "_expiry_note_needed", _spying)
    updated = service.note_keep_alive_expired(ADAPTER, TABLE, "c", now=_SCAN_NOW)
    assert seen == [_SCAN_NOW, _SCAN_NOW]
    assert updated is not None and updated.state == RecommendationState.REJECTED
    assert _expiry_notes(updated) == []

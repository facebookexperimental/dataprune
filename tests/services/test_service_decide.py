# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""RecommendationService.decide over the in-memory fakes."""

from __future__ import annotations

import pytest
from fakes_storage import FakeDecisionRepo

from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.services.errors import (
    DecisionInputError,
    DecisionRefusedError,
    IdempotencyConflictError,
)
from dataprune.services.recommendations import (
    DecisionCommand,
    RecommendationRef,
    RecommendationService,
)
from dataprune.storage.contracts import StaleVersionError

ADAPTER = "duckdb"
TABLE = "t"
COLUMN = "c"
FP = "fp"


def _service(repo=None):
    return RecommendationService(repo or FakeDecisionRepo())


def _seed(service, *, verdicts=None, verdict_blockers=None, scheduled_sources=None):
    return service.record_observation(
        ADAPTER,
        TABLE,
        {COLUMN: "VARCHAR"},
        schema_fingerprint=FP,
        run_id="run1",
        verdicts=verdicts,
        verdict_blockers=verdict_blockers,
        scheduled_sources=scheduled_sources,
    )


def _command(*, action=DecisionAction.APPROVE, **overrides):
    values = {
        "table": TABLE,
        "column": COLUMN,
        "action": action,
        "actor": "u",
        "reason": "ok",
        "adapter": ADAPTER,
    }
    values.update(overrides)
    return DecisionCommand(**values)


def test_decide_approve_records() -> None:
    service = _service()
    _seed(service)
    outcome = service.decide(_command())
    assert outcome.replayed is False
    assert outcome.event is not None
    assert outcome.event.action == DecisionAction.APPROVE
    assert outcome.recommendation.state == RecommendationState.APPROVED
    assert outcome.warnings == []


def test_decide_blank_actor_and_reason() -> None:
    service = _service()
    _seed(service)
    with pytest.raises(DecisionInputError) as excinfo:
        service.decide(_command(actor="  "))
    assert excinfo.value.usage is False
    with pytest.raises(DecisionInputError) as excinfo:
        service.decide(_command(reason=""))
    assert excinfo.value.usage is False


def test_decide_propose_is_not_a_decision() -> None:
    service = _service()
    _seed(service)
    with pytest.raises(DecisionInputError) as excinfo:
        service.decide(_command(action=DecisionAction.PROPOSE))
    assert excinfo.value.usage is False


def test_decide_needs_resolved_adapter() -> None:
    service = _service()
    _seed(service)
    with pytest.raises(DecisionInputError) as excinfo:
        service.decide(_command(adapter=None))
    assert excinfo.value.usage is False


def test_decide_missing_recommendation() -> None:
    service = _service()
    from dataprune.core.recommendations import RecommendationNotFoundError

    with pytest.raises(RecommendationNotFoundError):
        service.decide(_command())


def test_decide_past_expiry_keep_alive_is_usage() -> None:
    service = _service()
    _seed(service)
    with pytest.raises(DecisionInputError) as excinfo:
        service.decide(_command(action=DecisionAction.KEEP_ALIVE, expires_at="2000-01-01"))
    assert excinfo.value.usage is True


def test_decide_scheduled_refuses() -> None:
    service = _service()
    # A scheduled verdict only lands on an existing row: propose first,
    # then re-observe as already scheduled.
    _seed(service, verdicts={COLUMN: "prune"})
    _seed(service, verdicts={COLUMN: "already_scheduled"})
    with pytest.raises(DecisionRefusedError) as excinfo:
        service.decide(_command())
    assert excinfo.value.kind == "scheduled"
    assert excinfo.value.detail == "the cleanup list"


def test_decide_store_hold_refuses_and_force_warns() -> None:
    service = _service()
    _seed(service)
    service.record_decision(
        ADAPTER,
        TABLE,
        COLUMN,
        actor="u",
        action=DecisionAction.KEEP_ALIVE,
        reason="hold",
    )
    with pytest.raises(DecisionRefusedError) as excinfo:
        service.decide(_command())
    assert excinfo.value.kind == "live_hold"
    forced = service.decide(_command(force=True))
    assert forced.recommendation.state == RecommendationState.APPROVED
    assert [note.kind for note in forced.warnings] == ["force_over_hold"]


def test_decide_keep_verdict_refuses_and_force_warns() -> None:
    service = _service()
    _seed(service, verdicts={COLUMN: "keep"})
    with pytest.raises(DecisionRefusedError) as excinfo:
        service.decide(_command())
    assert excinfo.value.kind == "keep_verdict"
    forced = service.decide(_command(force=True))
    assert forced.recommendation.state == RecommendationState.APPROVED
    assert [note.kind for note in forced.warnings] == ["force_over_keep"]


def test_decide_failed_record_keeps_gate_warnings() -> None:
    """A forced re-approve fails the transition but keeps its warning."""
    from dataprune.services.recommendations import DecisionFailedError

    repo = FakeDecisionRepo()
    service = _service(repo)
    _seed(service)
    service.decide(_command())
    # An APPROVED row with a KEEP verdict: flip the stored verdict
    # (the touch path would reset the approval, so set it directly).
    stored = next(iter(repo._rows.values()))
    stored.scan_verdict = "keep"
    stored.scan_verdict_blockers = ["x-guard"]
    with pytest.raises(DecisionFailedError) as excinfo:
        service.decide(_command(force=True))
    assert [note.kind for note in excinfo.value.warnings] == ["force_over_keep"]


def test_decide_keep_from_human_rejection_needs_no_override() -> None:
    service = _service()
    _seed(service, verdicts={COLUMN: "keep"}, verdict_blockers={COLUMN: ["human_decision"]})
    outcome = service.decide(_command())
    assert outcome.recommendation.state == RecommendationState.APPROVED
    assert outcome.warnings == []


def test_decide_request_id_replays_and_conflicts() -> None:
    service = _service()
    _seed(service)
    first = service.decide(_command(request_id="req-1"))
    assert first.replayed is False
    replayed = service.decide(_command(request_id="req-1"))
    assert replayed.replayed is True
    assert replayed.event is None
    assert replayed.recommendation.id == first.recommendation.id
    with pytest.raises(IdempotencyConflictError):
        service.decide(_command(request_id="req-1", reason="different"))


def test_decide_expected_stale() -> None:
    service = _service()
    _seed(service)
    current = service.get(ADAPTER, TABLE, COLUMN)
    assert current is not None
    ok = service.decide(_command(expected=RecommendationRef(current.id, current.version)))
    assert ok.recommendation.state == RecommendationState.APPROVED
    service2 = _service()
    _seed(service2)
    current2 = service2.get(ADAPTER, TABLE, COLUMN)
    assert current2 is not None
    with pytest.raises(StaleVersionError):
        service2.decide(_command(expected=RecommendationRef(current2.id, current2.version + 1)))
    with pytest.raises(StaleVersionError):
        service2.decide(_command(expected=RecommendationRef("other", current2.version)))


def test_decide_keep_alive_replay() -> None:
    service = _service()
    _seed(service)
    service.record_decision(
        ADAPTER,
        TABLE,
        COLUMN,
        actor="u",
        action=DecisionAction.REJECT,
        reason="no",
    )
    first = service.decide(_command(action=DecisionAction.KEEP_ALIVE, reason="hold"))
    assert first.replayed is False
    replayed = service.decide(_command(action=DecisionAction.KEEP_ALIVE, reason="hold"))
    assert replayed.replayed is True
    assert replayed.event is None


def test_open_sqlite_services_opens_bundle(tmp_path) -> None:
    """open_sqlite_services builds a bundle whose services work."""
    from dataprune.cli.app import open_sqlite_services

    with open_sqlite_services(tmp_path / "rec.db") as services:
        services.recommendations.record_observation(
            ADAPTER,
            TABLE,
            {COLUMN: "VARCHAR"},
            schema_fingerprint=FP,
            run_id="run1",
            verdicts={COLUMN: "prune"},
        )
        outcome = services.recommendations.decide(_command())
        assert outcome.recommendation.state == RecommendationState.APPROVED
        assert services.runs.latest_run(ADAPTER, TABLE) is None


def test_decide_illegal_transition() -> None:
    from dataprune.core.recommendations import IllegalTransitionError

    service = _service()
    _seed(service)
    service.decide(_command())
    with pytest.raises(IllegalTransitionError):
        service.decide(_command())


def test_decide_request_hash_ignores_unset_owner() -> None:
    """An unset owner hashes exactly as before owners existed; a set one changes it."""
    from dataprune.services.recommendation_types import _decision_request_hash

    ownerless = _decision_request_hash(
        action=DecisionAction.KEEP_ALIVE,
        adapter="duckdb",
        table="t",
        column="c",
        actor="alice",
        reason="r",
        expires_at=None,
        force=False,
    )
    assert ownerless == "69aeb6df243f21f49f9a99cfdab024b189eb553dcbcdcc2091d0a592ebe9851c"
    assert (
        _decision_request_hash(
            action=DecisionAction.KEEP_ALIVE,
            adapter="duckdb",
            table="t",
            column="c",
            actor="alice",
            reason="r",
            expires_at=None,
            force=False,
            owner="bob",
        )
        != ownerless
    )

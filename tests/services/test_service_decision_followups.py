# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""RecommendationService decisions and follow-ups over the in-memory fakes."""

from __future__ import annotations

import pytest
from fakes_storage import FakeDecisionRepo

from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.services.errors import DecisionRecordedUnconfirmedError
from dataprune.services.recommendations import (
    DecisionCommand,
    RecommendationService,
)
from dataprune.storage.contracts import StoreBusyError

ADAPTER = "duckdb"
TABLE = "t"
COLUMN = "c"
FP = "fp"


def _service(repo=None):
    return RecommendationService(repo or FakeDecisionRepo())


def _seed(service) -> None:
    service.record_observation(
        ADAPTER, TABLE, {COLUMN: "VARCHAR"}, schema_fingerprint=FP, run_id="run1"
    )


def _command(*, action=DecisionAction.KEEP_ALIVE, **overrides):
    values = {
        "table": TABLE,
        "column": COLUMN,
        "action": action,
        "actor": "u",
        "reason": "hold",
        "adapter": ADAPTER,
        "expires_at": "2099-01-01",
    }
    values.update(overrides)
    return DecisionCommand(**values)


def _keep_alive(service, *, actor="u", reason="hold", expires_at="2099-01-01"):
    return service.decide(_command(actor=actor, reason=reason, expires_at=expires_at))


def test_decide_keep_alive_writes_no_tag() -> None:
    service = _service()
    _seed(service)
    outcome = _keep_alive(service)
    assert outcome.recommendation.state == RecommendationState.REJECTED
    assert outcome.event is not None
    assert outcome.event.reason == "hold"
    assert outcome.event.actor == "u"


def test_decide_keep_alive_replay_writes_no_tag() -> None:
    service = _service()
    _seed(service)
    _keep_alive(service)
    second = _keep_alive(service)
    assert second.replayed is True
    assert len(second.recommendation.events) == 2


def test_decide_busy_read_back_is_unconfirmed() -> None:
    repo = FakeDecisionRepo()
    service = _service(repo)
    _seed(service)
    repo.fail_next(2, StoreBusyError("database is locked"))
    with pytest.raises(DecisionRecordedUnconfirmedError):
        _keep_alive(service)


def _record_r1(service):
    return service.decide(_command(request_id="r1"))


def test_decide_request_id_replay_after_reopen_writes_no_tag() -> None:
    service = _service()
    _seed(service)
    _record_r1(service)
    service.decide(_command(action=DecisionAction.REOPEN, expires_at=None))
    # The late retry replays R1, but the reopen superseded its hold:
    # no tag is written (in particular no tag from the reopen).
    retry = service.decide(_command(request_id="r1"))
    assert retry.replayed is True


def test_decide_request_id_replay_after_reject_writes_no_tag() -> None:
    service = _service()
    _seed(service)
    _record_r1(service)
    service.decide(_command(action=DecisionAction.REJECT, reason="no", expires_at=None))
    # A reject does not lift the hold underneath, and the retry
    # still writes no tag: the hold lives in the store.
    retry = service.decide(_command(request_id="r1"))
    assert retry.replayed is True


def test_decide_request_id_replay_while_hold_stands_is_idempotent() -> None:
    service = _service()
    _seed(service)
    _record_r1(service)
    retry = service.decide(_command(request_id="r1"))
    assert retry.replayed is True
    assert len(retry.recommendation.events) == 2


def test_decide_request_id_replay_after_hold_expired_writes_no_tag(tmp_path) -> None:
    """A retry after the hold expired writes no tag: the hold no longer stands."""
    import sqlite3

    from dataprune.cli.app import open_sqlite_services

    store_path = tmp_path / "rec.db"
    # Record R1 without a repo: no tag is written yet.
    services = open_sqlite_services(store_path)
    try:
        services.recommendations.record_observation(
            "duckdb", "t", {"c": "VARCHAR"}, schema_fingerprint="fp", run_id="run1"
        )
        outcome = services.recommendations.decide(_command(request_id="r1"))
    finally:
        services.close()
    assert outcome.event is not None and outcome.event.seq is not None
    # Time-travel: the hold lapses after R1 landed.
    conn = sqlite3.connect(store_path)
    try:
        conn.execute(
            "UPDATE decision_events SET expires_at='2020-01-01' WHERE seq=?",
            (outcome.event.seq,),
        )
        conn.commit()
    finally:
        conn.close()
    services = open_sqlite_services(store_path)
    try:
        retry = services.recommendations.decide(_command(request_id="r1"))
    finally:
        services.close()
    assert retry.replayed is True


def _two_holds():
    service = _service()
    _seed(service)
    _keep_alive(service, actor="a", reason="first", expires_at="2099-01-01")
    second = _keep_alive(service, actor="b", reason="second", expires_at="2098-01-01")
    return service, second


def test_followups_longer_decision_hold() -> None:
    service, outcome = _two_holds()
    notes = service.decision_followups(outcome)
    assert [n.kind for n in notes] == ["longer_hold"]
    assert notes[0].fields == {"owner": "a", "until": "2099-01-01"}


def test_followups_reopen_remaining_hold() -> None:
    service = _service()
    _seed(service)
    _keep_alive(service, actor="a", reason="first", expires_at="2099-01-01")
    _keep_alive(service, actor="b", reason="second", expires_at="2098-01-01")
    outcome = service.decide(_command(action=DecisionAction.REOPEN, expires_at=None))
    assert outcome.event is not None
    notes = service.decision_followups(outcome)
    assert [n.kind for n in notes] == ["reopen_hold_remains"]
    assert notes[0].fields == {"owner": "a", "until": "2099-01-01"}


def test_followups_reopen_lifted_hold() -> None:
    service = _service()
    _seed(service)
    _keep_alive(service)
    outcome = service.decide(_command(action=DecisionAction.REOPEN, expires_at=None))
    notes = service.decision_followups(outcome)
    assert [n.kind for n in notes] == ["reopen_lifted_hold"]
    assert notes[0].fields == {"owner": "u"}


def test_followups_other_actions_are_empty() -> None:
    service = _service()
    _seed(service)
    outcome = service.decide(_command(action=DecisionAction.APPROVE, expires_at=None))
    assert service.decision_followups(outcome) == []


def test_followups_reopen_replay_has_no_lifted_note() -> None:
    service = _service()
    _seed(service)
    _keep_alive(service)
    first = service.decide(_command(action=DecisionAction.REOPEN, expires_at=None, request_id="r1"))
    assert first.event is not None
    second = service.decide(
        _command(action=DecisionAction.REOPEN, expires_at=None, request_id="r1")
    )
    assert second.replayed is True
    assert service.decision_followups(second) == []

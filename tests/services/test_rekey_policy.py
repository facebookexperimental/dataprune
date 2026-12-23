# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rekey decision policy at the service, on the in-memory store."""

import pytest
from fakes_storage import FakeDecisionRepo

from dataprune.core.decision_policy import rekey_row_kind, rekey_transition
from dataprune.core.keep_alive.holds import RekeyItem, rekey_group_proof
from dataprune.core.recommendations import DecisionOrigin, RecommendationState
from dataprune.services.recommendations import RecommendationService


def service():
    """Fresh service."""
    return RecommendationService(FakeDecisionRepo())


def propose(s, table):
    """Propose cold."""
    s.propose("duckdb", table, "cold", schema_fingerprint="fp", run_id="r1")


def rekey(s, dry=False):
    """Plan and optionally apply explicit rekey."""
    source, target = s.get("duckdb", "old", "cold"), s.get("duckdb", "new", "cold")
    step = rekey_transition(source, target)
    plan = [
        RekeyItem(
            "old",
            "cold",
            rekey_row_kind(source) or "proposed",
            "store",
            "new",
            step.status,
            rows=rekey_group_proof([source]),
            carried=tuple(e.action.value for e in step.carried),
        )
    ]
    return plan if dry else s.rekey_rows("duckdb", plan, actor="u")


@pytest.mark.parametrize("kind", ["hold", "reject", "emitted", "approved"])
def test_merge(kind):
    """Decisions merge onto proposed target."""
    s = service()
    propose(s, "old")
    propose(s, "new")
    if kind in ("hold", "reject"):
        s.record_decision(
            "duckdb",
            "old",
            "cold",
            actor="u",
            action="keep_alive" if kind == "hold" else "reject",
            reason="x",
            expires_at="2099-01-01",
        )
    else:
        s.record_decision(
            "duckdb", "old", "cold", actor="u", action="approve", reason="x", force=True
        )
        if kind == "emitted":
            s.record_decision("duckdb", "old", "cold", actor="u", action="emit", reason="x")
    dry = rekey(s, True)
    applied = rekey(s)
    assert [(i.status, i.carried) for i in dry] == [(i.status, i.carried) for i in applied]
    target = s.get("duckdb", "new", "cold")
    assert (
        target.state
        == {
            "hold": RecommendationState.REJECTED,
            "reject": RecommendationState.REJECTED,
            "emitted": RecommendationState.EMITTED,
            "approved": RecommendationState.PROPOSED,
        }[kind]
    )
    if kind != "approved":
        assert target.events[-1].origin == DecisionOrigin.REKEY
        assert target.events[-1].carried_from_seq is not None
    assert s.get("duckdb", "old", "cold").state == RecommendationState.PROPOSED


def test_force_approval_hold_and_emitted_move():
    """Approval resets with hold live; emitted stays."""
    s = service()
    propose(s, "old")
    s.record_decision(
        "duckdb", "old", "cold", actor="u", action="keep_alive", reason="x", expires_at="2099-01-01"
    )
    s.record_decision("duckdb", "old", "cold", actor="u", action="approve", reason="x", force=True)
    assert rekey(s)[0].status == "reset"
    assert s.get("duckdb", "new", "cold").state == RecommendationState.PROPOSED
    from dataprune.core.recommendations import live_keep_alive_hold

    assert live_keep_alive_hold(s.get("duckdb", "new", "cold")) is not None


def test_conflict_apply_reports_conflict_and_atomic_refuses():
    """A conflicting target reports conflict; an atomic apply refuses."""
    from helpers import _future_expiry

    from dataprune.services.errors import RekeyRefusedError

    s = service()
    propose(s, "old")
    propose(s, "new")
    s.record_decision(
        "duckdb",
        "old",
        "cold",
        actor="u",
        action="keep_alive",
        reason="x",
        expires_at=_future_expiry(365),
    )
    s.record_decision(
        "duckdb",
        "new",
        "cold",
        actor="u",
        action="keep_alive",
        reason="x",
        expires_at=_future_expiry(30),
    )
    source = s.get("duckdb", "old", "cold")
    plan = [
        RekeyItem(
            "old",
            "cold",
            "hold",
            "store",
            "new",
            "move",
            rows=rekey_group_proof([source]),
        )
    ]
    applied = s.rekey_rows("duckdb", plan, actor="u")
    assert [item.status for item in applied] == ["conflict"]
    with pytest.raises(RekeyRefusedError):
        s.rekey_rows("duckdb", plan, actor="u", atomic=True)

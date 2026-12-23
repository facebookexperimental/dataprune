# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The decision policy: only proven evidence revokes an approval; rekey's transitions."""

import dataclasses
from types import SimpleNamespace

import pytest

from dataprune.core.decision_policy import (
    EvidenceContext,
    Proven,
    Unproven,
    column_evidence,
    scan_refresh,
    unproven_columns,
    verdict_blockers,
)
from dataprune.core.models import ColumnMetadata, EvidenceCard, GuardCheckDetail, Verdict
from dataprune.core.recommendations import RecommendationState as S


def card(
    guard="usage",
    query=9,
    verdict=Verdict.KEEP,
    meta=None,
    reason="blocked",
    kind="native",
    created="2020-01-01",
):
    """One column's card with a single failed check."""
    return EvidenceCard(
        column=ColumnMetadata("c", "t", query, created, column_kind=kind),
        verdict=verdict,
        checks=[GuardCheckDetail(guard, False, reason, meta or {"evaluated": True})],
    )


@pytest.mark.parametrize("state", list(S))
@pytest.mark.parametrize("kind", ["keep", "unsafe", "unproven", "review"])
def test_scan_matrix(state, kind):
    """Proven KEEP or a name blocker revokes only APPROVED; unproven and REVIEW never do."""
    evidence = Unproven("x") if kind == "unproven" else Proven("keep")
    verdict = "review" if kind == "review" else "keep"
    blockers = ["unsafe_name"] if kind == "unsafe" else ["usage"]
    result = scan_refresh(state, "prune", verdict, [], blockers, evidence)
    if kind == "unproven":
        assert result.verdict is None and result.supersede_reason is None
    elif state == S.APPROVED and kind in ("keep", "unsafe"):
        assert result.supersede_reason
    else:
        assert result.supersede_reason is None and result.verdict == verdict


@pytest.mark.parametrize("state", list(S))
def test_name_blocker_revokes_even_when_unproven(state):
    """A name blocker is proven by the name alone; the stored verdict still stays."""
    result = scan_refresh(state, "prune", "keep", [], ["unsafe_name"], Unproven("x"))
    assert result.verdict is None
    if state == S.APPROVED:
        assert result.supersede_reason == (
            "scan gained blocker unsafe_name; approval no longer stands"
        )
    else:
        assert result.supersede_reason is None


def test_scheduled_rows_follow_the_verdict():
    """Arriving at or leaving already-scheduled revokes an approval, as before."""
    arrive = scan_refresh(S.APPROVED, "prune", "already_scheduled", [], [], Proven("x"))
    leave = scan_refresh(S.APPROVED, "already_scheduled", "prune", [], [], Proven("x"))
    stay = scan_refresh(S.APPROVED, "prune", None, [], [], Proven("x"))
    assert arrive.supersede_reason and leave.supersede_reason
    assert stay.supersede_reason is None and stay.verdict is None


@pytest.mark.parametrize(
    "context",
    [
        EvidenceContext(error=True),
        EvidenceContext(failures=frozenset({"c"})),
        EvidenceContext(not_attempted=frozenset({"c"})),
        EvidenceContext(withheld=frozenset({"c"})),
        EvidenceContext(unproven_guards=frozenset({"usage"})),
    ],
)
def test_unproven_causes(context):
    """Every run-level cause makes a KEEP unproven."""
    assert isinstance(column_evidence(card(), context=context), Unproven)


@pytest.mark.parametrize(
    ("built", "proven"),
    [
        (card(query=None), False),
        (card(query=9), True),
        (card(guard="column_kind", kind=None), False),
        (card(guard="column_kind", kind="materialized"), False),
        (card(guard="column_kind", kind="derived"), True),
        (card(guard="recency", created=""), False),
        (card(guard="recency", created="", reason="too recent: created 2099-01-01"), True),
        (card(guard="recency", created="2020-01-01"), True),
        (card(guard="recency", created="not-a-date"), False),
        (card(guard="lineage", meta={"evaluated": True, "unavailable": True}), False),
        (card(guard="lineage"), True),
        (card(meta={"evaluated": False}), False),
        (card(meta={"evaluated": True, "skip_reason": "earlier_guard"}), False),
    ],
)
def test_a_keep_is_proven_only_on_a_known_input(built, proven):
    """A guard that fails closed on an unknown input proves nothing."""
    evidence = column_evidence(built, context=EvidenceContext())
    assert isinstance(evidence, Proven if proven else Unproven)


def test_review_routed_checks_are_never_blockers():
    """A pii flag routes to review; it never blocks the verdict or proves a KEEP."""
    reviewed = card(guard="pii", verdict=Verdict.REVIEW)
    assert verdict_blockers(reviewed) == []
    assert isinstance(column_evidence(reviewed, context=EvidenceContext()), Proven)
    kept = card(guard="pii")
    assert verdict_blockers(kept) == []
    assert isinstance(column_evidence(kept, context=EvidenceContext()), Unproven)
    assert verdict_blockers(card()) == ["usage"]


def test_unproven_columns_of_a_halted_result():
    """Breaker-withheld and failure-covered columns are unproven, cards or not."""
    result = SimpleNamespace(
        error=None,
        evidence_cards=[card(), card(query=None)],
        data_source_failures=[],
        guard_metadata={
            "circuit_breaker": {"withheld": ["w"]},
            "keep_alive": {"not_attempted": ["k"]},
        },
    )
    assert unproven_columns(result) == ["c", "k", "w"]


def _event(action, state, seq, expires=None, carried=None):
    from dataprune.core.recommendations import DecisionEvent

    return DecisionEvent(
        "x", "u", "2098-01-01", action, state, seq=seq, expires_at=expires, carried_from_seq=carried
    )


@dataclasses.dataclass(frozen=True)
class _Row:
    """The parts of a recommendation the rekey policy reads."""

    id: str
    state: S
    events: list


def _row(state, *events):
    return _Row(id="t", state=state, events=list(events))


def test_rekey_transition_matrix():
    """Every cell of the rekey table: source kind x what the canonical key holds."""
    from dataprune.core.decision_policy import rekey_row_kind, rekey_transition
    from dataprune.core.recommendations import DecisionAction as A

    hold = _event(A.KEEP_ALIVE, S.REJECTED, 2, expires="2099-01-01")
    reject = _event(A.REJECT, S.REJECTED, 1, expires="2099-06-01")
    approve = _event(A.APPROVE, S.APPROVED, 3)
    emit = _event(A.EMIT, S.EMITTED, 4)
    sources = {
        "approved": _row(S.APPROVED, approve),
        "approved-over-hold": _row(S.APPROVED, hold, approve),
        "emitted": _row(S.EMITTED, approve, emit),
        "emitted-over-hold": _row(S.EMITTED, hold, approve, emit),
        "hold": _row(S.REJECTED, hold),
        "rejected": _row(S.REJECTED, reject),
        "hold-over-rejection": _row(S.REJECTED, reject, hold),
        "proposed": _row(S.PROPOSED),
    }
    assert {name: rekey_row_kind(rec) for name, rec in sources.items()} == {
        "approved": "approved",
        "approved-over-hold": "approved",
        "emitted": "emitted",
        "emitted-over-hold": "emitted",
        "hold": "hold",
        "rejected": "rejected",
        "hold-over-rejection": "hold",
        "proposed": None,
    }
    proposed = _row(S.PROPOSED)
    longer_hold = _row(S.REJECTED, _event(A.KEEP_ALIVE, S.REJECTED, 9))  # no expiry
    shorter_hold = _row(S.REJECTED, _event(A.KEEP_ALIVE, S.REJECTED, 9, expires="2098-06-01"))

    def cell(name, target):
        step = rekey_transition(sources[name], target)
        return step.status, [e.seq for e in step.carried]

    # No canonical row: an approval resets; everything else moves.
    assert {name: cell(name, None) for name in sources} == {
        "approved": ("reset", []),
        "approved-over-hold": ("reset", []),
        "emitted": ("move", []),
        "emitted-over-hold": ("move", []),
        "hold": ("move", []),
        "rejected": ("move", []),
        "hold-over-rejection": ("move", []),
        "proposed": ("move", []),
    }
    # The canonical row holds only a proposal: the standing decision merges.
    assert {name: cell(name, proposed) for name in sources} == {
        "approved": ("merge", []),
        "approved-over-hold": ("merge", [2]),
        "emitted": ("merge", [3, 4]),
        "emitted-over-hold": ("merge", [2, 3, 4]),
        "hold": ("merge", [2]),
        "rejected": ("merge", [1]),
        "hold-over-rejection": ("merge", [1, 2]),
        "proposed": ("merge", []),
    }
    # The canonical row holds a decision: subsumed when it lasts at least as long.
    assert cell("hold", longer_hold) == ("subsumed", [])
    assert cell("approved", shorter_hold) == ("subsumed", [])
    assert cell("hold", shorter_hold) == ("conflict", [])
    assert cell("rejected", longer_hold) == ("conflict", [])
    # An expired rejection is not carried; a proposal with a live hold is a decision.
    expired = _row(S.REJECTED, _event(A.REJECT, S.REJECTED, 5, expires="2020-01-01"))
    assert rekey_transition(expired, proposed).carried == ()
    held_proposal = _row(S.PROPOSED, _event(A.KEEP_ALIVE, S.REJECTED, 9))
    assert rekey_transition(sources["hold"], held_proposal).status == "subsumed"


def test_project_merge_carries_the_root_seq():
    """A carried event points at the original decision, even when it is itself a carry."""
    from dataprune.core.decision_policy import project_merge, rekey_transition
    from dataprune.core.recommendations import DecisionAction as A
    from dataprune.core.recommendations import DecisionOrigin

    carried_hold = _event(A.KEEP_ALIVE, S.REJECTED, 7, expires="2099-01-01", carried=3)
    step = rekey_transition(_row(S.REJECTED, carried_hold), _row(S.PROPOSED))
    projected = project_merge(_row(S.PROPOSED), step)
    assert projected.state == S.REJECTED
    (landed,) = projected.events
    assert (landed.origin, landed.carried_from_seq, landed.prev_state, landed.new_state) == (
        DecisionOrigin.REKEY,
        3,
        S.PROPOSED,
        S.REJECTED,
    )


def test_project_rekey_step_shows_the_key_as_the_rekey_leaves_it():
    """A reset approval reads as proposed with its hold live; a merge carries; others keep rows."""
    from dataprune.core.decision_policy import RekeyStep, project_rekey_step
    from dataprune.core.recommendations import DecisionAction as A
    from dataprune.core.recommendations import DecisionOrigin, live_keep_alive_hold

    hold = _event(A.KEEP_ALIVE, S.REJECTED, 1, expires="2099-01-01")
    approved = _row(S.APPROVED, hold, _event(A.APPROVE, S.APPROVED, 2))
    (reset,) = project_rekey_step(RekeyStep("reset"), [approved], [])
    assert reset.state == S.PROPOSED
    assert (reset.events[-1].action, reset.events[-1].origin) == (A.REOPEN, DecisionOrigin.REKEY)
    assert live_keep_alive_hold(reset) is hold
    target = _row(S.PROPOSED)
    assert project_rekey_step(RekeyStep("move"), [approved], []) == [approved]
    assert project_rekey_step(RekeyStep("subsumed"), [approved], [target]) == [target]
    assert project_rekey_step(RekeyStep("merge"), [approved], [target]) == [target]
    (merged,) = project_rekey_step(RekeyStep("merge", (hold,)), [approved], [target])
    assert merged.state == S.REJECTED and merged.events[-1].carried_from_seq == 1


def test_emission_places_matrix():
    """Emission only same place."""

    from dataprune.core.decision_policy import rekey_transition
    from dataprune.core.recommendations import (
        DecisionAction,
        DecisionEvent,
        Recommendation,
        RecommendationState,
    )

    def rec(state, relation, digest, hold=False):
        events = []
        if hold:
            events.append(
                DecisionEvent(
                    "r",
                    "a",
                    "2098-01-01",
                    DecisionAction.KEEP_ALIVE,
                    RecommendationState.REJECTED,
                    expires_at="2099-01-01",
                )
            )
        if state == RecommendationState.EMITTED:
            events += [
                DecisionEvent(
                    "r", "a", "2098-02-01", DecisionAction.APPROVE, RecommendationState.APPROVED
                ),
                DecisionEvent("r", "a", "2098-03-01", DecisionAction.EMIT, state),
            ]
        return Recommendation(
            id="r",
            adapter="dbt",
            table="t",
            column="c",
            schema_fingerprint="f",
            generation=0,
            state=state,
            run_id="r1",
            events=events,
            relation_name=relation,
            source_digest=digest,
        )

    cases = [
        (("a", "d"), ("a", "d"), False),
        (("a", "d"), ("b", "d"), True),
        (("a", "d"), ("a", "e"), True),
        ((None, None), (None, None), False),
        (("a", "d"), (None, None), True),
    ]
    for source_place, target_place, not_carried in cases:
        for hold in (False, True):
            step = rekey_transition(
                rec(RecommendationState.EMITTED, *source_place, hold),
                rec(RecommendationState.PROPOSED, *target_place),
            )
            assert step.emission_not_carried is not_carried
            actions = [e.action for e in step.carried]
            assert (DecisionAction.EMIT in actions) is not not_carried
            if not not_carried:
                expected = (
                    [DecisionAction.KEEP_ALIVE, DecisionAction.APPROVE, DecisionAction.EMIT]
                    if hold
                    else [DecisionAction.APPROVE, DecisionAction.EMIT]
                )
            else:
                expected = [DecisionAction.KEEP_ALIVE] if hold else []
            assert actions == expected

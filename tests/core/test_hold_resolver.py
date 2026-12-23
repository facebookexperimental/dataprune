# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold resolver texts, order, and the call-site pins."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from dataprune.core.hold_resolver import (
    Hold,
    HoldSource,
    decision_hold_event,
    decision_holds,
    resolve_hold,
)
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    Recommendation,
    RecommendationState,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "dataprune"


def _record(expires="2098-01-01"):
    event = DecisionEvent(
        "r",
        "alice",
        "2098-01-01",
        DecisionAction.KEEP_ALIVE,
        RecommendationState.REJECTED,
        reason="needed",
        expires_at=expires,
    )
    return Recommendation(
        id="r",
        adapter="duckdb",
        table="t",
        column="c",
        schema_fingerprint="f",
        generation=0,
        state=RecommendationState.REJECTED,
        run_id="r1",
        events=[event],
    )


def test_record_only_decision_hold():
    """A record-only resolution carries the decision's text and parts."""
    from dataprune.core.keep_alive.holds import describe_decision_hold

    decision = resolve_hold("duckdb", "t", "c", record=_record()).holds[0]
    assert decision.text == describe_decision_hold(decision.event)
    assert (decision.actor, decision.reason, decision.expires_at) == (
        "alice",
        "needed",
        "2098-01-01",
    )


def test_now_reaches_the_decision_hold():
    """An explicit now either side of the hold expiry decides, everywhere."""
    expiry = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
    rec = _record(expiry.isoformat())
    before = expiry - timedelta(hours=1)
    after = expiry + timedelta(hours=1)
    assert resolve_hold("duckdb", "t", "c", record=rec, now=before).held
    assert not resolve_hold("duckdb", "t", "c", record=rec, now=after).held
    assert decision_hold_event(rec, now=before) is not None
    assert decision_hold_event(rec, now=after) is None


def _keep(actor, reason="needed", expires="2098-01-01", recorded="2098-01-01"):
    return DecisionEvent(
        "r",
        actor,
        recorded,
        DecisionAction.KEEP_ALIVE,
        RecommendationState.REJECTED,
        reason=reason,
        expires_at=expires,
    )


def _lift():
    return DecisionEvent(
        "r",
        "alice",
        "2098-01-02",
        DecisionAction.LIFT,
        RecommendationState.PROPOSED,
    )


def _reopen():
    return DecisionEvent(
        "r",
        "alice",
        "2098-01-02",
        DecisionAction.REOPEN,
        RecommendationState.PROPOSED,
        prev_state=RecommendationState.REJECTED,
    )


def _record_with(*events):
    return Recommendation(
        id="r",
        adapter="duckdb",
        table="t",
        column="c",
        schema_fingerprint="f",
        generation=0,
        state=RecommendationState.REJECTED,
        run_id="r1",
        events=list(events),
    )


def _decision_hold_cases():
    """Records with live decision holds, for the ordering matrix."""
    return [
        _record_with(_keep("alice")),
        _record_with(_keep("alice"), _keep("bob")),
        _record_with(_keep("alice", expires="2098-01-01"), _keep("bob", expires=None)),
        _record_with(_keep("alice", expires=None), _keep("bob", expires="2098-01-01")),
        _record_with(_keep("alice", expires="2020-01-01"), _keep("bob")),
        _record_with(_keep("alice"), _lift(), _keep("bob")),
        _record_with(_keep("alice"), _keep("bob"), _reopen()),
        _record_with(
            _keep("alice", expires="2098-01-01"),
            _keep("bob", expires="2098-01-01T12:00:00+00:00"),
        ),
    ]


def _decision_hold_boundary_cases():
    """Records whose hold run ends, for the two-way invariant."""
    return [
        _record_with(_keep("alice"), _reopen()),
        _record_with(_keep("alice"), _lift()),
        _record_with(_keep("alice"), _keep("bob"), _reopen()),
        None,
    ]


def test_decision_holds_ordering():
    """Same expiry puts the newer first; no expiry is longest; expired excluded."""
    tied = _record_with(_keep("alice"), _keep("bob"))
    assert [h.actor for h in decision_holds(tied)] == ["bob", "alice"]
    dated_first = _record_with(_keep("alice", expires="2098-01-01"), _keep("bob", expires=None))
    assert [h.actor for h in decision_holds(dated_first)] == ["bob", "alice"]
    undated_first = _record_with(_keep("alice", expires=None), _keep("bob", expires="2098-01-01"))
    assert [h.actor for h in decision_holds(undated_first)] == ["alice", "bob"]
    with_expired = _record_with(_keep("alice", expires="2020-01-01"), _keep("bob"))
    assert [h.actor for h in decision_holds(with_expired)] == ["bob"]


def test_decision_holds_run_boundaries():
    """A reopen drops only its keep, a lift ends the run, None gives no holds."""
    assert decision_holds(_record_with(_keep("alice"), _reopen())) == ()
    assert decision_holds(_record_with(_keep("alice"), _lift())) == ()
    assert [
        h.actor for h in decision_holds(_record_with(_keep("alice"), _lift(), _keep("bob")))
    ] == ["bob"]
    assert [
        h.actor for h in decision_holds(_record_with(_keep("alice"), _keep("bob"), _reopen()))
    ] == ["alice"]
    assert decision_holds(None) == ()


def test_decision_holds_first_is_decision_hold_event():
    """The first hold is resolve_hold's decision hold, over the matrix."""
    for record in _decision_hold_cases():
        holds = decision_holds(record)
        assert holds
        assert holds[0].event is decision_hold_event(record)
        assert (
            holds[0]
            == resolve_hold("duckdb", "t", "c", record=record).from_source(HoldSource.DECISION)[0]
        )
    for record in _decision_hold_boundary_cases():
        holds = decision_holds(record)
        first = holds[0].event if holds else None
        assert first is decision_hold_event(record)


def test_decision_holds_now():
    """now threads through to the expiry check."""
    record = _record_with(_keep("alice", expires="2098-06-01"))
    assert len(decision_holds(record, now=date(2098, 1, 1))) == 1
    assert decision_holds(record, now=date(2099, 1, 1)) == ()


def test_decision_holds_scan_clock_disagrees_with_live_clock():
    """At a scan instant the live clock disagrees with, both judges agree."""
    lapsed_live = _record_with(_keep("alice", expires="2020-01-01"))
    assert decision_holds(lapsed_live) == ()
    assert decision_hold_event(lapsed_live) is None
    holds = decision_holds(lapsed_live, now=date(2019, 1, 1))
    assert [h.actor for h in holds] == ["alice"]
    assert holds[0].event is decision_hold_event(lapsed_live, now=date(2019, 1, 1))
    live_now = _record_with(_keep("bob", expires="2098-01-01"))
    assert [h.actor for h in decision_holds(live_now)] == ["bob"]
    assert decision_hold_event(live_now) is not None
    assert decision_holds(live_now, now=date(2099, 1, 1)) == ()
    assert decision_hold_event(live_now, now=date(2099, 1, 1)) is None


def _resolve_hold_calls() -> list[tuple[str, list[str]]]:
    """Every ``resolve_hold`` call in src, with its keyword names."""
    calls = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "resolve_hold"
            ):
                calls.append(
                    (
                        f"{path.relative_to(SRC)}:{node.lineno}",
                        [kw.arg for kw in node.keywords if kw.arg is not None],
                    )
                )
    return calls


def test_no_caller_passes_tags_to_resolve_hold():
    """The resolver takes the record only: no caller passes tags."""
    calls = _resolve_hold_calls()
    assert calls, "the resolver has no callers left to pin"
    passing_tags = [loc for loc, keywords in calls if "tags" in keywords]
    assert passing_tags == [], f"callers still pass tags: {passing_tags}"


def test_resolve_stays_provider_free():
    """No caller passes a provider; the docstring says so."""
    assert "never consulted" in (resolve_hold.__doc__ or "")
    calls = _resolve_hold_calls()
    assert calls, "the resolver has no callers left to pin"
    passing_provider = [loc for loc, keywords in calls if "provider" in keywords]
    assert passing_provider == [], f"callers still pass a provider: {passing_provider}"
    resolved = resolve_hold("duckdb", "t", "c", record=_record())
    assert [hold.source for hold in resolved.holds] == [HoldSource.DECISION]


def test_resolve_hold_takes_record_only():
    """The resolver narrowed to decisions: no tags, provider, or primary."""
    import inspect

    assert list(inspect.signature(resolve_hold).parameters) == [
        "adapter",
        "table",
        "column",
        "record",
        "now",
    ]


def test_hold_sources_are_decision_only():
    """TAG and PROVIDER sources are gone with the tag reads."""
    assert list(HoldSource) == [HoldSource.DECISION]
    assert "tag" not in Hold.__dataclass_fields__

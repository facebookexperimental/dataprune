# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Events attach to inserted rows; blank run ids refuse."""

import pytest
from fakes_storage import FakeDecisionRepo
from store_harness import SqliteStore

from dataprune.core.recommendations import (
    DecisionAction,
    DecisionOrigin,
    RecommendationState,
)
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import NewDecisionEvent, UnknownRecommendationError


@pytest.fixture(params=["sqlite", "memory"])
def repo(request, tmp_path):
    if request.param == "sqlite":
        store = SqliteStore(tmp_path / "s.db")
        yield store._repo
        store.close()
    else:
        yield FakeDecisionRepo()


def orphans(repo):
    """Events whose recommendation id names no stored row."""
    if hasattr(repo, "_rows"):
        return sum(
            e.recommendation_id not in repo._rows for r in repo._rows.values() for e in r.events
        )
    with repo.transaction(write=False) as tx:
        return tx._conn.execute(
            "SELECT COUNT(*) FROM decision_events WHERE recommendation_id NOT IN "
            "(SELECT id FROM recommendations)"
        ).fetchone()[0]


@pytest.mark.parametrize("action", ["keep_alive", "reject"])
def test_raw_adapter_events_and_carry(repo, action):
    """A raw adapter spelling still attaches the proposal and the carried decision."""
    service = RecommendationService(repo)
    service.propose("DuckDB", "t", "c", schema_fingerprint="fp1", run_id="r1")
    rec = service.get("duckdb", "t", "c")
    assert [e.action for e in rec.events] == [DecisionAction.PROPOSE]
    service.record_decision(
        "duckdb",
        "t",
        "c",
        actor="u",
        action=action,
        reason="hold",
        expires_at="2099-01-01",
    )
    service.propose("DuckDB", "t", "c", schema_fingerprint="fp2", run_id="r2")
    rec = service.get("duckdb", "t", "c")
    assert rec.generation == 1 and rec.state == RecommendationState.REJECTED
    carried = DecisionAction.KEEP_ALIVE if action == "keep_alive" else DecisionAction.REJECT
    assert [e.action for e in rec.events] == [DecisionAction.PROPOSE, carried]
    assert orphans(repo) == 0


def test_append_unknown_and_mark_absent_blank(repo):
    """An event for a missing row and a blank absence run id both refuse, writing nothing."""
    event = NewDecisionEvent(
        actor="u",
        recorded_at="2098-01-01T00:00:00+00:00",
        action=DecisionAction.PROPOSE,
        reason="x",
        prev_state=None,
        new_state=RecommendationState.PROPOSED,
        expires_at=None,
        origin=DecisionOrigin.HUMAN,
    )
    with pytest.raises(UnknownRecommendationError), repo.transaction(write=True) as tx:
        tx.append_event("rec_missing", event)
    assert orphans(repo) == 0
    with pytest.raises(ValueError), repo.transaction(write=True) as tx:
        tx.mark_absent("duckdb", "t", "c", "")


@pytest.mark.parametrize("run_id", ["", "  "])
def test_blank_run_ids_refused(repo, run_id):
    """Blank and whitespace run ids refuse before any store write."""
    service = RecommendationService(repo)
    with pytest.raises(ValueError, match="non-blank"):
        service.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id=run_id)
    with pytest.raises(ValueError, match="non-blank"):
        service.record_observation(
            "duckdb", "t", {"c": "INT"}, schema_fingerprint="fp", run_id=run_id
        )
    assert service.get("duckdb", "t", "c") is None

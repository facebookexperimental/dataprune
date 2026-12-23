# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""History events, expired rejections, and approving over an expired hold."""

from __future__ import annotations

from pathlib import Path

from helpers import _future_expiry
from store_harness import SqliteStore

from dataprune.core.recommendations import DecisionAction, RecommendationState


def test_events_return_all_generations(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp1", run_id="run1")
        store.decide("duckdb", "t", "a", actor="alice", action="approve", reason="ok")
        store.propose("duckdb", "t", "a", schema_fingerprint="fp2", run_id="run2")
        store.decide("duckdb", "t", "a", actor="alice", action="reject", reason="no")
        events = store.events("duckdb", "t", "a")
        assert [e.action for e in events] == [
            DecisionAction.PROPOSE,
            DecisionAction.APPROVE,
            DecisionAction.PROPOSE,
            DecisionAction.REJECT,
        ]
        assert len({e.recommendation_id for e in events}) == 2
        gen0 = store.get("duckdb", "t", "a", schema_fingerprint="fp1")
        gen1 = store.get("duckdb", "t", "a", schema_fingerprint="fp2")
        assert gen0 is not None and gen1 is not None
        assert [e.action for e in gen0.events] == [DecisionAction.PROPOSE, DecisionAction.APPROVE]
        assert [e.action for e in gen1.events] == [DecisionAction.PROPOSE, DecisionAction.REJECT]
    finally:
        store.close()


def _rejected_store(tmp_path: Path, first_action: str, first_expiry: str) -> SqliteStore:
    from helpers import insert_lapsed_keep_alive_hold, insert_lapsed_rejection

    from dataprune.core.recommendations import decision_expired

    store = SqliteStore(tmp_path / "rec.db")
    store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1")
    action = DecisionAction.KEEP_ALIVE if first_action == "keep_alive" else DecisionAction.REJECT
    if decision_expired(first_expiry):
        # A lapsed decision: decide() refuses an already-past expiry,
        # so it is inserted as recorded-then-lapsed.
        if action == DecisionAction.KEEP_ALIVE:
            insert_lapsed_keep_alive_hold(store, "duckdb", "t", "a", first_expiry)
        else:
            insert_lapsed_rejection(
                store, "duckdb", "t", "a", first_expiry, actor="u", reason="first"
            )
        return store
    store.decide(
        "duckdb", "t", "a", actor="u", action=action, reason="first", expires_at=first_expiry
    )
    return store


def test_reject_from_expired_rejection(tmp_path: Path):
    store = _rejected_store(tmp_path, "reject", "2020-01-01")
    try:
        expiry = _future_expiry(365)
        rec = store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="reject",
            reason="again",
            expires_at=expiry,
        )
        assert rec.state == RecommendationState.REJECTED
        assert rec.events[-1].expires_at == expiry
    finally:
        store.close()


def test_keep_alive_from_expired_hold_and_approve_from_rejected(tmp_path: Path):
    store = _rejected_store(tmp_path, "keep_alive", "2020-01-01")
    try:
        expiry = _future_expiry(365)
        rec = store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="keep_alive",
            reason="hold again",
            expires_at=expiry,
        )
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
        assert rec.events[-1].expires_at == expiry
        rec = store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        assert rec.state == RecommendationState.APPROVED
        assert rec.events[-1].prev_state == RecommendationState.REJECTED
    finally:
        store.close()

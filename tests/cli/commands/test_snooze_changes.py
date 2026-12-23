# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A live snooze can be changed: re-reject, new hold, or approve from REJECTED."""

from __future__ import annotations

from pathlib import Path

from helpers import _future_expiry
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState


def _store(tmp_path: Path) -> SqliteStore:
    store = SqliteStore(tmp_path / "rec.db")
    store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1")
    return store


def _events(store: SqliteStore):
    rec = store.get("duckdb", "t", "a")
    assert rec is not None
    return rec, rec.events


def test_reject_from_rejected_updates_expiry(tmp_path: Path):
    store = _store(tmp_path)
    try:
        first_expiry = _future_expiry(365)
        longer_expiry = _future_expiry(730)
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="reject",
            reason="first",
            expires_at=first_expiry,
        )
        rec = store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="reject",
            reason="longer",
            expires_at=longer_expiry,
        )
        assert rec.state == RecommendationState.REJECTED
        last = rec.events[-1]
        assert last.action == DecisionAction.REJECT
        assert last.actor == "u" and last.reason == "longer"
        assert last.prev_state == RecommendationState.REJECTED
        assert last.new_state == RecommendationState.REJECTED
        assert last.expires_at == longer_expiry
        assert len(rec.events) == 3
    finally:
        store.close()


def test_keep_alive_from_rejected_replaces_hold(tmp_path: Path):
    store = _store(tmp_path)
    try:
        hold_expiry = _future_expiry(730)
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="reject",
            reason="first",
            expires_at=_future_expiry(365),
        )
        rec = store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="keep_alive",
            reason="hold",
            expires_at=hold_expiry,
        )
        last = rec.events[-1]
        assert last.action == DecisionAction.KEEP_ALIVE
        assert last.prev_state == RecommendationState.REJECTED
        assert last.new_state == RecommendationState.REJECTED
        assert last.expires_at == hold_expiry
        assert len(rec.events) == 3
    finally:
        store.close()


def test_reject_from_keep_alive_hold(tmp_path: Path):
    store = _store(tmp_path)
    try:
        snooze_expiry = _future_expiry(365)
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="keep_alive",
            reason="hold",
            expires_at=_future_expiry(730),
        )
        rec = store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="reject",
            reason="snooze",
            expires_at=snooze_expiry,
        )
        last = rec.events[-1]
        assert last.action == DecisionAction.REJECT
        assert last.prev_state == RecommendationState.REJECTED
        assert last.expires_at == snooze_expiry
        assert len(rec.events) == 3
    finally:
        store.close()


def test_keep_alive_from_expired_hold(tmp_path: Path):
    from helpers import insert_lapsed_keep_alive_hold

    store = _store(tmp_path)
    try:
        insert_lapsed_keep_alive_hold(store, "duckdb", "t", "a")
        renewed_expiry = _future_expiry(365)
        rec = store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="keep_alive",
            reason="renewed",
            expires_at=renewed_expiry,
        )
        last = rec.events[-1]
        assert last.action == DecisionAction.KEEP_ALIVE
        assert last.prev_state == RecommendationState.REJECTED
        assert last.expires_at == renewed_expiry
        assert len(rec.events) == 3
    finally:
        store.close()


def test_approve_from_rejected_still_legal(tmp_path: Path):
    store = _store(tmp_path)
    try:
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="reject",
            reason="first",
            expires_at=_future_expiry(365),
        )
        rec = store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        assert rec.state == RecommendationState.APPROVED
        assert rec.events[-1].prev_state == RecommendationState.REJECTED
    finally:
        store.close()


def test_cli_reject_again_and_keep_alive_again(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "snooze_tester")
    store_path = tmp_path / "rec.db"
    longer_expiry = _future_expiry(730)
    hold_expiry = _future_expiry(730)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1")
        store.decide(
            "duckdb",
            "t",
            "a",
            actor="snooze_tester",
            action="reject",
            reason="first",
            expires_at=_future_expiry(365),
        )
    finally:
        store.close()
    runner = StrictCliRunner()
    again = runner.invoke(
        cli,
        [
            "reject",
            "--table",
            "t",
            "--column",
            "a",
            "--reason",
            "longer",
            "--expires-at",
            longer_expiry,
            "--store",
            str(store_path),
        ],
    )
    assert again.exit_code == 0, again.output
    assert f"expires_at={longer_expiry}" in again.output
    kept_on_request = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            "a",
            "--reason",
            "hold",
            "--expires-at",
            hold_expiry,
            "--store",
            str(store_path),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output
    store = SqliteStore(store_path)
    try:
        rec, events = _events(store)
        assert rec.state == RecommendationState.REJECTED
        assert [e.action for e in events] == [
            DecisionAction.PROPOSE,
            DecisionAction.REJECT,
            DecisionAction.REJECT,
            DecisionAction.KEEP_ALIVE,
        ]
        assert events[-1].expires_at == hold_expiry
    finally:
        store.close()

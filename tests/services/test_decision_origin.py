# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every decision writer states an origin.

Origins are compared as plain strings so each test fails on its
own behavior on a build without origins, not at import time.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes_storage import FakeDecisionRepo
from helpers import _future_expiry
from store_harness import SqliteStore

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionOrigin,
    RecommendationState,
)
from dataprune.core.rekey import plan_store_rekey
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import NewDecisionEvent

ADAPTER = "duckdb"
TABLE = "t1"


def _origins(store: SqliteStore, column: str) -> list[str]:
    return [event.origin for event in store.events(ADAPTER, TABLE, column)]


def test_scan_propose_records_scan_origin(tmp_path: Path) -> None:
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose(ADAPTER, TABLE, "a", schema_fingerprint="fp", run_id="run1")
        assert _origins(store, "a") == ["scan"]
    finally:
        store.close()


def test_scan_supersede_records_scan_origin(tmp_path: Path) -> None:
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose(
            ADAPTER,
            TABLE,
            "a",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
        store.record_decision(
            ADAPTER,
            TABLE,
            "a",
            actor="u",
            action="approve",
            reason="ok",
            force=True,
        )
        store.propose(
            ADAPTER,
            TABLE,
            "a",
            schema_fingerprint="fp",
            run_id="run2",
            verdict="keep",
        )
        events = store.events(ADAPTER, TABLE, "a")
        assert events[-1].action == DecisionAction.PROPOSE
        assert _origins(store, "a")[-1] == "scan"
    finally:
        store.close()


def test_human_commands_record_human_origin(tmp_path: Path) -> None:
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose(ADAPTER, TABLE, "keep", schema_fingerprint="fp", run_id="run1")
        store.record_decision(
            ADAPTER,
            TABLE,
            "keep",
            actor="u",
            action="keep_alive",
            reason="needed",
        )
        store.propose(ADAPTER, TABLE, "drop", schema_fingerprint="fp", run_id="run1")
        store.record_decision(ADAPTER, TABLE, "drop", actor="u", action="reject", reason="wide")
        store.propose(ADAPTER, TABLE, "ship", schema_fingerprint="fp", run_id="run1")
        store.record_decision(ADAPTER, TABLE, "ship", actor="u", action="approve", reason="ok")
        store.record_emit_once(ADAPTER, TABLE, "ship", actor="u", reason="ddl", run_id="run1")
        store.propose(ADAPTER, TABLE, "free", schema_fingerprint="fp", run_id="run1")
        store.record_decision(
            ADAPTER,
            TABLE,
            "free",
            actor="u",
            action="keep_alive",
            reason="needed",
        )
        store.record_decision(ADAPTER, TABLE, "free", actor="u", action="lift", reason="done")
        store.propose(ADAPTER, TABLE, "again", schema_fingerprint="fp", run_id="run1")
        store.record_decision(ADAPTER, TABLE, "again", actor="u", action="reject", reason="wide")
        store.record_decision(ADAPTER, TABLE, "again", actor="u", action="reopen", reason="retry")
        for column in ("keep", "drop", "ship", "free", "again"):
            origins = _origins(store, column)
            assert origins, column
            assert origins[0] == "scan", column
            assert set(origins[1:]) == {"human"}, column
    finally:
        store.close()


def test_expiry_note_records_expiry_origin(tmp_path: Path) -> None:
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        rec = store.propose(ADAPTER, TABLE, "a", schema_fingerprint="fp", run_id="run1")
        with store._repo.transaction(write=True) as tx:
            tx.append_event(
                rec.id,
                NewDecisionEvent(
                    actor="u",
                    recorded_at="2000-01-02T00:00:00+00:00",
                    action=DecisionAction.KEEP_ALIVE,
                    reason="needed",
                    prev_state=RecommendationState.PROPOSED,
                    new_state=RecommendationState.REJECTED,
                    expires_at="2000-01-01",
                    origin=DecisionOrigin.HUMAN,
                ),
            )
        noted = store.note_keep_alive_expired(ADAPTER, TABLE, "a")
        assert noted is not None
        assert _origins(store, "a") == ["scan", "human", "expiry"]
    finally:
        store.close()


class _AliasAdapter:
    """Adapter mapping old.orders onto orders."""

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return {"old.orders": "orders"}.get(table, table)

    @classmethod
    def table_aliases_offline(cls, table, options=None):
        return ["old.orders"] if table == "orders" else []


def _rekey_service(monkeypatch, adapter: str) -> RecommendationService:
    monkeypatch.setitem(ADAPTER_REGISTRY, adapter, _AliasAdapter)
    return RecommendationService(FakeDecisionRepo())


def test_rekey_reset_records_rekey_origin(monkeypatch) -> None:
    service = _rekey_service(monkeypatch, "originrekey")
    service.propose(
        "originrekey",
        "old.orders",
        "amount",
        schema_fingerprint="fp",
        run_id="run1",
    )
    service.record_decision(
        "originrekey",
        "old.orders",
        "amount",
        actor="reviewer",
        action=DecisionAction.APPROVE,
        reason="ok",
        force=True,
    )
    plan = plan_store_rekey("originrekey", list(service.list(adapter="originrekey")), {})
    applied = service.rekey_rows("originrekey", plan, actor="reviewer")
    assert [item.status for item in applied] == ["reset"]
    row = service.get("originrekey", "orders", "amount")
    assert row is not None
    assert [event.origin for event in row.events][-1] == "rekey"


def test_rekey_retire_records_rekey_origin(monkeypatch) -> None:
    service = _rekey_service(monkeypatch, "retirerekey")
    service.propose(
        "retirerekey",
        "old.orders",
        "amount",
        schema_fingerprint="fp",
        run_id="run1",
    )
    service.record_decision(
        "retirerekey",
        "old.orders",
        "amount",
        actor="reviewer",
        action=DecisionAction.KEEP_ALIVE,
        reason="needed",
        expires_at=_future_expiry(),
    )
    service.propose(
        "retirerekey",
        "orders",
        "amount",
        schema_fingerprint="fp",
        run_id="run1",
    )
    service.record_decision(
        "retirerekey",
        "orders",
        "amount",
        actor="reviewer",
        action=DecisionAction.KEEP_ALIVE,
        reason="needed",
    )
    plan = plan_store_rekey("retirerekey", list(service.list(adapter="retirerekey")), {})
    applied = service.rekey_rows("retirerekey", plan, actor="reviewer")
    statuses = {item.table: item.status for item in applied}
    assert statuses["old.orders"] == "subsumed"
    row = service.get("retirerekey", "old.orders", "amount")
    assert row is not None
    origins = [event.origin for event in row.events]
    assert origins == ["scan", "human", "rekey"]


def test_operator_initiated_covers_human_and_rekey() -> None:
    assert DecisionOrigin.HUMAN.operator_initiated is True
    assert DecisionOrigin.REKEY.operator_initiated is True
    assert DecisionOrigin.SCAN.operator_initiated is False
    assert DecisionOrigin.EXPIRY.operator_initiated is False


def test_tool_recorded_covers_scan_and_expiry() -> None:
    assert DecisionOrigin.SCAN.tool_recorded is True
    assert DecisionOrigin.EXPIRY.tool_recorded is True
    assert DecisionOrigin.HUMAN.tool_recorded is False
    assert DecisionOrigin.REKEY.tool_recorded is False


def test_origin_values_are_stable() -> None:
    assert DecisionOrigin.HUMAN == "human"
    assert DecisionOrigin.SCAN == "scan"
    assert DecisionOrigin.EXPIRY == "expiry"
    assert DecisionOrigin.REKEY == "rekey"


def test_new_decision_event_requires_origin() -> None:
    with pytest.raises(TypeError):
        NewDecisionEvent(
            actor="analyst",
            recorded_at="2026-12-14T00:00:00+00:00",
            action=DecisionAction.PROPOSE,
            reason="too wide",
            prev_state=None,
            new_state=RecommendationState.PROPOSED,
            expires_at=None,
        )  # type: ignore[call-arg]

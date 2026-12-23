# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rekey apply re-checks the plan against the store it writes.

A decision landing after planning must never be overwritten
by the planned reset: the group reports ``changed`` and
nothing in it moves.
"""

from __future__ import annotations

from fakes_storage import FakeDecisionRepo

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.core.rekey import plan_store_rekey
from dataprune.services.recommendations import RecommendationService


class _FreshnessAdapter:
    """Adapter claiming one alias spelling for its canonical table."""

    @classmethod
    def canonical_table_offline(cls, table, options=None):
        return {"old.orders": "orders"}.get(table, table)

    @classmethod
    def table_aliases_offline(cls, table, options=None):
        return ["old.orders"] if table == "orders" else []


def test_decision_landing_after_planning_is_left_unchanged(monkeypatch) -> None:
    """Plan a reset, land a rejection, apply: changed, still rejected, no reset."""
    monkeypatch.setitem(ADAPTER_REGISTRY, "freshrekey", _FreshnessAdapter)
    service = RecommendationService(FakeDecisionRepo())
    service.propose("freshrekey", "old.orders", "amount", schema_fingerprint="fp", run_id="run1")
    service.record_decision(
        "freshrekey",
        "old.orders",
        "amount",
        actor="reviewer",
        action=DecisionAction.APPROVE,
        reason="ok",
        force=True,
    )
    plan = plan_store_rekey("freshrekey", list(service.list(adapter="freshrekey")), {})
    assert [item.status for item in plan] == ["reset"]
    service.record_decision(
        "freshrekey",
        "old.orders",
        "amount",
        actor="reviewer",
        action=DecisionAction.REJECT,
        reason="changed mind",
        expires_at="2099-12-31",
    )
    applied = service.rekey_rows("freshrekey", plan, actor="reviewer")
    assert [item.status for item in applied] == ["changed"]
    row = service.get("freshrekey", "old.orders", "amount")
    assert row is not None
    assert row.state == RecommendationState.REJECTED
    assert DecisionAction.REOPEN not in [event.action for event in row.events]
    assert service.get("freshrekey", "orders", "amount") is None

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Lapsed holds release: expired decisions stop holding.

These tests use a lapsed fixture — an expired decision inserted
as recorded-then-lapsed — rather than recording past expiries,
which the store and CLI refuse. They pin that the
store-decision provider respects decision expiry.
"""

from __future__ import annotations

from pathlib import Path

from helpers import insert_lapsed_keep_alive_hold, make_run_record
from store_harness import SqliteStore

import dataprune.core.keep_alive.providers as providers_mod
from dataprune.core.recommendations import DecisionAction

TABLE = "orders"
COLUMN = "amount"


def _store_with_proposal(tmp_path: Path, table: str = TABLE, adapter: str = "dbt") -> SqliteStore:
    from helpers import seed_run

    # Seed first: seeding re-proposes, so the recommendation must come after.
    seed_run(
        tmp_path / "rec.db",
        make_run_record([COLUMN], run_id="run1", table=table, adapter=adapter, discovered=1),
    )
    store = SqliteStore(tmp_path / "rec.db")
    store.propose(
        adapter=adapter, table=table, column=COLUMN, schema_fingerprint="fp1", run_id="run1"
    )
    return store


def test_expired_store_decision_falls_through(tmp_path: Path):
    """A lapsed keep-alive decision is not a hold: the provider reports
    not keep-alive and no tags."""
    store = _store_with_proposal(tmp_path)
    try:
        insert_lapsed_keep_alive_hold(store, "dbt", TABLE, COLUMN)
        assert any(
            e.action == DecisionAction.KEEP_ALIVE for e in store.events("dbt", TABLE, COLUMN)
        )
        provider = providers_mod.DecisionKeepAliveProvider(store, "dbt", None)
        assert provider.is_keep_alive(TABLE, COLUMN) is False
        assert provider.get_keep_alive_tags(TABLE, COLUMN) == []
    finally:
        store.close()


def test_live_store_decision_still_holds(tmp_path: Path):
    """Counterpart: a live decision still holds through the provider."""
    store = _store_with_proposal(tmp_path)
    try:
        store.decide(
            "dbt",
            TABLE,
            COLUMN,
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold",
            expires_at="2999-01-01",
        )
        provider = providers_mod.DecisionKeepAliveProvider(store, "dbt", None)
        assert provider.is_keep_alive(TABLE, COLUMN) is True
        assert provider.get_keep_alive_tags(TABLE, COLUMN) != []
    finally:
        store.close()

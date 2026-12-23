# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The store-decision tag is built independently of the adapter.

A keep-alive decision in the store protects its column
on its own. An adapter error while fetching adapter tags must not
discard that decision tag — but when there is no decision, the adapter
error must propagate so the guard records a provider error instead of
treating the column as unprotected.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.core.keep_alive.providers import DecisionKeepAliveProvider
from dataprune.core.recommendations import DecisionAction


class _BrokenAdapter:
    def is_keep_alive(self, table: str, column: str) -> bool:
        raise RuntimeError("tag service timeout")

    def get_keep_alive_tags(self, table: str, column: str):
        raise RuntimeError("tag service timeout")


def _store_with_decision(tmp_path: Path) -> SqliteStore:
    store = SqliteStore(tmp_path / "rec.db")
    store.propose(adapter="duckdb", table="t", column="c", schema_fingerprint="fp1", run_id="run1")
    store.decide(
        "duckdb",
        "t",
        "c",
        actor="tester",
        action=DecisionAction.KEEP_ALIVE,
        reason="contract hold",
        expires_at="2999-01-01",
    )
    return store


def test_decision_tag_survives_adapter_error(tmp_path: Path):
    store = _store_with_decision(tmp_path)
    try:
        provider = DecisionKeepAliveProvider(store, "duckdb", fallback_provider=_BrokenAdapter())
        assert provider.is_keep_alive("t", "c") is True
        tags = provider.get_keep_alive_tags("t", "c")
        assert len(tags) == 1
        assert tags[0]["tag"] == "keep"
        assert tags[0]["reason"] == "contract hold"
        assert tags[0]["expires_at"] == "2999-01-01"
    finally:
        store.close()


def test_adapter_error_propagates_without_a_decision(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose(
            adapter="duckdb", table="t", column="c", schema_fingerprint="fp1", run_id="run1"
        )
        provider = DecisionKeepAliveProvider(store, "duckdb", fallback_provider=_BrokenAdapter())
        with pytest.raises(RuntimeError, match="tag service timeout"):
            provider.is_keep_alive("t", "c")
    finally:
        store.close()


def test_adapter_error_propagates_from_get_tags_without_a_decision(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose(
            adapter="duckdb", table="t", column="c", schema_fingerprint="fp1", run_id="run1"
        )
        provider = DecisionKeepAliveProvider(store, "duckdb", fallback_provider=_BrokenAdapter())
        with pytest.raises(RuntimeError, match="tag service timeout"):
            provider.get_keep_alive_tags("t", "c")
    finally:
        store.close()

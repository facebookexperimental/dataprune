# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A raising fallback still lets store decisions hold.

A decided column stays held through a decision provider whose
fallback re-raises; an undecided column surfaces the fallback
error.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.core.keep_alive.providers import DecisionKeepAliveProvider
from dataprune.core.recommendations import DecisionAction


class _RaisingFallback:
    """Local raising fallback standing in for an unopened repo's provider."""

    def __init__(self, cause: BaseException) -> None:
        self.cause = cause

    def is_keep_alive(self, table: str, column: str) -> bool:
        raise self.cause.with_traceback(None)

    def get_keep_alive_tags(self, table: str, column: str) -> list[object]:
        raise self.cause.with_traceback(None)


def test_store_decision_holds_through_unavailable_provider(tmp_path: Path) -> None:
    """A decided column stays held; an undecided column raises the open error."""
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose(
            adapter="duckdb", table="t", column="held", schema_fingerprint="fp1", run_id="run1"
        )
        store.decide(
            "duckdb",
            "t",
            "held",
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="contract hold",
            expires_at="2999-01-01",
        )
        store.propose(
            adapter="duckdb", table="t", column="open", schema_fingerprint="fp1", run_id="run1"
        )
        provider = DecisionKeepAliveProvider(
            store,
            "duckdb",
            fallback_provider=_RaisingFallback(RuntimeError("boom")),
        )
        assert provider.is_keep_alive("t", "held") is True
        tags = provider.get_keep_alive_tags("t", "held")
        assert len(tags) == 1
        assert tags[0]["reason"] == "contract hold"
        with pytest.raises(RuntimeError, match="boom"):
            provider.is_keep_alive("t", "open")
        with pytest.raises(RuntimeError, match="boom"):
            provider.get_keep_alive_tags("t", "open")
    finally:
        store.close()

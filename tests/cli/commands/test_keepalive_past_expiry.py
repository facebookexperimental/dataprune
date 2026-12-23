# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A keep-alive whose expiry is already in the past must be rejected.

Recording it would tell the owner the hold was recorded while it
protects nothing. The store API and the ``hold add`` CLI entry point
refuse it with a clear error instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.expiry import PastExpiryError
from dataprune.core.recommendations import DecisionAction, RecommendationState


def _proposal(tmp_path: Path) -> SqliteStore:
    store = SqliteStore(tmp_path / "rec.db")
    store.propose(adapter="duckdb", table="t", column="c", schema_fingerprint="fp1", run_id="run1")
    return store


def test_store_rejects_past_keep_alive_expiry(tmp_path: Path):
    store = _proposal(tmp_path)
    try:
        with pytest.raises(PastExpiryError, match="already in the past"):
            store.decide(
                "duckdb",
                "t",
                "c",
                actor="tester",
                action=DecisionAction.KEEP_ALIVE,
                reason="hold",
                expires_at="2020-01-01",
            )
        events = store.events("duckdb", "t", "c")
        assert [e.action for e in events] == [DecisionAction.PROPOSE]
        assert store.get("duckdb", "t", "c").state == RecommendationState.PROPOSED
    finally:
        store.close()


def test_store_rejects_past_keep_alive_datetime_expiry(tmp_path: Path):
    store = _proposal(tmp_path)
    try:
        with pytest.raises(PastExpiryError, match="already in the past"):
            store.decide(
                "duckdb",
                "t",
                "c",
                actor="tester",
                action=DecisionAction.KEEP_ALIVE,
                reason="hold",
                expires_at="2020-01-01T00:00:00+00:00",
            )
    finally:
        store.close()


def test_cli_keep_rejects_past_expiry_with_exit_2(tmp_path: Path):
    store = _proposal(tmp_path)
    try:
        out = StrictCliRunner().invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                "t",
                "--column",
                "c",
                "--reason",
                "hold",
                "--expires-at",
                "2020-01-01",
                "--store",
                str(tmp_path / "rec.db"),
            ],
        )
        assert out.exit_code == 2, out.output
        assert "already in the past" in out.output
        events = store.events("duckdb", "t", "c")
        assert [e.action for e in events] == [DecisionAction.PROPOSE]
    finally:
        store.close()


def test_cli_blank_reason_with_past_expiry_exits_2(tmp_path: Path):
    """Past expiry beats a blank reason: keep exits 2, not 1."""
    store = _proposal(tmp_path)
    try:
        out = StrictCliRunner().invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                "t",
                "--column",
                "c",
                "--reason",
                "  ",
                "--expires-at",
                "2020-01-01",
                "--store",
                str(tmp_path / "rec.db"),
            ],
        )
        assert out.exit_code == 2, out.output
        assert "already in the past" in out.output
        events = store.events("duckdb", "t", "c")
        assert [e.action for e in events] == [DecisionAction.PROPOSE]
    finally:
        store.close()


def test_cli_past_expiry_today_date_only_is_accepted(tmp_path: Path, frozen_clock):
    """A date-only expiry of today holds through the end of the day
    everywhere, so it is not 'already in the past'.

    The day comes from the pinned instant: read from the local clock
    instead, it could lapse between the read and the decision in the
    last timezone still on that day.
    """
    store = _proposal(tmp_path)
    try:
        today = frozen_clock.date().isoformat()
        rec = store.decide(
            "duckdb",
            "t",
            "c",
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold",
            expires_at=today,
        )
        assert rec.events[-1].expires_at == today
    finally:
        store.close()

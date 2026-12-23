# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A decision whose read-back finds no row reports recorded-but-unconfirmed.

Another process can move a recommendation row between the
decision write and its read-back. The decision landed, so
the caller hears the recorded message (exit 1), never a
traceback and never a claim that nothing was recorded.
The expiry note is the one other shape: its read-back
returns None, the value its caller already handles.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    Recommendation,
    RecommendationState,
)
from dataprune.services.errors import DecisionRecordedUnconfirmedError
from dataprune.services.recommendation_decisions import DecisionEngine
from dataprune.services.recommendation_expiry import ExpiryEngine


def _rec(*, events: tuple[DecisionEvent, ...] = ()) -> Recommendation:
    return Recommendation(
        id="rec-1",
        adapter="duckdb",
        table="t",
        column="c",
        schema_fingerprint="fp",
        generation=0,
        state=RecommendationState.PROPOSED,
        run_id="run-1",
        events=events,
    )


class _Tx:
    """One fake decision transaction over scripted reads."""

    def __init__(self, *, latest=None, event=None) -> None:
        self._latest = latest
        self._event = event
        self.appended: list = []

    def latest_recommendation(self, adapter, table, column):
        return self._latest

    def event_by_request_id(self, request_id):
        return self._event

    def append_event(self, *args):
        self.appended.append(args)
        return SimpleNamespace(id="evt-2")


class _Repo:
    """A fake DecisionRepo handing out scripted transactions in order."""

    def __init__(self, transactions: list[_Tx]) -> None:
        self._transactions = list(transactions)

    @contextmanager
    def transaction(self, *, write: bool = False):
        yield self._transactions.pop(0)


class _Listing:
    def list(self, *, adapter=None, table=None):
        return []


def _engine(repo: _Repo, decide_in_tx=None) -> DecisionEngine:
    return DecisionEngine(
        repo,
        decide_in_tx=decide_in_tx or (lambda tx, *a, **k: _rec()),
        listing=_Listing(),
    )


def test_record_decision_unconfirmed_when_read_back_finds_no_row() -> None:
    """record_decision raises recorded-but-unconfirmed, not an assertion."""
    recorded = _rec()
    repo = _Repo([_Tx(), _Tx(latest=None)])
    engine = _engine(repo, decide_in_tx=lambda tx, *a, **k: recorded)
    with pytest.raises(DecisionRecordedUnconfirmedError):
        engine.record_decision(
            "duckdb", "t", "c", actor="tester", action=DecisionAction.APPROVE, reason="go"
        )


def test_request_replay_unconfirmed_when_row_moved() -> None:
    """A replayed request whose row moved raises recorded-but-unconfirmed."""
    engine = _engine(_Repo([]))
    tx = _Tx(latest=None, event=SimpleNamespace(request_hash="h1"))
    with pytest.raises(DecisionRecordedUnconfirmedError):
        engine._check_request_replay(tx, "duckdb", "t", "c", "req-1", "h1")


def test_outcome_unconfirmed_when_read_back_finds_no_row() -> None:
    """The outcome read raises recorded-but-unconfirmed when the row is gone."""
    engine = _engine(_Repo([_Tx(latest=None)]))
    with pytest.raises(DecisionRecordedUnconfirmedError):
        engine._outcome_for_recorded(_rec(), DecisionAction.APPROVE, "duckdb", "t", "c", ())


def test_outcome_unconfirmed_when_read_back_has_no_events() -> None:
    """A read-back row with no events raises recorded-but-unconfirmed."""
    engine = _engine(_Repo([_Tx(latest=_rec(events=()))]))
    with pytest.raises(DecisionRecordedUnconfirmedError):
        engine._outcome_for_recorded(_rec(), DecisionAction.APPROVE, "duckdb", "t", "c", ())


def _expired_hold_rec() -> Recommendation:
    event = DecisionEvent(
        recommendation_id="rec-1",
        actor="tester",
        recorded_at="2020-01-01T00:00:00+00:00",
        action=DecisionAction.KEEP_ALIVE,
        new_state=RecommendationState.REJECTED,
        reason="hold",
        expires_at="2020-06-01",
    )
    return Recommendation(
        id="rec-1",
        adapter="duckdb",
        table="t",
        column="c",
        schema_fingerprint="fp",
        generation=0,
        state=RecommendationState.REJECTED,
        run_id="run-1",
        events=(event,),
    )


def test_expiry_note_read_back_returns_none() -> None:
    """The expiry note returns None when its read-back finds no row."""
    current = _expired_hold_rec()
    repo = _Repo([_Tx(latest=current), _Tx(latest=current), _Tx(latest=None)])
    engine = ExpiryEngine(repo)
    assert engine.note_keep_alive_expired("duckdb", "t", "c") is None


def _dbt_setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    "model.test.orders": {
                        "unique_id": "model.test.orders",
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "test",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"c": {"name": "c"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as c",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "config.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    return cfg, tmp_path / "store.db"


def test_reject_with_row_moved_before_read_back_reports_recorded(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Reject whose row moves before the read-back: recorded message, exit 1."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _dbt_setup(tmp_path)
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.test.orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    table = "model.test.orders"
    moved = {"done": False}
    original = DecisionEngine._outcome_for_recorded

    def move_then_read(self, recorded, act, adapter, tbl, col, warnings):
        if not moved["done"]:
            moved["done"] = True
            conn = sqlite3.connect(store)
            try:
                conn.execute(
                    "UPDATE recommendations SET table_name = ? WHERE table_name = ?",
                    ("analytics.orders", tbl),
                )
                conn.commit()
            finally:
                conn.close()
        return original(self, recorded, act, adapter, tbl, col, warnings)

    monkeypatch.setattr(DecisionEngine, "_outcome_for_recorded", move_then_read)
    result = cli_runner.invoke(
        cli,
        [
            "reject",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--table",
            table,
            "--column",
            "c",
            "--reason",
            "still used",
        ],
    )
    assert moved["done"]
    assert result.exit_code == 1, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "recorded" in result.stderr
    assert "AssertionError" not in result.stderr
    conn = sqlite3.connect(store)
    try:
        rows = conn.execute("SELECT action FROM decision_events ORDER BY seq").fetchall()
    finally:
        conn.close()
    assert ("reject",) in rows


def test_recorded_message_names_both_causes() -> None:
    """The recorded-but-unconfirmed message names a busy store or a moved row."""
    from dataprune.cli.store import RECORDED_MESSAGE

    assert "(store busy, or the row moved)" in RECORDED_MESSAGE
    assert "(store busy, or the row moved)" in str(DecisionRecordedUnconfirmedError())

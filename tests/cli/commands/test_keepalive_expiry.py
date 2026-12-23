# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Audited keep-alive expiry: decisions carry expiry end to end.

DecisionEvent stores expires_at (SQLite migration keeps old DBs readable);
expired decisions stop protecting at guard level and return to review via an
idempotent PROPOSED note. `history` shows the audit trail read-only.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.models import KeepAliveTag
from dataprune.core.recommendations import DecisionAction, RecommendationState, decision_expired


def _store_with_proposal(tmp_path: Path, column: str = "c1") -> SqliteStore:
    store = SqliteStore(tmp_path / "rec.db")
    store.propose(
        adapter="duckdb",
        table="t",
        column=column,
        schema_fingerprint="fp1",
        run_id="run1",
    )
    return store


def test_decision_expired_cases():
    assert decision_expired(None) is False
    assert decision_expired("") is False
    assert decision_expired("not-a-date") is False
    assert decision_expired("2020-01-01") is True
    assert decision_expired("2999-01-01") is False
    assert decision_expired("2020-01-01T00:00:00+00:00") is True


def test_decide_stores_and_reads_expiry(tmp_path: Path):
    store = _store_with_proposal(tmp_path)
    try:
        rec = store.decide(
            "duckdb",
            "t",
            "c1",
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold",
            expires_at="2999-01-01",
        )
        assert rec.events[-1].expires_at == "2999-01-01"
        assert store.events("duckdb", "t", "c1")[-1].expires_at == "2999-01-01"
    finally:
        store.close()


def test_decide_rejects_garbage_expiry(tmp_path: Path):
    import pytest

    store = _store_with_proposal(tmp_path)
    try:
        with pytest.raises(ValueError, match="unparsable"):
            store.decide(
                "duckdb",
                "t",
                "c1",
                actor="tester",
                action=DecisionAction.KEEP_ALIVE,
                reason="hold",
                expires_at="someday",
            )
    finally:
        store.close()


def test_note_keep_alive_expired_returns_to_review_idempotent(tmp_path: Path):
    from helpers import insert_lapsed_keep_alive_hold

    store = _store_with_proposal(tmp_path)
    try:
        # A hold recorded with a future expiry that has since lapsed:
        # decide() refuses an already-past expiry, so the lapsed hold is
        # inserted the way it would have looked after lapsing.
        insert_lapsed_keep_alive_hold(store, "duckdb", "t", "c1")
        noted = store.note_keep_alive_expired("duckdb", "t", "c1")
        assert noted is not None and noted.state == RecommendationState.PROPOSED
        assert noted.events[-1].action == DecisionAction.PROPOSE
        assert "keep-alive expired" in (noted.events[-1].reason or "")
        count = len(noted.events)
        again = store.note_keep_alive_expired("duckdb", "t", "c1")
        assert again is not None and len(again.events) == count
        assert again.state == RecommendationState.PROPOSED
    finally:
        store.close()


def test_note_keep_alive_expired_noops(tmp_path: Path):
    store = _store_with_proposal(tmp_path)
    try:
        assert store.note_keep_alive_expired("duckdb", "t", "missing") is None
        # Future expiry: protection holds, no note.
        store.decide(
            "duckdb",
            "t",
            "c1",
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold",
            expires_at="2999-01-01",
        )
        assert store.note_keep_alive_expired("duckdb", "t", "c1").state == (
            RecommendationState.REJECTED
        )
        # Non-keep-alive REJECTED: untouched.
        store2 = _store_with_proposal(tmp_path / "sub")
        try:
            store2.propose(
                adapter="duckdb",
                table="t",
                column="c2",
                schema_fingerprint="fp1",
                run_id="run1",
            )
            store2.decide(
                "duckdb",
                "t",
                "c2",
                actor="tester",
                action=DecisionAction.REJECT,
                reason="no",
            )
            assert store2.note_keep_alive_expired("duckdb", "t", "c2").state == (
                RecommendationState.REJECTED
            )
        finally:
            store2.close()
    finally:
        store.close()


def _scan_store(tmp_path: Path) -> tuple[Path, list[str]]:
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.pipeline import DataPrunePipeline

    adapter = DuckDBAdapter(table_name="t")
    store_path = tmp_path / "rec.db"
    pipeline = DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        config=DataPruneConfig(table="t"),
        recommendation_store=SqliteStore(store_path),
    )
    result = pipeline.run("t")
    store = pipeline.recommendation_store
    rec = pipeline.build_run_record(result)
    stored = store.record_run(rec)
    store.save_evidence(stored)
    proposed = store.save_proposals(stored, result.evidence_cards)
    pipeline.recommendation_store.close()
    return store_path, sorted(r.column for r in proposed)


def test_bare_keep_alive_expiry_audited_in_store(tmp_path: Path, monkeypatch):
    import dataprune.core.keep_alive.providers as providers_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "expiry_tester")
    store_path, _cols = _scan_store(tmp_path)
    c1 = _cols[0]
    runner = StrictCliRunner()
    out = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            c1,
            "--reason",
            "hold till review",
            "--expires-at",
            "2999-06-01",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, f"hold add failed: {out.output}\n{out.exception}"
    store = SqliteStore(store_path)
    try:
        events = store.events("duckdb", "t", c1)
        assert events[-1].expires_at == "2999-06-01"
        assert events[-1].actor == "expiry_tester"
        # A live decision protects: the provider reports the hold
        # from the store, with the decision's expiry and actor.
        provider = providers_mod.DecisionKeepAliveProvider(store, "duckdb", None)
        assert provider.is_keep_alive("t", c1) is True
        tags = provider.get_keep_alive_tags("t", c1)
        assert len(tags) == 1
        assert tags[0]["expires_at"].startswith("2999-06-01")
        assert tags[0]["actor"] == "expiry_tester"
    finally:
        store.close()
    assert not (tmp_path / "holds.json").exists()


def test_bare_keep_alive_rejects_garbage_expiry(tmp_path: Path):
    monkeypatch_store, _cols = _scan_store(tmp_path)
    c1 = _cols[0]
    out = StrictCliRunner().invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            c1,
            "--reason",
            "hold",
            "--expires-at",
            "someday",
            "--store",
            str(monkeypatch_store),
        ],
    )
    assert out.exit_code != 0
    assert "expires-at" in out.output.lower()


def test_hold_add_records_audited_without_warns(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "add_tester")
    store_path, _cols = _scan_store(tmp_path)
    c2 = _cols[1]
    runner = StrictCliRunner()
    audited = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            c2,
            "--reason",
            "audited hold",
            "--expires-at",
            "2999-01-01",
            "--store",
            str(store_path),
        ],
    )
    assert audited.exit_code == 0, f"hold add failed: {audited.output}\n{audited.exception}"
    store = SqliteStore(store_path)
    try:
        events = store.events("duckdb", "t", c2)
        assert events[-1].action == DecisionAction.KEEP_ALIVE
        assert events[-1].expires_at == "2999-01-01"
    finally:
        store.close()


def test_history_reads_state_and_events(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "history_tester")
    store_path, _cols = _scan_store(tmp_path)
    c1, c2 = _cols[0], _cols[1]
    runner = StrictCliRunner()
    assert (
        runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                "t",
                "--column",
                c1,
                "--reason",
                "hold",
                "--expires-at",
                "2999-06-01",
                "--store",
                str(store_path),
            ],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            cli,
            [
                "approve",
                "--table",
                "t",
                "--column",
                c2,
                "--reason",
                "ok",
                "--store",
                str(store_path),
                # c2 carries a KEEP scan verdict; --force overrides the gate.
                # This test pins history reading, not the gate itself.
                "--force",
            ],
        ).exit_code
        == 0
    )
    shown = runner.invoke(cli, ["history", "--table", "t", "--store", str(store_path)])
    assert shown.exit_code == 0, f"history failed: {shown.output}\n{shown.exception}"
    assert "state=rejected" in shown.output
    assert "state=approved" in shown.output
    assert "keep_alive" in shown.output
    assert "history_tester" in shown.output
    assert "expires_at=2999-06-01" in shown.output
    one = runner.invoke(
        cli,
        ["history", "--table", "t", "--column", c2, "--store", str(store_path)],
    )
    assert one.exit_code == 0 and "approve" in one.output and "keep_alive" not in one.output
    missing = runner.invoke(
        cli,
        ["history", "--table", "t", "--store", str(tmp_path / "nope.db")],
    )
    assert missing.exit_code != 0


def test_decision_and_tag_expiry_agree_on_aoe_rule():
    # One shared rule: a date-only expiry D holds through the end of D
    # everywhere on Earth, expiring at D+1 12:00 UTC. Both paths agree
    # around that deadline. (The full instant grid lives in
    # test_date_only_expiry_aoe.py.)
    deadline = datetime(2030, 6, 2, 12, 0, tzinfo=UTC)
    assert decision_expired("2030-06-01", now=deadline - timedelta(seconds=1)) is False
    assert decision_expired("2030-06-01", now=deadline) is True
    tag = KeepAliveTag.from_raw({"tag": "hold", "reason": "x", "expires_at": "2030-06-01"})
    assert tag.is_expired(now=deadline - timedelta(seconds=1)) is False
    assert tag.is_expired(now=deadline) is True
    # The calendar-day reading survives when only a reference date is given.
    assert tag.is_expired(reference_date=date(2030, 6, 1)) is False
    assert tag.is_expired(reference_date=date(2030, 6, 2)) is True

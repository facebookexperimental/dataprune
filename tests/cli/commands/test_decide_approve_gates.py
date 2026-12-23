# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""APPROVE gates through submit_decision: scheduled, live hold, force override."""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import open_sqlite_services
from dataprune.cli.commands.decide import submit_decision
from dataprune.core.recommendations import DecisionAction, RecommendationState


def _seeded_store(store_path: Path, verdict: str | None = None) -> None:
    store = SqliteStore(store_path)
    try:
        store.propose(
            "duckdb",
            "t",
            "c",
            schema_fingerprint="fp",
            run_id="run1",
            verdict=verdict,
        )
    finally:
        store.close()


def _seeded_store_with_hold(store_path: Path) -> None:
    _seeded_store(store_path)
    store = SqliteStore(store_path)
    try:
        store.decide("duckdb", "t", "c", actor="u", action=DecisionAction.KEEP_ALIVE, reason="hold")
    finally:
        store.close()


def test_approve_refuses_already_scheduled(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """A scan verdict of ALREADY_SCHEDULED refuses approval, even with --force implied."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    _seeded_store(store_path, verdict="already_scheduled")
    with pytest.raises(SystemExit) as exc:
        submit_decision(
            DecisionAction.APPROVE,
            None,
            "t",
            "c",
            "test",
            str(store_path),
            open_services=open_sqlite_services,
        )
    assert exc.value.code == 1
    assert "ALREADY_SCHEDULED" in capsys.readouterr().err


def test_approve_refuses_live_store_hold(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """A live store hold refuses approval without --force."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    _seeded_store_with_hold(store_path)
    with pytest.raises(SystemExit) as exc:
        submit_decision(
            DecisionAction.APPROVE,
            None,
            "t",
            "c",
            "test",
            str(store_path),
            open_services=open_sqlite_services,
        )
    assert exc.value.code == 1
    assert "live keep-alive hold" in capsys.readouterr().err


def test_approve_with_force_warns_over_live_store_hold(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """With --force, approval over a live store hold warns and records the decision."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    _seeded_store_with_hold(store_path)
    submit_decision(
        DecisionAction.APPROVE,
        None,
        "t",
        "c",
        "test",
        str(store_path),
        force=True,
        open_services=open_sqlite_services,
    )
    assert "Warning: approving" in capsys.readouterr().err
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
    finally:
        store.close()
    assert rec is not None
    assert rec.state == RecommendationState.APPROVED


def _seeded_store_two_adapters(store_path: Path) -> None:
    store = SqliteStore(store_path)
    try:
        for adapter in ("duckdb", "snowflake"):
            store.propose(
                adapter,
                "t",
                "c",
                schema_fingerprint="fp",
                run_id="run1",
            )
    finally:
        store.close()


def test_canonical_hook_bug_at_resolve_reports_cleanly(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """A canonicalization hook bug at command resolve still reports in one clean line."""
    from dataprune.services import recommendation_resolvers

    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    _seeded_store(store_path)
    calls: list[str] = []

    def _boom_canonical(adapter_name: str, table: str, options: object) -> str:
        calls.append(table)
        raise ValueError("boom-canonical-hook")

    monkeypatch.setattr(recommendation_resolvers, "canonical_table_for_adapter", _boom_canonical)
    with pytest.raises(SystemExit) as exc:
        submit_decision(
            DecisionAction.APPROVE,
            "duckdb",
            "t",
            "c",
            "test",
            str(store_path),
            open_services=open_sqlite_services,
        )
    assert exc.value.code == 1
    assert "boom-canonical-hook" in capsys.readouterr().err
    assert calls == ["t"]


def test_canonical_hook_bug_inside_decide_propagates(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """A canonicalization hook bug inside decide() is not a refusal: it propagates."""
    from dataprune.services import recommendation_resolvers

    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    _seeded_store(store_path)
    calls: list[str] = []

    def _flaky_canonical(adapter_name: str, table: str, options: object) -> str:
        calls.append(table)
        if len(calls) == 1:
            return table
        raise ValueError("boom-decide-hook")

    monkeypatch.setattr(recommendation_resolvers, "canonical_table_for_adapter", _flaky_canonical)
    with pytest.raises(ValueError, match="boom-decide-hook"):
        submit_decision(
            DecisionAction.APPROVE,
            "duckdb",
            "t",
            "c",
            "test",
            str(store_path),
            open_services=open_sqlite_services,
        )
    assert calls == ["t", "t"]

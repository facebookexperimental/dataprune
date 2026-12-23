# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan accounts for live rejections, and rejections snooze (default 30 days).

A rejected column must not reappear as prunable / needs-review on rescan
until its rejection expires; an expired rejection re-enters review with an
audit event. Keep-alive REJECTED decisions are not double-counted here —
the keep-alive guard already holds those columns.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from helpers import insert_lapsed_rejection
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    default_reject_expiry,
)

TABLE = "t"


class _FakeProvider:
    # No kind distinction, like the DuckDB adapter it stands in for.
    declared_capabilities = {"column_kind": False}

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=n) for n in ("a", "b", "c")]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=n, table=table, query_count=Known(0), created_on=Known(date(2020, 1, 1))
            )
            for n in ("a", "b", "c")
        ]


def _pipeline(store) -> DataPrunePipeline:
    provider = _FakeProvider()
    config = DataPruneConfig(table=TABLE, adapter={"type": "duckdb"})
    config.circuit_breaker.enabled = False
    return DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        config=config,
        recommendation_store=store,
    )


def _scan_and_propose(pipeline: DataPrunePipeline):
    result = pipeline.run(TABLE)
    store = pipeline.recommendation_store
    rec = pipeline.build_run_record(result)
    stored = store.record_run(rec)
    store.save_evidence(stored)
    store.save_proposals(stored, result.evidence_cards)
    return result


def _reject(store, column: str, expires_at: str | None) -> None:
    store.decide(
        "duckdb",
        TABLE,
        column,
        actor="tester",
        action=DecisionAction.REJECT,
        reason="still used",
        expires_at=expires_at,
    )


def test_live_rejection_held_out_of_rescan(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        pipeline = _pipeline(store)
        first = _scan_and_propose(pipeline)
        assert first.prunable == ["a", "b", "c"]
        _reject(store, "a", "2999-01-01")
        second = _pipeline(store).run(TABLE)
        assert second.prunable == ["b", "c"]
        assert "a" in second.kept
        stage = next(s for s in second.funnel if s.name == "human_decision_rejected")
        assert stage.columns == ["a"]
        (card,) = [c for c in second.evidence_cards if c.column.name == "a"]
        assert card.verdict == Verdict.KEEP
        check = next(c for c in card.checks if c.guard == "human_decision")
        assert not check.passed
        assert "rejected by tester: still used" in check.reason
        assert "rejection expires 2999-01-01" in check.reason
        # Non-rejected columns still pass the decision step.
        (card_b,) = [c for c in second.evidence_cards if c.column.name == "b"]
        assert next(c for c in card_b.checks if c.guard == "human_decision").passed
    finally:
        store.close()


def test_expired_and_no_expiry_rejections(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        _scan_and_propose(_pipeline(store))
        insert_lapsed_rejection(
            store, "duckdb", TABLE, "a", "2020-01-01", actor="tester", reason="still used"
        )
        _reject(store, "b", None)
        second = _pipeline(store).run(TABLE)
        assert "a" in second.prunable
        assert "b" not in second.prunable
        assert "b" in second.kept
    finally:
        store.close()


def test_keep_alive_rejected_not_double_counted(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        _scan_and_propose(_pipeline(store))
        store.decide(
            "duckdb",
            TABLE,
            "a",
            actor="tester",
            action=DecisionAction.KEEP_ALIVE,
            reason="hold",
            expires_at="2999-01-01",
        )
        second = _pipeline(store).run(TABLE)
        assert "a" in second.prunable
        assert not any(s.name == "human_decision_rejected" for s in second.funnel)
    finally:
        store.close()


def test_approved_and_proposed_stay_prunable(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        _scan_and_propose(_pipeline(store))
        store.decide(
            "duckdb",
            TABLE,
            "a",
            actor="tester",
            action=DecisionAction.APPROVE,
            reason="owner confirmed",
        )
        second = _pipeline(store).run(TABLE)
        assert second.prunable == ["a", "b", "c"]
    finally:
        store.close()


def test_rejected_review_column_moves_to_kept(tmp_path: Path):
    from dataprune.adapters.dbt_adapter import DbtAdapter

    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {"old_col": {"name": "old_col"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select old_col from upstream",
            }
        },
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    adapter = DbtAdapter(manifest_path=manifest_path, table_name="orders")
    store = SqliteStore(tmp_path / "rec.db")
    try:
        config = DataPruneConfig(table="orders", adapter={"type": "dbt"})
        config.lineage_guard.enabled = True
        config.circuit_breaker.enabled = False

        def _run() -> object:
            pipeline = DataPrunePipeline(
                usage_provider=adapter,
                schema_provider=adapter,
                lineage_provider=adapter,
                config=config,
                recommendation_store=store,
            )
            return pipeline.run("orders")

        first = _run()
        assert first.needs_review == ["old_col"]
        pipeline = DataPrunePipeline(
            usage_provider=adapter,
            schema_provider=adapter,
            lineage_provider=adapter,
            config=config,
            recommendation_store=store,
        )
        rec = pipeline.build_run_record(first)
        stored = store.record_run(rec)
        store.save_evidence(stored)
        store.save_proposals(stored, first.evidence_cards)
        store.decide(
            "dbt",
            "orders",
            "old_col",
            actor="tester",
            action=DecisionAction.REJECT,
            reason="warehouse may read it",
            expires_at="2999-01-01",
        )
        second = _run()
        assert second.needs_review == []
        assert "old_col" in second.kept
    finally:
        store.close()


def test_store_error_holds_survivors_as_keep(tmp_path: Path):
    class _BrokenStore:
        def get(self, *args, **kwargs):
            raise RuntimeError("store down")

    provider = _FakeProvider()
    config = DataPruneConfig(table=TABLE, adapter={"type": "duckdb"})
    config.circuit_breaker.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=provider,
        schema_provider=provider,
        config=config,
        recommendation_store=_BrokenStore(),
    )
    result = pipeline.run(TABLE)
    assert result.prunable == []
    assert sorted(result.kept) == ["a", "b", "c"]
    assert "could not read prior decisions" in result.warnings["human_decision"]
    for card in result.evidence_cards:
        check = next(c for c in card.checks if c.guard == "human_decision")
        assert check.reason == "prior decisions unreadable"


def test_rejected_columns_do_not_count_toward_breaker(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        pipeline = _pipeline(store)
        pipeline.config.circuit_breaker.enabled = True
        pipeline.config.circuit_breaker.max_prune_fraction = 1.0
        first = _scan_and_propose(pipeline)
        assert not first.halted
        # Reject 2 of 3: only 1 prunable survivor left, below the breaker.
        _reject(store, "a", "2999-01-01")
        _reject(store, "b", "2999-01-01")
        second = _pipeline(store)
        second.config.circuit_breaker.enabled = True
        second.config.circuit_breaker.max_prune_fraction = 0.5
        result = second.run(TABLE)
        assert not result.halted
        assert result.prunable == ["c"]
    finally:
        store.close()


def test_note_reject_expired_returns_to_review(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        _scan_and_propose(_pipeline(store))
        insert_lapsed_rejection(
            store, "duckdb", TABLE, "a", "2020-01-01", actor="tester", reason="still used"
        )
        noted = store.note_reject_expired("duckdb", TABLE, "a")
        assert noted is not None and noted.state == RecommendationState.PROPOSED
        assert "reject expired" in (noted.events[-1].reason or "")
        again = store.note_reject_expired("duckdb", TABLE, "a")
        assert len(again.events) == len(noted.events)
        # Live rejection is untouched.
        _reject(store, "b", "2999-01-01")
        assert store.note_reject_expired("duckdb", TABLE, "b").state == (
            RecommendationState.REJECTED
        )
        assert store.note_reject_expired("duckdb", TABLE, "missing") is None
    finally:
        store.close()


def test_default_reject_expiry_is_30_days(frozen_clock):
    # One pinned read: product and expectation share frozen_clock's
    # instant, so the check cannot split across midnight.
    assert default_reject_expiry() == (frozen_clock.date() + timedelta(days=30)).isoformat()


# ---------------------------------------------------------------------------
# CLI: reject expiry + rescan
# ---------------------------------------------------------------------------

_LIFECYCLE_CONFIG = """\
adapter: {type: duckdb}
table: e2e_lifecycle_table
keep_alive_guard:
  enabled: true
cleanup_list_guard:
  enabled: true
  columns: []
usage_guard:
  max_queries: 2
  window_days: 30
recency_guard:
  min_age_days: 90
lineage_guard:
  enabled: true
critical_guard:
  protected_columns: []
  protected_patterns: []
pii_guard:
  enabled: true
circuit_breaker:
  enabled: true
  max_prune_fraction: 1.0
"""


def test_cli_reject_snooze_and_expiry(tmp_path: Path, monkeypatch, frozen_clock):
    # One pinned instant: the CLI's default expiry and the expectation
    # below read the same day, even when midnight falls between them.
    # The lapsed rejection is dated 2020, so it stays lapsed.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "cli_tester")
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(_LIFECYCLE_CONFIG)
    track = tmp_path / "runs1.jsonl"
    store_path = tmp_path / "rec.db"
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(cfg),
            "--store",
            str(store_path),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    exported = runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    prunable = json.loads(track.read_text().splitlines()[0])["prunable"]
    snoozed, expired, permanent = prunable[:3]

    out = runner.invoke(
        cli,
        [
            "reject",
            "-t",
            "e2e_lifecycle_table",
            "-c",
            snoozed,
            "-r",
            "recheck later",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.output
    assert f"expires_at={default_reject_expiry()}" in out.output

    # The CLI refuses an already-past expiry, so the expired rejection is
    # inserted as recorded-then-lapsed.
    with SqliteStore(store_path) as db:
        insert_lapsed_rejection(
            db,
            "duckdb",
            "e2e_lifecycle_table",
            expired,
            "2020-01-01",
            actor="cli_tester",
            reason="already stale",
        )

    out = runner.invoke(
        cli,
        [
            "reject",
            "-t",
            "e2e_lifecycle_table",
            "-c",
            permanent,
            "-r",
            "never",
            "--no-expiry",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 0, out.output
    assert "expires_at=" not in out.output

    track2 = tmp_path / "runs2.jsonl"
    rescanned = runner.invoke(
        cli,
        [
            "scan",
            "--no-notify",
            "--config",
            str(cfg),
            "--store",
            str(store_path),
        ],
    )
    assert rescanned.exit_code == 0, rescanned.output
    exported2 = runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store_path),
            "--output",
            str(track2),
        ],
    )
    assert exported2.exit_code == 0, exported2.output
    prunable2 = json.loads(track2.read_text().splitlines()[0])["prunable"]
    assert snoozed not in prunable2
    assert permanent not in prunable2
    assert expired in prunable2
    assert "Rejection expired for 1 column(s): back to review" in rescanned.output

    history = runner.invoke(
        cli,
        ["history", "-t", "e2e_lifecycle_table", "-c", expired, "--store", str(store_path)],
    )
    assert "reject expired" in " ".join(history.output.split())


def _hold(store, column: str) -> None:
    store.decide(
        "duckdb", TABLE, column, actor="holder", action=DecisionAction.KEEP_ALIVE, reason="hold"
    )


def _lift(store, column: str) -> None:
    store.decide(
        "duckdb",
        TABLE,
        column,
        actor="holder",
        action=DecisionAction.LIFT,
        reason="hold over",
    )


def test_reject_survives_lift_in_rescan(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        first = _scan_and_propose(_pipeline(store))
        assert first.prunable == ["a", "b", "c"]
        _hold(store, "a")
        _reject(store, "a", "2999-01-01")
        _lift(store, "a")
        rec = store.get("duckdb", TABLE, "a")
        assert rec is not None and rec.state == RecommendationState.REJECTED
        second = _pipeline(store).run(TABLE)
        assert second.prunable == ["b", "c"]
        assert "a" in second.kept
        stage = next(s for s in second.funnel if s.name == "human_decision_rejected")
        assert stage.columns == ["a"]
        (card,) = [c for c in second.evidence_cards if c.column.name == "a"]
        assert card.verdict == Verdict.KEEP
    finally:
        store.close()


def test_no_expiry_reject_survives_lift_in_rescan(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        _scan_and_propose(_pipeline(store))
        _hold(store, "a")
        _reject(store, "a", None)
        _lift(store, "a")
        second = _pipeline(store).run(TABLE)
        assert "a" not in second.prunable
        assert "a" in second.kept
    finally:
        store.close()


def test_second_lift_keeps_live_reject(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        _scan_and_propose(_pipeline(store))
        _hold(store, "a")
        _reject(store, "a", "2999-01-01")
        _lift(store, "a")
        _lift(store, "a")
        rec = store.get("duckdb", TABLE, "a")
        assert rec is not None and rec.state == RecommendationState.REJECTED
        second = _pipeline(store).run(TABLE)
        assert "a" not in second.prunable
    finally:
        store.close()


def test_emit_after_lift_drops_nothing(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        _scan_and_propose(_pipeline(store))
        _hold(store, "a")
        _reject(store, "a", "2999-01-01")
        _lift(store, "a")
        second = _pipeline(store).run(TABLE)
        assert "a" not in second.prunable
        # Guards metadata is synthetic, but prunable comes from the real rescan.
        # The pipeline already stored the second run; emit reads it.
        runner = StrictCliRunner()
        emitted = runner.invoke(
            cli,
            [
                "emit",
                "--format",
                "ddl",
                "--store",
                str(tmp_path / "rec.db"),
            ],
        )
        assert emitted.exit_code != 0, emitted.output
        assert 'DROP COLUMN "a"' not in emitted.output
    finally:
        store.close()

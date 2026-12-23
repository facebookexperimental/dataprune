# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scans record evidence: run payload + fingerprint + stored evidence."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from store_harness import SqliteStore

import dataprune.core.runs as runs_module
from dataprune import __version__ as _PACKAGE_VERSION
from dataprune.cli.app import cli
from dataprune.core.evidence import build_evidence_cards
from dataprune.core.guards.base import GuardResult
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    KeptOnRequestColumn,
    PipelineResult,
    Verdict,
)
from dataprune.core.runs import RunRecord, compute_evidence_fingerprint, evidence_config_values

BASE_CONFIG: dict = {
    "usage_guard": {"max_queries": 2, "window_days": 30},
    "recency_guard": {"min_age_days": 90},
    "lineage_guard": {"enabled": False},
    "circuit_breaker": {"max_prune_fraction": 0.2, "enabled": True},
    "pii_guard": {"enabled": True, "patterns": ["email"], "exclude_patterns": []},
    "critical_guard": {"protected_columns": [], "protected_patterns": []},
    "keep_alive_guard": {"enabled": True},
    "cleanup_list_guard": {"enabled": False, "columns": []},
    "column_kind_guard": {"enabled": True},
}


def _fingerprint(**overrides: object) -> str:
    config = dict(BASE_CONFIG)
    config.update(overrides)
    return compute_evidence_fingerprint(
        adapter="duckdb",
        table="wide_table",
        adapter_options={},
        config_values=config,
    )


def _card(name: str = "col_a") -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name,
            table="test_table",
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
            proven_age_ge_days=90,
            proven_checkpoint_as_of="2026-01-01",
            column_kind="native",
        ),
        verdict=Verdict.PRUNE,
        checks=[
            GuardCheckDetail(
                guard="usage",
                passed=True,
                reason="0 queries in the last 30 days",
                metadata={"evaluated": True},
            ),
            GuardCheckDetail(
                guard="lineage",
                passed=True,
                reason="no downstream consumers",
                metadata={"evaluated": True},
            ),
        ],
        downstream_consumers=["downstream_table"],
        owner_team="team-alpha",
        usage_as_of="2026-01-01",
        checkpoint_max_as_of="2026-01-01",
    )


def _result() -> PipelineResult:
    return PipelineResult(
        table="test_table",
        total_columns=3,
        funnel=[
            FunnelStage(name="discovered", count=3, columns=["col_a", "col_b", "col_c"]),
            FunnelStage(name="usage_passed", count=1, columns=["col_a"]),
        ],
        evidence_cards=[_card()],
        prunable=["col_a"],
        kept=["col_b"],
        needs_review=["col_c"],
        kept_on_request=[
            KeptOnRequestColumn(name="col_b", source="keep-alive", expires_at="2999-01-01")
        ],
        usage_as_of="2026-01-01",
        checkpoint_max_as_of="2026-01-01",
    )


def test_record_does_not_alias_result_cards():
    result = _result()
    rec = RunRecord.from_result(result, run_id="r1", adapter="duckdb")
    result.evidence_cards[0].checks[0].reason = "mutated"
    result.evidence_cards[0].column.query_count = 999
    assert rec.evidence_cards[0].checks[0].reason != "mutated"
    assert rec.evidence_cards[0].column.query_count == 0


def test_fingerprint_stable_for_same_inputs():
    assert _fingerprint() == _fingerprint()


def test_fingerprint_changes_with_version(monkeypatch):
    base = _fingerprint()
    monkeypatch.setattr(runs_module, "_DATAPRUNE_VERSION", "9.9-test")
    assert _fingerprint() != base
    assert _fingerprint() == _fingerprint()


@pytest.mark.parametrize(
    "override",
    [
        {"usage_guard": {"max_queries": 3, "window_days": 30}},
        {"usage_guard": {"max_queries": 2, "window_days": 60}},
        {"recency_guard": {"min_age_days": 30}},
        {"lineage_guard": {"enabled": True}},
        {"circuit_breaker": {"max_prune_fraction": 0.5, "enabled": True}},
        {"circuit_breaker": {"max_prune_fraction": 0.2, "enabled": False}},
        {"pii_guard": {"enabled": False, "patterns": ["email"], "exclude_patterns": []}},
        {"critical_guard": {"protected_columns": ["user_id"], "protected_patterns": []}},
        {"keep_alive_guard": {"enabled": False}},
        {"cleanup_list_guard": {"enabled": True, "columns": []}},
        {"column_kind_guard": {"enabled": False}},
    ],
)
def test_fingerprint_changes_for_each_verdict_input(override):
    assert _fingerprint() != _fingerprint(**override)


def test_fingerprint_changes_for_adapter_table_and_options():
    base = _fingerprint()
    assert base != compute_evidence_fingerprint(
        adapter="other", table="wide_table", adapter_options={}, config_values=BASE_CONFIG
    )
    assert base != compute_evidence_fingerprint(
        adapter="duckdb", table="other_table", adapter_options={}, config_values=BASE_CONFIG
    )
    assert base != compute_evidence_fingerprint(
        adapter="duckdb",
        table="wide_table",
        adapter_options={"manifest": "other.json"},
        config_values=BASE_CONFIG,
    )


def test_fingerprint_ignores_non_verdict_sections():
    full = {
        "version": 1,
        "adapter": {"type": "duckdb"},
        "tables": [],
        "table": None,
        "notification": {"type": "stdout"},
        **BASE_CONFIG,
    }
    changed = dict(full)
    changed["notification"] = {"type": "slack"}
    changed["version"] = 2
    assert evidence_config_values(full) == evidence_config_values(changed)
    assert compute_evidence_fingerprint(
        adapter="duckdb",
        table="wide_table",
        adapter_options={},
        config_values=evidence_config_values(full),
    ) == compute_evidence_fingerprint(
        adapter="duckdb",
        table="wide_table",
        adapter_options={},
        config_values=evidence_config_values(changed),
    )


def test_fingerprint_ignores_store_block():
    """Changing only the store path keeps evidence reuse: store: is excluded."""
    base = {
        **BASE_CONFIG,
        "store": {"path": "dataprune.db"},
    }
    changed = dict(base)
    changed["store"] = {"path": "elsewhere.db"}
    assert evidence_config_values(base) == evidence_config_values(changed)
    assert compute_evidence_fingerprint(
        adapter="duckdb",
        table="wide_table",
        adapter_options={},
        config_values=evidence_config_values(base),
    ) == compute_evidence_fingerprint(
        adapter="duckdb",
        table="wide_table",
        adapter_options={},
        config_values=evidence_config_values(changed),
    )


def _wide_result() -> PipelineResult:
    today = date.today()
    cols = [
        ColumnMetadata(
            name=f"col_{i:05d}",
            table="wide_table",
            query_count=0 if i % 3 else 5,
            created_date=(today - timedelta(days=200 + i % 300)).isoformat(),
            data_type="VARCHAR",
            column_kind="native",
        )
        for i in range(4000)
    ]
    guard_results = {}
    for guard in (
        "usage",
        "recency",
        "lineage",
        "critical",
        "pii",
        "keep_alive",
        "cleanup_list",
        "column_kind",
        "circuit_breaker",
    ):
        guard_results[guard] = GuardResult(
            passed=cols,
            failed=[],
            reasons={c.name: f"{guard} passed: within thresholds for {c.name}" for c in cols},
            metadata={"enabled": True, "evaluated": True},
        )
    cards = build_evidence_cards(
        prunable=cols[:1000],
        kept=cols[1000:],
        guard_results=guard_results,
        downstream_map={
            c.name: ["consumer_table"] if i % 7 == 0 else [] for i, c in enumerate(cols)
        },
        owner_team_map={c.name: "team-alpha" for c in cols},
    )
    return PipelineResult(
        table="wide_table",
        total_columns=4000,
        funnel=[
            FunnelStage(name="discovered", count=4000, columns=[c.name for c in cols]),
        ],
        evidence_cards=cards,
        prunable=[c.name for c in cols[:1000]],
        kept=[c.name for c in cols[1000:]],
    )


def test_run_payload_size_for_4000_column_table(tmp_path: Path):
    """The run payload stays small (no cards); the stored evidence holds them."""
    with SqliteStore(tmp_path / "rec.db") as store:
        rec = RunRecord.from_result(_wide_result(), run_id="r1", adapter="duckdb")
        stored = store.record_run(rec)
        payload = json.dumps(rec.to_dict(), sort_keys=True, default=str)
        assert len(payload) < 1_000_000
        assert "evidence_cards" not in payload
        store.save_evidence(stored)
        latest = store.latest_run("duckdb", "wide_table")
        assert latest is not None
        evidence = store.evidence_for_run(latest)
        assert evidence is not None
        assert len(evidence.payload.evidence_cards) == 4000
        assert all(len(stage.columns) <= 20 for stage in evidence.payload.funnel_stages)


def test_scan_writes_store_run_with_fingerprint(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        """\
adapter: {type: duckdb}
table: synthetic_wide_table
circuit_breaker:
  enabled: true
  max_prune_fraction: 0.5
""",
    )
    store_path = tmp_path / "rec.db"
    out = cli_runner.invoke(cli, ["scan", "--no-notify", "--store", str(store_path)])
    assert out.exit_code == 0, out.output
    with SqliteStore(store_path) as store:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        record = stored.record
        assert record.evidence_fingerprint
        assert record.dataprune_version == _PACKAGE_VERSION
        assert record.synthetic_data is True
        assert record.total_columns == 500
        evidence = store.evidence_for_run(stored)
        assert evidence is not None
        assert evidence.payload.evidence_cards
        assert evidence.payload.evidence_cards[0].column.name
        assert evidence.payload.kept

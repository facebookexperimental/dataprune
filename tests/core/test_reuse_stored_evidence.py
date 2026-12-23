# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""reuse_stored_evidence with a real store: freshness by max_age and recorded date."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from store_harness import SqliteStore

import dataprune
from dataprune.cli.app import open_sqlite_services
from dataprune.cli.commands.evidence import reuse_stored_evidence
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    Verdict,
)
from dataprune.core.pipeline import PipelineResult
from dataprune.core.runs import RunRecord, compute_evidence_fingerprint, evidence_config_values


def _fake_fingerprint() -> str:
    cfg = DataPruneConfig(adapter={"type": "fakeadapter"}, table="t1")
    return compute_evidence_fingerprint(
        adapter="fakeadapter",
        table="t1",
        adapter_options={},
        config_values=evidence_config_values(cfg.to_dict()),
    )


def _card() -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name="col_a",
            table="t1",
            query_count=0,
            created_date="2020-01-01",
            data_type="VARCHAR",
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
        ],
        downstream_consumers=[],
        owner_team="team-alpha",
    )


def _write_record(tmp_path: Path, recorded_at: str) -> Path:
    result = PipelineResult(
        table="t1",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["col_a"])],
        evidence_cards=[_card()],
        prunable=["col_a"],
        kept=[],
        needs_review=[],
    )
    rec = RunRecord.from_result(
        result,
        run_id="run-reuse-1",
        adapter="fakeadapter",
        evidence_fingerprint=_fake_fingerprint(),
        recorded_at=recorded_at,
    )
    store_path = tmp_path / "store.db"
    store = SqliteStore(store_path)
    try:
        stored = store.record_run(rec)
        store.save_evidence(stored)
    finally:
        store.close()
    (tmp_path / "dataprune.yml").write_text("adapter: {type: fakeadapter}\ntable: t1\n")
    return store_path


def _reuse(tmp_path: Path, store_path: Path, max_age: str) -> None:
    reuse_stored_evidence(
        table="t1",
        adapter="fakeadapter",
        config_path=None,
        adapter_options=(),
        column=None,
        max_prune_fraction=None,
        store_path=str(store_path),
        max_age=max_age,
        open_services=open_sqlite_services,
    )


def test_reuse_within_max_age_renders(tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture):
    """A fresh stored record reuses: exit 0 and the stored card."""
    monkeypatch.chdir(tmp_path)
    now = datetime.now(UTC).isoformat()
    store_path = _write_record(tmp_path, now)
    with pytest.raises(SystemExit) as exc:
        _reuse(tmp_path, store_path, "24h")
    assert exc.value.code == 0
    assert "Reused evidence" in capsys.readouterr().out


def test_reuse_known_stale_date_falls_through(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """A record from a known stale date does not reuse: falls through, no render."""
    monkeypatch.chdir(tmp_path)
    store_path = _write_record(tmp_path, "2020-01-01T00:00:00+00:00")
    assert _reuse(tmp_path, store_path, "24h") is None
    assert "Reused evidence" not in capsys.readouterr().out


def test_reuse_shorter_max_age_falls_through(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """A record older than the shorter max_age does not reuse."""
    monkeypatch.chdir(tmp_path)
    two_hours_ago = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    store_path = _write_record(tmp_path, two_hours_ago)
    assert _reuse(tmp_path, store_path, "1h") is None
    assert "Reused evidence" not in capsys.readouterr().out


def test_fingerprint_differs_across_build_ids(monkeypatch) -> None:
    """The fingerprint covers the code build, so two builds never share one."""
    monkeypatch.setattr(dataprune, "build_id", lambda *a, **k: "build-a", raising=False)
    first = _fake_fingerprint()
    monkeypatch.setattr(dataprune, "build_id", lambda *a, **k: "build-b", raising=False)
    second = _fake_fingerprint()
    assert first != second

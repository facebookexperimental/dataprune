# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence payload payload: versioned, strictly parsed, size-bounded.

The payload is the latest evidence cards for one (adapter, table),
stored as one gzip payload in the single store. These tests pin the
payload contract (round trip, version, malformed input, size); the
store's read/write paths pin the binding.
"""

from __future__ import annotations

import gzip
import json
from datetime import date, timedelta

import pytest

from dataprune.core.evidence import build_evidence_cards
from dataprune.core.guards.base import GuardResult
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    PipelineResult,
    Verdict,
)
from dataprune.core.runs import EVIDENCE_VERSION, EvidencePayload, RunRecord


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


def _payload() -> EvidencePayload:
    return EvidencePayload(
        run_id="r1",
        table="test_table",
        adapter="duckdb",
        evidence_cards=[_card()],
        funnel_stages=[
            FunnelStage(name="discovered", count=3, columns=["col_a", "col_b", "col_c"])
        ],
        kept=["col_b"],
    )


def _encode(payload: EvidencePayload) -> bytes:
    return gzip.compress(
        json.dumps(payload.to_dict(), sort_keys=True, default=str).encode("utf-8"),
        compresslevel=6,
        mtime=0,
    )


def test_payload_roundtrip():
    # The payload does not carry per-card usage_as_of/checkpoint_max_as_of;
    # the store restores them from the bound run (see evidence_for_run).
    rebuilt = EvidencePayload.from_dict(_payload().to_dict())
    assert rebuilt.evidence_cards[0].usage_as_of is None
    assert rebuilt.evidence_cards[0].checkpoint_max_as_of is None
    original = _payload()
    for card in original.evidence_cards:
        card.usage_as_of = None
        card.checkpoint_max_as_of = None
    assert rebuilt == original
    assert rebuilt.evidence_cards[0].column.table == "test_table"
    assert rebuilt.funnel_stages[0].columns == ["col_a", "col_b", "col_c"]
    assert rebuilt.kept == ["col_b"]
    # The person-shaped column owner is never persisted.
    assert '"owner":' not in json.dumps(_payload().to_dict())


def test_evidence_version_mismatch():
    from dataprune.core.runs import EvidenceUndecodableError

    blob_dict = _payload().to_dict()
    blob_dict["evidence_version"] = 99
    with pytest.raises((TypeError, EvidenceUndecodableError)):
        EvidencePayload.from_dict(blob_dict)


def test_newer_evidence_version_is_undecodable_cache_miss():
    """A newer payload raises the undecodable subclass, never a plain error."""
    from dataprune.core.runs import EvidenceTooNewError, EvidenceUndecodableError

    assert issubclass(EvidenceTooNewError, EvidenceUndecodableError)
    blob_dict = _payload().to_dict()
    blob_dict["evidence_version"] = EVIDENCE_VERSION + 1
    with pytest.raises(EvidenceTooNewError):
        EvidencePayload.from_dict(blob_dict)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update({"evidence_version": 99}),
        lambda d: d.update({"run_id": 1}),
        lambda d: d.update({"evidence_cards": {}}),
        lambda d: d["evidence_cards"].append({"verdict": "archive"}),
        lambda d: d["evidence_cards"].append({"column": {"name": 1}}),
        lambda d: d["evidence_cards"].append({"column": {"name": "x"}}),
        lambda d: d["evidence_cards"].append(
            {"column": {"name": "x", "created_date": "2020-01-01", "query_count": True}}
        ),
        lambda d: d["evidence_cards"].append(
            {
                "column": {"name": "x", "created_date": "2020-01-01", "query_count": 0},
                "verdict": "prune",
                "checks": [{"guard": "usage", "passed": "yes", "reason": ""}],
            }
        ),
        lambda d: d["evidence_cards"].append(
            {
                "column": {"name": "x", "created_date": "2020-01-01", "query_count": 0},
                "verdict": "prune",
                "checks": [{"guard": 1, "passed": True, "reason": ""}],
            }
        ),
        lambda d: d["evidence_cards"].append(
            {
                "column": {"name": "x", "created_date": "2020-01-01", "query_count": 0},
                "verdict": "prune",
                "checks": [{"guard": "usage", "passed": True, "reason": 1}],
            }
        ),
        lambda d: d["evidence_cards"].append(
            {
                "column": {"name": "x", "created_date": "2020-01-01", "query_count": 0},
                "verdict": "prune",
                "checks": [{"guard": "usage", "passed": True, "reason": "", "metadata": []}],
            }
        ),
        lambda d: d.update({"funnel_stages": {}}),
        lambda d: d["funnel_stages"].append({"name": 1, "count": 1, "columns": []}),
        lambda d: d["funnel_stages"].append({"name": "s", "count": True, "columns": []}),
        lambda d: d.update({"kept": "nope"}),
    ],
)
def test_payload_parser_rejects_malformed_input(mutate):
    from dataprune.core.runs import EvidenceUndecodableError

    blob = _payload().to_dict()
    mutate(blob)
    with pytest.raises((TypeError, ValueError, EvidenceUndecodableError)):
        EvidencePayload.from_dict(blob)


def test_payload_size_for_4000_column_table():
    """The gzipped payload payload for a 4000-column table is bounded."""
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
    result = PipelineResult(
        table="wide_table",
        total_columns=4000,
        funnel=[FunnelStage(name="discovered", count=4000, columns=[c.name for c in cols])],
        evidence_cards=cards,
        prunable=[c.name for c in cols[:1000]],
        kept=[c.name for c in cols[1000:]],
    )
    payload = EvidencePayload(
        run_id="r1",
        table="wide_table",
        adapter="duckdb",
        evidence_cards=result.evidence_cards,
        funnel_stages=[
            FunnelStage(name="discovered", count=4000, columns=[c.name for c in cols[:20]])
        ],
        kept=result.kept,
    )
    assert len(_encode(payload)) < 1_000_000
    assert all(len(stage.columns) <= 20 for stage in payload.funnel_stages)
    rebuilt = EvidencePayload.from_dict(
        json.loads(gzip.decompress(_encode(payload)).decode("utf-8"))
    )
    assert len(rebuilt.evidence_cards) == 4000


def test_stored_as_of_names() -> None:
    """Stored record and evidence keys use as-of names, with no old-key read."""
    record = RunRecord(
        run_id="r1",
        recorded_at="2098-01-01T00:00:00+00:00",
        table="test_table",
        adapter="duckdb",
    )
    record.usage_as_of = "2098-01-02"
    record.checkpoint_max_as_of = "2098-01-03"
    data = record.to_dict()
    assert data.get("usage_as_of") == "2098-01-02"
    assert data.get("checkpoint_max_as_of") == "2098-01-03"
    assert "usage_ds" not in data
    assert "checkpoint_max_ds" not in data
    rebuilt = RunRecord.from_dict(data)
    assert rebuilt.usage_as_of == "2098-01-02"
    assert rebuilt.checkpoint_max_as_of == "2098-01-03"

    column = _payload().to_dict()["evidence_cards"][0]["column"]
    assert column.get("proven_checkpoint_as_of") == "2026-01-01"
    assert "proven_checkpoint_ds" not in column

    old = record.to_dict()
    old["usage_ds"] = "2098-01-02"
    with pytest.raises(ValueError, match="unknown key"):
        RunRecord.from_dict(old)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run log/query contract: the primitives the run service adds.

Runs against the SQLite backend and the in-memory fakes, so the two
cannot drift: the same suite pins the run semantics of both.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes_storage import FakeRunRepo
from helpers import make_run_record
from store_harness import SqliteStore

from dataprune.core.models import ColumnMetadata, EvidenceCard, Verdict
from dataprune.core.runs import (
    RUN_STEP_FAILED,
    RUN_STEP_PENDING,
    RUN_STEP_SAVED,
    RUN_STEP_SKIPPED,
    RUN_STEP_SUPERSEDED,
    EvidencePayload,
    StoredRun,
    StoredRunError,
)


@pytest.fixture(params=["sqlite", "memory"])
def repo(request, tmp_path: Path):
    """A RunLog and RunQuery: the SQLite backend, or the in-memory fake."""
    if request.param == "sqlite":
        store = SqliteStore(tmp_path / "rec.db")
        yield store._repo
        store.close()
    else:
        yield FakeRunRepo()


def _payload(run_id: str = "run1", table: str = "t", adapter: str = "duckdb") -> EvidencePayload:
    return EvidencePayload(
        run_id=run_id,
        table=table,
        adapter=adapter,
        evidence_cards=[],
        funnel_stages=[],
        kept=[],
    )


def _append(repo, run_id: str = "run1", **overrides) -> StoredRun:
    return repo.append_run(make_run_record(run_id=run_id, **overrides))


def test_append_run_is_append_only(repo):
    first = _append(repo)
    second = _append(repo)
    assert first.seq != second.seq
    assert first.attempt == 1
    assert second.attempt == 2
    assert (first.evidence_status, first.proposals_status) == (
        RUN_STEP_PENDING,
        RUN_STEP_PENDING,
    )
    assert [r.attempt for r in repo.runs_for_id("run1")] == [2, 1]


def test_append_run_crash_writes_skipped_steps(repo):
    rec = make_run_record(run_id="run1")
    rec.error = "boom"
    stored = repo.append_run(rec)
    assert (stored.evidence_status, stored.proposals_status) == (
        RUN_STEP_SKIPPED,
        RUN_STEP_SKIPPED,
    )
    assert repo.latest_run("duckdb", "t") is not None
    assert repo.latest_run("duckdb", "t").evidence_status == RUN_STEP_SKIPPED


def test_append_evidence_newest_wins(repo):
    first = _append(repo, run_id="run1")
    second = _append(repo, run_id="run2")
    assert repo.append_evidence(first, _payload(run_id="run1")) == RUN_STEP_SAVED
    assert repo.append_evidence(first, _payload(run_id="run1")) == RUN_STEP_SAVED
    assert repo.append_evidence(second, _payload(run_id="run2")) == RUN_STEP_SAVED
    assert repo.evidence_for_run(first) is None
    assert repo.evidence_for_run(second) is not None
    assert repo.evidence_for_run(second).payload.run_id == "run2"
    assert repo.append_evidence(first, _payload(run_id="run1")) == RUN_STEP_SUPERSEDED
    assert repo.evidence_for_run(second).payload.run_id == "run2"


def test_append_evidence_none_payload_skips(repo):
    stored = _append(repo)
    assert repo.append_evidence(stored, None) == RUN_STEP_SKIPPED
    assert repo.latest_run("duckdb", "t").evidence_status == RUN_STEP_SKIPPED
    assert repo.evidence_for_run(stored) is None


def test_append_evidence_requires_a_stored_run(repo):
    stored = _append(repo)
    missing = StoredRun(
        seq=stored.seq + 100,
        record=stored.record,
        attempt=99,
        evidence_status=RUN_STEP_PENDING,
        proposals_status=RUN_STEP_PENDING,
    )
    with pytest.raises(StoredRunError, match="no stored run with seq"):
        repo.append_evidence(missing, _payload())


def test_step_append_newest_wins_and_failed_only_without_a_row(repo):
    stored = _append(repo)
    repo.append_step_standalone(stored, "evidence", RUN_STEP_SAVED)
    repo.append_step_standalone(stored, "evidence", RUN_STEP_SAVED)
    assert repo.latest_run("duckdb", "t").evidence_status == RUN_STEP_SAVED
    repo.append_step_standalone(stored, "recommendations", RUN_STEP_FAILED)
    repo.append_step_standalone(stored, "recommendations", RUN_STEP_FAILED)
    assert repo.latest_run("duckdb", "t").proposals_status == RUN_STEP_FAILED
    repo.append_step_standalone(stored, "evidence", RUN_STEP_FAILED)
    assert repo.latest_run("duckdb", "t").evidence_status == RUN_STEP_SAVED


def test_append_step_outside_transaction_raises(repo):
    """The joined entry point refuses to run outside a transaction."""
    stored = _append(repo)
    with pytest.raises(RuntimeError, match="joins the caller's transaction"):
        repo.append_step(stored, "evidence", RUN_STEP_SAVED)
    assert repo.latest_run("duckdb", "t").evidence_status == RUN_STEP_PENDING


def test_run_reads(repo):
    _append(repo, run_id="run1", table="b")
    _append(repo, run_id="run1", table="a")
    _append(repo, run_id="run2", table="a")
    with pytest.raises(StoredRunError, match="spans several tables"):
        repo.run_by_id("run1")
    assert repo.run_by_id("run1", table="a") is not None
    assert repo.run_by_id("missing") is None
    assert len(repo.runs_for_id("run1")) == 2
    assert len(repo.list_runs()) == 3
    assert len(repo.list_runs(table="a")) == 2
    assert len(repo.list_runs(limit=1)) == 1
    with pytest.raises(ValueError, match="limit must be >= 0"):
        repo.list_runs(limit=-1)
    assert repo.run_tables() == ["a", "b"]
    assert repo.latest_run("duckdb", "a") is not None
    assert repo.latest_run("duckdb", "missing") is None


def test_evidence_for_run_binding(repo):
    stored = _append(repo)
    repo.append_evidence(stored, _payload())
    assert repo.evidence_for_run(stored) is not None
    other = _append(repo, run_id="run2")
    assert repo.evidence_for_run(other) is None


def test_run_by_seq(repo):
    """run_by_seq reads the exact attempt by seq; a missing seq is None."""
    first = _append(repo)
    second = _append(repo)
    assert repo.run_by_seq(first.seq) is not None
    assert repo.run_by_seq(first.seq).seq == first.seq
    assert repo.run_by_seq(first.seq).attempt == 1
    assert repo.run_by_seq(second.seq).attempt == 2
    assert repo.run_by_seq(9999) is None


def test_run_by_id_and_list_runs_normalize_adapter(repo):
    _append(repo, run_id="run1", table="a")
    assert repo.run_by_id("run1", adapter=" DuckDB ", table="a") is not None
    assert repo.run_by_id("run1", adapter="DUCKDB", table="a") is not None
    assert len(repo.list_runs(adapter=" DuckDB ")) == 1
    assert repo.latest_run(" DuckDB ", "a") is not None


def test_evidence_for_run_restores_usage_partitions(repo):
    stored = repo.append_run(
        make_run_record(
            run_id="run1",
            usage_as_of="2026-01-05",
            checkpoint_max_as_of="2026-01-06",
        )
    )
    payload = _payload()
    payload.evidence_cards = [
        EvidenceCard(
            column=ColumnMetadata(
                name="c",
                table="t",
                query_count=0,
                created_date="2020-01-01",
                data_type="INT",
            ),
            verdict=Verdict.PRUNE,
            checks=[],
            usage_as_of="1999-01-01",
            checkpoint_max_as_of="1999-01-02",
        )
    ]
    repo.append_evidence(stored, payload)
    found = repo.evidence_for_run(stored)
    assert found is not None
    assert len(found.payload.evidence_cards) == 1
    card = found.payload.evidence_cards[0]
    assert card.usage_as_of == "2026-01-05"
    assert card.checkpoint_max_as_of == "2026-01-06"

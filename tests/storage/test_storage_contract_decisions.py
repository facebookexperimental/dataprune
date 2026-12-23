# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision transaction contract: the primitives the decision unit of work adds.

Runs against the SQLite backend and the in-memory fakes, so the two
cannot drift: the same suite pins the transaction semantics of both.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes_storage import FakeDecisionRepo
from store_harness import SqliteStore

from dataprune.core.recommendations import (
    DecisionAction,
    DecisionOrigin,
    RecommendationState,
    recommendation_id_for,
)
from dataprune.storage.contracts import (
    DecisionRepo,
    NewDecisionEvent,
    NewRecommendation,
    RecommendationIdClashError,
    RekeyIdClashError,
    RunKey,
    StaleVersionError,
)


@pytest.fixture(params=["sqlite", "memory"])
def repo(request, tmp_path: Path):
    """A DecisionRepo: the SQLite backend, or the in-memory fake."""
    if request.param == "sqlite":
        store = SqliteStore(tmp_path / "rec.db")
        yield store._repo
        store.close()
    else:
        yield FakeDecisionRepo()


def _seed(repo: DecisionRepo) -> str:
    """One proposed recommendation; returns its id."""
    with repo.transaction(write=True) as tx:
        rec = tx.insert_recommendation(
            NewRecommendation(
                adapter="duckdb",
                table="t",
                column="c",
                schema_fingerprint="fp",
                generation=0,
                run_id="run1",
                candidate_commit=None,
                created_at="2025-01-01T00:00:00+00:00",
                last_seen_run_id="run1",
                scan_verdict=None,
                scan_verdict_blockers=None,
                scan_scheduled_source=None,
            )
        )
        tx.append_event(
            rec.id,
            NewDecisionEvent(
                actor="system",
                recorded_at="2025-01-01T00:00:00+00:00",
                action=DecisionAction.PROPOSE,
                reason="proposed by scan run run1",
                prev_state=None,
                new_state=RecommendationState.PROPOSED,
                expires_at=None,
                origin=DecisionOrigin.SCAN,
            ),
        )
        return rec.id


def _get(repo: DecisionRepo, column: str = "c"):
    with repo.transaction(write=False) as tx:
        return tx.latest_recommendation("duckdb", "t", column)


def _seed_run_rows(repo: DecisionRepo, count: int) -> None:
    """scan_runs parents for ledger seqs 1..count; the memory fake needs none."""
    conn = getattr(repo, "_conn", None)
    if conn is None:
        return
    for i in range(1, count + 1):
        conn.execute(
            "INSERT INTO scan_runs (run_id, adapter, table_name, attempt, recorded_at,"
            " record_version, outcome, record_gzip)"
            " VALUES (?, 'duckdb', 't', 1, '2025-01-01T00:00:00+00:00', 3, 'ok', ?)",
            (f"run{i}", b"blob"),
        )
    conn.commit()


def _event(rec_id: str = "rec", **overrides) -> NewDecisionEvent:
    values: dict = {
        "actor": "u",
        "recorded_at": "2025-01-01T00:00:00+00:00",
        "action": DecisionAction.APPROVE,
        "reason": "ok",
        "prev_state": RecommendationState.PROPOSED,
        "new_state": RecommendationState.APPROVED,
        "expires_at": None,
        "origin": DecisionOrigin.HUMAN,
    }
    values.update(overrides)
    return NewDecisionEvent(**values)


def test_append_event_bumps_version_and_returns_the_event(repo: DecisionRepo):
    rec_id = _seed(repo)
    with repo.transaction(write=True) as tx:
        event = tx.append_event(rec_id, _event())
    assert event.seq is not None
    assert event.action == DecisionAction.APPROVE
    assert _get(repo).events[-1].action == DecisionAction.APPROVE


def test_append_event_wrong_expected_version_raises_and_writes_nothing(repo: DecisionRepo):
    rec_id = _seed(repo)
    with (
        pytest.raises(StaleVersionError) as excinfo,
        repo.transaction(write=True) as tx,
    ):
        tx.append_event(rec_id, _event(), expected_version=99)
    assert excinfo.value.current == 1
    assert len(_get(repo).events) == 1


def test_rollback_on_error_writes_nothing(repo: DecisionRepo):
    rec_id = _seed(repo)
    with (
        pytest.raises(RuntimeError, match="boom"),
        repo.transaction(write=True) as tx,
    ):
        tx.append_event(rec_id, _event())
        raise RuntimeError("boom")
    assert len(_get(repo).events) == 1


def test_reads_in_a_write_transaction_see_its_writes(repo: DecisionRepo):
    rec_id = _seed(repo)
    with repo.transaction(write=True) as tx:
        tx.append_event(rec_id, _event())
        seen = tx.latest_recommendation("duckdb", "t", "c")
    assert seen is not None
    assert [e.action for e in seen.events] == [DecisionAction.PROPOSE, DecisionAction.APPROVE]


def test_event_by_request_id_finds_the_event(repo: DecisionRepo):
    rec_id = _seed(repo)
    with repo.transaction(write=True) as tx:
        tx.append_event(rec_id, _event(request_id="req-1", request_hash="hash-1"))
    with repo.transaction(write=False) as tx:
        found = tx.event_by_request_id("req-1")
        missing = tx.event_by_request_id("req-nope")
    assert found is not None
    assert found.action == DecisionAction.APPROVE
    assert missing is None


def test_max_event_seq_tracks_appends(repo: DecisionRepo):
    with repo.transaction(write=False) as tx:
        assert tx.max_event_seq() is None
    rec_id = _seed(repo)
    with repo.transaction(write=False) as tx:
        assert tx.max_event_seq() == 1
    with repo.transaction(write=True) as tx:
        tx.append_event(rec_id, _event())
    with repo.transaction(write=False) as tx:
        assert tx.max_event_seq() == 2


def test_recommendation_reads(repo: DecisionRepo):
    _seed(repo)
    with repo.transaction(write=False) as tx:
        assert tx.recommendation("duckdb", "t", "c", "fp") is not None
        assert tx.recommendation("duckdb", "t", "c", "other") is None
        assert len(tx.recommendations(adapter="duckdb", table="t")) == 1
        assert tx.recommendations(adapter="snowflake") == []
        assert len(tx.events_for_column("duckdb", "t", "c")) == 1
        assert tx.events_for_column("duckdb", "t", "missing") == []


def test_known_columns_includes_absent(repo: DecisionRepo):
    _seed(repo)
    with repo.transaction(write=True) as tx:
        tx.mark_absent("duckdb", "t", "gone", "run1")
    with repo.transaction(write=False) as tx:
        assert tx.known_columns("duckdb", "t") == {"c", "gone"}
        assert tx.known_columns("duckdb", "other") == set()


def test_update_scan_fields(repo: DecisionRepo):
    rec_id = _seed(repo)
    with repo.transaction(write=True) as tx:
        tx.update_scan_fields(
            rec_id, last_seen_run_id="run2", verdict=None, blockers=None, scheduled_source=None
        )
    rec = _get(repo)
    assert rec.last_seen_run_id == "run2"
    assert rec.scan_verdict is None
    with repo.transaction(write=True) as tx:
        tx.update_scan_fields(
            rec_id,
            last_seen_run_id="run3",
            verdict="keep",
            blockers=["z-guard", " a-guard ", "z-guard"],
            scheduled_source=None,
        )
    rec = _get(repo)
    assert (rec.last_seen_run_id, rec.scan_verdict) == ("run3", "keep")
    assert rec.scan_verdict_blockers == ["a-guard", "z-guard"]


def test_absence_markers_and_take(repo: DecisionRepo):
    _seed(repo)
    with repo.transaction(write=True) as tx:
        tx.mark_absent("duckdb", "t", "c", "run1")
        tx.mark_absent("duckdb", "t", "c", "run2")
    with repo.transaction(write=False) as tx:
        assert tx.absent_since_run_id("duckdb", "t", "c") == "run1"
    with repo.transaction(write=True) as tx:
        assert tx.take_absent_marker("duckdb", "t", "c") == "run1"
    with repo.transaction(write=True) as tx:
        assert tx.take_absent_marker("duckdb", "t", "c") is None
    with repo.transaction(write=False) as tx:
        assert tx.absent_since_run_id("duckdb", "t", "c") is None


def test_absence_marker_empty_run_id_raw_vs_coerced(repo: DecisionRepo):
    _seed(repo)
    with pytest.raises(ValueError, match="non-blank"), repo.transaction(write=True) as tx:
        tx.mark_absent("duckdb", "t", "c", "")
    with repo.transaction(write=True) as tx:
        tx.mark_absent("duckdb", "t", "c", None)
        assert tx.take_absent_marker("duckdb", "t", "c") is None
    with repo.transaction(write=False) as tx:
        assert tx.absent_since_run_id("duckdb", "t", "c") is None


def test_acknowledgement_round_trip(repo: DecisionRepo):
    from dataprune.core.recommendations import UnevaluatedAcknowledgement

    _seed(repo)
    ack = UnevaluatedAcknowledgement(
        guard="usage",
        reason="accepted",
        actor="u",
        run_id="run1",
        adapter="duckdb",
        table="t",
        columns=["c"],
    )
    with repo.transaction(write=True) as tx:
        stored = tx.insert_acknowledgement(ack)
    assert stored.max_decision_seq == 1
    with repo.transaction(write=False) as tx:
        assert tx.acknowledgements() == [stored]
        assert tx.acknowledgements(adapter="snowflake") == []


def test_refresh_ledger_records_and_supersedes(repo: DecisionRepo):
    """The refresh ledger: a run records itself; a newer run supersedes older ones."""
    _seed_run_rows(repo, 2)
    with repo.transaction(write=False) as tx:
        assert tx.recommendations_refreshed(RunKey("run1", "duckdb", "t")) is False
        assert tx.refreshed_by_newer_run("duckdb", "t", 1) is False
    with repo.transaction(write=True) as tx:
        tx.record_recommendations_refreshed(RunKey("run1", "duckdb", "t"), 1)
    with repo.transaction(write=False) as tx:
        assert tx.recommendations_refreshed(RunKey("run1", "duckdb", "t")) is True
        # The run's own row is not newer than itself.
        assert tx.refreshed_by_newer_run("duckdb", "t", 1) is False
        assert tx.refreshed_by_newer_run("duckdb", "t", 0) is True
    # Re-recording the same key at a newer seq adopts it.
    with repo.transaction(write=True) as tx:
        tx.record_recommendations_refreshed(RunKey("run1", "duckdb", "t"), 2)
    with repo.transaction(write=False) as tx:
        assert tx.refreshed_by_newer_run("duckdb", "t", 1) is True
        assert tx.refreshed_by_newer_run("duckdb", "t", 2) is False
    # Re-recording the same key at an older seq keeps the highest seq.
    with repo.transaction(write=True) as tx:
        tx.record_recommendations_refreshed(RunKey("run1", "duckdb", "t"), 1)
    with repo.transaction(write=False) as tx:
        assert tx.refreshed_run_seq(RunKey("run1", "duckdb", "t")) == 2
        assert tx.refreshed_by_newer_run("duckdb", "t", 1) is True
        assert tx.refreshed_by_newer_run("duckdb", "t", 2) is False
    # A newer run for the same table supersedes older runs; another table is unaffected.
    with repo.transaction(write=True) as tx:
        tx.record_recommendations_refreshed(RunKey("run2", "duckdb", "t"), 2)
    with repo.transaction(write=False) as tx:
        assert tx.refreshed_by_newer_run("duckdb", "t", 1) is True
        assert tx.refreshed_by_newer_run("duckdb", "other", 1) is False


def test_refresh_ledger_rolls_back_with_failed_transaction(repo: DecisionRepo):
    """A failed write transaction takes its ledger row with it."""
    with (
        pytest.raises(RuntimeError, match="injected failure"),
        repo.transaction(write=True) as tx,
    ):
        tx.record_recommendations_refreshed(RunKey("run1", "duckdb", "t"), 1)
        raise RuntimeError("injected failure")
    with repo.transaction(write=False) as tx:
        assert tx.recommendations_refreshed(RunKey("run1", "duckdb", "t")) is False
        assert tx.refreshed_by_newer_run("duckdb", "t", 0) is False


def test_decision_writes_normalize_mixed_case_adapter(repo: DecisionRepo):
    """Writes under a mixed-case adapter read back under both spellings."""
    from dataprune.core.recommendations import UnevaluatedAcknowledgement

    _seed_run_rows(repo, 1)
    with repo.transaction(write=True) as tx:
        rec = tx.insert_recommendation(
            NewRecommendation(
                adapter="DuckDB",
                table="t",
                column="c",
                schema_fingerprint="fp",
                generation=0,
                run_id="run1",
                candidate_commit=None,
                created_at="2025-01-01T00:00:00+00:00",
                last_seen_run_id="run1",
                scan_verdict=None,
                scan_verdict_blockers=None,
                scan_scheduled_source=None,
            )
        )
        tx.append_event(
            rec.id,
            NewDecisionEvent(
                actor="system",
                recorded_at="2025-01-01T00:00:00+00:00",
                action=DecisionAction.PROPOSE,
                reason="proposed by scan run run1",
                prev_state=None,
                new_state=RecommendationState.PROPOSED,
                expires_at=None,
                origin=DecisionOrigin.SCAN,
            ),
        )
        tx.mark_absent("DuckDB", "t", "c", "run1")
        ack = tx.insert_acknowledgement(
            UnevaluatedAcknowledgement(
                guard="usage",
                reason="accepted",
                actor="u",
                run_id="run1",
                adapter="DuckDB",
                table="t",
                columns=["c"],
            )
        )
        tx.record_recommendations_refreshed(RunKey("run1", "DuckDB", "t"), 1)
    for adapter in ("DuckDB", "duckdb"):
        with repo.transaction(write=False) as tx:
            latest = tx.latest_recommendation(adapter, "t", "c")
            assert latest is not None
            assert latest.adapter == "duckdb"
            assert tx.recommendation(adapter, "t", "c", "fp") is not None
            assert [r.column for r in tx.recommendations(adapter=adapter, table="t")] == ["c"]
            assert len(tx.events_for_column(adapter, "t", "c")) == 1
            assert tx.absent_since_run_id(adapter, "t", "c") == "run1"
            assert "c" in tx.known_columns(adapter, "t")
            assert tx.acknowledgements(adapter=adapter, table="t") == [ack]
    # The refreshed ledger reads take the normalized key: the write
    # under a mixed-case name lands under the normalized key.
    with repo.transaction(write=False) as tx:
        assert tx.recommendations_refreshed(RunKey("run1", "duckdb", "t")) is True
        assert tx.refreshed_run_seq(RunKey("run1", "duckdb", "t")) == 1
        assert tx.refreshed_by_newer_run("duckdb", "t", 0) is True
    with repo.transaction(write=True) as tx:
        assert tx.take_absent_marker("DuckDB", "t", "c") == "run1"
        assert tx.take_absent_marker("duckdb", "t", "c") is None


def test_refresh_ledger_reads_normalize_mixed_case_adapter(repo: DecisionRepo):
    """Refreshed-ledger reads under a mixed-case adapter find the ledger row."""
    _seed_run_rows(repo, 1)
    with repo.transaction(write=True) as tx:
        tx.record_recommendations_refreshed(RunKey("run1", "DuckDB", "t"), 1)
    for adapter in ("DuckDB", "duckdb"):
        with repo.transaction(write=False) as tx:
            assert tx.recommendations_refreshed(RunKey("run1", adapter, "t")) is True
            assert tx.refreshed_run_seq(RunKey("run1", adapter, "t")) == 1
            assert tx.refreshed_by_newer_run(adapter, "t", 0) is True
            assert tx.refreshed_by_newer_run(adapter, "t", 1) is False


def _insert(
    repo: DecisionRepo,
    adapter: str,
    table: str,
    column: str,
    fingerprint: str = "fp",
    generation: int = 0,
) -> str:
    """One recommendation row, no events; returns its id."""
    with repo.transaction(write=True) as tx:
        rec = tx.insert_recommendation(
            NewRecommendation(
                adapter=adapter,
                table=table,
                column=column,
                schema_fingerprint=fingerprint,
                generation=generation,
                run_id="run1",
                candidate_commit=None,
                created_at="2025-01-01T00:00:00+00:00",
                last_seen_run_id="run1",
                scan_verdict=None,
                scan_verdict_blockers=None,
                scan_scheduled_source=None,
            )
        )
        return rec.id


def test_recommendation_tables_lists_distinct_sorted_tables(repo: DecisionRepo):
    _seed(repo)
    _insert(repo, "duckdb", "a_table", "c")
    _insert(repo, "duckdb", "t", "d")
    _insert(repo, "snowflake", "other", "c")
    with repo.transaction(write=False) as tx:
        assert tx.recommendation_tables("duckdb") == ["a_table", "t"]
        assert tx.recommendation_tables("DuckDB") == ["a_table", "t"]
        assert tx.recommendation_tables("snowflake") == ["other"]
        assert tx.recommendation_tables("dbt") == []


def test_rekey_column_moves_every_generation_with_events_and_new_ids(repo: DecisionRepo):
    """Every generation moves with its events, under the id its new table gives it."""
    _seed(repo)
    _insert(repo, "duckdb", "t", "c", generation=1)
    other_id = _insert(repo, "duckdb", "t", "d")
    with repo.transaction(write=True) as tx:
        tx.mark_absent("duckdb", "t", "c", "run2")
        tx.rekey_column("duckdb", "t", "c", "t2")
    with repo.transaction(write=False) as tx:
        moved = tx.latest_recommendation("duckdb", "t2", "c")
        assert moved is not None
        new_first = recommendation_id_for("duckdb", "t2", "c", "fp", 0)
        new_second = recommendation_id_for("duckdb", "t2", "c", "fp", 1)
        assert moved.id == new_second
        assert moved.generation == 1
        rows = {row.id: row for row in tx.recommendations("duckdb", "t2")}
        assert set(rows) == {new_first, new_second}
        assert [event.action for event in rows[new_first].events] == [DecisionAction.PROPOSE]
        assert tx.latest_recommendation("duckdb", "t", "c") is None
        assert tx.absent_since_run_id("duckdb", "t2", "c") == "run2"
        assert tx.absent_since_run_id("duckdb", "t", "c") is None
        untouched = tx.latest_recommendation("duckdb", "t", "d")
        assert untouched is not None
        assert untouched.id == other_id
    # A failed transaction rolls the move back.
    with (
        pytest.raises(RuntimeError, match="boom"),
        repo.transaction(write=True) as tx,
    ):
        tx.rekey_column("duckdb", "t2", "c", "t3")
        raise RuntimeError("boom")
    with repo.transaction(write=False) as tx:
        assert tx.latest_recommendation("duckdb", "t2", "c") is not None
        assert tx.latest_recommendation("duckdb", "t3", "c") is None
    # Rekeying a missing column is a no-op.
    with repo.transaction(write=True) as tx:
        tx.rekey_column("duckdb", "missing", "c", "t9")
    with repo.transaction(write=False) as tx:
        assert tx.latest_recommendation("duckdb", "t9", "c") is None


def test_rekey_column_target_marker_wins_over_source_marker(repo: DecisionRepo):
    _seed(repo)
    with repo.transaction(write=True) as tx:
        tx.mark_absent("duckdb", "t", "c", "run-source")
        tx.mark_absent("duckdb", "t2", "c", "run-target")
        tx.rekey_column("duckdb", "t", "c", "t2")
    with repo.transaction(write=False) as tx:
        assert tx.absent_since_run_id("duckdb", "t2", "c") == "run-target"
        assert tx.absent_since_run_id("duckdb", "t", "c") is None
        assert tx.latest_recommendation("duckdb", "t2", "c") is not None


def test_rekey_column_id_clash_rolls_back(repo: DecisionRepo):
    _seed(repo)
    _insert(repo, "duckdb", "t2", "c")
    with (
        pytest.raises(RekeyIdClashError) as caught,
        repo.transaction(write=True) as tx,
    ):
        tx.rekey_column("duckdb", "t", "c", "t2")
    assert caught.value.target == "t2"
    assert caught.value.holder_table == "t2"
    assert caught.value.rec_id.startswith("rec_")
    with repo.transaction(write=False) as tx:
        assert tx.latest_recommendation("duckdb", "t", "c") is not None
        assert len(tx.recommendations("duckdb", "t2")) == 1


def test_insert_id_clash_and_same_key_duplicate(repo: DecisionRepo):
    """A same-key duplicate fails as today; an id held under another table is a typed clash."""
    rec_id = _seed(repo)
    with pytest.raises(Exception, match="UNIQUE|unique|constraint"):
        _seed(repo)
    # Simulate an earlier build's rekey: table moves, id stays.
    if hasattr(repo, "_rows"):
        repo._rows[rec_id].table = "t2"
    else:
        with repo.transaction(write=True) as tx:
            tx._conn.execute("UPDATE recommendations SET table_name='t2'")
    with pytest.raises(RecommendationIdClashError) as caught:
        _seed(repo)
    assert (caught.value.table, caught.value.holder_table, caught.value.rec_id) == (
        "t",
        "t2",
        rec_id,
    )

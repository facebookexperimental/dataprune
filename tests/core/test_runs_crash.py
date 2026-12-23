# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Crash tracking — the store records failed runs.

A provider that raised mid-scan left no
record at all:

    class Exploding(DuckDBAdapter):
        def get_all_columns(self, table):
            raise RuntimeError("simulated")

    pipe = DataPrunePipeline(..., recommendation_store=store)
    pipe.run("synthetic_wide_table")  -> RuntimeError, no run row

The store's purpose is a record of every run; failed runs are most
worth keeping. "ran and found nothing" vs "died" were
indistinguishable (both empty store). Same shape as guard defects:
two states, one rendering.

Three scenarios.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from helpers import _ExplodingStore
from store_harness import SqliteStore

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import AdapterError
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import FunnelStage, PipelineResult
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.core.runs import RunRecord


class _ExplodingAdapter(DuckDBAdapter):
    """Simulates provider crash mid-scan (discover stage).

    Explodes in the schema provider: a usage-provider failure no
    longer fails the table (the scan finishes with usage unknown and
    records a data-source failure), so the crash path is exercised
    through the schema provider, which still fails the table.
    """

    def get_all_columns(self, table):
        raise RuntimeError("simulated provider crash mid-scan")


# ---- 1. Crash writes one failed record and exception propagates ----
# No record, file absent.


def test_crash_writes_one_failed_record_and_propagates(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        pipe = DataPrunePipeline(
            usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
            schema_provider=_ExplodingAdapter(table_name="synthetic_wide_table"),
            recommendation_store=store,
            config=DataPruneConfig(),
        )

        with pytest.raises(RuntimeError, match="simulated provider crash"):
            pipe.run("synthetic_wide_table")

        # Exactly one run row, marked failed (crash: only the run row)
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        rec = stored.record
        assert rec.table == "synthetic_wide_table"
        assert rec.error is not None
        assert "simulated provider crash" in rec.error
        assert rec.failed_stage == "discover"
        assert rec.prunable == []
        assert rec.halted is False
        assert (stored.evidence_status, stored.proposals_status) == (
            "skipped",
            "skipped",
        )
    finally:
        store.close()


# ---- 2. Reader can distinguish crashed vs clean zero ----
# from_failure does not exist, and crash left 0 records.
# Error field + funnel make it byte-distinct.


class _RecommendationOnlyStore:
    """A recommendation-only store without record(): no run-store methods."""

    def record_observation(self, *args, **kwargs):
        return None


def test_default_record_sink_when_store_implements_record(tmp_path: Path):
    """A record-capable store alone is the default sink.

    The pipeline defaults run_store to it (runtime isinstance check),
    so a crash records through it.
    """
    store = SqliteStore(tmp_path / "rec.db")
    try:
        pipe = DataPrunePipeline(
            usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
            schema_provider=_ExplodingAdapter(table_name="synthetic_wide_table"),
            recommendation_store=store,
            config=DataPruneConfig(),
        )
        assert pipe.run_store is store
        with pytest.raises(RuntimeError, match="simulated provider crash"):
            pipe.run("synthetic_wide_table")
        assert store.latest_run("duckdb", "synthetic_wide_table") is not None
    finally:
        store.close()


def test_recommendation_only_store_is_not_a_default_record_sink(tmp_path: Path):
    """A recommendation-only store without record() stays off as a sink.

    No sink means the crash path writes nothing, and a crash
    propagates without an AttributeError.
    """
    pipe = DataPrunePipeline(
        usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
        schema_provider=_ExplodingAdapter(table_name="synthetic_wide_table"),
        recommendation_store=_RecommendationOnlyStore(),
        config=DataPruneConfig(),
    )
    assert pipe.run_store is None
    with pytest.raises(RuntimeError, match="simulated provider crash"):
        pipe.run("synthetic_wide_table")


def test_storeless_pipeline_reads_default_store_without_recording(tmp_path: Path):
    """A store-less scan reads the read-only default store and records nothing.

    The read-only reader cannot satisfy RunRecorder, so the
    crash path stays off: run_store is None.
    """
    from dataprune.cli.app import open_sqlite_services
    from dataprune.cli.commands.scan import _build_scan_pipeline
    from dataprune.core.config import DataPruneConfig
    from dataprune.core.runs import RunRecorder

    store_path = tmp_path / "dataprune.db"
    seeded = SqliteStore(store_path)
    try:
        seeded.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        seeded.close()
    services = open_sqlite_services(str(store_path), read_only=True)
    try:
        assert not isinstance(services.recommendations, RunRecorder)
        pipe = _build_scan_pipeline(
            DuckDBAdapter(table_name="synthetic_wide_table"),
            None,
            DataPruneConfig(table="synthetic_wide_table"),
            None,
            None,
            {},
            decision_services=services,
        )
        assert pipe.recommendation_store is services.recommendations
        assert pipe.run_store is None
    finally:
        services.close()


def test_crashed_distinguishable_from_clean_zero():
    crashed = RunRecord.from_failure(
        table="t",
        adapter="duckdb",
        run_id="run1",
        error="RuntimeError: boom",
        failed_stage="discover",
        funnel={},
    )

    clean_zero_result = PipelineResult(
        table="t",
        total_columns=5,
        funnel=[
            FunnelStage(name="discovered", count=5, columns=[]),
            FunnelStage(name="final_prunable", count=0, columns=[]),
        ],
        prunable=[],
        kept=["a", "b", "c", "d", "e"],
        halted=False,
    )
    clean = RunRecord.from_result(clean_zero_result, run_id="run1", adapter="duckdb")

    # Distinguishable by field
    assert crashed.error is not None
    assert clean.error is None
    assert crashed.failed_stage == "discover"
    assert clean.failed_stage is None

    # Byte-distinct on disk representation
    json_crashed = json.dumps(crashed.to_dict(), sort_keys=True)
    json_clean = json.dumps(clean.to_dict(), sort_keys=True)
    assert json_crashed != json_clean

    # Round-trip preserves distinction
    assert RunRecord.from_dict(crashed.to_dict()).error == crashed.error
    assert RunRecord.from_dict(clean.to_dict()).error is None


# ---- 3. Store raising during crash does not mask original ----
# No tracking attempt, so original survives (inner try preserves original).
# Must still propagate RuntimeError, not OSError.


@pytest.mark.parametrize(
    ("error", "record_error"),
    [
        pytest.param(RuntimeError("backend down"), "RuntimeError: backend down", id="typed"),
        pytest.param(RuntimeError(), "RuntimeError", id="blank"),
    ],
)
def test_crash_record_keeps_original_failure_type(tmp_path: Path, error, record_error):
    """A schema-provider crash records the original failure's type.

    The record names the failure that crashed the scan, not the
    wrapper: a blank failure records its type alone.
    """
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:

        class _FailingSchema:
            def get_all_columns(self, table):
                raise error

        pipe = DataPrunePipeline(
            usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
            schema_provider=_FailingSchema(),
            recommendation_store=store,
            config=DataPruneConfig(),
        )

        with pytest.raises(RuntimeError):
            pipe.run("synthetic_wide_table")

        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        assert stored.record.error == record_error
        assert stored.record.failed_stage == "discover"
    finally:
        store.close()


def test_store_raising_during_crash_does_not_mask_original(tmp_path: Path):
    pipe = DataPrunePipeline(
        usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
        schema_provider=_ExplodingAdapter(table_name="synthetic_wide_table"),
        run_store=_ExplodingStore(),
        config=DataPruneConfig(),
    )

    with pytest.raises(RuntimeError, match="simulated provider crash"):
        pipe.run("synthetic_wide_table")

    # If tracking error masked original, we'd get OSError instead.
    try:
        pipe.run("synthetic_wide_table")
    except Exception as exc:
        assert not isinstance(exc, OSError) or "disk on fire" not in str(exc)
        assert isinstance(exc, RuntimeError)
        assert "simulated provider crash" in str(exc)


def test_crash_record_failure_attaches_to_original_exception() -> None:
    """A failed crash record attaches to the re-raised original, unchanged.

    The schema crash wraps as an AdapterError over the provider's
    RuntimeError; the record failure attaches to that same wrapper,
    whose cause chain and message stay exactly as without the
    record failure.
    """
    from dataprune.core.runs import crash_record_failure

    pipe = DataPrunePipeline(
        usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
        schema_provider=_ExplodingAdapter(table_name="synthetic_wide_table"),
        run_store=_ExplodingStore(),
        config=DataPruneConfig(),
    )

    with pytest.raises(RuntimeError, match="simulated provider crash") as exc_info:
        pipe.run("synthetic_wide_table")

    err = exc_info.value
    assert type(err) is AdapterError
    assert str(err) == "RuntimeError: simulated provider crash mid-scan"
    assert type(err.__cause__) is RuntimeError
    assert str(err.__cause__) == "simulated provider crash mid-scan"
    assert crash_record_failure(err) == "OSError: disk on fire"
    assert len(err.__notes__) == 1
    assert "OSError: disk on fire" in err.__notes__[0]


@dataclasses.dataclass(frozen=True)
class _FrozenCrash(Exception):
    """A crash whose instances refuse new attributes."""

    detail: str


class _UnlistedNotesCrash(Exception):
    """A crash whose ``__notes__`` is not a list."""


class _UnprintableRecordError(OSError):
    """A record-write failure whose ``str()`` raises."""

    def __str__(self) -> str:
        raise RuntimeError("no str for you")


def _crashing_pipeline(monkeypatch: pytest.MonkeyPatch, crash: BaseException) -> DataPrunePipeline:
    """A pipeline whose discover stage raises ``crash`` and whose run store always fails."""

    def _discover(self, *args, **kwargs):
        raise crash

    monkeypatch.setattr(DataPrunePipeline, "discover", _discover)
    return DataPrunePipeline(
        usage_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
        schema_provider=DuckDBAdapter(table_name="synthetic_wide_table"),
        run_store=_ExplodingStore(),
        config=DataPruneConfig(),
    )


def test_crash_record_failure_keeps_a_frozen_original(monkeypatch: pytest.MonkeyPatch) -> None:
    """An original that refuses attributes still propagates itself, unchanged."""
    from dataprune.core.runs import crash_record_failure

    crash = _FrozenCrash("frozen detail")
    pipe = _crashing_pipeline(monkeypatch, crash)

    with pytest.raises(_FrozenCrash) as exc_info:
        pipe.run("synthetic_wide_table")

    assert exc_info.value is crash
    assert crash.detail == "frozen detail"
    assert crash_record_failure(crash) is None


def test_crash_record_failure_keeps_an_original_with_unlisted_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An original whose ``__notes__`` is not a list still propagates, the failure attached."""
    from dataprune.core.runs import crash_record_failure

    crash = _UnlistedNotesCrash("notes detail")
    crash.__notes__ = "not a list"  # type: ignore[assignment]
    pipe = _crashing_pipeline(monkeypatch, crash)

    with pytest.raises(_UnlistedNotesCrash, match="notes detail") as exc_info:
        pipe.run("synthetic_wide_table")

    assert exc_info.value is crash
    assert crash.__notes__ == "not a list"
    assert crash_record_failure(crash) == "OSError: disk on fire"


def test_crash_record_failure_names_an_unprintable_failure_by_type() -> None:
    """A record failure whose ``str()`` raises still attaches, named by its type."""
    from dataprune.core.runs import attach_crash_record_failure, crash_record_failure

    crash = RuntimeError("boom")
    attach_crash_record_failure(crash, _UnprintableRecordError())

    assert crash_record_failure(crash) == "_UnprintableRecordError"
    assert crash.__notes__ == ["crash record not saved: _UnprintableRecordError"]

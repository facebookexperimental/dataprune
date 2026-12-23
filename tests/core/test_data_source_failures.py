# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Data-source failures: a provider call that errors or times out is recorded in the scan result.

The signal is ``PipelineResult.data_source_failures`` (and the tracking
record's copy): one entry per check that could not run, with the check
name, the table, the affected columns and the cause. Absent-by-design
cases — a capability the adapter declares absent (NOT APPLICABLE), evidence
that is unknown by design, a provider that returned an empty result, and
no provider wired — record nothing. A recorded failure also keeps its
columns: the scan lists, the cards and the saved verdicts all read KEEP.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest
from guard_contexts import make_guard_context

from dataprune.adapters.protocols import (
    NOT_REPORTED,
    ColumnAge,
    ColumnReport,
    Failed,
    Known,
    RecencyCheckpoint,
    SchemaColumn,
    SourceValue,
    Unknown,
    known_or_unknown,
)
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.evidence import generate_markdown_report
from dataprune.core.guards.cleanup_list import CleanupListGuard, CleanupListGuardConfig
from dataprune.core.guards.keep_alive import KeepAliveGuard, KeepAliveGuardConfig
from dataprune.core.guards.lineage import LineageGuard, LineageGuardConfig
from dataprune.core.models import ColumnMetadata, DataSourceFailure, Verdict
from dataprune.core.pipeline import DataPrunePipeline, Discovery
from dataprune.core.runs import RunRecord


def _col(
    name: str, *, query_count: int | None = 0, created_date: str = "2020-01-01"
) -> ColumnMetadata:
    return ColumnMetadata(name=name, table="t", query_count=query_count, created_date=created_date)


def _config(*, lineage: bool = False) -> DataPruneConfig:
    config = DataPruneConfig(table="t", adapter={"type": "test"})
    config.lineage_guard.enabled = lineage
    config.circuit_breaker.enabled = False
    return config


class _Schema:
    # No kind distinction: previously this fake had no with-kind method,
    # so the pipeline treated it as having no kind provider.
    declared_capabilities = {"column_kind": False}

    def __init__(self, columns: list[str]) -> None:
        self._columns = list(columns)

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=c) for c in self._columns]


class _Usage:
    def __init__(
        self,
        rows: list[ColumnMetadata] | None = None,
        *,
        exc: Exception | None = None,
        static: bool = False,
        checkpoint_exc: Exception | None = None,
        checkpoint_status: str | None = None,
        checkpoint_columns: set[str] | None = None,
        checkpoint_warning: object = None,
    ) -> None:
        self._rows = list(rows or [])
        self._exc = exc
        self._static = static
        # Only a checkpoint provider when the test asks: the pipeline
        # probes with isinstance, so an always-present method would
        # make every test a checkpoint test.
        if checkpoint_exc is not None:
            self.get_recency_checkpoint_columns = self._raise_checkpoint  # type: ignore[method-assign]
        self._checkpoint_exc = checkpoint_exc
        if checkpoint_status is not None or checkpoint_warning is not None:
            self.get_recency_checkpoint_columns = self._status_checkpoint  # type: ignore[method-assign]
        self._checkpoint_status = checkpoint_status
        self._checkpoint_columns = set(checkpoint_columns or ())
        self._checkpoint_warning = (
            checkpoint_warning
            if checkpoint_warning is not None
            else "Recency checkpoint unavailable — age query failed: statement timeout"
        )

    def _raise_checkpoint(self, table: str, min_age_days: int) -> object:
        assert self._checkpoint_exc is not None
        raise self._checkpoint_exc

    def _status_checkpoint(self, table: str, min_age_days: int) -> object:
        status = self._checkpoint_status
        warning = self._checkpoint_warning
        if status == "ok":
            return RecencyCheckpoint(
                columns=Known(
                    {column: Known(ColumnAge(True)) for column in self._checkpoint_columns}
                )
            )
        if status is not None and isinstance(warning, str) and warning.strip():
            if status == "not applicable":
                return RecencyCheckpoint(columns=Unknown(warning))
            return RecencyCheckpoint(columns=Failed(warning, code=status))
        # A warning with no status, blank or not, has no typed form:
        # its columns are present and must prove nothing, which no
        # typed outcome states. Keep the legacy shape those tests
        # pin, with no status attribute when the test does not name one.
        fields: dict[str, object] = {
            "columns": set(self._checkpoint_columns),
            "checkpoint_as_of": None,
            "warning": warning,
            "max_as_of": None,
            "unproven_reasons": {},
        }
        if status is not None:
            fields["status"] = status
        return SimpleNamespace(**fields)

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        if self._exc is not None:
            raise self._exc
        return [
            ColumnReport(
                name=row.name,
                table=row.table,
                query_count=known_or_unknown(row.query_count, "usage not reported for this column"),
                created_on=(
                    Known(date.fromisoformat(row.created_date))
                    if row.created_date
                    else NOT_REPORTED
                ),
            )
            for row in self._rows
        ]

    def usage_is_static_lineage_only(self) -> bool:
        return self._static


def _checks(result) -> list[str]:
    return sorted(f.check for f in result.data_source_failures)


def test_usage_provider_failure_is_recorded_and_scan_finishes() -> None:
    """A usage provider that raises: the scan finishes, columns stay kept, the failure is recorded."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(exc=PermissionError("usage table denied")),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert result.prunable == []
    assert len(result.data_source_failures) == 1
    failure = result.data_source_failures[0]
    assert failure.check == "usage"
    assert failure.table == "t"
    assert sorted(failure.columns) == ["a", "b"]
    assert "PermissionError" in failure.cause
    assert "usage table denied" in failure.cause


def test_usage_provider_empty_result_is_not_a_failure() -> None:
    """A provider that runs and returns no rows is not a failure: usage is unknown by design."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(rows=[]),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert result.data_source_failures == []


def test_static_lineage_unknown_usage_is_not_a_failure() -> None:
    """dbt posture (manifest+catalog only): usage unknown by design records no failure."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(rows=[], static=True),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert result.data_source_failures == []


def test_checkpoint_provider_failure_is_recorded() -> None:
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_exc=RuntimeError("checkpoint query denied"),
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert _checks(result) == ["recency"]
    failure = result.data_source_failures[0]
    assert failure.table == "t"
    assert sorted(failure.columns) == ["a", "b"]
    assert "checkpoint query denied" in failure.cause


def test_checkpoint_failed_status_is_recorded() -> None:
    """A returned failed status is a failure, like a raise: columns kept, cause recorded."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_status="checkpoint_query_failed",
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert _checks(result) == ["recency"]
    failure = result.data_source_failures[0]
    assert failure.table == "t"
    assert sorted(failure.columns) == ["a", "b"]
    assert "statement timeout" in failure.cause
    assert result.prunable == []


def test_checkpoint_warning_without_status_keeps_columns_and_records_failure() -> None:
    """A warning without a status proves nothing: columns kept, failure recorded, never PRUNE."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_columns={"a", "b"},
            checkpoint_warning=(
                "Recency checkpoint unavailable — age query failed: statement timeout"
            ),
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    discovery = pipeline.discover("t")
    assert all(m.proven_age_ge_days is None for m in discovery.columns)
    result = pipeline.run("t")
    assert _checks(result) == ["recency"]
    failure = result.data_source_failures[0]
    assert failure.table == "t"
    assert sorted(failure.columns) == ["a", "b"]
    assert "expected a source value" in failure.cause
    assert result.prunable == []


def test_checkpoint_warning_without_status_keeps_static_usage() -> None:
    """Static-lineage usage with a warning and no status is kept, not PRUNE (lineage unevaluated)."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            static=True,
            checkpoint_columns={"a", "b"},
            checkpoint_warning=(
                "Recency checkpoint unavailable — age query failed: statement timeout"
            ),
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert _checks(result) == ["recency"]
    assert result.prunable == []
    assert result.kept == ["a", "b"]


def test_checkpoint_blank_warning_without_status_is_a_failure() -> None:
    """A blank warning without a status proves nothing and is a failure, not a silent ok."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_columns={"a", "b"},
            checkpoint_warning="",
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    discovery = pipeline.discover("t")
    assert all(m.proven_age_ge_days is None for m in discovery.columns)
    result = pipeline.run("t")
    assert _checks(result) == ["recency"]
    assert "expected a source value" in result.data_source_failures[0].cause
    assert result.prunable == []


def test_checkpoint_non_string_warning_without_status_is_a_failure() -> None:
    """A non-string warning without a status proves nothing and is a failure."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_columns={"a", "b"},
            checkpoint_warning=42,
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert _checks(result) == ["recency"]
    assert "expected a source value" in result.data_source_failures[0].cause
    assert result.prunable == []


class _ReusedRowsUsage(_Usage):
    """Usage fake returning the same typed reports each scan."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reports = super().get_column_usage("t", 30)

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return list(self._reports)


def test_reused_provider_rows_do_not_carry_proof_across_scans() -> None:
    """A row reused across two pipeline instances: the second scan gives KEEP, earlier objects unchanged."""
    rows = [_col("a"), _col("b")]
    first = DataPrunePipeline(
        usage_provider=_ReusedRowsUsage(
            rows=rows,
            checkpoint_status="ok",
            checkpoint_columns={"a", "b"},
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    first_result = first.run("t")
    assert first_result.prunable == ["a", "b"]
    second = DataPrunePipeline(
        usage_provider=_ReusedRowsUsage(
            rows=rows,
            checkpoint_status="ok",
            checkpoint_columns=set(),
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    second_result = second.run("t")
    assert second_result.prunable == []
    assert second_result.kept == ["a", "b"]
    # Provider rows never mutated: no proof carried into the second scan.
    assert all(m.proven_age_ge_days is None for m in rows)
    # Earlier result objects left unchanged: scan 1's cards still carry their proof.
    card = next(c for c in first_result.evidence_cards if c.column.name == "a")
    assert card.column.proven_age_ge_days == 90


class _VerbatimColumnsUsage(_Usage):
    """Usage fake returning the checkpoint columns value verbatim, unnormalized."""

    def __init__(self, columns_value: object) -> None:
        super().__init__(rows=[_col("a", created_date=""), _col("b", created_date="")])
        self._columns_value = columns_value

    def get_recency_checkpoint_columns(self, table: str, min_age_days: int) -> object:
        return SimpleNamespace(
            columns=self._columns_value,
            checkpoint_as_of=None,
            warning=None,
            status="ok",
            max_as_of=None,
            unproven_reasons={},
        )


def test_checkpoint_malformed_columns_is_a_failure_not_prune() -> None:
    """A string or dict checkpoint columns value is a failure, not manufactured proof."""
    for columns_value in ("cold", {"a": True}):
        pipeline = DataPrunePipeline(
            usage_provider=_VerbatimColumnsUsage(columns_value),
            schema_provider=_Schema(["a", "b"]),
            config=_config(),
        )
        result = pipeline.run("t")
        assert _checks(result) == ["recency"]
        assert "expected a source value" in result.data_source_failures[0].cause
        assert result.prunable == []


def test_checkpoint_non_str_entry_is_a_failure_not_prune() -> None:
    """A checkpoint columns entry that is not a str is a failure, never PRUNE."""
    for columns_value in (["a", 42], ("a", None), {"a", 3.5}):
        pipeline = DataPrunePipeline(
            usage_provider=_VerbatimColumnsUsage(columns_value),
            schema_provider=_Schema(["a", "b"]),
            config=_config(),
        )
        result = pipeline.run("t")
        assert _checks(result) == ["recency"]
        assert "expected a source value" in result.data_source_failures[0].cause
        assert result.prunable == []


@pytest.mark.parametrize("columns_value", [(("a", "b")), frozenset({"a", "b"})])
def test_checkpoint_tuple_and_frozenset_columns_refused(columns_value) -> None:
    """A raw checkpoint is refused whatever its columns shape."""
    pipeline = DataPrunePipeline(
        usage_provider=_VerbatimColumnsUsage(columns_value),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert _checks(result) == ["recency"]
    assert "expected a source value" in result.data_source_failures[0].cause
    assert result.prunable == []


def test_checkpoint_ok_status_still_proves_age() -> None:
    """Status ok with the column in the checkpoint still proves age: PRUNE, no failure."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_status="ok",
            checkpoint_columns={"a", "b"},
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert result.data_source_failures == []
    assert result.prunable == ["a", "b"]


def test_checkpoint_not_applicable_status_is_not_a_failure() -> None:
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_status="not applicable",
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert result.data_source_failures == []


def test_checkpoint_failure_survives_record_round_trip() -> None:
    """A recorded checkpoint failure persists through the run record."""
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(
            rows=[_col("a"), _col("b")],
            checkpoint_status="checkpoint_query_failed",
        ),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    result = pipeline.run("t")
    record = RunRecord.from_result(result, run_id="r1", adapter="test")
    restored = RunRecord.from_dict(record.to_dict())
    assert [f.check for f in restored.data_source_failures] == ["recency"]
    assert "statement timeout" in restored.data_source_failures[0].cause


def test_lineage_malformed_answer_is_recorded_and_column_kept() -> None:
    """A malformed downstream answer is a provider error: kept, failure recorded."""

    class _MalformedLineage:
        def get_downstream_consumers(self, table: str, column: str) -> object:
            return Known("not-a-list")

    pipeline = DataPrunePipeline(
        usage_provider=_Usage(rows=[_col("a"), _col("b")]),
        schema_provider=_Schema(["a", "b"]),
        lineage_provider=_MalformedLineage(),
        config=_config(lineage=True),
    )
    result = pipeline.run("t")
    assert _checks(result) == ["lineage", "lineage"]
    assert result.prunable == []
    assert all("expected list[str]" in f.cause for f in result.data_source_failures)


def test_lineage_tuple_consumers_answer_is_accepted() -> None:
    """A tuple of downstream consumers is accepted, converted to a list."""

    class _TupleLineage:
        def get_downstream_consumers(self, table: str, column: str) -> object:
            return Known(("downstream_a", "downstream_b"))

    pipeline = DataPrunePipeline(
        usage_provider=_Usage(rows=[_col("a"), _col("b")]),
        schema_provider=_Schema(["a", "b"]),
        lineage_provider=_TupleLineage(),
        config=_config(lineage=True),
    )
    result = pipeline.run("t")
    assert result.data_source_failures == []
    assert result.prunable == []
    assert {c.column.name: c.downstream_consumers for c in result.evidence_cards} == {
        "a": ["downstream_a", "downstream_b"],
        "b": ["downstream_a", "downstream_b"],
    }


def test_lineage_provider_failure_is_recorded() -> None:
    class _Lineage:
        def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
            raise RuntimeError("lineage service unavailable")

    pipeline = DataPrunePipeline(
        usage_provider=_Usage(rows=[_col("a"), _col("b")]),
        schema_provider=_Schema(["a", "b"]),
        lineage_provider=_Lineage(),
        config=_config(lineage=True),
    )
    result = pipeline.run("t")
    # One entry per column (guard convention); the exit summary groups by cause.
    assert _checks(result) == ["lineage", "lineage"]
    assert sorted(f.columns[0] for f in result.data_source_failures) == ["a", "b"]
    assert result.prunable == []


def test_lineage_guard_records_failures_in_metadata() -> None:
    class _Lineage:
        def get_downstream_consumers(self, table: str, column: str) -> list[str]:
            raise RuntimeError("lineage service unavailable")

    result = LineageGuard().run(
        [_col("a"), _col("b")],
        LineageGuardConfig(enabled=True),
        context=make_guard_context(lineage_provider=_Lineage()),
    )
    failures = result.metadata.get("data_source_failures", [])
    assert [f.check for f in failures] == ["lineage", "lineage"]
    assert sorted(f.columns[0] for f in failures) == ["a", "b"]
    assert all("lineage service unavailable" in f.cause for f in failures)


def test_lineage_not_applicable_is_not_a_failure() -> None:
    result = LineageGuard().run(
        [_col("a")],
        LineageGuardConfig(enabled=False),
        context=make_guard_context(declared_capabilities={"lineage": False}),
    )
    assert result.metadata.get("applicable") is False
    assert result.metadata.get("data_source_failures", []) == []


def test_keep_alive_busy_failure_records_raising_and_skipped_columns() -> None:
    import sqlite3

    from dataprune.storage.contracts import StoreBusyError

    class _BusyProvider:
        def is_keep_alive(self, table: str, column: str) -> bool:
            raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    result = KeepAliveGuard().run(
        [_col("a"), _col("b")],
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(keep_alive_provider=_BusyProvider()),
    )
    assert result.metadata.get("store_busy") is True
    failures = result.metadata.get("data_source_failures", [])
    assert sorted(f.columns[0] for f in failures) == ["a", "b"]
    assert all(f.check == "keep_alive" for f in failures)
    assert any("not attempted" in f.cause for f in failures)
    assert [c.name for c in result.failed] == ["a", "b"]


def test_keep_alive_no_provider_is_not_a_failure() -> None:
    result = KeepAliveGuard().run(
        [_col("a")],
        KeepAliveGuardConfig(enabled=True),
        context=make_guard_context(),
    )
    assert result.metadata.get("data_source_failures", []) == []


def test_cleanup_list_provider_failure_is_recorded() -> None:
    class _FailingCleanupList:
        def is_on_cleanup_list(self, table: str, column: str) -> bool:
            raise PermissionError("cleanup config denied")

    result = CleanupListGuard().run(
        [_col("a")],
        CleanupListGuardConfig(enabled=True),
        context=make_guard_context(cleanup_list_provider=_FailingCleanupList()),
    )
    failures = result.metadata.get("data_source_failures", [])
    assert len(failures) == 1
    assert failures[0].check == "cleanup_list"
    assert failures[0].columns == ["a"]
    assert "is_on_cleanup_list failed" in failures[0].cause
    assert "cleanup config denied" in failures[0].cause


def test_cleanup_list_not_applicable_is_not_a_failure() -> None:
    result = CleanupListGuard().run(
        [_col("a")],
        CleanupListGuardConfig(enabled=True),
        context=make_guard_context(declared_capabilities={"cleanup_list": False}),
    )
    assert result.metadata.get("applicable") is False
    assert result.metadata.get("data_source_failures", []) == []


def test_failures_persist_in_run_record() -> None:
    from dataprune.core.models import PipelineResult

    pipeline_result = PipelineResult(
        table="t",
        total_columns=2,
        prunable=[],
        data_source_failures=[
            DataSourceFailure(
                check="usage", table="t", columns=["a"], cause="PermissionError: denied"
            ),
        ],
    )
    record = RunRecord.from_result(pipeline_result, run_id="run1", adapter="test")
    restored = RunRecord.from_dict(record.to_dict())
    assert restored.data_source_failures == [
        DataSourceFailure(check="usage", table="t", columns=["a"], cause="PermissionError: denied"),
    ]


def test_record_without_failures_reads_empty() -> None:
    record = RunRecord.from_dict(
        {
            "run_id": "r",
            "recorded_at": "2026-01-01T00:00:00Z",
            "table": "t",
            "adapter": "test",
            "record_version": 1,
        }
    )
    assert record.data_source_failures == []


def test_failure_cause_is_bounded() -> None:
    failure = DataSourceFailure(check="usage", table="t", columns=["a"], cause="x" * 500)
    assert len(failure.cause) <= 200


def test_grouping_groups_by_check_and_table_with_counts_and_sample() -> None:
    from dataprune.core.models import group_data_source_failures

    failures = [
        DataSourceFailure(check="lineage", table="t", columns=[f"c{i}"], cause=f"err {i}")
        for i in range(12)
    ]
    failures.append(DataSourceFailure(check="lineage", table="t", columns=["c0"], cause="err 0"))
    grouped = group_data_source_failures(failures)
    assert len(grouped) == 1
    (entry,) = grouped
    assert entry.check == "lineage" and entry.table == "t"
    assert entry.column_count == 12
    assert entry.columns == [f"c{i}" for i in range(10)]
    assert entry.cause == "err 0"
    assert entry.cause_count == 12


def test_grouping_keeps_tables_separate() -> None:
    from dataprune.core.models import group_data_source_failures

    grouped = group_data_source_failures(
        [
            DataSourceFailure(check="usage", table="t", columns=["a"], cause="denied"),
            DataSourceFailure(check="usage", table="u", columns=["b"], cause="denied"),
        ]
    )
    assert [(g.check, g.table, g.column_count) for g in grouped] == [
        ("usage", "t", 1),
        ("usage", "u", 1),
    ]


def test_run_record_groups_failures_and_marks_check_not_evaluated() -> None:
    from dataprune.core.models import PipelineResult

    pipeline_result = PipelineResult(
        table="t",
        total_columns=3,
        prunable=[],
        guard_metadata={},
        data_source_failures=[
            DataSourceFailure(check="usage", table="t", columns=[f"c{i}"], cause="denied")
            for i in range(3)
        ],
    )
    record = RunRecord.from_result(pipeline_result, run_id="run1", adapter="test")
    assert len(record.data_source_failures) == 1
    (entry,) = record.data_source_failures
    assert entry.column_count == 3
    assert entry.columns == ["c0", "c1", "c2"]
    # A failed check did not evaluate: emit refuses the record.
    assert "usage" in record.not_evaluated
    assert "usage" not in record.not_applicable


def test_run_record_failed_check_is_never_not_applicable() -> None:
    from dataprune.core.models import PipelineResult

    pipeline_result = PipelineResult(
        table="t",
        total_columns=1,
        prunable=[],
        guard_metadata={"lineage": {"applicable": False, "evaluated": False}},
        data_source_failures=[
            DataSourceFailure(check="lineage", table="t", columns=["a"], cause="down"),
        ],
    )
    record = RunRecord.from_result(pipeline_result, run_id="run1", adapter="test")
    assert "lineage" in record.not_evaluated
    assert "lineage" not in record.not_applicable


def test_cleanup_list_version_failure_is_not_a_data_source_failure() -> None:
    class _VersionBroken:
        def is_on_cleanup_list(self, table: str, column: str) -> bool:
            return True

        def get_cleanup_list_version(self, table: str, column: str) -> str:
            raise RuntimeError("version endpoint down")

    result = CleanupListGuard().run(
        [_col("a")],
        CleanupListGuardConfig(enabled=True),
        context=make_guard_context(cleanup_list_provider=_VersionBroken()),
    )
    # The check ran (the column is scheduled); only the auxiliary
    # version lookup failed, so no data-source failure is recorded.
    assert "get_cleanup_list_version failed" in result.metadata["provider_errors"]["a"]
    assert result.metadata.get("data_source_failures", []) == []


class _RelationSchema(_Schema):
    """Schema provider whose relation hook raises."""

    # Redeclared, not inherited: capability reads are own-class only.
    declared_capabilities = {"column_kind": False}

    def get_relation_name(self, table: str) -> SourceValue[str]:
        raise RuntimeError("relation lookup down")


def test_relation_hook_failure_keeps_survivors_and_reports_it() -> None:
    """A relation hook that raises: every survivor reads KEEP, with the cause on its card.

    The warehouse relation is unknown, so no survivor's verdict is
    actionable: the scan lists, the cards and the report all read
    KEEP, never PRUNE or REVIEW beside the failure.
    """
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(rows=[_col("a"), _col("customer_email")]),
        schema_provider=_RelationSchema(["a", "customer_email"]),
        config=_config(),
    )
    result = pipeline.run("t")
    assert result.prunable == []
    assert result.needs_review == []
    assert result.kept == ["a", "customer_email"]
    (failure,) = result.data_source_failures
    assert failure.check == "relation"
    assert failure.table == "t"
    assert "relation lookup down" in failure.cause
    assert "relation lookup down" in result.warnings["relation"]
    cards = {c.column.name: c for c in result.evidence_cards}
    for name in ("a", "customer_email"):
        assert cards[name].verdict == Verdict.KEEP
        check = next(c for c in cards[name].checks if c.guard == "relation")
        assert "relation lookup down" in check.reason
        assert check.metadata.get("evaluated") is False
    md = generate_markdown_report(result)
    assert "### a — keep" in md
    assert "### customer_email — keep" in md
    assert "## Needs Review" not in md
    prunable_section = md.split("## Prunable Columns", 1)[1].split("\n## ", 1)[0]
    assert "| a |" not in prunable_section
    assert "| customer_email |" not in prunable_section
    assert "[NOT EVALUATED] relation:" in md
    assert "relation lookup down" in md


@pytest.mark.parametrize("columns", [["a"], []])
def test_hook_failure_with_partial_columns_keeps_all_survivors(columns) -> None:
    """A failure naming only some survivors still keeps every survivor.

    The failure's column list is advisory: a partial or empty list
    defaults to every survivor of the stage.
    """
    pipeline = DataPrunePipeline(
        usage_provider=_Usage(rows=[_col("a"), _col("b")]),
        schema_provider=_Schema(["a", "b"]),
        config=_config(),
    )
    discovery = Discovery(
        table="t",
        all_columns=("a", "b"),
        columns=(_col("a"), _col("b")),
    )
    context, _, _ = pipeline.build_guard_context(discovery, clock=ScanClock.capture())
    failure = DataSourceFailure(check="usage", table="t", columns=list(columns), cause="boom")
    validation = pipeline.validate(discovery, context, failure, None)
    assert [c.name for c in validation.prunable] == []
    assert [c.name for c in validation.needs_review] == []
    assert [c.name for c in validation.kept] == ["a", "b"]
    guard_result = validation.guard_results["usage_review"]
    assert [c.name for c in guard_result.failed] == ["a", "b"]


class _CliRelationAdapter:
    """Fake adapter for CLI scans: relation hook raises."""

    def __init__(self, columns: dict[str, int]) -> None:
        self._columns = columns

    def get_all_columns(self, table: str):
        return [SchemaColumn(name=name, kind=Known("native")) for name in self._columns]

    def get_column_usage(self, table: str, window_days: int):
        return [
            ColumnReport(
                name=name,
                table=table,
                query_count=Known(count),
                created_on=Known(date(2020, 1, 1)),
            )
            for name, count in self._columns.items()
        ]

    def get_downstream_consumers(self, table: str, column: str):
        return Known([])

    def get_relation_name(self, table: str) -> SourceValue[str]:
        raise RuntimeError("relation lookup down")


def test_cli_relation_hook_failure_lists_keep_and_skips_refresh(tmp_path, monkeypatch, cli_runner):
    """A relation-hook failure's cards read KEEP, but no verdict is refreshed.

    The place is unknown, so the refresh is skipped: no recommendation
    is saved from this run, and an existing approval is never reset
    by the failed lookup.
    """
    import yaml
    from store_harness import SqliteStore

    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.cli.app import cli

    instance = _CliRelationAdapter({"legacy_attr": 0, "customer_email": 0})

    class _Cls:
        adapter_api_version = 1

        @classmethod
        def from_options(cls, options, table_name=""):
            return instance

    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", _Cls)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(yaml.safe_dump({"adapter": {"type": "databricks"}, "tables": [{"name": "t"}]}))
    store_path = tmp_path / "rec.db"
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", str(cfg), "--store", str(store_path)],
    )
    assert result.exit_code == 1, result.stderr
    assert "relation" in result.stderr
    assert "Data-source failures" in result.stderr
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", "t")
        assert stored is not None
        evidence = store.evidence_for_run(stored)
        assert evidence is not None
        cards = evidence.payload.evidence_cards
        assert {c.column.name for c in cards} == {"legacy_attr", "customer_email"}
        for card in cards:
            assert card.verdict == Verdict.KEEP
            check = next(c for c in card.checks if c.guard == "relation")
            assert "relation lookup down" in check.reason
        assert store.list() == []
        assert sorted(stored.record.no_refresh_columns) == [
            "customer_email",
            "legacy_attr",
        ]
        assert any(failure.check == "relation" for failure in stored.record.data_source_failures)
    finally:
        store.close()


def test_cli_relation_hook_failure_fails_loudly_without_refresh_skipped_warning(
    tmp_path, monkeypatch, cli_runner
):
    """A relation failure fails loudly and never prints the refresh-skipped warning.

    The previous recommendations carry a known place, so without the
    relation-failure exclusion the scan would report the refresh as
    skipped for an unanswered lookup. The failure already fails the
    scan, so that warning must not appear: it would read as a
    routine skip rather than a failure.
    """
    import yaml
    from store_harness import SqliteStore

    from dataprune.adapters import ADAPTER_REGISTRY
    from dataprune.cli.app import cli

    instance = _CliRelationAdapter({"legacy_attr": 0, "customer_email": 0})

    class _HookCls:
        adapter_api_version = 1

        def get_relation_name(self, table: str) -> SourceValue[str]:
            raise RuntimeError("relation lookup down")

        @classmethod
        def from_options(cls, options, table_name=""):
            return instance

    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", _HookCls)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(yaml.safe_dump({"adapter": {"type": "databricks"}, "tables": [{"name": "t"}]}))
    store_path = tmp_path / "rec.db"
    store = SqliteStore(str(store_path))
    try:
        store.record_observation(
            "databricks",
            "t",
            {"legacy_attr": "VARCHAR", "customer_email": "VARCHAR"},
            schema_fingerprint="fp",
            run_id="prior",
            relation_name="db.sch.t",
        )
    finally:
        store.close()
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", str(cfg), "--store", str(store_path)],
    )
    assert result.exit_code == 1, result.stderr
    assert "relation" in result.stderr
    assert "Data-source failures" in result.stderr
    assert "not refreshed" not in result.stdout
    assert "not refreshed" not in result.stderr

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Per-table REVIEW routing for partial usage evidence.

A usage provider may declare that its recorded counts are only partial
evidence for a table by returning a reason from
``usage_review_reason(table)``. That table's guard survivors then route
to human REVIEW when lineage evaluated, else to KEEP; UNKNOWN columns
stay KEEP, the circuit breaker never counts routed columns, and the
evidence card names the usage guard as the REVIEW decision. Absent or
None keeps today's behavior: survivors stay prunable.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from guard_contexts import make_guard_context
from helpers import seed_run
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.adapters._contract import AdapterContractError, validate_adapter_hooks
from dataprune.adapters.protocols import (
    ColumnReport,
    Known,
    SchemaColumn,
    SourceValue,
    known_or_unknown,
)
from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig
from dataprune.core.evidence import generate_markdown_report
from dataprune.core.guards.usage import UsageGuard, UsageGuardConfig
from dataprune.core.keep_alive.providers import adapter_keep_alive_provider
from dataprune.core.models import ColumnMetadata, Verdict
from dataprune.core.pipeline import DataPrunePipeline

REASON = "counts record projected reads only; filter-only reads are not recorded"
OLD_DATE = "2020-01-01"


class _PartialUsageAdapter:
    """Fake provider: explicit counts, no consumers, optional review reason."""

    def __init__(
        self,
        counts: dict[str, int | None],
        *,
        reason: str | None = REASON,
        fail_hook: bool = False,
    ) -> None:
        self._counts = counts
        self._reason = reason
        self._fail_hook = fail_hook
        self.seen_tables: list[str] = []

    def get_all_columns(self, table: str) -> list[SchemaColumn]:
        return [SchemaColumn(name=name, kind=Known("native")) for name in self._counts]

    def get_column_usage(self, table: str, window_days: int) -> list[ColumnReport]:
        return [
            ColumnReport(
                name=name,
                table=table,
                query_count=known_or_unknown(count, "usage not reported for this column"),
                created_on=Known(date.fromisoformat(OLD_DATE)),
            )
            for name, count in self._counts.items()
        ]

    def get_downstream_consumers(self, table: str, column: str) -> SourceValue[list[str]]:
        return Known([])

    def usage_review_reason(self, table: str) -> str | None:
        self.seen_tables.append(table)
        if self._fail_hook:
            raise RuntimeError("boom")
        return self._reason

    # Keep-alive / cleanup-list providers, only wired by the emit test so
    # every guard evaluates there. No column is held or already scheduled.
    def is_keep_alive(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)

    def get_keep_alive_tags(self, table: str, column: str) -> SourceValue[list]:
        return Known([])

    def is_on_cleanup_list(self, table: str, column: str) -> SourceValue[bool]:
        return Known(False)


def _pipeline(
    adapter: _PartialUsageAdapter,
    *,
    lineage_enabled: bool = True,
    breaker_threshold: float | None = None,
    full_providers: bool = False,
    critical_patterns: list[str] | None = None,
) -> DataPrunePipeline:
    config = DataPruneConfig(table="t", adapter={"type": "duckdb"})
    config.lineage_guard.enabled = lineage_enabled
    config.cleanup_list_guard.enabled = full_providers
    if critical_patterns is not None:
        config.critical_guard.protected_patterns = critical_patterns
    config.circuit_breaker.enabled = full_providers or breaker_threshold is not None
    if breaker_threshold is not None:
        config.circuit_breaker.max_prune_fraction = breaker_threshold
    extras: dict = {}
    if full_providers:
        extras["keep_alive_provider"] = adapter_keep_alive_provider(adapter, "duckdb")
        extras["cleanup_list_provider"] = adapter
    return DataPrunePipeline(
        usage_provider=adapter,  # type: ignore[arg-type]
        schema_provider=adapter,  # type: ignore[arg-type]
        lineage_provider=adapter,  # type: ignore[arg-type]
        config=config,
        **extras,  # type: ignore[arg-type],
    )


def _col(name: str, count: int | None) -> ColumnMetadata:
    return ColumnMetadata(name=name, table="t", query_count=count, created_date=OLD_DATE)


# ---------------------------------------------------------------------------
# Usage guard wording
# ---------------------------------------------------------------------------


def test_low_usage_reason_gets_review_reason_appended():
    guard = UsageGuard()
    result = guard.run(
        [_col("old_col", 0)],
        UsageGuardConfig(),
        context=make_guard_context(usage_review_reason=REASON),
    )
    assert result.reasons["old_col"] == f"low usage: 0 <= 2; {REASON}"
    assert result.metadata["review_reason"] == REASON


def test_absent_reason_leaves_low_usage_reason_unchanged():
    guard = UsageGuard()
    result = guard.run([_col("old_col", 0)], UsageGuardConfig(), context=make_guard_context())
    assert result.reasons["old_col"] == "low usage: 0 <= 2"
    assert "review_reason" not in result.metadata


def test_review_reason_does_not_change_unknown_or_high_usage():
    guard = UsageGuard()
    result = guard.run(
        [_col("mystery_col", None), _col("used_col", 5)],
        UsageGuardConfig(),
        context=make_guard_context(usage_review_reason=REASON),
    )
    assert [c.name for c in result.failed] == ["mystery_col", "used_col"]
    assert "usage unknown" in result.reasons["mystery_col"]
    assert REASON not in result.reasons["mystery_col"]
    assert REASON not in result.reasons["used_col"]
    # The table-level reason still records, so the card can name the routing.
    assert result.metadata["review_reason"] == REASON


def test_blank_or_non_string_reason_is_ignored():
    guard = UsageGuard()
    for raw in ("   ", 42, None):
        result = guard.run(
            [_col("old_col", 0)],
            UsageGuardConfig(),
            context=make_guard_context(usage_review_reason=raw),
        )
        assert result.reasons["old_col"] == "low usage: 0 <= 2"
        assert "review_reason" not in result.metadata


# ---------------------------------------------------------------------------
# Pipeline routing
# ---------------------------------------------------------------------------


def test_evaluated_survivors_route_to_review_never_prunable():
    adapter = _PartialUsageAdapter({"old_col": 0, "used_col": 5})
    result = _pipeline(adapter).run("t")
    assert result.prunable == []
    assert result.needs_review == ["old_col"]
    assert result.kept == ["used_col"]
    assert not result.halted
    assert adapter.seen_tables == ["t"]


def test_review_funnel_stage_names_routed_columns():
    adapter = _PartialUsageAdapter({"old_col": 0})
    result = _pipeline(adapter).run("t")
    stages = {s.name: s.columns for s in result.funnel}
    assert stages["final_needs_review"] == ["old_col"]
    assert stages["final_prunable"] == []


def test_unevaluated_lineage_fails_closed_to_kept():
    adapter = _PartialUsageAdapter({"old_col": 0})
    result = _pipeline(adapter, lineage_enabled=False).run("t")
    assert result.prunable == []
    assert result.needs_review == []
    assert result.kept == ["old_col"]


def test_unknown_usage_stays_kept_under_review_routing():
    adapter = _PartialUsageAdapter({"old_col": 0, "mystery_col": None})
    result = _pipeline(adapter).run("t")
    assert result.needs_review == ["old_col"]
    assert result.kept == ["mystery_col"]
    assert result.prunable == []


def test_absent_hook_keeps_todays_prunable_behavior():
    adapter = _PartialUsageAdapter({"old_col": 0}, reason=None)
    result = _pipeline(adapter).run("t")
    assert result.prunable == ["old_col"]
    assert result.needs_review == []
    assert result.kept == []


def _assert_broken_hook_keeps(result, *, cause_substr: str) -> None:
    """A declared but broken hook keeps survivors and records a failure."""
    assert result.prunable == []
    assert result.needs_review == []
    assert result.kept == ["old_col"]
    (failure,) = result.data_source_failures
    assert failure.check == "usage"
    assert failure.table == "t"
    assert cause_substr in failure.cause
    assert "usage_review_reason" in result.warnings


def test_blank_hook_keeps_and_records_failure():
    adapter = _PartialUsageAdapter({"old_col": 0}, reason="   ")
    _assert_broken_hook_keeps(_pipeline(adapter).run("t"), cause_substr="blank string")


def test_raising_hook_keeps_and_records_failure():
    adapter = _PartialUsageAdapter({"old_col": 0}, fail_hook=True)
    _assert_broken_hook_keeps(_pipeline(adapter).run("t"), cause_substr="RuntimeError: boom")


def test_non_string_hook_keeps_and_records_failure():
    adapter = _PartialUsageAdapter({"old_col": 0}, reason=True)  # type: ignore[arg-type]
    _assert_broken_hook_keeps(_pipeline(adapter).run("t"), cause_substr="got bool")


def _assert_broken_hook_keeps_pii(result, *, columns: list[str], cause_substr: str) -> None:
    """A broken hook keeps PII candidates too, with the cause on their cards.

    PII columns sit in review before routing, so a failure branch that
    clears only the ordinary survivors would leave them REVIEW with
    usage still reading passed.
    """
    assert result.prunable == []
    assert result.needs_review == []
    assert result.kept == columns
    (failure,) = result.data_source_failures
    assert failure.check == "usage"
    assert failure.table == "t"
    assert cause_substr in failure.cause
    assert cause_substr in result.warnings["usage_review_reason"]
    cards = {c.column.name: c for c in result.evidence_cards}
    for name in columns:
        assert cards[name].verdict == Verdict.KEEP
        check = next(c for c in cards[name].checks if c.guard == "usage_review")
        assert cause_substr in check.reason


@pytest.mark.parametrize(
    ("counts", "columns"),
    [
        ({"old_col": 0, "user_email": 0}, ["old_col", "user_email"]),
        ({"customer_email": 0, "user_phone": 0}, ["customer_email", "user_phone"]),
    ],
)
@pytest.mark.parametrize(
    ("hook", "cause_substr"),
    [
        ("raising", "RuntimeError: boom"),
        ("malformed", "got bool"),
    ],
)
def test_broken_hook_keeps_pii_candidates(counts, columns, hook, cause_substr):
    if hook == "raising":
        adapter = _PartialUsageAdapter(counts, fail_hook=True)
    else:
        adapter = _PartialUsageAdapter(counts, reason=True)  # type: ignore[arg-type]
    _assert_broken_hook_keeps_pii(
        _pipeline(adapter).run("t"), columns=columns, cause_substr=cause_substr
    )


def test_two_tables_route_independently_per_table():
    """One pipeline, two runs: the hook is asked per table, never cached."""

    class _TwoTableAdapter:
        def __init__(self) -> None:
            self.seen_tables: list[str] = []

        def get_all_columns(self, table: str):
            return [SchemaColumn(name="old_col", kind=Known("native"))]

        def get_column_usage(self, table: str, window_days: int):
            return [
                ColumnReport(
                    name="old_col",
                    table=table,
                    query_count=Known(0),
                    created_on=Known(date(2020, 1, 1)),
                )
            ]

        def get_downstream_consumers(self, table: str, column: str):
            return Known([])

        def usage_review_reason(self, table: str):
            self.seen_tables.append(table)
            return REASON if table == "a" else None

    adapter = _TwoTableAdapter()
    pipeline = _pipeline(adapter)  # type: ignore[arg-type]
    first = pipeline.run("a")
    assert first.needs_review == ["old_col"]
    assert first.prunable == []
    second = pipeline.run("b")
    assert second.prunable == ["old_col"]
    assert second.needs_review == []
    assert adapter.seen_tables == ["a", "b"]


def test_circuit_breaker_ignores_review_routed_columns():
    adapter = _PartialUsageAdapter({"old_col": 0, "older_col": 1})
    result = _pipeline(adapter, breaker_threshold=0.01).run("t")
    assert not result.halted
    assert result.needs_review == ["old_col", "older_col"]
    assert result.prunable == []
    assert result.guard_metadata["circuit_breaker"]["prunable_count"] == 0


def test_circuit_breaker_still_halts_prunable_columns_without_hook():
    adapter = _PartialUsageAdapter({"old_col": 0, "older_col": 1}, reason=None)
    result = _pipeline(adapter, breaker_threshold=0.01).run("t")
    assert result.halted
    assert result.prunable == []
    assert result.kept == ["old_col", "older_col"]


def test_routing_keeps_pii_decision_and_critical_keep():
    """Under routing, a guard-failed column keeps its own decision."""
    adapter = _PartialUsageAdapter({"user_email": 0, "user_id": 0, "old_col": 0})
    result = _pipeline(adapter, critical_patterns=[r".*_id$"]).run("t")
    assert result.needs_review == ["user_email", "old_col"]
    assert result.kept == ["user_id"]
    assert result.prunable == []
    cards = {c.column.name: c for c in result.evidence_cards}
    assert cards["user_email"].verdict == Verdict.REVIEW
    pii_decision = next(c for c in cards["user_email"].checks if c.metadata.get("final_decision"))
    assert pii_decision.guard == "pii"
    usage_decision = next(c for c in cards["old_col"].checks if c.metadata.get("final_decision"))
    assert usage_decision.guard == "usage"
    assert cards["user_id"].verdict == Verdict.KEEP


# ---------------------------------------------------------------------------
# CLI exit code on a broken hook
# ---------------------------------------------------------------------------


class _CliBrokenAdapter:
    """Fake adapter for CLI scans: explicit zeros plus a broken hook."""

    def __init__(self, hook: object) -> None:
        self._hook = hook

    def get_all_columns(self, table: str):
        return [SchemaColumn(name="old_col", kind=Known("native"))]

    def get_column_usage(self, table: str, window_days: int):
        return [
            ColumnReport(
                name="old_col",
                table=table,
                query_count=Known(0),
                created_on=Known(date(2020, 1, 1)),
            )
        ]

    def get_downstream_consumers(self, table: str, column: str):
        return Known([])

    def usage_review_reason(self, table: str):
        if isinstance(self._hook, Exception):
            raise self._hook
        return self._hook


@pytest.mark.parametrize(
    ("hook", "cause_substr"),
    [
        (RuntimeError("boom"), "RuntimeError: boom"),
        (True, "must return str | None"),
        ("   ", "blank string"),
    ],
)
def test_cli_broken_hook_exits_1(
    tmp_path: Path, monkeypatch, hook: object, cause_substr: str, cli_runner
):
    import yaml

    from dataprune.adapters import ADAPTER_REGISTRY

    instance = _CliBrokenAdapter(hook)

    class _Cls:
        adapter_api_version = 1

        @classmethod
        def from_options(cls, options, table_name=""):
            return instance

    monkeypatch.setitem(ADAPTER_REGISTRY, "databricks", _Cls)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "dataprune.yml"
    cfg.write_text(yaml.safe_dump({"adapter": {"type": "databricks"}, "tables": [{"name": "t"}]}))
    # cli_runner separates stderr on click 8.1 and 8.2+; a bare runner's
    # .stderr raises on 8.1, so assert on the separated stream.
    result = cli_runner.invoke(
        cli,
        ["scan", "--config", str(cfg), "--store", str(tmp_path / "rec.db")],
    )
    assert result.exit_code == 1, result.stderr
    assert cause_substr in result.stderr
    assert "Data-source failures" in result.stderr


class _CliPiiBrokenAdapter:
    """Fake adapter for CLI scans: PII columns plus a broken hook."""

    def __init__(self, columns: dict[str, int], hook: object) -> None:
        self._columns = columns
        self._hook = hook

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

    def usage_review_reason(self, table: str):
        if isinstance(self._hook, Exception):
            raise self._hook
        return self._hook


@pytest.mark.parametrize(
    ("columns", "hook", "cause_substr"),
    [
        ({"old_col": 0, "user_email": 0}, RuntimeError("boom"), "RuntimeError: boom"),
        ({"old_col": 0, "user_email": 0}, True, "must return str | None"),
        ({"customer_email": 0, "user_phone": 0}, RuntimeError("boom"), "RuntimeError: boom"),
        ({"customer_email": 0, "user_phone": 0}, True, "must return str | None"),
    ],
)
def test_cli_broken_hook_keeps_pii_columns(
    tmp_path: Path, monkeypatch, columns, hook: object, cause_substr: str, cli_runner
):
    import yaml

    from dataprune.adapters import ADAPTER_REGISTRY

    instance = _CliPiiBrokenAdapter(columns, hook)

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
    assert cause_substr in result.stderr
    assert "Data-source failures" in result.stderr
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("databricks", "t")
        assert stored is not None
        evidence = store.evidence_for_run(stored)
        assert evidence is not None
        cards = evidence.payload.evidence_cards
        assert {c.column.name for c in cards} == set(columns)
        for card in cards:
            assert card.verdict == Verdict.KEEP
            check = next(c for c in card.checks if c.guard == "usage_review")
            assert cause_substr in check.reason
        # A usage failure skips proposals: no recommendation is stored.
        assert store.list() == []
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Evidence card
# ---------------------------------------------------------------------------


def test_review_card_names_usage_guard_as_decision():
    adapter = _PartialUsageAdapter({"old_col": 0})
    result = _pipeline(adapter).run("t")
    (card,) = [c for c in result.evidence_cards if c.column.name == "old_col"]
    assert card.verdict == Verdict.REVIEW
    decision = next(c for c in card.checks if c.metadata.get("final_decision"))
    assert decision.guard == "usage"
    assert decision.reason == f"low usage: 0 <= 2; {REASON}"


def test_review_reason_appears_in_markdown_table():
    adapter = _PartialUsageAdapter({"old_col": 0})
    result = _pipeline(adapter).run("t")
    md = generate_markdown_report(result)
    review_row = next(line for line in md.splitlines() if line.startswith("| old_col "))
    assert f"| usage: low usage: 0 &lt;= 2; {REASON} |" in review_row


def test_approved_review_column_emits(tmp_path: Path):
    adapter = _PartialUsageAdapter({"old_col": 0})
    pipeline = _pipeline(adapter, full_providers=True)
    result = pipeline.run("t")
    assert result.needs_review == ["old_col"]
    store_path = tmp_path / "rec.db"
    seed_run(
        store_path,
        pipeline.build_run_record(result),
    )
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "old_col", schema_fingerprint="fp", run_id=pipeline.run_id)
        store.decide("duckdb", "t", "old_col", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    out = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert out.exit_code == 0, out.output
    assert 'DROP COLUMN "old_col"' in out.output


# ---------------------------------------------------------------------------
# Registration: HOOK_SPECS
# ---------------------------------------------------------------------------


def test_hook_spec_accepts_plain_instance_method():
    class Good:
        def usage_review_reason(self, table: str) -> str | None:
            return "reason"

    validate_adapter_hooks("good", Good)


def test_hook_spec_rejects_classmethod():
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks(
            "bad",
            type(
                "Bad",
                (),
                {"usage_review_reason": classmethod(lambda cls, table: "reason")},
            ),
        )


def test_hook_spec_rejects_wrong_arity():
    with pytest.raises(AdapterContractError):
        validate_adapter_hooks(
            "bad",
            type("Bad", (), {"usage_review_reason": lambda self: "reason"}),
        )

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A declared static-lineage hook that raises fails the table.

The failure is a data-source failure: the cause is recorded, the
classification falls back to classic fail-closed handling (not
static-lineage review), and the scan exits 1. An absent hook keeps
the fallback, and a hook returning a bool keeps the current
behaviour. A hook returning a non-bool is a provider failure too:
it must never read as "not static" with no failure recorded.
"""

from __future__ import annotations

import json

import pytest
from helpers import TESTS_DIR
from store_harness import SqliteStore

from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import Known, SchemaColumn
from dataprune.cli.app import cli
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.models import ColumnMetadata, Verdict
from dataprune.core.pipeline import DataPrunePipeline, Discovery

SUMMARY_HEADER = "Data-source failures"


class _Schema:
    def get_all_columns(self, table):
        return [SchemaColumn(name="a", kind=Known("native"))]


class _UsageRaising:
    def get_column_usage(self, table, window):
        return []

    def usage_is_static_lineage_only(self):
        raise RuntimeError("lineage classifier down")


class _UsageStatic:
    def get_column_usage(self, table, window):
        return []

    def usage_is_static_lineage_only(self):
        return True


def _pipeline(usage):
    return DataPrunePipeline(
        usage_provider=usage,
        schema_provider=_Schema(),
        config=DataPruneConfig(table="t"),
    )


def _discovery():
    return Discovery(
        table="t",
        all_columns=("a",),
        columns=(ColumnMetadata(name="a", table="t", query_count=None, created_date=""),),
    )


def test_static_hook_raising_records_failure_and_falls_back() -> None:
    pipeline = _pipeline(_UsageRaising())
    discovery = _discovery()
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    assert context.static_lineage_review is False
    assert review_failure is None
    assert static_failure is not None
    assert static_failure.check == "static_lineage"
    assert static_failure.table == "t"
    assert static_failure.columns == ["a"]
    assert "lineage classifier down" in static_failure.cause
    validation = pipeline.validate(discovery, context, review_failure, static_failure)
    # Classic fail-closed: the unknown column is kept, never routed to review.
    assert [c.name for c in validation.kept] == ["a"]
    assert validation.needs_review == ()
    assert any(f.check == "static_lineage" for f in validation.data_source_failures)


def test_static_hook_returning_true_still_works() -> None:
    pipeline = _pipeline(_UsageStatic())
    discovery = _discovery()
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    assert context.static_lineage_review is True
    assert static_failure is None


@pytest.mark.parametrize("answer", [None, 0, 1, "", "yes"])
def test_static_hook_returning_non_bool_records_failure_and_falls_back(answer) -> None:
    class _UsageNonBool:
        def get_column_usage(self, table, window):
            return []

        def usage_is_static_lineage_only(self):
            return answer

    pipeline = _pipeline(_UsageNonBool())
    discovery = _discovery()
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    assert context.static_lineage_review is False
    assert static_failure is not None
    assert static_failure.check == "static_lineage"
    assert static_failure.table == "t"
    assert static_failure.columns == ["a"]
    assert "expected bool" in static_failure.cause
    validation = pipeline.validate(discovery, context, review_failure, static_failure)
    assert [c.name for c in validation.kept] == ["a"]
    assert validation.needs_review == ()
    assert any(f.check == "static_lineage" for f in validation.data_source_failures)


def _prunable_discovery() -> Discovery:
    # Explicit zero usage with old native metadata: every guard
    # passes, so without the failure both columns would leave
    # validation as PRUNE ("a") and REVIEW ("user_email", PII).
    return Discovery(
        table="t",
        all_columns=("a", "user_email"),
        columns=(
            ColumnMetadata(
                name="a",
                table="t",
                query_count=0,
                created_date="2020-01-01",
                column_kind="native",
            ),
            ColumnMetadata(
                name="user_email",
                table="t",
                query_count=0,
                created_date="2020-01-01",
                column_kind="native",
            ),
        ),
    )


def _prunable_pipeline(usage) -> DataPrunePipeline:
    config = DataPruneConfig(table="t")
    config.circuit_breaker.enabled = False
    return DataPrunePipeline(
        usage_provider=usage,
        schema_provider=_Schema(),
        config=config,
    )


@pytest.mark.parametrize("mode", ["raising", "non_bool"])
def test_static_hook_failure_keeps_explicit_zero_usage_survivors(mode) -> None:
    class _UsageFailing:
        def get_column_usage(self, table, window):
            return []

        def usage_is_static_lineage_only(self):
            if mode == "raising":
                raise RuntimeError("lineage classifier down")
            return "yes"

    pipeline = _prunable_pipeline(_UsageFailing())
    discovery = _prunable_discovery()
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    assert static_failure is not None
    validation = pipeline.validate(discovery, context, review_failure, static_failure)
    assert validation.prunable == ()
    assert [c.name for c in validation.kept] == ["a", "user_email"]
    assert validation.needs_review == ()
    assert any(f.check == "static_lineage" for f in validation.data_source_failures)
    assert "static_lineage" in validation.warnings
    assert static_failure.cause in validation.warnings["static_lineage"]
    cards = pipeline.build_evidence(
        list(validation.prunable),
        list(validation.kept),
        list(validation.needs_review),
        dict(validation.guard_results),
        dict(validation.downstream_map),
        dict(validation.owner_team_map),
    )
    assert len(cards) == 2
    for card in cards:
        assert card.verdict == Verdict.KEEP
        check = next(c for c in card.checks if c.guard == "static_lineage")
        assert static_failure.cause in check.reason


def test_static_hook_absent_keeps_fallback() -> None:
    class _UsagePlain:
        def get_column_usage(self, table, window):
            return []

    pipeline = _pipeline(_UsagePlain())
    discovery = _discovery()
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    assert context.static_lineage_review is False
    assert static_failure is None


def test_both_review_hooks_failing_records_both() -> None:
    class _UsageBoth:
        def get_column_usage(self, table, window):
            return []

        def usage_review_reason(self, table):
            raise RuntimeError("review hook down")

        def usage_is_static_lineage_only(self):
            raise RuntimeError("lineage classifier down")

    pipeline = _pipeline(_UsageBoth())
    discovery = _discovery()
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    assert review_failure is not None and review_failure.check == "usage"
    assert static_failure is not None and static_failure.check == "static_lineage"
    validation = pipeline.validate(discovery, context, review_failure, static_failure)
    checks = sorted(f.check for f in validation.data_source_failures)
    assert checks == ["static_lineage", "usage"]


@pytest.fixture
def demo_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "exit_tester")
    monkeypatch.chdir(tmp_path)
    tree = TESTS_DIR.parent
    return {
        "config": str(tree / "dataprune.yml.example"),
        "store": str(tmp_path / "rec.db"),
        "tmp": tmp_path,
    }


def _scan(cli_runner, paths, args, *, store=True, export_name="runs.jsonl", no_notify=True):
    cmd = ["scan", "--adapter", "duckdb", "--config", paths["config"]]
    if no_notify:
        cmd += ["--no-notify"]
    if store:
        cmd += ["--store", paths["store"]]
    cmd += args
    out = cli_runner.invoke(cli, cmd)
    if store:
        exported = cli_runner.invoke(
            cli,
            [
                "runs",
                "export",
                "--latest",
                "--store",
                paths["store"],
                "--output",
                str(paths["tmp"] / export_name),
            ],
        )
        assert exported.exit_code == 0, exported.output
    return out.exit_code, out.stdout, out.stderr


def _record(paths, export_name="runs.jsonl"):
    lines = (paths["tmp"] / export_name).read_text().splitlines()
    assert lines, "no run record written"
    return json.loads(lines[-1])


def test_static_hook_raising_exits_1(demo_paths, monkeypatch, cli_runner):
    monkeypatch.setattr(
        DuckDBAdapter,
        "usage_is_static_lineage_only",
        lambda self: (_ for _ in ()).throw(RuntimeError("lineage classifier down")),
        raising=False,
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    assert SUMMARY_HEADER in stderr
    assert "static_lineage" in stderr
    assert "lineage classifier down" in stderr
    assert "Traceback" not in stdout + stderr
    record = _record(demo_paths)
    assert any(f["check"] == "static_lineage" for f in record["data_source_failures"])


def test_static_hook_raising_keeps_demo_prune_and_review_columns(
    demo_paths, monkeypatch, cli_runner
):
    monkeypatch.setattr(
        DuckDBAdapter,
        "usage_is_static_lineage_only",
        lambda self: (_ for _ in ()).throw(RuntimeError("lineage classifier down")),
        raising=False,
    )
    exit_code, stdout, stderr = _scan(cli_runner, demo_paths, [])
    assert exit_code == 1, stdout + stderr
    record = _record(demo_paths)
    assert any(f["check"] == "static_lineage" for f in record["data_source_failures"])
    store = SqliteStore(demo_paths["store"], read_only=True)
    try:
        stored = store.latest_run("duckdb", "synthetic_wide_table")
        assert stored is not None
        evidence = store.evidence_for_run(stored)
        assert evidence is not None
        cards = evidence.payload.evidence_cards
        assert cards
        assert {card.verdict for card in cards} == {Verdict.KEEP}
        moved = [
            card
            for card in cards
            if any(
                c.guard == "static_lineage" and "lineage classifier down" in c.reason
                for c in card.checks
            )
        ]
        assert moved
        assert store.list()
        assert all(rec.scan_verdict == "keep" for rec in store.list())
    finally:
        store.close()

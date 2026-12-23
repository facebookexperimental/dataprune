# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""dbt REVIEW-not-KEEP routing.

dbt artifacts carry lineage but no usage telemetry, so every column reports
query_count None. Before this change the usage guard auto-kept all of them
and lineage/recency never evaluated. Now usage-unknown defers to
lineage/recency on dbt scans: evaluated-clean columns route to human REVIEW
(never prunable), everything unknown stays kept (fail closed).
"""

from __future__ import annotations

import json
from pathlib import Path

from guard_contexts import make_guard_context
from helpers import fixture_path
from rich.console import Console
from strict_cli_runner import StrictCliRunner

from dataprune.adapters.dbt_adapter import DbtAdapter
from dataprune.adapters.protocols import ColumnReport, SchemaColumn, Unknown
from dataprune.cli.app import cli
from dataprune.core.clock import ScanClock
from dataprune.core.config import DataPruneConfig
from dataprune.core.guards.usage import UsageGuard, UsageGuardConfig
from dataprune.core.models import ColumnMetadata, Verdict
from dataprune.core.pipeline import DataPrunePipeline

VERSION_URL = "https://schemas.getdbt.com/dbt/manifest/v12.json"
OLD_TS = "2020-01-01 08:00UTC"


def _model(uid: str, name: str, columns: list[str], sql: str = "") -> dict:
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "columns": {c: {"name": c} for c in columns},
        "depends_on": {"nodes": []},
        "compiled_code": sql or f"select {', '.join(columns)} from upstream",
    }


def _write_project(
    tmp_path: Path,
    nodes: dict,
    child_map: dict | None = None,
    catalog_nodes: dict | None = None,
) -> DbtAdapter:
    manifest = {
        "metadata": {"dbt_schema_version": VERSION_URL},
        "nodes": nodes,
        "child_map": child_map or {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    kwargs: dict = {"manifest_path": manifest_path, "table_name": "orders"}
    if catalog_nodes is not None:
        catalog_path = tmp_path / "catalog.json"
        catalog_path.write_text(
            json.dumps(
                {
                    "metadata": {
                        "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"
                    },
                    "nodes": catalog_nodes,
                }
            )
        )
        kwargs["catalog_path"] = catalog_path
    return DbtAdapter(**kwargs)


def _old_catalog(uid: str, columns: list[str]) -> dict:
    return {
        uid: {
            "columns": {c: {"type": "VARCHAR", "index": i} for i, c in enumerate(columns)},
            "stats": {"last_modified": {"value": OLD_TS, "include": True}},
        },
    }


def _review_adapter(tmp_path: Path) -> DbtAdapter:
    """One old column, no downstream: the REVIEW path."""
    uid = "model.test.orders"
    return _write_project(
        tmp_path,
        nodes={uid: _model(uid, "orders", ["old_col"])},
        catalog_nodes=_old_catalog(uid, ["old_col"]),
    )


def _review_pipeline(adapter: DbtAdapter, lineage_enabled: bool = True) -> DataPrunePipeline:
    config = DataPruneConfig(table="orders", adapter={"type": "dbt"})
    config.lineage_guard.enabled = lineage_enabled
    config.circuit_breaker.enabled = False
    return DataPrunePipeline(
        usage_provider=adapter,
        schema_provider=adapter,
        lineage_provider=adapter,
        config=config,
    )


def _unknown(name: str = "old_col") -> ColumnMetadata:
    return ColumnMetadata(name=name, table="orders", query_count=None, created_date="")


# ---------------------------------------------------------------------------
# Capability flag
# ---------------------------------------------------------------------------


def test_dbt_adapter_declares_static_lineage_only(tmp_path: Path):
    assert _review_adapter(tmp_path).usage_is_static_lineage_only() is True


# ---------------------------------------------------------------------------
# Usage guard deferral
# ---------------------------------------------------------------------------


def test_static_flag_defers_unknown_instead_of_keeping():
    guard = UsageGuard()
    result = guard.run(
        [_unknown()], UsageGuardConfig(), context=make_guard_context(static_lineage_review=True)
    )
    assert [c.name for c in result.passed] == ["old_col"]
    assert result.failed == []
    assert result.metadata["deferred_unknown"] == ["old_col"]
    assert "never prunable on usage alone" in result.reasons["old_col"]


def test_static_warning_names_review_routing():
    guard = UsageGuard()
    result = guard.run(
        [_unknown()], UsageGuardConfig(), context=make_guard_context(static_lineage_review=True)
    )
    assert "REVIEW routing" in result.metadata["warning"]


def test_no_flag_keeps_unknown_classic_fail_closed():
    guard = UsageGuard()
    result = guard.run([_unknown()], UsageGuardConfig(), context=make_guard_context())
    assert result.passed == []
    assert [c.name for c in result.failed] == ["old_col"]
    assert "deferred_unknown" not in result.metadata


def test_explicit_zero_still_uses_threshold_in_static_mode():
    col = ColumnMetadata(name="c", table="orders", query_count=0, created_date="")
    guard = UsageGuard()
    result = guard.run(
        [col], UsageGuardConfig(), context=make_guard_context(static_lineage_review=True)
    )
    assert [c.name for c in result.passed] == ["c"]
    assert "low usage" in result.reasons["c"]


def test_capability_error_falls_back_to_fail_closed():
    class ExplodingProvider:
        def get_all_columns(self, table: str) -> list[SchemaColumn]:
            return [SchemaColumn(name="old_col")]

        def get_column_usage(self, table: str, window_days: int):
            return [
                ColumnReport(
                    name="old_col",
                    table="orders",
                    query_count=Unknown("dbt artifacts record no query usage"),
                )
            ]

        def usage_is_static_lineage_only(self) -> bool:
            raise RuntimeError("boom")

    config = DataPruneConfig(table="orders", adapter={"type": "dbt"})
    config.circuit_breaker.enabled = False
    pipeline = DataPrunePipeline(
        usage_provider=ExplodingProvider(),  # type: ignore[arg-type]
        schema_provider=ExplodingProvider(),  # type: ignore[arg-type]
        config=config,
    )
    from dataprune.core.pipeline import Discovery

    discovery = Discovery(
        table="orders",
        all_columns=("old_col",),
        columns=(_unknown(),),
    )
    context, review_failure, static_failure = pipeline.build_guard_context(
        discovery, clock=ScanClock.capture()
    )
    validation = pipeline.validate(discovery, context, review_failure, static_failure)
    assert validation.prunable == ()
    assert [c.name for c in validation.kept] == ["old_col"]


# ---------------------------------------------------------------------------
# Pipeline routing
# ---------------------------------------------------------------------------


def test_evaluated_clean_column_routes_to_review_never_prunable(tmp_path: Path):
    result = _review_pipeline(_review_adapter(tmp_path)).run("orders")
    assert result.prunable == []
    assert result.needs_review == ["old_col"]
    assert result.kept == []
    assert not result.halted


def test_review_funnel_stage_names_routed_columns(tmp_path: Path):
    result = _review_pipeline(_review_adapter(tmp_path)).run("orders")
    stages = {s.name: s.columns for s in result.funnel}
    assert stages["final_needs_review"] == ["old_col"]
    assert stages["final_prunable"] == []


REVIEW_REASON = "not read by any dbt model or exposure, check warehouse usage before removing"


def test_review_card_names_lineage_as_decision(tmp_path: Path):
    result = _review_pipeline(_review_adapter(tmp_path)).run("orders")
    (card,) = [c for c in result.evidence_cards if c.column.name == "old_col"]
    assert card.verdict == Verdict.REVIEW
    decision = next(c for c in card.checks if c.metadata.get("final_decision"))
    assert decision.guard == "lineage"
    assert decision.reason == REVIEW_REASON


def test_consumer_column_stays_kept(tmp_path: Path):
    parent = "model.test.orders"
    child = "model.test.summary"
    adapter = _write_project(
        tmp_path,
        nodes={
            parent: _model(parent, "orders", ["old_col"]),
            child: _model(child, "summary", ["old_col"], sql="select old_col from orders"),
        },
        child_map={parent: [child]},
        catalog_nodes={
            **_old_catalog(parent, ["old_col"]),
            **_old_catalog(child, ["old_col"]),
        },
    )
    result = _review_pipeline(adapter).run("orders")
    assert result.prunable == []
    assert result.needs_review == []
    assert result.kept == ["old_col"]


def _test_node(uid: str, parent: str, column: str) -> dict:
    return {
        "unique_id": uid,
        "name": uid.split(".")[-1],
        "resource_type": "test",
        "column_name": column,
        "depends_on": {"nodes": [parent]},
        "compiled_code": "",
    }


def test_test_node_alone_routes_to_review_and_lists_test(tmp_path: Path):
    """A test reference alone never blocks REVIEW, but is listed on the card."""
    parent = "model.test.orders"
    test_uid = "test.test.unique_orders_old_col.c10774a2"
    adapter = _write_project(
        tmp_path,
        nodes={
            parent: _model(parent, "orders", ["old_col"]),
            test_uid: _test_node(test_uid, parent, "old_col"),
        },
        child_map={parent: [test_uid]},
        catalog_nodes=_old_catalog(parent, ["old_col"]),
    )
    result = _review_pipeline(adapter).run("orders")
    assert result.prunable == []
    assert result.needs_review == ["old_col"]
    assert result.kept == []
    (card,) = [c for c in result.evidence_cards if c.column.name == "old_col"]
    assert test_uid in card.downstream_consumers


def test_test_plus_model_consumer_still_keeps(tmp_path: Path):
    """Real model readers still KEEP, with the test listed alongside."""
    parent = "model.test.orders"
    child = "model.test.summary"
    test_uid = "test.test.unique_orders_old_col.c10774a2"
    adapter = _write_project(
        tmp_path,
        nodes={
            parent: _model(parent, "orders", ["old_col"]),
            child: _model(child, "summary", ["old_col"], sql="select old_col from orders"),
            test_uid: _test_node(test_uid, parent, "old_col"),
        },
        child_map={parent: [child, test_uid]},
        catalog_nodes={
            **_old_catalog(parent, ["old_col"]),
            **_old_catalog(child, ["old_col"]),
        },
    )
    result = _review_pipeline(adapter).run("orders")
    assert result.needs_review == []
    assert result.kept == ["old_col"]
    (card,) = [c for c in result.evidence_cards if c.column.name == "old_col"]
    assert child in card.downstream_consumers
    assert test_uid in card.downstream_consumers


def test_unevaluated_lineage_fails_closed_to_kept(tmp_path: Path):
    result = _review_pipeline(_review_adapter(tmp_path), lineage_enabled=False).run("orders")
    assert result.prunable == []
    assert result.needs_review == []
    assert result.kept == ["old_col"]


def test_withheld_card_names_unevaluated_lineage(tmp_path: Path):
    result = _review_pipeline(_review_adapter(tmp_path), lineage_enabled=False).run("orders")
    (card,) = [c for c in result.evidence_cards if c.column.name == "old_col"]
    assert card.verdict == Verdict.KEEP
    lineage_check = next(c for c in card.checks if c.guard == "lineage")
    assert lineage_check.metadata.get("final_decision") is True
    assert "NOT EVALUATED" in lineage_check.reason


def test_unknown_recency_warns_but_allows_review(tmp_path: Path):
    """Unknown recency warns and continues to lineage; known too-new still blocks."""
    uid = "model.test.orders"
    adapter = _write_project(tmp_path, nodes={uid: _model(uid, "orders", ["old_col"])})
    result = _review_pipeline(adapter).run("orders")
    assert result.prunable == []
    assert result.needs_review == ["old_col"]
    assert result.kept == []
    assert "usage" in result.warnings
    assert "recency" in result.warnings


def test_known_too_new_still_blocks_review():
    """Absent at a valid checkpoint means too new: blocks even in static mode."""
    from types import SimpleNamespace

    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig

    col = ColumnMetadata(name="old_col", table="orders", query_count=None, created_date="")
    checkpoint = SimpleNamespace(
        columns=set(), checkpoint_as_of="2026-10-21", status="ok", warning=None, max_as_of=None
    )
    res = RecencyGuard().run(
        [col],
        RecencyGuardConfig(),
        context=make_guard_context(
            static_lineage_review=True,
            recency_checkpoint=checkpoint,
        ),
    )
    assert [c.name for c in res.failed] == ["old_col"]
    assert "too recent" in res.reasons["old_col"]


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def test_cli_enables_lineage_and_reports_review(tmp_path: Path, monkeypatch):
    # Run from an empty directory so no sample config is auto-loaded: the
    # test covers the dbt default-on path, which only triggers when the
    # config leaves lineage_guard.enabled unset.
    monkeypatch.chdir(tmp_path)
    uid = "model.test.orders"
    manifest = {
        "metadata": {"dbt_schema_version": VERSION_URL},
        "nodes": {uid: _model(uid, "orders", ["old_col"])},
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"
                },
                "nodes": _old_catalog(uid, ["old_col"]),
            }
        )
    )
    report = tmp_path / "report.md"

    runner = StrictCliRunner()
    result = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--adapter-option",
            f"catalog={str(catalog_path)}",
            "--no-notify",
            "--output",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "lineage guard enabled" in result.output
    text = report.read_text()
    assert "## Needs Review (1)" in text
    assert "REVIEW — lineage" in text
    assert REVIEW_REASON in text


def test_cli_explicit_lineage_off_warns_and_keeps(tmp_path: Path):
    """Explicit lineage opt-out stays off: warns, no REVIEW produced."""
    uid = "model.test.orders"
    manifest = {
        "metadata": {"dbt_schema_version": VERSION_URL},
        "nodes": {uid: _model(uid, "orders", ["old_col"])},
        "child_map": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        "version: 1\nadapter: {type: dbt}\ntable: orders\nlineage_guard:\n  enabled: false\n",
    )
    report = tmp_path / "report.md"

    runner = StrictCliRunner()
    result = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--config",
            str(config_path),
            "--no-notify",
            "--output",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "explicitly disabled" in result.output
    assert "REVIEW cannot be produced" in result.output
    text = report.read_text()
    assert "Needs Review" not in text


def test_lineage_enabled_explicitness_tracks_config():
    """model_fields_set distinguishes default-off from explicit-off."""
    assert "enabled" not in DataPruneConfig().lineage_guard.model_fields_set
    explicit = DataPruneConfig(table="orders", lineage_guard={"enabled": False})
    assert "enabled" in explicit.lineage_guard.model_fields_set
    assert explicit.lineage_guard.enabled is False


# ---------------------------------------------------------------------------
# Jaffle fixture end-to-end acceptance
# ---------------------------------------------------------------------------

JAFFLE = fixture_path("dbt_manifest.json")


def test_jaffle_orders_review_and_keep(tmp_path: Path):
    """Acceptance on the jaffle fixture: status/order_id REVIEW with the exact
    reason; customer_id/order_amount KEEP naming customer_summary."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(JAFFLE.read_text())
    # Unique id: bare "orders" is ambiguous (model and source share the name).
    adapter = DbtAdapter(manifest_path=manifest_path, table_name="model.jaffle_shop.orders")
    result = _review_pipeline(adapter).run("model.jaffle_shop.orders")
    assert result.prunable == []
    assert set(result.needs_review) == {"order_id", "status"}
    assert set(result.kept) == {"customer_id", "order_amount"}
    for name in ("order_id", "status"):
        (card,) = [c for c in result.evidence_cards if c.column.name == name]
        assert card.verdict == Verdict.REVIEW
        decision = next(c for c in card.checks if c.metadata.get("final_decision"))
        assert decision.guard == "lineage"
        assert decision.reason == REVIEW_REASON
    for name in ("customer_id", "order_amount"):
        (card,) = [c for c in result.evidence_cards if c.column.name == name]
        assert card.verdict == Verdict.KEEP
        lineage_check = next(c for c in card.checks if c.guard == "lineage")
        assert not lineage_check.passed
        assert "model.jaffle_shop.customer_summary" in lineage_check.reason


# ---------------------------------------------------------------------------
# REVIEW Reason in tables (user-test fix)
# ---------------------------------------------------------------------------


def test_review_reason_appears_in_console_and_markdown_tables(tmp_path: Path, capsys):
    """Lineage-REVIEW passes every guard, so tables must use the recorded
    decision check — not the first failing check (absent, rendered blank)."""
    from dataprune.core.evidence import generate_markdown_report, render_funnel_console

    result = _review_pipeline(_review_adapter(tmp_path)).run("orders")
    assert result.needs_review == ["old_col"]

    console = Console(emoji=False)
    for part in render_funnel_console(result):
        console.print(part)
    console_out = capsys.readouterr().out
    assert "Needs Review Columns" in console_out
    # Console wraps long cells, so only fragments are stable here; the
    # markdown assertion below pins the exact full Reason cell.
    assert "lineage: not read by" in console_out.replace("│", " ")

    md = generate_markdown_report(result)
    review_row = next(line for line in md.splitlines() if line.startswith("| old_col "))
    assert f"| lineage: {REVIEW_REASON} |" in review_row


def test_disabled_lineage_rewords_usage_warning_to_kept():
    guard = UsageGuard()
    ctx = make_guard_context(static_lineage_review=True, lineage_enabled=False)
    result = guard.run([_unknown()], UsageGuardConfig(), context=ctx)
    assert [c.name for c in result.passed] == ["old_col"]
    assert "REVIEW routing" not in result.metadata["warning"]
    assert "columns stay kept" in result.metadata["warning"]
    assert "stays kept" in result.reasons["old_col"]


def test_disabled_lineage_rewords_recency_warning_to_kept():
    from dataprune.core.guards.recency import RecencyGuard, RecencyGuardConfig

    guard = RecencyGuard()
    ctx = make_guard_context(static_lineage_review=True, lineage_enabled=False)
    result = guard.run([_unknown()], RecencyGuardConfig(), context=ctx)
    assert [c.name for c in result.passed] == ["old_col"]
    assert "REVIEW" not in result.metadata["warning"]
    assert "columns stay kept" in result.metadata["warning"]
    assert "stays kept" in result.reasons["old_col"]


def test_disabled_lineage_scan_warnings_say_kept(tmp_path: Path):
    uid = "model.test.orders"
    adapter = _write_project(tmp_path, nodes={uid: _model(uid, "orders", ["old_col"])})
    result = _review_pipeline(adapter, lineage_enabled=False).run("orders")
    assert result.needs_review == []
    assert result.kept == ["old_col"]
    assert "REVIEW routing" not in result.warnings["usage"]
    assert "columns stay kept" in result.warnings["usage"]
    assert "REVIEW" not in result.warnings["recency"]
    assert "columns stay kept" in result.warnings["recency"]


def test_review_reason_uses_decision_check_for_non_lineage_sources():
    """PII-routed REVIEW names the pii check, not lineage."""
    from dataprune.core.evidence import _review_reason
    from dataprune.core.models import EvidenceCard, GuardCheckDetail

    card = EvidenceCard(
        column=_unknown("ssn"),
        verdict=Verdict.REVIEW,
        checks=[
            GuardCheckDetail(guard="usage", passed=True, reason="low usage: 0 <= 2"),
            GuardCheckDetail(
                guard="pii",
                passed=False,
                reason="looks like ssn",
                metadata={"final_decision": True},
            ),
        ],
    )
    assert _review_reason(card) == "pii: looks like ssn"


def _card_section(text: str, column: str) -> str:
    start = text.index(f"### {column} —")
    rest = text[start:]
    end = rest.index("### ", 4) if rest.count("### ") > 1 else len(rest)
    return rest[:end]


def test_cli_select_star_keeps_every_column(tmp_path: Path):
    data = json.loads(JAFFLE.read_text())
    node = data["nodes"]["model.jaffle_shop.customer_summary"]
    node["compiled_code"] = 'select * from "analytics"."orders"'
    node["columns"] = {}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(data))
    report = tmp_path / "star.md"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.jaffle_shop.orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--no-notify",
            "--output",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    text = report.read_text()
    assert "not read by any dbt model or exposure" not in text
    for column in ("order_id", "customer_id", "order_amount", "status"):
        assert f"### {column} — keep" in text


def test_cli_cleanup_list_enabled_is_not_applicable_not_pass(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(JAFFLE.read_text())
    config_path = tmp_path / "dataprune.yml"
    config_path.write_text(
        "version: 1\nadapter: {type: dbt}\ntable: model.jaffle_shop.orders\n"
        "cleanup_list_guard:\n  enabled: true\n"
    )
    report = tmp_path / "report.md"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.jaffle_shop.orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--config",
            str(config_path),
            "--no-notify",
            "--output",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    text = report.read_text()
    assert "[PASS] cleanup_list" not in text
    assert "[NOT APPLICABLE] cleanup_list" in text
    assert "unknown (not in config)" in text


def test_cli_downstream_line_uses_own_lineage_result(tmp_path: Path):
    manifest_path = tmp_path / "jaffle_shop" / "target" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(JAFFLE.read_text())
    report = tmp_path / "report.md"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.jaffle_shop.orders",
            "--adapter-option",
            f"manifest={str(manifest_path)}",
            "--no-notify",
            "--output",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    text = report.read_text()
    order_card = _card_section(text, "order_id")
    assert "- Downstream: none" in order_card
    assert "NOT EVALUATED — lineage guard disabled" not in order_card
    assert "Lineage status: PASS" in order_card
    status_card = _card_section(text, "status")
    assert "NOT EVALUATED — lineage guard disabled" not in status_card

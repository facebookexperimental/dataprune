# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence-card cap controls and single-column card display."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from rich.console import Console
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _result_with_cards(n_prune: int):
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        PipelineResult,
        Verdict,
    )

    today = date.today()
    cols = [
        ColumnMetadata(
            name=f"c{i}",
            table="t",
            query_count=0,
            created_date=(today - timedelta(days=200)).isoformat(),
        )
        for i in range(n_prune)
    ]
    cards = [
        EvidenceCard(
            column=col,
            verdict=Verdict.PRUNE,
            checks=[],
            downstream_consumers=[],
            owner_team=None,
        )
        for col in cols
    ]
    return PipelineResult(
        table="t",
        total_columns=n_prune,
        funnel=[FunnelStage(name="discovered", count=n_prune, columns=[])],
        evidence_cards=cards,
        prunable=[c.name for c in cols],
        kept=[],
        needs_review=[],
    )


def test_markdown_report_default_cap_is_fifty():
    from dataprune.core.evidence import generate_markdown_report

    md = generate_markdown_report(_result_with_cards(60))
    assert "### c49 — prune" in md
    assert "### c50 — prune" not in md
    assert "more non-review cards truncated" in md


def test_markdown_report_uncapped_shows_all_cards():
    from dataprune.core.evidence import generate_markdown_report

    md = generate_markdown_report(_result_with_cards(60), card_budget=None)
    assert "### c59 — prune" in md
    assert "truncated" not in md
    assert "all review + all others" in md


def test_markdown_report_small_cap_shows_first_n():
    from dataprune.core.evidence import generate_markdown_report

    md = generate_markdown_report(_result_with_cards(60), card_budget=5)
    assert "### c4 — prune" in md
    assert "### c5 — prune" not in md
    assert "+55 more non-review cards truncated" in md


def test_scan_max_cards_and_all_cards_flags(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = StrictCliRunner()
    default = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--output",
            "default.md",
        ],
    )
    assert default.exit_code == 0, default.output
    default_md = (tmp_path / "default.md").read_text()
    assert "more non-review cards truncated" in default_md

    uncapped = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--all-cards",
            "--output",
            "all.md",
        ],
    )
    assert uncapped.exit_code == 0, uncapped.output
    all_md = (tmp_path / "all.md").read_text()
    assert "more non-review cards truncated" not in all_md
    assert all_md.count("### ") > default_md.count("### ")

    capped = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "0.5",
            "--max-cards",
            "5",
            "--output",
            "capped.md",
        ],
    )
    assert capped.exit_code == 0, capped.output
    assert "more non-review cards truncated" in (tmp_path / "capped.md").read_text()

    conflict = runner.invoke(
        cli,
        ["scan", "--all-cards", "--max-cards", "5", "--no-notify"],
    )
    assert conflict.exit_code != 0
    assert "--all-cards" in conflict.output


def _write_two_column_manifest(tmp_path: Path) -> Path:
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "columns": {
                    "old_col": {"name": "old_col"},
                    "other_col": {"name": "other_col"},
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select old_col, other_col from upstream",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_evidence_column_prints_one_card(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest = _write_two_column_manifest(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--column",
            "old_col",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "### old_col — review" in result.output
    # Guard warnings may name other columns in samples; their cards must not print.
    assert "### other_col" not in result.output


def test_scan_and_evidence_agree_on_threshold(tmp_path: Path, monkeypatch):
    """The same threshold must give the same verdict in scan and evidence."""
    monkeypatch.chdir(tmp_path)
    runner = StrictCliRunner()
    scan = runner.invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--max-prune-fraction", "0.5"],
    )
    assert scan.exit_code == 0, scan.output
    assert "Max prune fraction: 0.5" in scan.output
    assert "account_id" in " ".join(scan.output.split())

    agreed = runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--adapter",
            "duckdb",
            "--column",
            "account_id",
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert agreed.exit_code == 0, agreed.output
    assert "Max prune fraction: 0.5" in agreed.output
    assert "### account_id — prune" in agreed.output

    # Without the flag the default threshold applies and the card disagrees.
    defaulted = runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "synthetic_wide_table",
            "--adapter",
            "duckdb",
            "--column",
            "account_id",
        ],
    )
    assert defaulted.exit_code == 4, defaulted.output
    assert "Max prune fraction: 0.2" in defaulted.output


def test_evidence_store_decision_holds_column(tmp_path: Path, monkeypatch):
    """A keep-alive decision in the store holds the column in evidence."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "agreement_tester")
    manifest = _write_two_column_manifest(tmp_path)
    store = tmp_path / "dataprune.db"
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    # The decision names the canonical node ID: the alias would need
    # a manifest to resolve, and this call carries none.
    decided = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "model.test.orders",
            "--column",
            "old_col",
            "--reason",
            "contract hold",
            "--expires-at",
            "2999-01-01",
            "--store",
            str(store),
        ],
    )
    assert decided.exit_code == 0, decided.output

    kept_on_request = runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--column",
            "old_col",
            "--store",
            str(store),
        ],
    )
    assert kept_on_request.exit_code == 0, kept_on_request.output
    assert "old_col (keep)" in kept_on_request.output

    storeless = runner.invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--column",
            "old_col",
        ],
    )
    assert storeless.exit_code == 0, storeless.output
    # The fresh scan reads keep decisions from ./dataprune.db
    # read-only, so the store-less evidence run holds it too.
    assert "old_col (keep)" in storeless.output


def test_single_card_renders_markup_literally():
    """Card text is data: regexes and bracketed text must print literally."""
    import contextlib
    import io
    from datetime import date, timedelta

    from dataprune.core.evidence import render_single_card_console
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        GuardCheckDetail,
        PipelineResult,
        Verdict,
    )

    reason = "matches ^account_[a-z]+$ but not [/x] markers"
    col = ColumnMetadata(
        name="account_id",
        table="t",
        query_count=0,
        created_date=(date.today() - timedelta(days=200)).isoformat(),
    )
    card = EvidenceCard(
        column=col,
        verdict=Verdict.REVIEW,
        checks=[
            GuardCheckDetail(
                guard="critical",
                passed=False,
                reason=reason,
                metadata={"final_decision": True},
            ),
        ],
        downstream_consumers=[],
        owner_team="team",
    )
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=[])],
        evidence_cards=[card],
        prunable=[],
        kept=[],
        needs_review=["account_id"],
    )
    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_single_card_console(card, result):
            console.print(part)
    out = buf.getvalue()
    assert "^account_[a-z]+$" in out
    assert "[/x]" in out


def test_single_card_prints_held_and_warnings():
    """Kept on request columns and guard warnings explain the verdict, so they print
    under the card — but only this column's holds: other columns' holds
    would read as if they applied to it."""
    import contextlib
    import io
    from datetime import date, timedelta

    from dataprune.core.evidence import render_single_card_console
    from dataprune.core.models import (
        ColumnMetadata,
        EvidenceCard,
        FunnelStage,
        KeptOnRequestColumn,
        PipelineResult,
        Verdict,
    )

    col = ColumnMetadata(
        name="account_id",
        table="t",
        query_count=0,
        created_date=(date.today() - timedelta(days=200)).isoformat(),
    )
    card = EvidenceCard(
        column=col,
        verdict=Verdict.KEEP,
        checks=[],
        downstream_consumers=[],
        owner_team="team",
    )
    result = PipelineResult(
        table="t",
        total_columns=2,
        funnel=[FunnelStage(name="discovered", count=2, columns=[])],
        evidence_cards=[card],
        prunable=[],
        kept=["account_id"],
        needs_review=[],
        kept_on_request=[
            KeptOnRequestColumn(name="held_col", source="keep-alive", expires_at="2999-01-01"),
            KeptOnRequestColumn(name="account_id", source="keep-alive", expires_at="2999-01-01"),
        ],
        warnings={"lineage": "lineage provider unavailable"},
    )
    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_single_card_console(card, result):
            console.print(part)
    out = buf.getvalue()
    assert "held_col" not in out
    assert "Kept on request" in out
    assert "keep-alive" in out
    assert "lineage provider unavailable" in out


def test_evidence_column_unknown_exits_nonzero(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manifest = _write_two_column_manifest(tmp_path)
    result = StrictCliRunner().invoke(
        cli,
        [
            "evidence",
            "--table",
            "orders",
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--column",
            "no_such_col",
        ],
    )
    assert result.exit_code == 1
    assert "No evidence card for column 'no_such_col'" in result.output

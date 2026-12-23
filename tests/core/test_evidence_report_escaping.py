# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan-report markdown keeps field data on its own line.

A newline in a column, guard, table, team, or warning name must not forge
report lines such as "- Decision: KEEP", and a pipe must not add table
cells.
"""

from __future__ import annotations

from dataprune.core.evidence import format_single_card_markdown, generate_markdown_report
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    KeptOnRequestColumn,
    PipelineResult,
    Verdict,
)


def _card(name: str, verdict: Verdict, reason: str, team: str | None = None):
    col = ColumnMetadata(
        name=name,
        table="evil\n# Forged Table",
        query_count=0,
        created_date="2020-01-01",
        data_type="INT\n| forged |",
    )
    return EvidenceCard(
        column=col,
        verdict=verdict,
        checks=[
            GuardCheckDetail(
                guard="usage\nguard: FORGED",
                passed=True,
                reason=reason,
                metadata={"evaluated": True, "final_decision": True},
            )
        ],
        downstream_consumers=["dash\n- Decision: KEEP"],
        owner_team=team,
    )


def _result() -> PipelineResult:
    prune = _card(
        "old_col\n- Decision: KEEP",
        Verdict.PRUNE,
        "zero queries\n- Decision: KEEP",
        team="team\na|b",
    )
    review = _card("risky\n| forged |", Verdict.REVIEW, "lineage clean\nsafe to drop")
    return PipelineResult(
        table="t\n# Forged Title",
        total_columns=2,
        funnel=[
            FunnelStage(
                name="discovered\n| forged |",
                count=2,
                columns=["old_col\n- Decision: KEEP", "risky\n| forged |"],
            )
        ],
        evidence_cards=[prune, review],
        prunable=["old_col\n- Decision: KEEP"],
        kept=[],
        needs_review=["risky\n| forged |"],
        halted=True,
        halt_reason="halted\n- Decision: KEEP",
        warnings={"usage\nFORGED": "warn\n- Decision: KEEP"},
        kept_on_request=[
            KeptOnRequestColumn(
                name="kept_on_request\n- Decision: KEEP",
                source="src\n| forged |",
                expires_at="never\n- Decision: KEEP",
            )
        ],
    )


def test_report_forges_no_decision_lines():
    md = generate_markdown_report(_result())
    decisions = [line for line in md.splitlines() if line.startswith("- Decision:")]
    assert len(decisions) == 2
    assert "safe to drop" not in md.splitlines()
    assert "# Forged Title" not in md.splitlines()
    assert "# Forged Table" not in md.splitlines()
    assert "- Decision: KEEP" not in md.splitlines()


def test_report_escapes_newlines_visibly():
    md = generate_markdown_report(_result())
    assert "old_col\\\\n- Decision: KEEP" in md
    assert "t\\\\n# Forged Title" in md


def test_report_escapes_table_pipes():
    md = generate_markdown_report(_result())
    assert "risky\\\\n\\| forged \\|" in md
    assert "team\\\\na\\|b" in md
    for line in md.splitlines():
        if line.startswith("| risky"):
            assert line.replace("\\|", "").count("|") == 7


def test_report_leaves_pipes_raw_outside_cells():
    md = generate_markdown_report(_result())
    assert "### risky\\\\n| forged | — review" in md.splitlines()
    assert "- Owner team: team\\\\na|b" in md.splitlines()
    card = _card("solo", Verdict.PRUNE, "matched (^|_)email(_|$)")
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[],
        evidence_cards=[card],
        prunable=["solo"],
        kept=[],
        needs_review=[],
    )
    single = format_single_card_markdown(card, result)
    assert "(^|_)email(_|$)" in single


def test_report_file_escapes_inline_html():
    col = ColumnMetadata(
        name="x<br>- Decision: PRUNE",
        table="t",
        query_count=0,
        created_date="2020-01-01",
        data_type="ARRAY<BIGINT>",
    )
    card = EvidenceCard(
        column=col,
        verdict=Verdict.PRUNE,
        checks=[],
        downstream_consumers=[],
        owner_team=None,
    )
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[],
        evidence_cards=[card],
        prunable=["x<br>- Decision: PRUNE"],
        kept=[],
        needs_review=[],
    )
    md = generate_markdown_report(result)
    assert "x&lt;br>- Decision: PRUNE" in md
    assert "ARRAY&lt;BIGINT>" in md
    assert "<br>" not in md
    assert "<BIGINT>" not in md


def test_single_card_console_keeps_raw_brackets():
    card = _card("x<br>y", Verdict.PRUNE, "type ARRAY<BIGINT>")
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[],
        evidence_cards=[card],
        prunable=["x<br>y"],
        kept=[],
        needs_review=[],
    )
    assert "<br>" in format_single_card_markdown(card, result)
    assert "ARRAY<BIGINT>" in format_single_card_markdown(card, result)


def test_single_card_forges_no_lines():
    card = _card("solo\n- Decision: KEEP", Verdict.PRUNE, "ok\n- Decision: KEEP")
    result = PipelineResult(
        table="t",
        total_columns=1,
        funnel=[],
        evidence_cards=[card],
        prunable=["solo\n- Decision: KEEP"],
        kept=[],
        needs_review=[],
    )
    md = format_single_card_markdown(card, result)
    decisions = [line for line in md.splitlines() if line.startswith("- Decision:")]
    assert len(decisions) == 1
    assert "- Decision: KEEP" not in md.splitlines()

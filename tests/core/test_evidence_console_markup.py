# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence console tables render user data literally, never as markup."""

from __future__ import annotations

import contextlib
import io

import pytest
from helpers import HOSTILE_MARKUP, _sections, _shown
from rich.console import Console

from dataprune.core.evidence import render_funnel_console, render_single_card_console
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    KeptOnRequestColumn,
    PipelineResult,
    Verdict,
)

HOSTILE_CONTROLS = ["x\ny", "\x1b[31mx", "a\u2028b"]

SECTION_MARKERS = [
    "DataPrune Scan Results",
    "HALTED",
    "Funnel Report",
    "Kept on request",
    "Guard Warnings",
    "Prunable Columns",
    "Needs Review Columns",
    "Already Scheduled Columns",
    "Summary:",
]


def _hostile_result(
    name: str, *, halted: bool = False, warn_key: str = "lineage"
) -> PipelineResult:
    col = ColumnMetadata(
        name=name,
        table=f"t{name}",
        query_count=0,
        created_date="2024-01-01",
        data_type="VARCHAR",
        owner="team",
    )
    prune_card = EvidenceCard(
        column=col,
        verdict=Verdict.PRUNE,
        checks=[],
        owner_team=f"team{name}",
    )
    review_card = EvidenceCard(
        column=col,
        verdict=Verdict.REVIEW,
        checks=[
            GuardCheckDetail(
                guard="lineage",
                passed=True,
                reason=f"why{name}",
                metadata={"final_decision": True},
            )
        ],
        owner_team=f"team{name}",
    )
    return PipelineResult(
        table=f"t{name}",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=[name])],
        evidence_cards=[prune_card, review_card],
        prunable=[name],
        kept=[],
        needs_review=[name],
        halted=halted,
        halt_reason=f"halt{name}" if halted else None,
        warnings={warn_key: f"warn{name}"},
        kept_on_request=[
            KeptOnRequestColumn(name=name, source="keep-alive", expires_at=f"exp{name}")
        ],
    )


def _rendered(result: PipelineResult) -> str:
    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_funnel_console(result):
            console.print(part)
    return buf.getvalue()


def test_console_renderers_return_renderables_without_printing() -> None:
    """Core returns renderables: calling the renderers writes nothing."""
    from rich.console import ConsoleRenderable

    result = _hostile_result("col")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        funnel_parts = render_funnel_console(result)
        card_parts = render_single_card_console(result.evidence_cards[0], result)
    assert buf.getvalue() == ""
    assert funnel_parts and card_parts
    assert all(isinstance(part, ConsoleRenderable) for part in funnel_parts + card_parts)


def _scheduled_result(name: str) -> PipelineResult:
    col = ColumnMetadata(
        name=name,
        table=f"t{name}",
        query_count=0,
        created_date="2024-01-01",
        data_type="VARCHAR",
        owner="team",
    )
    card = EvidenceCard(
        column=col,
        verdict=Verdict.ALREADY_SCHEDULED,
        checks=[
            GuardCheckDetail(
                guard="cleanup_list",
                passed=False,
                reason=f"why{name}",
                metadata={"scheduled_source": f"src{name}"},
            )
        ],
        owner_team=f"team{name}",
    )
    return PipelineResult(
        table=f"t{name}",
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=[name])],
        evidence_cards=[card],
        prunable=[],
        kept=[],
        needs_review=[],
        already_scheduled=[name],
    )


def test_funnel_tables_say_owner_team() -> None:
    """The scan tables header matches the glossary and the evidence card: Owner team."""
    rendered = _rendered(_hostile_result("x"))
    assert "Owner team" in rendered
    assert "Owning team" not in rendered


def test_markdown_report_tables_say_owner_team() -> None:
    """The markdown report tables header matches the glossary: Owner team."""
    from dataprune.core.evidence import generate_markdown_report

    report = generate_markdown_report(_hostile_result("x"))
    assert "Owner team" in report
    assert "Owning team" not in report


def test_funnel_renders_emoji_code_literally() -> None:
    parts = _sections(_rendered(_hostile_result("x:id:y")), SECTION_MARKERS)
    assert "x:id:y" in parts["Funnel Report"]


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_funnel_renders_hostile_fields_literally(name: str) -> None:
    parts = _sections(_rendered(_hostile_result(name)), SECTION_MARKERS)
    shown = _shown(name)
    assert shown in parts["DataPrune Scan Results"]
    assert shown in parts["Funnel Report"]
    assert shown in parts["Prunable Columns"]
    assert shown in parts["Needs Review Columns"]
    assert f"why{shown}" in parts["Needs Review Columns"]
    assert f"team{shown}" in parts["Prunable Columns"]
    assert shown in parts["Kept on request"]
    assert f"exp{shown}" in parts["Kept on request"]
    assert f"warn{shown}" in parts["Guard Warnings"]


@pytest.mark.parametrize("key", HOSTILE_MARKUP)
def test_funnel_renders_hostile_warning_key_literally(key: str) -> None:
    parts = _sections(_rendered(_hostile_result("col", warn_key=key)), SECTION_MARKERS)
    assert _shown(key) in parts["Guard Warnings"]


@pytest.mark.parametrize("key", HOSTILE_MARKUP)
def test_single_card_renders_hostile_warning_key_literally(key: str) -> None:
    result = _hostile_result("col", warn_key=key)
    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_single_card_console(result.evidence_cards[0], result):
            console.print(part)
    assert _shown(key) in _sections(buf.getvalue(), SECTION_MARKERS)["Guard Warnings"]


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_halt_panel_renders_hostile_reason_literally(name: str) -> None:
    parts = _sections(_rendered(_hostile_result(name, halted=True)), SECTION_MARKERS)
    assert f"halt{_shown(name)}" in parts["HALTED"]


@pytest.mark.parametrize("name", HOSTILE_CONTROLS)
def test_funnel_escapes_control_characters(name: str) -> None:
    out = _rendered(_hostile_result(name))
    assert "\x1b" not in out
    assert "\u2028" not in out
    if name == "x\ny":
        assert "x\\ny" in out
    elif name == "\x1b[31mx":
        assert "\\u001b" in out
    else:
        assert "\\u2028" in out
    halted = _sections(_rendered(_hostile_result(name, halted=True)), SECTION_MARKERS)["HALTED"]
    assert "\x1b" not in halted
    assert "\u2028" not in halted
    if name == "x\ny":
        assert "x\\ny" in halted
    elif name == "\x1b[31mx":
        assert "\\u001b" in halted
    else:
        assert "\\u2028" in halted


@pytest.mark.parametrize("name", HOSTILE_MARKUP)
def test_scheduled_table_renders_hostile_fields_literally(name: str) -> None:
    parts = _sections(_rendered(_scheduled_result(name)), SECTION_MARKERS)
    table = parts["Already Scheduled Columns"]
    shown = _shown(name)
    assert shown in table
    assert f"team{shown}" in table
    assert f"src{shown}" in table
    assert "\x1b" not in table


def test_funnel_sections_render_in_category_order() -> None:
    """The funnel report prints before the verdict tables, in verdict order.

    Prunable, needs-review and already-scheduled tables follow the
    funnel table in that order, then the summary; funnel stages
    print in funnel order within the funnel table.
    """
    col = ColumnMetadata(
        name="col",
        table="t",
        query_count=0,
        created_date="2024-01-01",
        data_type="VARCHAR",
        owner="team",
    )
    cards = [
        EvidenceCard(column=col, verdict=verdict, checks=[], owner_team="team")
        for verdict in (Verdict.PRUNE, Verdict.REVIEW, Verdict.ALREADY_SCHEDULED)
    ]
    result = PipelineResult(
        table="t",
        total_columns=3,
        funnel=[
            FunnelStage(name="discovered", count=3, columns=[]),
            FunnelStage(name="usage_passed", count=2, columns=[]),
            FunnelStage(name="final_prunable", count=1, columns=[]),
        ],
        evidence_cards=cards,
        prunable=["col"],
        kept=[],
        needs_review=["col"],
        already_scheduled=["col"],
    )
    out = _rendered(result)
    positions = [
        out.index(marker)
        for marker in (
            "Funnel Report",
            "Prunable Columns",
            "Needs Review Columns",
            "Already Scheduled Columns",
            "Summary:",
        )
    ]
    assert positions == sorted(positions)
    funnel = out[positions[0] : positions[1]]
    stage_positions = [
        funnel.index(name) for name in ("discovered", "usage_passed", "final_prunable")
    ]
    assert stage_positions == sorted(stage_positions)


def test_evidence_consoles_disable_emoji(capsys: pytest.CaptureFixture[str]) -> None:
    from dataprune.cli.output import console

    # The shared console renders emoji shortcodes literally, never
    # expanded: evidence rendering goes through it, not its own.
    console.print(":heart:")
    assert ":heart:" in capsys.readouterr().out


@pytest.mark.parametrize("name", HOSTILE_MARKUP + HOSTILE_CONTROLS)
def test_single_card_renders_hostile_column(name: str) -> None:
    result = _hostile_result(name)
    card = result.evidence_cards[0]
    buf = io.StringIO()
    console = Console(emoji=False)
    with contextlib.redirect_stdout(buf):
        for part in render_single_card_console(card, result):
            console.print(part)
    out = buf.getvalue()
    assert "\x1b" not in out
    assert "\u2028" not in out
    border = out.splitlines()[0]
    if name in HOSTILE_MARKUP:
        assert _shown(name) in border
        parts = _sections(out, SECTION_MARKERS)
        assert _shown(name) in parts["Kept on request"]
        assert f"exp{_shown(name)}" in parts["Kept on request"]
        assert f"warn{_shown(name)}" in parts["Guard Warnings"]
    elif name == "x\ny":
        assert "x\\ny" in border
    elif name == "\x1b[31mx":
        assert "\\u001b" in border
    else:
        assert "\\u2028" in border

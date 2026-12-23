# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Each report field in each guard state keeps the report's structure.

A hostile value must not add lines, headings, decision lines, check
lines, or table cells versus the same report with benign values.
"""

from __future__ import annotations

import pytest
from cmarkgfm import markdown_to_html
from markdown_it import MarkdownIt

from dataprune.core.evidence import generate_markdown_report
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    GuardCheckDetail,
    KeptOnRequestColumn,
    PipelineResult,
    Verdict,
)

SEPARATORS = {
    "LF": "\n",
    "CR": "\r",
    "LS": "\u2028",
    "PS": "\u2029",
    "NEL": "\u0085",
    "C1": "\u0080",
    "ESC": "\x1b",
    "VT": "\x0b",
    "DEL": "\x7f",
}

INJECTION = "DROP TABLE users; --"

CHECK_FIELDS = ["col_name", "table", "data_type", "team", "downstream", "guard", "reason"]
EXTRA_FIELDS = [
    "halt_reason",
    "warn_key",
    "warn_value",
    "funnel_stage",
    "funnel_col",
    "held_name",
    "held_source",
    "held_expires",
]
STATES = ["pass", "fail", "not_evaluated", "not_applicable", "unavailable", "skipped", "absent"]


def _metadata(state: str) -> dict:
    if state == "pass":
        return {"evaluated": True}
    if state == "fail":
        return {"evaluated": True}
    if state == "not_evaluated":
        return {"evaluated": False}
    if state == "not_applicable":
        return {"evaluated": True, "applicable": False}
    if state == "unavailable":
        return {"evaluated": True, "unavailable": True}
    if state == "skipped":
        return {"evaluated": False, "skip_reason": "earlier_guard"}
    raise AssertionError(f"no metadata for {state}")


def _result(field: str, value: str, state: str) -> PipelineResult:
    guard = value if field == "guard" else "usage"
    reason = value if field == "reason" else "zero queries"
    # The hostile check leads so it decides REVIEW/KEEP verdicts; lineage
    # shares the case state so its status lines render the hostile reason.
    lineage_reason = value if field == "reason" else "lineage clean"
    checks = (
        []
        if state == "absent"
        else [
            GuardCheckDetail(
                guard=guard,
                passed=state != "fail",
                reason=reason,
                metadata=_metadata(state),
            ),
            GuardCheckDetail(
                guard="lineage",
                passed=state != "fail",
                reason=lineage_reason,
                metadata=_metadata(state),
            ),
            GuardCheckDetail(
                guard="keep_alive",
                passed=state != "fail",
                reason=value if field == "reason" else "keep-alive clean",
                metadata=_metadata(state),
            ),
        ]
    )
    downstream = [value] if field == "downstream" else ["dash"]
    team = value if field == "team" else "data-eng"
    dtype = value if field == "data_type" else "INT"
    table = value if field == "table" else "t"

    def card(name: str, verdict: Verdict) -> EvidenceCard:
        col = ColumnMetadata(
            name=value if field == "col_name" else name,
            table=table,
            query_count=0,
            created_date="2020-01-01",
            data_type=dtype,
        )
        return EvidenceCard(
            column=col,
            verdict=verdict,
            checks=list(checks),
            downstream_consumers=list(downstream),
            owner_team=team,
        )

    prune = card("old_col", Verdict.PRUNE)
    review = card("risky_col", Verdict.REVIEW)
    keep = card("live_col", Verdict.KEEP)
    funnel_col = value if field == "funnel_col" else "old_col"
    return PipelineResult(
        table=table,
        total_columns=3,
        funnel=[
            FunnelStage(
                name=value if field == "funnel_stage" else "discovered",
                count=3,
                columns=[funnel_col, "risky_col"],
            )
        ],
        evidence_cards=[prune, review, keep],
        prunable=["old_col"],
        kept=["live_col"],
        needs_review=["risky_col"],
        halted=field == "halt_reason",
        halt_reason=value if field == "halt_reason" else None,
        warnings=(
            {value: "note"}
            if field == "warn_key"
            else {"usage": value}
            if field == "warn_value"
            else {}
        ),
        kept_on_request=[
            KeptOnRequestColumn(
                name=value if field == "held_name" else "held_col",
                source=value if field == "held_source" else "keep_alive",
                expires_at=value if field == "held_expires" else None,
            )
        ],
    )


def _structure(md: str) -> tuple:
    lines = md.splitlines()
    rows = tuple(line.replace("\\|", "").count("|") for line in lines if line.startswith("|"))
    return (
        len(lines),
        sum(1 for line in lines if line.startswith("#")),
        sum(1 for line in lines if line.startswith("- Decision:")),
        sum(1 for line in lines if line.startswith("  - [")),
        rows,
    )


def _benign(field: str, state: str) -> str:
    benign = {
        "col_name": "old_col",
        "table": "t",
        "data_type": "INT",
        "team": "data-eng",
        "downstream": "dash",
        "guard": "usage",
        "reason": "zero queries",
        "halt_reason": "breaker tripped",
        "warn_key": "usage",
        "warn_value": "note",
        "funnel_stage": "discovered",
        "funnel_col": "old_col",
        "held_name": "held_col",
        "held_source": "keep_alive",
        "held_expires": "no expiry",
    }
    return generate_markdown_report(_result(field, benign[field], state))


COMBOS = [
    (field, state)
    for field in CHECK_FIELDS + EXTRA_FIELDS
    for state in STATES
    if not (state == "absent" and field in ("guard", "reason"))
]


def _assert_renders_no_live_syntax(md: str) -> None:
    """Parsed report holds no links, images, or HTML, nested or not."""
    stack = list(MarkdownIt().parse(md))
    while stack:
        token = stack.pop()
        assert token.type not in ("link_open", "image", "html_inline", "html_block"), md
        stack.extend(token.children or ())
    html = markdown_to_html(md)
    assert "<a" not in html and "<img" not in html, html


@pytest.mark.parametrize("value", ["![x](https://e/x.png)", "[t](http://e)", "x`<br>y"])
@pytest.mark.parametrize(("field", "state"), COMBOS)
def test_hostile_field_renders_no_live_syntax(field: str, state: str, value: str):
    md = generate_markdown_report(_result(field, value, state))
    _assert_renders_no_live_syntax(md)


@pytest.mark.parametrize(("field", "state"), COMBOS)
def test_hostile_field_keeps_structure(field: str, state: str):
    for sep_name in sorted(SEPARATORS):
        payload = f"evil{SEPARATORS[sep_name]}{INJECTION}|tail"
        hostile = generate_markdown_report(_result(field, payload, state))
        assert _structure(hostile) == _structure(_benign(field, state)), sep_name
        assert payload not in hostile, sep_name
        assert not any(c != "\n" and (ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F) for c in hostile), (
            sep_name,
            repr(hostile),
        )

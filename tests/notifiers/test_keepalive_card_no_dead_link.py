# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The keep-alive card must not ship a fallback link.

Before the fix, the card's unconfigured branch emitted a "How to keep a column"
button. Its original target was a hard-coded repo URL that does not
exist; repointing it at the real repo trips the public-artifact guard
instead. There is no correct target: DataPrune is a library, so where its docs
live depends on who deployed it.

The fix is to emit no button when `gchat_action_url_base` is unset and let the
CLI example in the card text carry the push-back route.

`test_no_button_when_action_url_base_unset` and
`test_unconfigured_card_has_no_external_links` fail before the fix.
"""

from __future__ import annotations

from dataprune.core.models import ColumnMetadata, EvidenceCard, PipelineResult, Verdict
from dataprune.notifiers.builtins import GChatNotifier

ACTION_BASE = "https://keepalive.example.internal/new"


def _make_result() -> PipelineResult:
    cards = [
        EvidenceCard(
            column=ColumnMetadata(
                name=name,
                table="events_wide",
                query_count=0,
                created_date="2020-01-01",
                data_type="VARCHAR",
                owner="team-ads",
            ),
            verdict=Verdict.PRUNE,
            checks=[],
            downstream_consumers=[],
            owner_team="team-ads",
        )
        for name in ("col_a", "col_b", "col_c")
    ]
    return PipelineResult(
        table="events_wide",
        total_columns=10,
        funnel=[],
        evidence_cards=cards,
        prunable=[c.column.name for c in cards],
        kept=[],
        needs_review=[],
        halted=False,
    )


def _sections(cards: list[dict]) -> list[dict]:
    return [sec for card in cards for sec in card["card"]["sections"]]


def _widgets(cards: list[dict]) -> list[dict]:
    return [w for sec in _sections(cards) for w in sec["widgets"]]


def _buttons(cards: list[dict]) -> list[dict]:
    return [b for w in _widgets(cards) if "buttonList" in w for b in w["buttonList"]["buttons"]]


def _urls(cards: list[dict]) -> list[str]:
    return [b["onClick"]["openLink"]["url"] for b in _buttons(cards)]


def _paragraphs(cards: list[dict]) -> str:
    return "\n".join(w["textParagraph"]["text"] for w in _widgets(cards) if "textParagraph" in w)


# --- the dead link itself ---


def test_no_card_contains_a_hard_coded_github_url():
    """No hard-coded github.com URL may appear in any card, configured or not.

    Where the docs live depends on who deployed the library, so a card
    must never hard-code a repo URL; every button URL comes from the
    configured action base.
    """
    result = _make_result()
    for base in (None, ACTION_BASE):
        cards = GChatNotifier("https://hooks.example/x", action_url_base=base)._build_gchat_cards(
            result,
        )
        for url in _urls(cards):
            assert "github.com" not in url, f"hard-coded repo URL in card: {url}"
        assert "github.com" not in _paragraphs(cards)


def test_no_button_when_action_url_base_unset():
    """Fails before the fix: the fallback button appears here."""
    cards = GChatNotifier("https://hooks.example/x", action_url_base=None)._build_gchat_cards(
        _make_result(),
    )
    assert _buttons(cards) == [], f"unconfigured card must carry no button, got {_buttons(cards)}"


# --- the card is still valid and still actionable ---


def test_unconfigured_card_is_valid_and_names_the_cli_route():
    """No empty sections, and the CLI push-back route survives the button's removal."""
    cards = GChatNotifier("https://hooks.example/x", action_url_base=None)._build_gchat_cards(
        _make_result(),
    )
    assert cards, "no card produced"
    sections = _sections(cards)
    assert sections, "card has no sections"
    for sec in sections:
        assert sec["widgets"], f"section {sec.get('header')!r} would render empty"

    action = [s for s in sections if "keep-alive" in s.get("header", "")]
    assert len(action) == 1, (
        f"expected one keep-alive section, got {[s.get('header') for s in sections]}"
    )
    text = "\n".join(
        w["textParagraph"]["text"] for w in action[0]["widgets"] if "textParagraph" in w
    )
    assert "dataprune hold add" in text, f"CLI route missing from action section: {text}"
    assert "--reason" in text
    assert "--expires-at" in text


def test_unconfigured_payload_is_serialisable_and_keeps_cards():
    """The card must survive _build_gchat_payload rather than silently falling back to text."""
    import json

    payload, notes = GChatNotifier(
        "https://hooks.example/x", action_url_base=None
    )._build_gchat_payload(
        _make_result(),
    )
    assert "cardsV2" in payload, f"card build fell back to text-only: {payload}"
    assert notes == []
    json.dumps(payload)


# --- the configured path is untouched ---


def test_configured_base_still_builds_per_column_buttons():
    result = _make_result()
    cards = GChatNotifier(
        "https://hooks.example/x",
        action_url_base=ACTION_BASE,
    )._build_gchat_cards(result)

    labels = [b["text"] for b in _buttons(cards)]
    for col in result.prunable:
        assert f"Keep {col}" in labels, f"missing per-column button for {col}: {labels}"
    assert "Add keep-alive (docs)" in labels

    urls = _urls(cards)
    assert urls, "configured card lost its buttons"
    assert all(u.startswith(ACTION_BASE) for u in urls), urls

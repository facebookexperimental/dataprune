# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Owner-team grouping for routed notifications: pure functions, no sends."""

from __future__ import annotations

import pytest

from dataprune.core.config import route_team
from dataprune.core.models import ColumnMetadata, EvidenceCard, PipelineResult, Verdict
from dataprune.notifiers.builtins import SlackNotifier, TeamColumns, columns_by_team
from dataprune.notifiers.protocol import owner_team_by_column


def _card(name: str, team: str | None, verdict: Verdict = Verdict.PRUNE) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table="t", query_count=0, created_date="2020-01-01", data_type="INT"
        ),
        verdict=verdict,
        checks=[],
        owner_team=team,
    )


def _result(prunable: dict[str, str | None], review: dict[str, str | None] | None = None):
    review = review or {}
    cards = [_card(n, t) for n, t in prunable.items()]
    cards += [_card(n, t, Verdict.REVIEW) for n, t in review.items()]
    return PipelineResult(
        table="t",
        total_columns=len(cards) + 3,
        evidence_cards=cards,
        prunable=list(prunable),
        kept=["k1", "k2", "k3"],
        needs_review=list(review),
        halted=False,
    )


@pytest.mark.parametrize(
    ("owner", "expected"),
    [
        ("analytics", "analytics"),
        ("  analytics  ", "analytics"),
        ("analytics (config)", "analytics"),
        (None, None),
        ("", None),
        ("unknown", None),
        ("Unknown", None),
        ("unknown (not in config)", None),
        ("unknown (owner lookup failed: timeout)", None),
        ("unknown_team_name", "unknown_team_name"),
        ("unknown_team", None),
        ("unknown_oncall", None),
        ("Unknown_Team (config)", None),
        ("N/A", None),
        ("none", None),
        ("NULL", None),
        ("TBD", None),
        ("-", None),
        ("NA", "NA"),
    ],
)
def test_route_team(owner, expected):
    assert route_team(owner) == expected


def test_columns_by_team_groups_case_insensitively_and_merges_config_source():
    result = _result(
        {"a": "Analytics", "b": "analytics (config)", "c": "data-platform", "d": None},
        {"r": "analytics", "s": "unknown (owner lookup failed: boom)"},
    )
    groups = columns_by_team(result)
    assert [g.team for g in groups] == ["Analytics", "data-platform", None]
    assert groups[0] == TeamColumns("Analytics", ["a", "b"], ["r"])
    assert groups[1] == TeamColumns("data-platform", ["c"], [])
    assert groups[2] == TeamColumns(None, ["d"], ["s"])


def test_columns_by_team_names_a_team_by_its_first_spelling_whatever_the_order():
    owners = {"a": "analytics", "b": "Analytics (config)", "c": "ANALYTICS"}
    for ordered in (owners, dict(reversed(owners.items()))):
        (group,) = columns_by_team(_result(ordered))
        assert group.team == "ANALYTICS"


def test_columns_by_team_uses_a_given_name_for_a_team():
    (group,) = columns_by_team(_result({"a": "analytics"}), {"analytics": "Analytics-Team"})
    assert group == TeamColumns("Analytics-Team", ["a"], [])


def test_columns_by_team_never_drops_or_duplicates_a_column():
    result = _result({f"p{i}": f"team{i % 3}" for i in range(10)}, {"r": None})
    groups = columns_by_team(result)
    flat = [c for g in groups for c in (*g.prunable, *g.needs_review)]
    assert sorted(flat) == sorted([*result.prunable, *result.needs_review])
    assert len(flat) == len(set(flat))


def test_columns_without_a_card_are_unknown():
    result = _result({"a": "analytics"})
    result.prunable.append("orphan")
    assert columns_by_team(result)[-1] == TeamColumns(None, ["orphan"], [])


def test_scoped_slack_text_lists_only_the_team_columns():
    result = _result({"a": "analytics", "b": "data-platform"}, {"r": "analytics"})
    scope = columns_by_team(result)[0]
    text = SlackNotifier("https://hooks.example/x")._build_slack_text(result, scope)
    assert "team `analytics`" in text
    assert "Prunable: 1 | Review: 1 | Table columns: 6" in text
    assert "Prunable columns: a\n" in text
    assert "Needs Review: r" in text
    assert "(analytics)" not in text.split("\n", 1)[1], "the header already names the team"


def test_scoped_slack_text_escapes_the_team_and_columns():
    result = _result({"<!here>": "<!channel>"})
    text = SlackNotifier("https://hooks.example/x")._build_slack_text(
        result, columns_by_team(result)[0], note="No route for <!everyone>"
    )
    assert "<!" not in text
    assert "team `&lt;!channel&gt;`" in text
    assert "Prunable columns: &lt;!here&gt;" in text


def test_scoped_slack_text_truncates_per_team_and_shows_halt_and_note():
    result = _result({f"c{i}": "analytics" for i in range(25)})
    result.halted = True
    result.halt_reason = "breaker"
    text = SlackNotifier("https://hooks.example/x")._build_slack_text(
        result, columns_by_team(result)[0], note="No route for team analytics"
    )
    assert "... (+5 more)" in text
    assert ":rotating_light: *HALTED*: breaker" in text
    assert ":warning: No route for team analytics" in text


def test_unscoped_slack_text_is_unchanged():
    result = _result({"a": "analytics"}, {"r": None})
    assert SlackNotifier("https://hooks.example/x")._build_slack_text(result) == (
        "*DataPrune Scan* — `t`\n"
        "Total: 5 | Prunable: 1 | Kept: 3 | Review: 1\n"
        "Prunable columns: a (analytics)\n"
        "Needs Review: r (unknown (not in config))"
    )


def test_scoped_slack_text_without_a_team_is_labelled_unrouted():
    result = _result({"a": None})
    text = SlackNotifier("https://hooks.example/x")._build_slack_text(
        result, TeamColumns(None, ["a"])
    )
    assert "team `unrouted`" in text
    assert "a (unknown (not in config))" in text, "unrouted columns keep their owner label"


def test_owner_team_by_column_gives_each_column_the_team_routes_match():
    result = _result(
        {"a": "analytics (config)", "b": "unknown (owner lookup failed: timeout)", "c": None},
        review={"d": "growth"},
    )
    assert owner_team_by_column(result) == {"a": "analytics", "b": None, "c": None, "d": "growth"}


def test_owner_team_by_column_agrees_with_team_grouping():
    result = _result(
        {"a": "Analytics", "b": "analytics (config)", "c": "unknown (not in config)"},
        review={"d": "growth", "e": None},
    )
    result.prunable.append("no_card")
    owners = owner_team_by_column(result)
    for group in columns_by_team(result):
        expected = group.team.casefold() if group.team is not None else None
        for column in (*group.prunable, *group.needs_review):
            owner = owners.get(column)
            assert (owner.casefold() if owner is not None else None) == expected, column

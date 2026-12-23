# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""notification.routes: each owner team's columns go to its own destination."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml
from helpers import register_test_notifier
from pydantic import ValidationError
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.config import NotificationConfig
from dataprune.core.models import ColumnMetadata, EvidenceCard, PipelineResult, Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.notifiers.builtins import get_notifier, notify_all, resolve_route_options
from dataprune.notifiers.protocol import (
    BaseNotifier,
    EmptyNotifierOptions,
    NotifierEntry,
    NotifyError,
    NotifyNoTeamDestination,
)

URLS = {
    "ANALYTICS_HOOK": "https://hooks.example/analytics-secret",
    "PLATFORM_HOOK": "https://hooks.example/platform-secret",
    "FALLBACK_HOOK": "https://hooks.example/fallback-secret",
}


def _card(name: str, team: str | None, verdict: Verdict) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table="t1", query_count=0, created_date="2020-01-01", data_type="INT"
        ),
        verdict=verdict,
        checks=[],
        owner_team=team,
    )


def _result(owners: dict[str, str | None], *, review: tuple[str, ...] = (), halted=False):
    cards = [
        _card(n, t, Verdict.REVIEW if n in review else Verdict.PRUNE) for n, t in owners.items()
    ]
    candidates = [n for n in owners if n not in review]
    return PipelineResult(
        table="t1",
        total_columns=len(cards),
        evidence_cards=cards,
        # A halted run moves its would-be prunable columns to kept, as the pipeline does.
        prunable=[] if halted else candidates,
        kept=candidates if halted else [],
        needs_review=list(review),
        halted=halted,
        halt_reason="breaker" if halted else None,
    )


def _config(**top: Any) -> NotificationConfig:
    return NotificationConfig.model_validate(
        {
            **top,
            "routes": [
                {"owner_team": "analytics", "type": "slack", "webhook_url_env": "ANALYTICS_HOOK"},
                {
                    "owner_team": "data-platform",
                    "type": "slack",
                    "webhook_url_env": "PLATFORM_HOOK",
                },
            ],
        }
    )


@pytest.fixture
def posts(monkeypatch):
    """Capture Slack posts; a URL listed in ``failing`` answers 500."""
    for name, url in URLS.items():
        monkeypatch.setenv(name, url)
    sent: list[tuple[str, str]] = []
    failing: set[str] = set()

    def post(url, json=None, timeout=None):
        sent.append((url, json["text"]))
        resp = MagicMock(status_code=200)
        if url in failing:
            resp.raise_for_status.side_effect = RuntimeError(f"500 Server Error for url: {url}")
        return resp

    requests = MagicMock(post=post)
    with patch.dict("sys.modules", {"requests": requests}):
        yield sent, failing


class _Recorder(BaseNotifier):
    """Plugin type that records each send: which method, the team, and the columns."""

    def __init__(self, log: list[tuple[str, str | None, list[str]]]) -> None:
        self.log = log

    def notify(self, result: PipelineResult) -> str:
        self.log.append(("notify", None, [*result.prunable, *result.needs_review]))
        return ""

    def notify_team(self, result: PipelineResult, team: str) -> str:
        self.log.append(("notify_team", team, [*result.prunable, *result.needs_review]))
        return ""


@pytest.fixture
def recorder(monkeypatch) -> list[tuple[str, str | None, list[str]]]:
    """Register the ``recorder`` notifier type; returns its send log."""
    log: list[tuple[str, str | None, list[str]]] = []
    entry = NotifierEntry(lambda options, type_name: _Recorder(log), EmptyNotifierOptions)
    register_test_notifier(monkeypatch, "recorder", entry)
    return log


def _texts_for(sent, env: str) -> list[str]:
    return [text for url, text in sent if url == URLS[env]]


def test_two_routed_teams_get_one_message_each_with_only_their_columns(posts):
    sent, _ = posts
    result = _result(
        {"a": "analytics", "b": "data-platform (config)", "r": "Analytics"}, review=("r",)
    )
    out = notify_all(result, _config())
    (analytics,) = _texts_for(sent, "ANALYTICS_HOOK")
    (platform,) = _texts_for(sent, "PLATFORM_HOOK")
    assert "Prunable columns: a\n" in analytics and "Needs Review: r" in analytics
    assert "Prunable columns: b" in platform and "Needs Review" not in platform
    assert len(sent) == 2
    assert out.count("Sent notification for team") == 2


def test_unrouted_columns_go_to_a_stdout_fallback_flagged_by_team(posts):
    sent, _ = posts
    result = _result({"a": "analytics", "x": "billing", "u": None})
    out = notify_all(result, _config())
    assert len(sent) == 1
    assert "[notify:routing] No notification route for: billing, unknown owner" in out
    assert "Prunable: 2 columns" in out


def test_unrouted_columns_go_to_a_slack_fallback_with_a_visible_note(posts):
    sent, _ = posts
    result = _result({"a": "analytics", "x": "billing"})
    notify_all(result, _config(type="slack", webhook_url_env="FALLBACK_HOOK"))
    (fallback,) = _texts_for(sent, "FALLBACK_HOOK")
    assert "team `unrouted`" in fallback
    assert ":warning: No notification route for: billing" in fallback
    assert "x (billing)" in fallback and "a (" not in fallback


def test_one_failing_webhook_does_not_stop_the_others(posts):
    sent, failing = posts
    failing.add(URLS["ANALYTICS_HOOK"])
    result = _result({"a": "analytics", "b": "data-platform"})
    with pytest.raises(NotifyError) as err:
        notify_all(result, _config())
    assert _texts_for(sent, "PLATFORM_HOOK"), "the healthy route still sends"
    message = str(err.value)
    assert "1 notification(s) failed" in message and "team 'analytics'" in message
    assert "analytics-secret" not in message
    assert "analytics-secret" not in err.value.print_text
    assert "Sent notification for team data-platform" in err.value.print_text


def test_a_halted_run_reaches_only_the_top_level_destination(posts, recorder):
    sent, _ = posts
    # A halt makes the scan's evidence suspect: no team route hears about its columns, not
    # even its needs-review ones; the top-level destination gets the whole table.
    config = NotificationConfig.model_validate(
        {"routes": ROUTES[:1], "default_route": {"type": "recorder"}}
    )
    result = _result({"a": "analytics", "r": "analytics", "s": "billing"}, review=("r", "s"))
    halted = replace(result, prunable=[], kept=["a"], halted=True, halt_reason="breaker")
    out = notify_all(halted, config)
    assert sent == [] and recorder == []
    assert "HALTED: breaker" in out
    assert "Review columns: r, s" in out


def test_a_table_that_flags_nothing_sends_its_summary_to_the_fallback(posts):
    sent, _ = posts
    out = notify_all(_result({}), _config())
    assert sent == []
    assert "[notify:stdout] Notification summary" in out


def test_unset_route_env_var_fails_when_the_notifier_is_built(monkeypatch, posts):
    monkeypatch.delenv("PLATFORM_HOOK")
    with pytest.raises(
        ValueError, match="notification.routes for 'data-platform': PLATFORM_HOOK .* is not set"
    ):
        get_notifier(_config())


@pytest.mark.parametrize(
    ("route", "match"),
    [
        ({"owner_team": "unknown (not in config)", "type": "slack"}, "must name a team"),
        ({"owner_team": "a (config)", "type": "slack"}, "without the '\\(config\\)'"),
        ({"owner_team": "a", "webhook_url_env": "A"}, "type"),
    ],
)
def test_route_model_rejects(route, match):
    with pytest.raises(ValidationError, match=match):
        NotificationConfig.model_validate({"routes": [route]})


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"webhook_url_env": "https://hooks.example/x"}, "not the URL"),
        ({"slack_webhook_url": "https://x"}, "Unknown notification setting 'slack_webhook_url'"),
    ],
)
def test_route_settings_are_validated_against_the_route_type(settings, match):
    config = NotificationConfig.model_validate(
        {"routes": [{"owner_team": "a", "type": "slack", **settings}]}
    )
    with pytest.raises(ValueError, match=match):
        resolve_route_options(config.routes[0])


def test_route_config_rejects_two_routes_for_one_team():
    routes = [
        {"owner_team": "Analytics", "type": "slack", "webhook_url_env": "A"},
        {"owner_team": "analytics", "type": "slack", "webhook_url_env": "B"},
    ]
    with pytest.raises(ValidationError, match="two routes for 'analytics'"):
        NotificationConfig.model_validate({"routes": routes})


def test_unknown_route_type_fails_when_the_notifier_is_built(posts):
    config = NotificationConfig.model_validate(
        {"routes": [{"owner_team": "analytics", "type": "pager"}]}
    )
    with pytest.raises(
        ValueError, match="Unknown notification type 'pager' in notification.routes"
    ):
        get_notifier(config)


def test_route_settings_never_reach_the_top_level_type():
    config = _config(type="slack", webhook_url_env="FALLBACK_HOOK")
    assert config.model_extra == {"webhook_url_env": "FALLBACK_HOOK"}


def test_a_non_slack_route_gets_the_result_narrowed_to_its_team(posts):
    sent, _ = posts
    config = NotificationConfig.model_validate(
        {"routes": [{"owner_team": "analytics", "type": "stdout"}]}
    )
    out = notify_all(_result({"a": "analytics", "b": "analytics", "x": "billing"}), config)
    assert sent == []
    assert "Prunable: 2 columns" in out
    assert "[notify:routing] No notification route for: billing" in out


ROUTES = [
    {"owner_team": "analytics", "type": "slack", "webhook_url_env": "ANALYTICS_HOOK"},
    {"owner_team": "data-platform", "type": "slack", "webhook_url_env": "PLATFORM_HOOK"},
]


def _write_config(tmp_path: Path, notification: dict[str, Any]) -> Path:
    cfg = {"adapter": {"type": "duckdb"}, "tables": [{"name": "t1"}], "notification": notification}
    path = tmp_path / "dataprune.yml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _scan(tmp_path: Path, monkeypatch, *extra: str):
    result = _result({"a": "analytics", "b": "data-platform"})
    monkeypatch.setattr(DataPrunePipeline, "run", lambda self, table, clock=None: result)
    cfg = {
        "adapter": {"type": "duckdb"},
        "tables": [{"name": "t1"}],
        "notification": {"routes": ROUTES},
    }
    path = tmp_path / "dataprune.yml"
    path.write_text(yaml.safe_dump(cfg))
    return StrictCliRunner().invoke(cli, ["scan", "--config", str(path), *extra])


def test_scan_exits_3_when_one_route_fails(tmp_path, monkeypatch, posts):
    sent, failing = posts
    failing.add(URLS["ANALYTICS_HOOK"])
    result = _scan(tmp_path, monkeypatch)
    assert result.exit_code == 3, result.output
    assert _texts_for(sent, "PLATFORM_HOOK")
    assert "analytics-secret" not in result.output


def test_scan_no_notify_sends_nothing(tmp_path, monkeypatch, posts):
    sent, _ = posts
    result = _scan(tmp_path, monkeypatch, "--no-notify")
    assert result.exit_code == 0, result.output
    assert sent == []


def test_a_bad_route_setting_fails_at_config_load(tmp_path, posts):
    bad = [{"owner_team": "analytics", "type": "slack", "webhook_url_env": "https://x"}]
    path = _write_config(tmp_path, {"routes": bad})
    result = StrictCliRunner().invoke(cli, ["config", "show", "--config", str(path)])
    assert result.exit_code == 2, result.output
    assert "not the URL" in result.output


def test_config_show_lists_routes_with_masking(tmp_path, posts):
    path = _write_config(
        tmp_path, {"type": "slack", "webhook_url_env": "FALLBACK_HOOK", "routes": ROUTES}
    )
    result = StrictCliRunner().invoke(cli, ["config", "show", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert "notification.routes[0].owner_team" in result.output
    assert "analytics" in result.output
    assert "notification.routes[1].webhook_url_env" in result.output
    assert "PLATFORM_HOOK" in result.output
    assert "notification.notify_on" in result.output
    assert "platform-secret" not in result.output


def test_a_destination_with_no_due_column_is_skipped(posts):
    sent, _ = posts
    result = _result({"a": "analytics", "b": "data-platform", "x": "billing"})
    out = notify_all(result, _config(), frozenset({"b"}))
    assert [url for url, _ in sent] == [URLS["PLATFORM_HOOK"]]
    assert "No notification route for" not in out, "the fallback has nothing due"


def test_a_failed_send_reports_only_its_own_columns_as_undelivered(posts):
    _, failing = posts
    failing.add(URLS["ANALYTICS_HOOK"])
    result = _result({"a": "analytics", "r": "analytics", "b": "data-platform"}, review=("r",))
    with pytest.raises(NotifyError) as err:
        notify_all(result, _config())
    assert err.value.undelivered == ("a", "r")


# ---------------------------------------------------------------------------
# The default route: every known team without a route of its own.
# ---------------------------------------------------------------------------

DEFAULT_ROUTE = {"type": "slack", "webhook_url_env": "PLATFORM_HOOK"}


def test_a_team_without_a_route_goes_to_the_default_route_and_its_own_route_wins(posts):
    sent, _ = posts
    config = NotificationConfig.model_validate(
        {
            "type": "slack",
            "webhook_url_env": "FALLBACK_HOOK",
            "routes": ROUTES[:1],
            "default_route": DEFAULT_ROUTE,
        }
    )
    notify_all(_result({"a": "analytics", "x": "billing", "y": "growth (config)"}), config)
    (analytics,) = _texts_for(sent, "ANALYTICS_HOOK")
    defaults = _texts_for(sent, "PLATFORM_HOOK")
    assert "Prunable columns: a\n" in analytics
    assert len(defaults) == 2, "one message per team"
    assert any("Prunable columns: x\n" in text for text in defaults)
    assert any("Prunable columns: y\n" in text for text in defaults)
    assert _texts_for(sent, "FALLBACK_HOOK") == []


def test_unknown_owners_go_to_the_top_level_destination_not_the_default_route(posts):
    sent, _ = posts
    config = NotificationConfig.model_validate(
        {"type": "slack", "webhook_url_env": "FALLBACK_HOOK", "default_route": DEFAULT_ROUTE}
    )
    notify_all(_result({"x": "billing", "u": None}), config)
    (fallback,) = _texts_for(sent, "FALLBACK_HOOK")
    (billing,) = _texts_for(sent, "PLATFORM_HOOK")
    assert ":warning: No notification route for: unknown owner" in fallback
    assert "x (" not in fallback
    assert "Prunable columns: x\n" in billing


def test_default_route_settings_never_reach_the_top_level_type():
    config = NotificationConfig.model_validate(
        {"type": "slack", "webhook_url_env": "FALLBACK_HOOK", "default_route": DEFAULT_ROUTE}
    )
    assert config.model_extra == {"webhook_url_env": "FALLBACK_HOOK"}


def test_an_unknown_default_route_type_fails_when_the_notifier_is_built(posts):
    config = NotificationConfig.model_validate({"default_route": {"type": "pager"}})
    with pytest.raises(
        ValueError, match="Unknown notification type 'pager' in notification.default_route"
    ):
        get_notifier(config)


def test_a_bad_default_route_setting_fails_at_config_load(tmp_path, posts):
    bad = {"type": "slack", "webhook_url_env": "https://x"}
    path = _write_config(tmp_path, {"default_route": bad})
    result = StrictCliRunner().invoke(cli, ["config", "show", "--config", str(path)])
    assert result.exit_code == 2, result.output
    assert "not the URL" in result.output


def test_config_show_lists_the_default_route_with_masking(tmp_path, posts):
    path = _write_config(tmp_path, {"default_route": DEFAULT_ROUTE})
    result = StrictCliRunner().invoke(cli, ["config", "show", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert "notification.default_route.type" in result.output
    assert "notification.default_route.webhook_url_env" in result.output
    assert "PLATFORM_HOOK" in result.output
    assert "platform-secret" not in result.output


# ---------------------------------------------------------------------------
# The team a routed send is for
# ---------------------------------------------------------------------------


def test_a_plugin_on_the_default_route_is_told_each_team(recorder):
    config = NotificationConfig.model_validate({"default_route": {"type": "recorder"}})
    notify_all(_result({"a": "analytics", "b": "billing", "r": "billing"}, review=("r",)), config)
    assert recorder == [
        ("notify_team", "analytics", ["a"]),
        ("notify_team", "billing", ["b", "r"]),
    ]


@pytest.mark.parametrize(
    "owners",
    [
        {"a": "analytics (config)", "b": "Analytics", "c": "analytics"},
        {"c": "analytics", "b": "Analytics", "a": "analytics (config)"},
    ],
    ids=["config-spelling-first", "reversed"],
)
def test_one_team_spelled_several_ways_gets_one_send_and_the_same_name_in_any_order(
    owners, recorder
):
    config = NotificationConfig.model_validate({"default_route": {"type": "recorder"}})
    notify_all(_result(owners), config)
    ((method, team, columns),) = recorder
    assert (method, team) == ("notify_team", "Analytics")
    assert sorted(columns) == ["a", "b", "c"]


def test_the_spelling_comes_from_every_card_not_only_the_flagged_columns(recorder):
    # A kept column's spelling counts too, so the name does not change with what is flagged.
    config = NotificationConfig.model_validate({"default_route": {"type": "recorder"}})
    result = _result({"a": "analytics", "k": "Analytics"})
    notify_all(replace(result, prunable=["a"], kept=["k"]), config)
    assert recorder == [("notify_team", "Analytics", ["a"])]


def test_a_team_with_its_own_route_is_named_as_the_route_spells_it(recorder):
    config = NotificationConfig.model_validate(
        {"routes": [{"owner_team": "ANALYTICS", "type": "recorder"}]}
    )
    notify_all(_result({"a": "analytics", "b": "Analytics"}), config)
    assert recorder == [("notify_team", "ANALYTICS", ["a", "b"])]


def test_a_slack_route_names_the_team_in_its_message(posts):
    sent, _ = posts
    config = NotificationConfig.model_validate(
        {"default_route": {"type": "slack", "webhook_url_env": "PLATFORM_HOOK"}}
    )
    out = notify_all(_result({"a": "billing (config)", "b": "Billing"}), config)
    (text,) = _texts_for(sent, "PLATFORM_HOOK")
    assert "team `Billing`" in text and "Prunable columns: a, b\n" in text
    assert "Sent notification for team Billing" in out


def test_unrouted_columns_reach_a_top_level_plugin_through_notify_never_notify_team(
    posts, recorder
):
    config = NotificationConfig.model_validate({"type": "recorder", "routes": ROUTES[:1]})
    notify_all(_result({"a": "analytics", "x": "billing", "u": None}), config)
    assert recorder == [("notify", None, ["x", "u"])]


def test_a_plugin_that_only_implements_notify_still_works_on_a_route(monkeypatch):
    seen: list[list[str]] = []

    class NotifyOnly(BaseNotifier):
        def notify(self, result: PipelineResult) -> str:
            seen.append([*result.prunable, *result.needs_review])
            return "sent\n"

    entry = NotifierEntry(lambda options, type_name: NotifyOnly(), EmptyNotifierOptions)
    register_test_notifier(monkeypatch, "notify-only", entry)
    config = NotificationConfig.model_validate({"default_route": {"type": "notify-only"}})
    out = notify_all(_result({"a": "analytics", "b": "billing"}), config)
    assert seen == [["a"], ["b"]]
    assert out == "sent\nsent\n"


@pytest.mark.parametrize("owner", ["unknown_team", "UNKNOWN_ONCALL", "N/A", "none", "TBD", "-"])
def test_a_placeholder_owner_goes_to_the_top_level_destination_not_the_default_route(
    owner, recorder
):
    config = NotificationConfig.model_validate({"default_route": {"type": "recorder"}})
    out = notify_all(_result({"a": owner, "b": "billing"}), config)
    assert recorder == [("notify_team", "billing", ["b"])]
    assert "[notify:routing] No notification route for: unknown owner" in out


def test_a_route_cannot_name_a_placeholder_team():
    with pytest.raises(ValidationError, match="must name a team"):
        NotificationConfig.model_validate({"routes": [{"owner_team": "TBD", "type": "stdout"}]})


# ---------------------------------------------------------------------------
# Halted runs and owed columns, end to end through scan and the store
# ---------------------------------------------------------------------------


def _scan_result(tmp_path: Path, monkeypatch, result: PipelineResult, notification: dict):
    monkeypatch.setattr(DataPrunePipeline, "run", lambda self, table, clock=None: result)
    cfg = {
        "adapter": {"type": "duckdb"},
        "tables": [{"name": "t1"}],
        "store": {"path": str(tmp_path / "rec.db")},
        "notification": notification,
    }
    path = tmp_path / "dataprune.yml"
    path.write_text(yaml.safe_dump(cfg))
    return StrictCliRunner().invoke(cli, ["scan", "--config", str(path)])


@pytest.mark.parametrize(
    "notification",
    [
        {"routes": ROUTES[:1]},
        {"default_route": {"type": "slack", "webhook_url_env": "ANALYTICS_HOOK"}},
    ],
    ids=["routes", "default_route"],
)
def test_a_halted_scan_keeps_routed_columns_owed_until_a_scan_that_does_not_halt(
    tmp_path, monkeypatch, posts, notification
):
    sent, _ = posts
    flagged = _result({"a": "analytics", "r": "analytics"}, review=("r",))
    halted = replace(flagged, prunable=[], kept=["a"], halted=True, halt_reason="breaker")

    first = _scan_result(tmp_path, monkeypatch, halted, notification)
    assert first.exit_code == 4, first.output  # halted, notification delivered
    assert "HALTED: breaker" in first.output
    assert sent == [], "no team hears about a halted scan"

    clean = _scan_result(tmp_path, monkeypatch, flagged, notification)
    assert clean.exit_code == 0, clean.output
    (text,) = _texts_for(sent, "ANALYTICS_HOOK")
    assert "Prunable columns: a\n" in text and "Needs Review: r" in text

    again = _scan_result(tmp_path, monkeypatch, flagged, notification)
    assert again.exit_code == 0, again.output
    assert len(sent) == 1, "a delivered send is not repeated"
    assert "No new recommendations for table 't1'" in again.output


def test_without_routes_a_delivered_halted_scan_owes_nothing(tmp_path, monkeypatch, posts):
    flagged = _result({"r": "analytics"}, review=("r",))
    halted = replace(flagged, halted=True, halt_reason="breaker")
    first = _scan_result(tmp_path, monkeypatch, halted, {"type": "stdout"})
    assert first.exit_code == 4, first.output  # halted, notification delivered
    after = _scan_result(tmp_path, monkeypatch, flagged, {"type": "stdout"})
    assert after.exit_code == 0, after.output
    assert "No new recommendations for table 't1'" in after.output, after.output


# ---------------------------------------------------------------------------
# A route with no destination for a team: its columns go to the fallback.
# ---------------------------------------------------------------------------


class _NoDestinationFor(BaseNotifier):
    """Sends nothing for the teams it lists, and reports them as having no destination."""

    def __init__(self, *teams_without_destination: str) -> None:
        self.teams_without_destination = teams_without_destination
        self.sent: list[list[str]] = []

    def notify_team(self, result: PipelineResult, team: str) -> str:
        if team in self.teams_without_destination:
            raise NotifyNoTeamDestination("no on-call rotation")
        self.sent.append(list(result.prunable))
        return ""

    def notify(self, result: PipelineResult) -> str:
        # The top-level destination names no team, so this toy has none to send to.
        raise NotifyNoTeamDestination("no on-call rotation")


@pytest.fixture
def no_destination(monkeypatch):
    notifier = _NoDestinationFor("billing")
    register_test_notifier(
        monkeypatch,
        "no-destination",
        NotifierEntry(lambda options, type_name: notifier, EmptyNotifierOptions),
    )
    return notifier


def test_a_team_with_no_destination_goes_to_the_fallback_with_a_note(posts, no_destination):
    sent, _ = posts
    config = NotificationConfig.model_validate(
        {
            "type": "slack",
            "webhook_url_env": "FALLBACK_HOOK",
            "default_route": {"type": "no-destination"},
        }
    )
    notify_all(_result({"x": "billing", "g": "growth", "u": None}), config)
    (fallback,) = _texts_for(sent, "FALLBACK_HOOK")
    assert no_destination.sent == [["g"]], "the other team is still sent"
    assert "No notification route for: unknown owner" in fallback
    assert "No team destination for: billing" in fallback
    assert "x (billing)" in fallback and "g (" not in fallback


def test_no_team_destination_is_a_failure_at_the_top_level(no_destination):
    config = NotificationConfig.model_validate({"type": "no-destination"})
    with pytest.raises(NotifyError, match="no on-call rotation"):
        notify_all(_result({"x": "billing"}), config)


def test_a_team_with_no_destination_and_nothing_due_is_not_sent_anywhere(posts, no_destination):
    sent, _ = posts
    config = NotificationConfig.model_validate(
        {
            "type": "slack",
            "webhook_url_env": "FALLBACK_HOOK",
            "default_route": {"type": "no-destination"},
        }
    )
    notify_all(_result({"x": "billing", "g": "growth"}), config, due=frozenset({"g"}))
    assert no_destination.sent == [["g"]]
    assert sent == []

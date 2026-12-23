# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared notifier contract suite: the same checks against every notifier.

Each case builds a registered notifier type from its settings, with webhook posts
faked so no case reaches a network. Every case is sent realistic results through the
real dispatch (``notify_all``), which enforces the contract on each send, and the suite
checks the output and the read-only rule itself as well. Every in-tree notifier must
have a case: test_every_in_tree_notifier_has_a_contract_case fails CI for one that does
not. A notifier plugin in this repository adds its own case file and calls
``check_case`` for each of its cases.

Run on its own with ``pytest tests/notifiers/test_notifier_contract.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from helpers import register_test_notifier
from toy_adapter import ToyAdapter

from dataprune.core.config import DataPruneConfig, NotificationConfig
from dataprune.core.keep_alive.providers import adapter_keep_alive_provider
from dataprune.core.models import ColumnMetadata, EvidenceCard, PipelineResult, Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.notifiers.builtins import notify_all
from dataprune.notifiers.protocol import (
    _NON_TEXT_NOTE,
    NOTIFIER_REGISTRY,
    BaseNotifier,
    EmptyNotifierOptions,
    NotifierEntry,
    NotifyError,
    enforce_notify_contract,
    notify_input_violations,
)

SECRET_URL = "https://hooks.example/contract-secret"


@dataclass(frozen=True)
class NotifierCase:
    """One registered notifier type, built from settings the suite can satisfy offline.

    Args:
        name: Registered notifier type.
        settings: The type's settings, as written in the notification block.
        env: Environment the settings need, such as a webhook URL variable.
        sends_over_network: Whether a send goes through the faked webhook post, so the
            suite can make it fail.
        route_only: Whether the type sends one owner team's columns and so works only as a
            team route. Its cases get stdout as the top-level destination and receive sends
            through ``default_route``; the scenarios are the same.
    """

    name: str
    settings: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    sends_over_network: bool = False
    route_only: bool = False


CASES = [
    NotifierCase("stdout"),
    NotifierCase(
        "slack",
        settings={"webhook_url_env": "CONTRACT_SLACK_HOOK"},
        env={"CONTRACT_SLACK_HOOK": SECRET_URL},
        sends_over_network=True,
    ),
    NotifierCase(
        "gchat",
        settings={"webhook_url_env": "CONTRACT_GCHAT_HOOK"},
        env={"CONTRACT_GCHAT_HOOK": SECRET_URL},
        sends_over_network=True,
    ),
]


def _ids(case: NotifierCase) -> str:
    return case.name


@pytest.fixture
def webhook(monkeypatch) -> Iterator[dict[str, bool]]:
    """Fake webhook posts for every case; set ``fail`` to make each post answer 500."""
    for case in CASES:
        for name, value in case.env.items():
            monkeypatch.setenv(name, value)
    state = {"fail": False}

    def post(url: str, json: Any = None, timeout: Any = None) -> MagicMock:
        response = MagicMock(status_code=200)
        if state["fail"]:
            response.raise_for_status.side_effect = RuntimeError(f"500 Server Error: {url}")
        return response

    with patch.dict("sys.modules", {"requests": MagicMock(post=post)}):
        yield state


def _card(name: str, team: str | None, verdict: Verdict) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table="orders", query_count=0, created_date="2020-01-01", data_type="INT"
        ),
        verdict=verdict,
        checks=[],
        owner_team=team,
    )


def _flagged() -> PipelineResult:
    """A scan that flags columns for two owner teams and an unknown owner."""
    return PipelineResult(
        table="orders",
        total_columns=5,
        evidence_cards=[
            _card("a", "analytics", Verdict.PRUNE),
            _card("b", "growth (config)", Verdict.PRUNE),
            _card("r", None, Verdict.REVIEW),
            _card("k", "analytics", Verdict.KEEP),
            _card("s", "growth", Verdict.ALREADY_SCHEDULED),
        ],
        prunable=["a", "b"],
        needs_review=["r"],
        kept=["k"],
        already_scheduled=["s"],
    )


def _halted() -> PipelineResult:
    """A halted run: its would-be prunable columns moved to kept, review columns stay."""
    return replace(
        _flagged(),
        prunable=[],
        kept=["a", "b", "k"],
        halted=True,
        halt_reason="Circuit breaker tripped: 2/5 (40.0%) would be pruned",
    )


def _nothing_flagged() -> PipelineResult:
    return replace(_flagged(), prunable=[], needs_review=[], kept=["a", "b", "r", "k"])


SCENARIOS = {"flagged": _flagged, "halted": _halted, "nothing flagged": _nothing_flagged}


def _config(case: NotifierCase, *, routed: bool) -> NotificationConfig:
    route = {"type": case.name, **case.settings}
    routes = [{"owner_team": "analytics", **route}] if routed else []
    if case.route_only:
        return NotificationConfig.model_validate(
            {"type": "stdout", "routes": routes, "default_route": route}
        )
    return NotificationConfig.model_validate({**route, "routes": routes})


def _stable_fields(result: PipelineResult) -> tuple[object, ...]:
    return (
        result.table,
        result.total_columns,
        tuple(result.prunable),
        tuple(result.needs_review),
        tuple(result.kept),
        tuple(result.already_scheduled),
        result.halted,
        result.halt_reason,
    )


def check_case(case: NotifierCase, result: PipelineResult, *, routed: bool) -> None:
    """Send ``result`` through the real dispatch and check the contract's output rules.

    Raises:
        AssertionError: The send failed, returned anything but text that is empty or ends
            with a newline, or changed the result.
    """
    before = _stable_fields(result)
    text = notify_all(result, _config(case, routed=routed))
    assert isinstance(text, str), f"{case.name} returned {type(text).__name__}, not text"
    assert text == "" or text.endswith("\n"), f"{case.name} returned text without a newline"
    assert _stable_fields(result) == before, f"{case.name} changed the scan result"


# ---------------------------------------------------------------------------
# The suite, run against every notifier.
# ---------------------------------------------------------------------------


def test_every_in_tree_notifier_has_a_contract_case():
    # Only in-tree notifiers need cases here: plugins in this repository carry their own.
    in_tree = {
        name
        for name, entry in NOTIFIER_REGISTRY.items()
        if entry.factory.__module__.startswith("dataprune.")
    }
    missing = sorted(in_tree - {case.name for case in CASES})
    assert not missing, f"add a NotifierCase for: {missing}"


@pytest.mark.parametrize("routed", [False, True], ids=["unrouted", "routed"])
@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_notifier_follows_the_contract(case, scenario, routed, webhook):
    check_case(case, SCENARIOS[scenario](), routed=routed)


@pytest.mark.parametrize("case", [c for c in CASES if c.sends_over_network], ids=_ids)
def test_failed_send_raises_notify_error_without_the_secret(case, webhook):
    webhook["fail"] = True
    with pytest.raises(NotifyError) as failure:
        notify_all(_flagged(), _config(case, routed=False))
    assert SECRET_URL not in str(failure.value)


# ---------------------------------------------------------------------------
# Real scans follow the input rules.
# ---------------------------------------------------------------------------


def _toy_scan(max_prune_fraction: float) -> PipelineResult:
    toy = ToyAdapter(table_name="toy_table")
    config = DataPruneConfig(table="toy_table", adapter={"type": "toy"})
    config.circuit_breaker.max_prune_fraction = max_prune_fraction
    pipeline = DataPrunePipeline(
        usage_provider=toy,
        schema_provider=toy,
        lineage_provider=toy,
        owner_provider=toy,
        keep_alive_provider=adapter_keep_alive_provider(toy, "toy"),
        cleanup_list_provider=toy,
        config=config,
    )
    return pipeline.run("toy_table")


def test_a_real_scan_follows_the_input_rules():
    result = _toy_scan(max_prune_fraction=1.0)
    assert result.prunable, "the scan should flag a column"
    assert notify_input_violations(result) == []


def test_a_real_halted_scan_follows_the_input_rules():
    result = _toy_scan(max_prune_fraction=0.01)
    assert result.halted, "the circuit breaker should halt the scan"
    assert notify_input_violations(result) == []


@pytest.mark.parametrize("name", [" ", "\u00a0", "\u2028", "\x1f"])
def test_whitespace_only_column_names_follow_the_input_rules(name):
    """Whitespace-only names are non-empty strings: no input rule breaks."""
    result = replace(_flagged(), prunable=[name])
    assert notify_input_violations(result) == []


def test_empty_column_name_still_breaks_the_input_rules():
    """The empty string is still not a column name."""
    result = replace(_flagged(), prunable=[""])
    assert "prunable is not a list of non-empty strings" in notify_input_violations(result)


# ---------------------------------------------------------------------------
# The checks reject what breaks the contract.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("broken", "rule"),
    [
        (lambda: replace(_flagged(), table=" "), "table is not a non-empty string"),
        (lambda: replace(_flagged(), total_columns=-1), "total_columns is not an int >= 0"),
        (lambda: replace(_flagged(), total_columns=4), "total_columns is less than"),
        (lambda: replace(_flagged(), kept=[""]), "kept is not a list of non-empty strings"),
        (lambda: replace(_halted(), halt_reason=None), "halted and halt_reason disagree"),
        (lambda: replace(_flagged(), halt_reason="breaker"), "halted and halt_reason disagree"),
        (lambda: replace(_halted(), prunable=["a"], kept=["b", "k"]), "a halted run recommends"),
        (lambda: replace(_flagged(), kept=["k", "a"]), "a column is in both prunable and kept"),
    ],
    ids=[
        "blank table",
        "negative total",
        "total below listed columns",
        "blank column name",
        "halted without a reason",
        "reason without a halt",
        "halted with prunable columns",
        "column in two lists",
    ],
)
def test_a_result_that_breaks_an_input_rule_is_refused_before_any_send(broken, rule, webhook):
    result = broken()
    assert any(rule in message for message in notify_input_violations(result))
    with pytest.raises(NotifyError, match="notify input breaks the notifier contract"):
        notify_all(result, _config(CASES[0], routed=False))


class _MutatingNotifier(BaseNotifier):
    def notify(self, result: PipelineResult) -> str:
        result.prunable.append("added")
        return ""


class _NoNewlineNotifier(BaseNotifier):
    def notify(self, result: PipelineResult) -> str:
        return "sent"


class _NotTextNotifier(BaseNotifier):
    def notify(self, result: PipelineResult) -> str:
        return None  # type: ignore[return-value]


def _toy_config(
    notifier_cls: type[BaseNotifier], monkeypatch, *, routed: bool
) -> NotificationConfig:
    register_test_notifier(
        monkeypatch,
        "contract-toy",
        NotifierEntry(lambda options, type_name: notifier_cls(), EmptyNotifierOptions),
    )
    routes = [{"owner_team": "analytics", "type": "contract-toy"}] if routed else []
    return NotificationConfig.model_validate({"type": "contract-toy", "routes": routes})


@pytest.mark.parametrize("routed", [False, True], ids=["unrouted", "routed"])
def test_a_plugin_that_mutates_the_result_cannot_change_the_scan_result(routed, monkeypatch):
    result = _flagged()
    notify_all(result, _toy_config(_MutatingNotifier, monkeypatch, routed=routed))
    assert result.prunable == ["a", "b"]


class _KeptClearingNotifier(BaseNotifier):
    def notify(self, result: PipelineResult) -> str:
        result.kept.clear()
        return ""


def test_a_plugin_that_mutates_its_result_cannot_change_what_a_later_send_sees(monkeypatch):
    seen: list[list[str]] = []

    class Recorder(BaseNotifier):
        def notify(self, result: PipelineResult) -> str:
            seen.append(list(result.kept))
            return ""

    for name, cls in (("contract-clearer", _KeptClearingNotifier), ("contract-recorder", Recorder)):
        entry = NotifierEntry(lambda options, type_name, cls=cls: cls(), EmptyNotifierOptions)
        register_test_notifier(monkeypatch, name, entry)
    routes = [{"owner_team": "analytics", "type": "contract-clearer"}]
    config = NotificationConfig.model_validate({"type": "contract-recorder", "routes": routes})
    notify_all(_flagged(), config)
    assert seen == [["k"]]


@pytest.mark.parametrize("routed", [False, True], ids=["unrouted", "routed"])
def test_text_without_a_trailing_newline_is_sent_and_gets_one(routed, monkeypatch):
    config = _toy_config(_NoNewlineNotifier, monkeypatch, routed=routed)
    assert notify_all(_flagged(), config).endswith("sent\n")


@pytest.mark.parametrize("routed", [False, True], ids=["unrouted", "routed"])
def test_a_return_that_is_not_text_is_sent_and_prints_a_note(routed, monkeypatch):
    config = _toy_config(_NotTextNotifier, monkeypatch, routed=routed)
    assert notify_all(_flagged(), config).endswith(_NON_TEXT_NOTE)


def test_the_check_returns_the_notifier_text_unchanged():
    assert enforce_notify_contract(_flagged(), lambda result: "sent\n") == "sent\n"

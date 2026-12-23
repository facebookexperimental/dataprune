# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Notify failure exit code + card includes owning teams.

A failed notification send exits non-zero and records the error on the run,
so the failure stays queryable after the terminal scrolls.

A card listed prunable columns but no owning teams.
EvidenceCard carries owner_team, PipelineResult carries evidence_cards —
rendering change only. Must include owning team per column, keeping
"unknown (not in config)" as-is. Teams only, never individuals.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.models import ColumnMetadata, EvidenceCard, PipelineResult, Verdict
from dataprune.notifiers.builtins import GChatNotifier, SlackNotifier


def _write_config_with_gchat(
    tmp_path: Path, webhook_url: str, store_path: Path, monkeypatch
) -> Path:
    monkeypatch.setenv("DATAPRUNE_GCHAT_WEBHOOK_URL", webhook_url)
    cfg = textwrap.dedent(
        f"""\
        adapter: {{type: duckdb}}
        table: test_table
        circuit_breaker:
          enabled: true
          max_prune_fraction: 0.99
        notification:
          type: gchat
          webhook_url_env: DATAPRUNE_GCHAT_WEBHOOK_URL
        store:
          path: {store_path}
        """,
    )
    path = tmp_path / "dataprune.yml"
    path.write_text(cfg)
    return path


def _write_config_with_slack(
    tmp_path: Path, webhook_url: str, store_path: Path, monkeypatch
) -> Path:
    monkeypatch.setenv("DATAPRUNE_SLACK_WEBHOOK_URL", webhook_url)
    cfg = textwrap.dedent(
        f"""\
        adapter: {{type: duckdb}}
        table: test_table
        circuit_breaker:
          enabled: true
          max_prune_fraction: 0.99
        notification:
          type: Slack
          webhook_url_env: DATAPRUNE_SLACK_WEBHOOK_URL
        store:
          path: {store_path}
        """,
    )
    path = tmp_path / "dataprune.yml"
    path.write_text(cfg)
    return path


def _make_evidence_card(col_name: str, owner_team: str | None) -> EvidenceCard:
    col = ColumnMetadata(
        name=col_name,
        table="events_wide",
        query_count=0,
        created_date="2020-01-01",
        data_type="VARCHAR",
        owner=owner_team,
    )
    return EvidenceCard(
        column=col,
        verdict=Verdict.PRUNE,
        checks=[],
        downstream_consumers=[],
        owner_team=owner_team,
    )


def _make_result_with_owners() -> PipelineResult:
    # Simulate events_wide case: 5 prunable, one resolved owning team, four unknown
    cards = [
        _make_evidence_card("col_owned", "team-data-platform"),
        _make_evidence_card("col_a", "unknown (not in config)"),
        _make_evidence_card("col_b", "unknown (not in config)"),
        _make_evidence_card("col_c", "unknown (not in config)"),
        _make_evidence_card("col_d", "unknown (not in config)"),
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


# --- Gap 2: card includes owning teams ---
# Before the fix, rendered text has bare names, no owning teams


def test_gchat_card_includes_resolved_and_unknown_owners():
    result = _make_result_with_owners()
    notifier = GChatNotifier("https://hooks.example/x", action_url_base=None)

    text = notifier._build_gchat_text(result)
    cards = notifier._build_gchat_cards(result)
    # Collect all textParagraphs
    paras = []
    for card in cards:
        for sec in card["card"]["sections"]:
            for w in sec["widgets"]:
                if "textParagraph" in w:
                    paras.append(w["textParagraph"]["text"])
    combined = "\n".join(paras) + "\n" + text

    # Must contain resolved owning team
    assert "team-data-platform" in combined, f"resolved owning team missing in {combined}"
    # Must contain unknown distinction as-is
    assert "unknown (not in config)" in combined
    # Must contain column names still
    assert "col_owned" in combined
    # Owner team per column format: col (team)
    assert (
        "col_owned (team-data-platform)" in combined
        or "col_owned" in combined
        and "(team-data-platform)" in combined
    )


def test_slack_text_includes_owners():
    result = _make_result_with_owners()
    notifier = SlackNotifier("https://hooks.example/x")
    text = notifier._build_slack_text(result)

    assert "team-data-platform" in text
    assert "unknown (not in config)" in text
    assert "col_owned" in text


def test_gchat_button_text_neutralized_while_url_and_prose_escape():
    """Button `text` gets the fullwidth swap, not entity escaping.

    A column like `a&b=c` (realistic for events_wide) renders
    with a fullwidth ampersand in the button label — it reads the
    same and forms no token, where html.escape would show a literal
    `&amp;` — while the openLink URL carries it urlencode'd and the
    prose paragraphs carry it html-escaped.
    """
    card = _make_evidence_card("a&b=c", "team-ads")
    result = PipelineResult(
        table="events_wide",
        total_columns=1,
        funnel=[],
        evidence_cards=[card],
        prunable=["a&b=c"],
        kept=[],
        needs_review=[],
        halted=False,
    )
    notifier = GChatNotifier(
        "https://hooks.example/x",
        action_url_base="https://keep.example/new",
    )
    cards = notifier._build_gchat_cards(result)

    buttons: list[dict] = []
    paras: list[str] = []
    for c in cards:
        for sec in c["card"]["sections"]:
            for w in sec["widgets"]:
                if "buttonList" in w:
                    buttons.extend(w["buttonList"]["buttons"])
                if "textParagraph" in w:
                    paras.append(w["textParagraph"]["text"])

    keep_buttons = [b for b in buttons if b["text"].startswith("Keep ")]
    assert keep_buttons, "expected a per-column keep-alive button"
    assert keep_buttons[0]["text"] == "Keep a\uff06b=c"
    url = keep_buttons[0]["onClick"]["openLink"]["url"]
    assert "column=a%26b%3Dc" in url
    assert any("a&amp;b=c" in p for p in paras)


# --- Gap 1: failed send exits 0 at old, should exit 3 now ---
# Before the fix: exit 0 despite notify failure, no notify_error recorded
# PASS after fix: exit 3, the run carries notify_error on its notify step


def test_notify_failure_exits_nonzero_and_records(tmp_path: Path, monkeypatch):
    # Use unresolvable host to simulate network failure
    webhook = "https://this-host-does-not-exist.invalid/webhook"
    store_path = tmp_path / "rec.db"
    cfg_path = _write_config_with_gchat(tmp_path, webhook, store_path, monkeypatch)

    # Simulate the failure rather than unplug the network
    def fake_post(url, json=None, timeout=None):
        if "invalid" in url or "does-not-exist" in url:
            raise ConnectionError(f"Failed to resolve '{url}' [Errno -2]")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    dummy_requests = MagicMock()
    dummy_requests.post = fake_post
    # Inject dummy requests module so patch works even when extra not installed
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch("requests.post", side_effect=fake_post),
    ):
        result = StrictCliRunner().invoke(
            cli,
            ["scan", "--config", str(cfg_path)],
        )

    # Gap 1: old code exit 0, new should be 3 (distinct from 1 pipeline failure, 4 halted)
    assert result.exit_code == 3, (
        f"expected exit 3 for notify failure, got {result.exit_code}\n{result.output}"
    )
    assert "Failed to send" in result.output or "Notification failed" in result.output

    # (b) The run should carry notify_error so failure queryable after terminal scrolled
    assert store_path.exists(), "store file should exist even when notify failed"
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "test_table")
    finally:
        store.close()
    assert stored is not None
    rec = stored.record
    # New field — fails at old (no attribute)
    assert stored.notify_error is not None
    assert (
        "gchat" in stored.notify_error.lower()
        or "notification failed" in stored.notify_error.lower()
        or "Failed to resolve" in stored.notify_error
        or "does-not-exist" in stored.notify_error
    )
    # Ensure error is NOT set (pipeline didn't crash)
    assert rec.error is None


def test_notify_failure_echoes_configured_type_in_output_and_record(tmp_path: Path, monkeypatch):
    """A failure echoes the configured type spelling in output and record."""
    webhook = "https://this-host-does-not-exist.invalid/webhook"
    store_path = tmp_path / "rec.db"
    cfg_path = _write_config_with_slack(tmp_path, webhook, store_path, monkeypatch)

    def fake_post(url, json=None, timeout=None):
        if "invalid" in url or "does-not-exist" in url:
            raise ConnectionError(f"Failed to resolve '{url}' [Errno -2]")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    dummy_requests = MagicMock()
    dummy_requests.post = fake_post
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch("requests.post", side_effect=fake_post),
    ):
        result = StrictCliRunner().invoke(
            cli,
            ["scan", "--config", str(cfg_path)],
        )

    assert result.exit_code == 3, (
        f"expected exit 3 for notify failure, got {result.exit_code}\n{result.output}"
    )
    assert "Slack notification failed to send" in result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "test_table")
    finally:
        store.close()
    assert stored is not None
    assert stored.notify_error is not None
    assert "Slack notification failed to send" in stored.notify_error


def test_notify_success_still_zero(tmp_path: Path, monkeypatch):
    # Regression: successful notify should still exit 0.
    # Asserts ONLY what existed before — exit code, one record, funnel.
    # No reference to notify_error so it passes before the fix.
    store_path = tmp_path / "rec.db"
    cfg_path = _write_config_with_gchat(
        tmp_path, "https://hooks.example/ok", store_path, monkeypatch
    )

    def fake_post_ok(url, json=None, timeout=None):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    dummy_requests = MagicMock()
    dummy_requests.post = fake_post_ok
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch("requests.post", side_effect=fake_post_ok),
    ):
        result = StrictCliRunner().invoke(
            cli,
            ["scan", "--config", str(cfg_path)],
        )

    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "test_table")
    finally:
        store.close()
    assert stored is not None
    assert stored.record.funnel


def test_success_records_have_no_notify_error(tmp_path: Path, monkeypatch):
    # New: successful run has notify_error None, so queryable and distinct
    # from failed notify. Fails before the fix: no attribute notify_error.
    store_path = tmp_path / "rec.db"
    cfg_path = _write_config_with_gchat(
        tmp_path, "https://hooks.example/ok", store_path, monkeypatch
    )

    def fake_post_ok(url, json=None, timeout=None):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    dummy_requests = MagicMock()
    dummy_requests.post = fake_post_ok
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch("requests.post", side_effect=fake_post_ok),
    ):
        result = StrictCliRunner().invoke(
            cli,
            ["scan", "--config", str(cfg_path)],
        )

    assert result.exit_code == 0, result.output
    store = SqliteStore(store_path, read_only=True)
    try:
        stored = store.latest_run("duckdb", "test_table")
    finally:
        store.close()
    assert stored is not None
    rec = stored.record
    assert stored.notify_error is None
    # Also ensure not conflated with crash
    assert rec.error is None

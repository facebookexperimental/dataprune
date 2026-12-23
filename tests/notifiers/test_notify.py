# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for notify.py — covers a regression (KeyError needs_review_count)."""

from unittest.mock import MagicMock, patch

import pytest

from dataprune.core.config import NotificationConfig
from dataprune.core.models import PipelineResult
from dataprune.notifiers.builtins import (
    SlackNotifier,
    StdoutNotifier,
    get_notifier,
    notify_all,
)
from dataprune.notifiers.protocol import NotifyError


def _make_result():
    return PipelineResult(
        table="test_table",
        total_columns=10,
        prunable=["col_a", "col_b"],
        kept=["col_c"],
        needs_review=["contact_email", "ssn_number"],
        halted=False,
    )


def test_stdout_notifier_includes_review():
    result = _make_result()
    notifier = StdoutNotifier()
    out = notifier.notify(result)
    assert "Prunable: 2" in out
    assert "Kept: 1" in out
    assert "Needs Review: 2" in out
    assert "contact_email" in out


def test_stdout_notifier_escapes_hostile_names():
    from dataprune.core.text import display_text

    table = "x\x1b[2Ky"
    review = "evil\u202ecol"
    hidden = "x\u200by"
    result = PipelineResult(
        table=table,
        total_columns=3,
        prunable=[],
        kept=[],
        needs_review=[review, hidden],
        halted=True,
        halt_reason="bad\x1b]8;;http://example.invalid\x07reason",
    )
    out = StdoutNotifier().notify(result)
    assert table not in out
    assert review not in out
    assert hidden not in out
    assert display_text(table) in out
    assert display_text(review) in out
    assert display_text(hidden) in out
    assert "\x1b" not in out


def test_slack_notifier_builds_text_with_requests_present():
    """Must not raise KeyError when requests is installed."""
    result = _make_result()
    mock_post = MagicMock()
    mock_post.return_value.status_code = 200
    # Ensure requests exists in sys.modules for patch to work
    dummy_requests = MagicMock()
    dummy_requests.post = mock_post
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch(
            "requests.post",
            mock_post,
        ),
    ):
        notifier = SlackNotifier("https://hooks.example/x")
        # Should not raise KeyError: 'needs_review_count'
        notifier.notify(result)
        # Ensure post was called
        mock_post.assert_called_once()
        payload = mock_post.call_args[1]["json"]
        assert "Review: 2" in payload["text"]
        assert "contact_email" in payload["text"]


def _mock_missing_requests_import():
    """Return a mock_import that raises ImportError for requests only."""
    original_import = __import__

    def mock_import(name, *args, **kwargs):
        if name == "requests":
            raise ImportError("No module named requests")
        return original_import(name, *args, **kwargs)

    return mock_import


def test_slack_notifier_raises_when_no_requests():
    """Slack configured with requests absent → raises naming extra."""
    result = _make_result()
    with patch("builtins.__import__", side_effect=_mock_missing_requests_import()):
        notifier = SlackNotifier("https://hooks.example/x")
        with pytest.raises(RuntimeError) as exc:
            notifier.notify(result)
        msg = str(exc.value)
        assert 'pip install -e ".[notify]"` from your DataPrune checkout' in msg
        assert "stdout" in msg.lower()
        assert "slack" in msg.lower()


def test_get_notifier_slack_raises_when_no_requests(monkeypatch):
    """get_notifier() must fail at config time when requests missing."""
    monkeypatch.setenv("DATAPRUNE_SLACK_WEBHOOK_URL", "https://hooks.example/x")
    config = NotificationConfig(type="slack", webhook_url_env="DATAPRUNE_SLACK_WEBHOOK_URL")
    with patch("builtins.__import__", side_effect=_mock_missing_requests_import()):
        with pytest.raises(RuntimeError) as exc:
            get_notifier(config)
        msg = str(exc.value)
        assert 'pip install -e ".[notify]"` from your DataPrune checkout' in msg
        assert "stdout" in msg.lower()


def test_get_notifier_slack_raises_when_no_webhook():
    config = NotificationConfig(type="slack")
    with pytest.raises(ValueError) as exc:
        get_notifier(config)
    msg = str(exc.value)
    assert "webhook_url_env" in msg.lower()


def test_gchat_notifier_raises_when_no_requests():
    """GChat configured with requests absent → raises naming extra."""
    result = _make_result()
    import dataprune.notifiers.builtins as notify_mod

    GChatNotifier = notify_mod.GChatNotifier
    with patch("builtins.__import__", side_effect=_mock_missing_requests_import()):
        notifier = GChatNotifier("https://hooks.example/x")
        with pytest.raises(RuntimeError) as exc:
            notifier.notify(result)
        msg = str(exc.value)
        assert 'pip install -e ".[notify]"` from your DataPrune checkout' in msg
        assert "stdout" in msg.lower()
        assert "gchat" in msg.lower()


def test_get_notifier_gchat_raises_when_no_requests(monkeypatch):
    """gchat configured with requests absent → raises at config time, names extra."""
    monkeypatch.setenv("DATAPRUNE_GCHAT_WEBHOOK_URL", "https://hooks.example/x")
    config = NotificationConfig(type="gchat", webhook_url_env="DATAPRUNE_GCHAT_WEBHOOK_URL")
    with patch("builtins.__import__", side_effect=_mock_missing_requests_import()):
        with pytest.raises(RuntimeError) as exc:
            get_notifier(config)
        msg = str(exc.value)
        assert 'pip install -e ".[notify]"` from your DataPrune checkout' in msg
        assert "stdout" in msg.lower()
        assert "gchat" in msg.lower()


def test_get_notifier_gchat_raises_when_no_webhook():
    """gchat configured with no webhook URL → raises."""
    config = NotificationConfig(type="gchat")
    with pytest.raises(ValueError) as exc:
        get_notifier(config)
    msg = str(exc.value)
    assert "webhook_url_env" in msg.lower()


def test_stdout_works_with_no_requests_installed():
    """stdout still works with no extra installed."""
    config = NotificationConfig(type="stdout")
    result = _make_result()
    with patch("builtins.__import__", side_effect=_mock_missing_requests_import()):
        notifier = get_notifier(config)
        # Should be StdoutNotifier, not raise
        assert isinstance(notifier, StdoutNotifier)
        # Should still notify
        out = notifier.notify(result)
        assert "Prunable" in out


def test_gchat_aliases_are_unknown_types():
    """The old gchat aliases are gone; only gchat is a valid type."""
    for alias in ["google_chat", "googlechat", "google-chat", "chat"]:
        with pytest.raises(ValueError) as exc:
            get_notifier(NotificationConfig(type=alias))
        assert "Unknown notification type" in str(exc.value)


def test_get_notifier_returns_stdout_by_default():
    config = NotificationConfig(type="stdout")
    notifier = get_notifier(config)
    assert isinstance(notifier, StdoutNotifier)


def test_notify_all():
    result = _make_result()
    config = NotificationConfig(type="stdout")
    # Should not raise
    notify_all(result, config)


def test_notify_failure_echoes_configured_type_spelling(monkeypatch):
    """A failure echoes the configured type spelling (Slack, not slack)."""
    result = _make_result()
    mock_post = MagicMock(side_effect=Exception("network fail"))
    dummy_requests = MagicMock()
    dummy_requests.post = mock_post
    monkeypatch.setenv("DATAPRUNE_WEBHOOK_URL", "https://hooks.example/x")
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch("requests.post", mock_post),
    ):
        for configured in ("Slack", "GChat"):
            config = NotificationConfig(type=configured, webhook_url_env="DATAPRUNE_WEBHOOK_URL")
            with pytest.raises(NotifyError) as caught:
                notify_all(result, config)
            assert str(caught.value).startswith(f"{configured} notification failed to send")


def test_slack_notifier_handles_post_failure():
    result = _make_result()
    mock_post = MagicMock(side_effect=Exception("network fail"))
    dummy_requests = MagicMock()
    dummy_requests.post = mock_post
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch(
            "requests.post",
            mock_post,
        ),
    ):
        notifier = SlackNotifier("https://hooks.example/x")
        with pytest.raises(NotifyError) as caught:
            notifier.notify(result)
        out = caught.value.print_text
        assert "Failed to send" in out
        assert "Failed to build" not in out


def test_slack_build_error_distinct_from_post_error():
    """Text-construction bug vs POST failure must be distinguishable."""
    result = _make_result()
    # Make _build_slack_text raise KeyError to simulate text bug
    with patch.object(SlackNotifier, "_build_slack_text", side_effect=KeyError("review_count")):
        dummy_requests = MagicMock()
        dummy_requests.post = MagicMock()
        with patch.dict("sys.modules", {"requests": dummy_requests}):
            notifier = SlackNotifier("https://hooks.example/x")
            with pytest.raises(NotifyError) as caught:
                notifier.notify(result)
            out = caught.value.print_text
            assert "Failed to build slack text" in out
            assert "review_count" in out
            # POST should not have been called
            dummy_requests.post.assert_not_called()

    # POST failure should still be "Failed to send", not "Failed to build"
    mock_post = MagicMock(side_effect=Exception("network fail"))
    dummy_requests = MagicMock()
    dummy_requests.post = mock_post
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch("requests.post", mock_post),
    ):
        notifier = SlackNotifier("https://hooks.example/x")
        with pytest.raises(NotifyError) as caught:
            notifier.notify(result)
        out = caught.value.print_text
        assert "Failed to send" in out
        assert "Failed to build" not in out

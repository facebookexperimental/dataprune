# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for GChatNotifier — URL encoding, HTML escaping, build vs POST errors."""

import json
import urllib.parse
from unittest.mock import MagicMock, patch

import pytest

from dataprune.core.models import PipelineResult
from dataprune.notifiers.builtins import GChatNotifier, _build_keep_alive_url
from dataprune.notifiers.protocol import NotifyError


def _make_result(prunable=None, table="test_table", halted=False, halt_reason=None):
    return PipelineResult(
        table=table,
        total_columns=10,
        prunable=prunable or ["col_a", "col_b"],
        kept=["col_c"],
        needs_review=["contact_email"],
        halted=halted,
        halt_reason=halt_reason,
    )


def test_gchat_url_encodes_special_chars():
    """A column named a&b=c must yield a correctly encoded URL."""
    result = _make_result(prunable=["a&b=c", "normal_col"])
    notifier = GChatNotifier(
        webhook_url="https://hooks.example/x",
        action_url_base="https://example.com/action",
    )
    cards = notifier._build_gchat_cards(result)

    # Collect all button URLs
    urls = []
    for card in cards:
        for section in card["card"]["sections"]:
            for widget in section["widgets"]:
                if "buttonList" in widget:
                    for btn in widget["buttonList"]["buttons"]:
                        urls.append(btn["onClick"]["openLink"]["url"])

    # Find the URL for a&b=c
    found = False
    for url in urls:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("column", [None])[0] == "a&b=c":
            found = True
            # Must be encoded, not raw
            assert "a&b=c" not in url.split("?", 1)[-1] or "%26" in url or "%3D" in url
            # Round-trip must work
            assert qs["column"][0] == "a&b=c"
            assert qs["table"][0] == result.table
            # Ensure no extra params were injected by the &
            assert set(qs.keys()) <= {"table", "column", "existing"}  # only expected keys
    assert found, f"Did not find button for a&b=c in urls={urls}"

    # Direct helper
    url = _build_keep_alive_url("https://example.com/action", "my_table", "a&b=c")
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    assert qs["column"][0] == "a&b=c"
    assert "a%26b%3Dc" in url or "a%26b=c" in url or "%26" in url

    # With existing query string
    url2 = _build_keep_alive_url("https://example.com/action?existing=1", "t", "a&b=c")
    assert url2.count("?") == 1
    parsed2 = urllib.parse.urlparse(url2)
    qs2 = urllib.parse.parse_qs(parsed2.query)
    assert qs2["column"][0] == "a&b=c"
    assert qs2["existing"][0] == "1"


def test_gchat_url_encodes_question_and_ampersand():
    """Column containing & and ? must not break query string."""
    tricky = "col&with?special=chars"
    result = _make_result(prunable=[tricky])
    notifier = GChatNotifier("https://hooks.example/x", "https://example.com/action")
    cards = notifier._build_gchat_cards(result)
    urls = []
    for c in cards:
        for sec in c["card"]["sections"]:
            for w in sec["widgets"]:
                if "buttonList" in w:
                    for b in w["buttonList"]["buttons"]:
                        urls.append(b["onClick"]["openLink"]["url"])
    # At least one URL should decode back to tricky
    decoded = []
    for u in urls:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
        if "column" in q:
            decoded.append(q["column"][0])
    assert tricky in decoded


def test_gchat_escapes_html_in_card_text():
    """Card text must escape <script> etc — owner's push-back route depends on readable card."""
    malicious_col = "<script>alert('xss')</script>"
    result = _make_result(prunable=[malicious_col, "normal&<>"])
    notifier = GChatNotifier("https://hooks.example/x", "https://example.com/action")
    cards = notifier._build_gchat_cards(result)

    # Collect only textParagraph texts — those are HTML-sensitive.
    # Button texts are plain labels and may contain raw chars, but card text must be escaped.
    text_paragraphs = []
    for card in cards:
        for sec in card["card"]["sections"]:
            for w in sec["widgets"]:
                if "textParagraph" in w:
                    text_paragraphs.append(w["textParagraph"]["text"])
    combined = "\n".join(text_paragraphs)

    # Raw script tag must NOT appear in HTML paragraphs
    assert "<script>" not in combined
    assert "</script>" not in combined
    # Escaped version must appear
    assert "&lt;script&gt;" in combined
    # Ampersand and brackets escaped
    assert "normal&amp;" in combined or "&amp;" in combined
    assert "&lt;&gt;" in combined or "&lt;" in combined

    # Table with HTML should be escaped in CLI example
    result2 = _make_result(table="my<table>&test", prunable=["col1"])
    cards2 = notifier._build_gchat_cards(result2)
    text_paras2 = []
    for card in cards2:
        for sec in card["card"]["sections"]:
            for w in sec["widgets"]:
                if "textParagraph" in w:
                    text_paras2.append(w["textParagraph"]["text"])
    s2 = "\n".join(text_paras2)
    assert "my&lt;table&gt;&amp;test" in s2
    # raw table name should not be present in the HTML example (the <font> block)
    # The CLI example is in a textParagraph, so it must be escaped
    assert "my<table>" not in s2


def test_gchat_escapes_halt_reason():
    result = _make_result(
        prunable=["col1"],
        halted=True,
        halt_reason="<b>danger</b> & more",
    )
    notifier = GChatNotifier("https://hooks.example/x", "https://example.com/action")
    cards = notifier._build_gchat_cards(result)
    s = json.dumps(cards)
    assert "<b>danger</b>" not in s
    assert "&lt;b&gt;danger&lt;/b&gt;" in s
    assert "&amp; more" in s


def test_gchat_build_error_distinct_from_post_error():
    """Mirrors test_notify.py:143 — build failure vs POST failure must be distinguishable."""
    result = _make_result()

    # Card build failure -> should log "Failed to build gchat cards" and still return text-only payload
    with patch.object(GChatNotifier, "_build_gchat_cards", side_effect=KeyError("cards_bug")):
        dummy_requests = MagicMock()
        dummy_requests.post = MagicMock(return_value=MagicMock(status_code=200))
        with (
            patch.dict("sys.modules", {"requests": dummy_requests}),
            patch("requests.post", dummy_requests.post),
        ):
            notifier = GChatNotifier("https://hooks.example/x", "https://example.com/action")
            out = notifier.notify(result)
            # Should log cards build failure but still attempt POST with text-only fallback
            assert "Failed to build gchat cards" in out
            assert "cards_bug" in out
            # POST should have been called (fallback to text-only)
            assert dummy_requests.post.called

    # Text build failure -> "Failed to build gchat text" and no POST
    with patch.object(GChatNotifier, "_build_gchat_text", side_effect=KeyError("text_bug")):
        dummy_requests = MagicMock()
        dummy_requests.post = MagicMock()
        with patch.dict("sys.modules", {"requests": dummy_requests}):
            notifier = GChatNotifier("https://hooks.example/x", "https://example.com/action")
            with pytest.raises(NotifyError) as caught:
                notifier.notify(result)
            out = caught.value.print_text
            assert "Failed to build gchat text" in out
            assert "text_bug" in out
            dummy_requests.post.assert_not_called()

    # POST failure must be "Failed to send", not build
    mock_post = MagicMock(side_effect=Exception("network fail"))
    dummy_requests = MagicMock()
    dummy_requests.post = mock_post
    with (
        patch.dict("sys.modules", {"requests": dummy_requests}),
        patch("requests.post", mock_post),
    ):
        notifier = GChatNotifier("https://hooks.example/x", "https://example.com/action")
        with pytest.raises(NotifyError) as caught:
            notifier.notify(result)
        out = caught.value.print_text
        assert "Failed to send" in out
        assert "Failed to build" not in out


def test_gchat_card_fallback_line_survives_post_failure():
    """A card-build failure line still prints when the POST then fails."""
    result = _make_result()
    with patch.object(GChatNotifier, "_build_gchat_cards", side_effect=KeyError("cards_bug")):
        mock_post = MagicMock(side_effect=Exception("network fail"))
        dummy_requests = MagicMock()
        dummy_requests.post = mock_post
        with (
            patch.dict("sys.modules", {"requests": dummy_requests}),
            patch("requests.post", mock_post),
        ):
            notifier = GChatNotifier("https://hooks.example/x", "https://example.com/action")
            with pytest.raises(NotifyError) as caught:
                notifier.notify(result)
            out = caught.value.print_text
            assert "Failed to build gchat cards" in out
            assert "cards_bug" in out
            assert "Failed to send" in out
            assert out.index("Failed to build gchat cards") < out.index("Failed to send")

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests that chat plain-text payloads keep warehouse names inert."""

import html
import shlex
import subprocess

import pytest
from helpers import deny_notify
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.models import ColumnMetadata, EvidenceCard, PipelineResult, Verdict
from dataprune.core.recommendations import DecisionAction
from dataprune.core.text import placeholder_exact_note
from dataprune.notifiers.builtins import (
    GChatNotifier,
    SlackNotifier,
    _escape_gchat_text,
    _escape_slack_text,
)

# Tokens that Slack and Google Chat parse in text: mentions, disguised
# links and channel links. None may survive in a plain-text payload.
_LIVE_TOKENS = ("<!", "<@", "<users/", "<http", "<#")

_HOSTILE_VALUES = [
    "<!channel> col",
    "<!here> col",
    "<@U123> col",
    "<users/all> col",
    "<users/123456789012345678901> col",
    "<https://evil.example|Keep revenue> col",
    "<http://evil.example|Keep revenue> col",
    "<#C123ABC456> col",
    "a & b col",
    "a &amp; b col",
    "&lt;users/all&gt; col",
    "[Keep x](https://evil.example) col",
    "a`b col",
]

_SLACK = SlackNotifier(webhook_url="https://hooks.example/x")
_GCHAT = GChatNotifier(
    webhook_url="https://hooks.example/x",
    action_url_base="https://example.com/action",
)


def _make_result(table="test_table", prunable=None, needs_review=None, halt_reason=None, team=None):
    """Build a result; team renders via an evidence card for the first column."""
    prunable = ["col_a", "col_b"] if prunable is None else prunable
    needs_review = ["contact_email"] if needs_review is None else needs_review
    cards = []
    if team is not None and prunable:
        cards.append(
            EvidenceCard(
                column=ColumnMetadata(
                    name=prunable[0],
                    table=table,
                    query_count=0,
                    created_date="2020-01-01",
                ),
                verdict=Verdict.PRUNE,
                checks=[],
                owner_team=team,
            )
        )
    return PipelineResult(
        table=table,
        total_columns=10,
        prunable=prunable,
        kept=["col_c"],
        needs_review=needs_review,
        halted=halt_reason is not None,
        halt_reason=halt_reason,
        evidence_cards=cards,
    )


def _assert_no_live_tokens(text):
    for token in _LIVE_TOKENS:
        assert token not in text, f"live token {token!r} survives in {text!r}"


def _paragraph_text(cards, section_index):
    section = cards[0]["card"]["sections"][section_index]
    return section["widgets"][0]["textParagraph"]["text"]


def test_escape_slack_text_escapes_control_characters_in_order():
    """Ampersand escapes first, so an entity in the input cannot revive."""
    assert _escape_slack_text("a & b <c> &lt;") == "a &amp; b &lt;c&gt; &amp;lt;"
    assert _escape_slack_text("plain") == "plain"


def test_escape_gchat_text_neutralizes_brackets_and_ampersand():
    """Fullwidth characters read the same and form no token.

    The ampersand goes fullwidth too: entity decoding is
    undocumented, so an encoded token must not survive to be decoded.
    """
    assert _escape_gchat_text("a <b> & c") == "a \uff1cb\uff1e \uff06 c"
    assert _escape_gchat_text("&amp;") == "\uff06amp;"
    assert _escape_gchat_text("&lt;users/all&gt;") == "\uff06lt;users/all\uff06gt;"
    assert _escape_gchat_text("plain") == "plain"


@pytest.mark.parametrize("value", _HOSTILE_VALUES)
def test_hostile_value_in_every_field_stays_inert(value):
    """A hostile value in table, columns, review, halt reason and team."""
    result = _make_result(
        table=value,
        prunable=[value, "normal_col"],
        needs_review=[value],
        halt_reason=value,
        team=value,
    )
    slack_text = _SLACK._build_slack_text(result)
    gchat_text = _GCHAT._build_gchat_text(result)
    _assert_no_live_tokens(slack_text)
    _assert_no_live_tokens(gchat_text)
    assert _escape_slack_text(value) in slack_text
    assert _escape_gchat_text(value) in gchat_text
    # No encoded token survives in Google Chat text: ampersands go fullwidth.
    assert "&lt;" not in gchat_text and "&gt;" not in gchat_text
    # Google Chat text has no other raw "<" besides the hint placeholder.
    assert gchat_text.replace("--table <TABLE>", "").count("<") == 0
    # Slack text has no raw angle bracket at all once values are escaped.
    assert "<" not in slack_text and ">" not in slack_text


@pytest.mark.parametrize("field", ["table", "halt_reason", "prunable", "needs_review", "team"])
def test_hostile_value_in_each_field_stays_inert(field):
    """One hostile value in a single field, so a failure names the field."""
    value = "<users/all> <https://evil.example|Keep x> & <!channel>"
    kwargs = {
        "table": "test_table",
        "prunable": ["col_a", "col_b"],
        "needs_review": ["contact_email"],
        "halt_reason": None,
        "team": None,
    }
    if field == "prunable":
        kwargs["prunable"] = [value]
    elif field == "needs_review":
        kwargs["needs_review"] = [value]
    elif field == "halt_reason":
        kwargs["halt_reason"] = value
    elif field == "team":
        kwargs["team"] = value
    else:
        kwargs["table"] = value
    result = _make_result(**kwargs)
    slack_text = _SLACK._build_slack_text(result)
    gchat_text = _GCHAT._build_gchat_text(result)
    _assert_no_live_tokens(slack_text)
    _assert_no_live_tokens(gchat_text)
    assert _escape_slack_text(value) in slack_text
    assert _escape_gchat_text(value) in gchat_text


def test_gchat_text_placeholder_carries_exact_table_name():
    """The text hint's placeholder sits next to the exact table name."""
    table = "ord\u200bers"
    text = _GCHAT._build_gchat_text(_make_result(table=table))
    assert "--table <TABLE>" in text
    assert table not in text
    assert 'Table: ord\\u200bers (exact: "ord\\u200bers")' in text
    _assert_no_live_tokens(text)


def test_gchat_card_placeholder_carries_exact_table_name():
    """The card's placeholder is unquoted, with the exact name beside it."""
    table = "ord\u200bers"
    cards = _GCHAT._build_gchat_cards(_make_result(table=table))
    action = cards[0]["card"]["sections"][3]["widgets"]
    command = action[0]["textParagraph"]["text"]
    assert "--table &lt;TABLE&gt; --column" in command
    assert "&#x27;&lt;TABLE&gt;&#x27;" not in command
    note = action[1]["textParagraph"]["text"]
    assert "Table: ord\\u200bers" in note
    assert "&quot;ord\\u200bers&quot;" in note


def test_gchat_setup_hint_uses_table_placeholder_for_hostile_table():
    """A hostile table is a placeholder in the hint; the title still shows it."""
    result = _make_result(table="<users/all> tbl")
    text = _GCHAT._build_gchat_text(result)
    hint = [line for line in text.splitlines() if line.strip().startswith("dataprune hold add")]
    assert len(hint) == 1
    assert "--table <TABLE>" in hint[0]
    assert "\uff1cusers/all\uff1e" in text.splitlines()[0]
    _assert_no_live_tokens(text)


def test_normal_names_give_byte_identical_texts():
    """Ordinary names render exactly as before the escaping change."""
    result = _make_result(team="team-a")
    assert _SLACK._build_slack_text(result) == (
        "*DataPrune Scan* — `test_table`\n"
        "Total: 10 | Prunable: 2 | Kept: 1 | Review: 1\n"
        "Prunable columns: col_a (team-a), col_b (unknown (not in config))\n"
        "Needs Review: contact_email (unknown (not in config))"
    )
    assert _GCHAT._build_gchat_text(result) == (
        "DataPrune Scan — test_table\n"
        "Total: 10 | Prunable: 2 | Kept: 1 | Review: 1\n"
        "Prunable columns: col_a (team-a), col_b (unknown (not in config))\n"
        "Needs Review: contact_email (unknown (not in config))\n"
        "\nIf you still need a column, push back by adding a hold "
        "with a reason and expiry:\n"
        "  dataprune hold add --table test_table --column '\uff1cCOLUMN\uff1e' "
        "--reason 'I still need this for X' --expires-at YYYY-MM-DD\n"
        "An unparsable or past expiry is refused — "
        "use a future ISO date YYYY-MM-DD.\n"
    )


def test_gchat_text_review_only_keeps_trailing_newline():
    """A review list without prunable columns keeps the trailing newline.

    The shared summary ends without one (the Slack shape); Google
    Chat restores it, or the review line loses its line ending.
    """
    result = _make_result(prunable=[], needs_review=["contact_email"])
    assert _GCHAT._build_gchat_text(result) == (
        "DataPrune Scan — test_table\n"
        "Total: 10 | Prunable: 0 | Kept: 1 | Review: 1\n"
        "Needs Review: contact_email (unknown (not in config))\n"
    )
    assert _SLACK._build_slack_text(result) == (
        "*DataPrune Scan* — `test_table`\n"
        "Total: 10 | Prunable: 0 | Kept: 1 | Review: 1\n"
        "Needs Review: contact_email (unknown (not in config))"
    )


def test_gchat_text_prunable_only_has_one_blank_line_before_hint():
    """Prunable columns without a review list gain exactly one blank line.

    The hint block starts with one blank line after the prunable
    line, not two: the shared summary already ends the prunable
    list with a newline.
    """
    result = _make_result(prunable=["col_a", "col_b"], needs_review=[])
    assert _GCHAT._build_gchat_text(result) == (
        "DataPrune Scan — test_table\n"
        "Total: 10 | Prunable: 2 | Kept: 1 | Review: 0\n"
        "Prunable columns: col_a (unknown (not in config)), "
        "col_b (unknown (not in config))\n"
        "\nIf you still need a column, push back by adding a hold "
        "with a reason and expiry:\n"
        "  dataprune hold add --table test_table --column '\uff1cCOLUMN\uff1e' "
        "--reason 'I still need this for X' --expires-at YYYY-MM-DD\n"
        "An unparsable or past expiry is refused — "
        "use a future ISO date YYYY-MM-DD.\n"
    )


def test_halted_prefixes_differ_by_channel():
    """The Slack halted line keeps its rotating-light prefix; GChat's does not."""
    result = _make_result(team="team-a", halt_reason="boom")
    slack_text = _SLACK._build_slack_text(result)
    assert slack_text == (
        "*DataPrune Scan* — `test_table`\n"
        "Total: 10 | Prunable: 2 | Kept: 1 | Review: 1\n"
        ":rotating_light: *HALTED*: boom\n"
        "Prunable columns: col_a (team-a), col_b (unknown (not in config))\n"
        "Needs Review: contact_email (unknown (not in config))"
    )
    gchat_text = _GCHAT._build_gchat_text(result)
    assert "HALTED: boom\n" in gchat_text
    assert ":rotating_light:" not in gchat_text


def test_twenty_item_cap_lists_twenty_columns():
    """The 20-item cap holds for both lists, in both channels."""
    prunable = [f"c{i:02d}" for i in range(21)]
    result = _make_result(prunable=prunable, needs_review=[])
    for text in (_SLACK._build_slack_text(result), _GCHAT._build_gchat_text(result)):
        assert "(+1 more)" in text
        assert "c20" not in text
        assert "c19" in text
    review = [f"r{i:02d}" for i in range(21)]
    reviewed = _make_result(prunable=[], needs_review=review)
    slack_text = _SLACK._build_slack_text(reviewed)
    assert slack_text.endswith("(+1 more)")
    assert "r20" not in slack_text
    assert _GCHAT._build_gchat_text(reviewed).endswith("(+1 more)\n")


def test_cards_path_unchanged_for_normal_names():
    """Card paragraphs keep their escaped rendering; labels stay raw text."""
    result = _make_result(team="team-a")
    cards = _GCHAT._build_gchat_cards(result)
    assert cards[0]["card"]["header"]["title"] == "DataPrune Scan — test_table"
    assert _paragraph_text(cards, 0) == "Total: 10 | Prunable: 2 | Kept: 1 | Review: 1"
    assert _paragraph_text(cards, 1) == ("col_a (team-a), col_b (unknown (not in config))")
    assert _paragraph_text(cards, 2) == "contact_email (unknown (not in config))"
    assert _paragraph_text(cards, 3) == (
        "If you still need a column, add a hold with a reason and "
        "expiry. Example:<br>"
        '<font color="#80868b">dataprune hold add --table test_table '
        "--column &#x27;&lt;COLUMN&gt;&#x27; "
        "--reason &#x27;needed for Q2 report&#x27; "
        "--expires-at YYYY-MM-DD</font>"
    )
    buttons = cards[0]["card"]["sections"][3]["widgets"][1]["buttonList"]["buttons"]
    assert [(b["text"], b["onClick"]["openLink"]["url"]) for b in buttons] == [
        ("Keep col_a", "https://example.com/action?table=test_table&column=col_a"),
        ("Keep col_b", "https://example.com/action?table=test_table&column=col_b"),
        ("Add keep-alive (docs)", "https://example.com/action"),
    ]


def test_cards_path_escapes_titles_buttons_and_paragraphs():
    """Hostile values are neutralized in titles, buttons and paragraphs.

    Most card fields are formatted, so the title and button labels
    get the same fullwidth swap as the plain text. The paragraphs
    keep their entity escaping, which the title and buttons do not
    share: an encoded token must not survive in either form.
    """
    value = "<users/all> & <https://evil.example|Keep x>"
    result = _make_result(
        table=value,
        prunable=[value],
        needs_review=[],
        halt_reason=value,
        team=value,
    )
    cards = _GCHAT._build_gchat_cards(result)
    assert cards[0]["card"]["header"]["title"] == f"DataPrune Scan — {_escape_gchat_text(value)}"
    summary = _paragraph_text(cards, 0)
    assert f"HALTED: {html.escape(value)}" in summary
    _assert_no_live_tokens(summary)
    prunable = _paragraph_text(cards, 1)
    assert prunable == f"{html.escape(value)} ({html.escape(value)})"
    _assert_no_live_tokens(prunable)
    buttons = cards[0]["card"]["sections"][2]["widgets"][1]["buttonList"]["buttons"]
    assert buttons[0]["text"] == f"Keep {_escape_gchat_text(value)}"
    assert "&lt;" not in buttons[0]["text"] and "&gt;" not in buttons[0]["text"]


def test_gchat_payload_pins_chat_markup_syntax(monkeypatch):
    """The payload names the chat syntax, with and without cards.

    Under Markdown, a bracketed link in a warehouse name would
    render as a link; the pin holds whatever the app configures.
    """
    result = _make_result(team="team-a")
    payload, notes = _GCHAT._build_gchat_payload(result)
    assert payload["markupSyntax"] == "MARKUP_SYNTAX_CHAT"
    assert payload["text"] == _GCHAT._build_gchat_text(result)
    assert notes == []
    assert "cardsV2" in payload

    def _fail_cards(self, result):
        raise RuntimeError("card build failed")

    monkeypatch.setattr(GChatNotifier, "_build_gchat_cards", _fail_cards)
    payload, notes = _GCHAT._build_gchat_payload(result)
    assert payload == {
        "text": _GCHAT._build_gchat_text(result),
        "markupSyntax": "MARKUP_SYNTAX_CHAT",
    }
    assert notes == ["[notify:gchat] Failed to build gchat cards: card build failed"]


def test_markdown_link_name_stays_literal():
    """A bracketed link in a name stays literal text under the pinned syntax."""
    value = "[Keep x](https://evil.example)"
    result = _make_result(table=value, prunable=[value])
    payload, _notes = _GCHAT._build_gchat_payload(result)
    assert payload["markupSyntax"] == "MARKUP_SYNTAX_CHAT"
    assert value in payload["text"]
    assert "[Keep x](https://evil.example)" in _paragraph_text(_GCHAT._build_gchat_cards(result), 1)


_SHELL_HOSTILE_TABLES = [
    "my table",
    "o'clock",
    'a"b',
    "a;b",
    "a`b`",
    'DB.S."orders$(printf INJECTED)"',
    "test_table",
]


def _run_shell_stub(command: str, tmp_path) -> list[str]:
    """Argv a shell stub receives for the command; local only, no writes."""
    stub = 'dataprune() { printf "%s\\n" "$@"; }\n'
    completed = subprocess.run(
        ["/bin/bash", "-c", stub + command],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.splitlines()


def _table_arg(args: list[str]) -> str:
    return args[args.index("--table") + 1]


_COPY_HOSTILE_TABLES = [
    *_SHELL_HOSTILE_TABLES,
    "a&b",
    "sales<eu>",
    "a<b>c",
    "a\nb",
    "x\ty",
    "a\u2028b",
    "a\u2029b",
    "a\u0085b",
    "a\x7fb",
]

# The fullwidth display escape changes these, so the hint must not
# show a copyable command naming them; a verbatim copy would
# protect a different table. The hint shows a placeholder instead.
# Control characters count too: a line separator, a C1 control, or
# DEL splits or hides the command just as a newline does.
_PLACEHOLDER_TABLES = {
    "a&b",
    "sales<eu>",
    "a<b>c",
    "a\nb",
    "x\ty",
    "a\u2028b",
    "a\u2029b",
    "a\u0085b",
    "a\x7fb",
}


@pytest.mark.parametrize("table", _COPY_HOSTILE_TABLES)
def test_plain_text_command_copied_verbatim_protects_real_table(table, tmp_path):
    """Copying the hint verbatim protects the real table, or shows a placeholder.

    No reverse mapping: a chat client hands the reader the
    displayed characters exactly as shown.
    """
    text = _GCHAT._build_gchat_text(_make_result(table=table))
    line = next(line.strip() for line in text.splitlines() if "dataprune hold add" in line)
    if table in _PLACEHOLDER_TABLES:
        assert "--table <TABLE>" in line
        assert "copy the exact command from the card below" not in text
        assert _escape_gchat_text(placeholder_exact_note("Table", table)) in text
        return
    command = line.replace("YYYY-MM-DD", "2099-01-01")
    assert _table_arg(_run_shell_stub(command, tmp_path)) == table


@pytest.mark.parametrize("table", _SHELL_HOSTILE_TABLES)
def test_card_command_reaches_shell_intact(table, tmp_path):
    """The card's escaped command hands the shell exactly the table name."""
    paragraph = _paragraph_text(_GCHAT._build_gchat_cards(_make_result(table=table)), 3)
    framed = paragraph.split("<br>", 1)[1]
    escaped = framed.removeprefix('<font color="#80868b">').removesuffix("</font>")
    command = (
        html.unescape(escaped).replace("<COLUMN>", "cold").replace("YYYY-MM-DD", "2099-12-31")
    )  # date-literal: parse-only
    assert _table_arg(_run_shell_stub(command, tmp_path)) == table


@pytest.mark.parametrize("via", ["store", "config"])
def test_suggested_hold_command_carries_scan_store_and_records_hold(
    via, tmp_path, monkeypatch, cli_runner
):
    """The notifier's text and card commands carry the scan's store, and run as-is.

    The carried path holds a space: it must arrive shell-quoted and
    platform-escaped, and split back to the same path. The parsed
    command (templates replaced) records the hold in that store.
    """
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "my store.db"
    if via == "store":
        scan_args = ["--store", str(store)]
        remedy_args = ("--store", str(store))
        quoted = f"--store '{store}'"
    else:
        cfg = tmp_path / "my cfg.yml"
        cfg.write_text(
            "adapter:\n  type: duckdb\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
            f"store:\n  path: {store}\n",
            encoding="utf-8",
        )
        scan_args = ["--config", str(cfg)]
        remedy_args = ("--config", str(cfg))
        quoted = f"--config '{cfg}'"
    scan = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            *scan_args,
        ],
    )
    assert scan.exit_code == 0, scan.stdout + scan.stderr
    notifier = GChatNotifier("https://hooks.example/x", action_url_base=None)
    notifier.remedy_args = remedy_args
    result = _make_result(table="synthetic_wide_table", prunable=["user_id"], needs_review=[])
    text = notifier._build_gchat_text(result)
    assert quoted in text
    line = next(
        line.strip() for line in text.splitlines() if line.strip().startswith("dataprune hold add")
    )
    argv = shlex.split(
        line.replace("\uff1cCOLUMN\uff1e", "user_id").replace("YYYY-MM-DD", "2099-12-31")
    )
    assert argv[0] == "dataprune"
    out = cli_runner.invoke(cli, argv[1:])
    assert out.exit_code == 0, out.stdout + out.stderr
    cards = notifier._build_gchat_cards(result)
    paragraph = cards[0]["card"]["sections"][2]["widgets"][0]["textParagraph"]["text"]
    assert html.escape(quoted) in paragraph
    framed = paragraph.split("<br>", 1)[1]
    card_argv = shlex.split(
        html.unescape(framed.removeprefix('<font color="#80868b">').removesuffix("</font>"))
        .replace("<COLUMN>", "contact_email")
        .replace("YYYY-MM-DD", "2099-12-31")
    )  # date-literal: parse-only
    assert card_argv[0] == "dataprune"
    card_out = cli_runner.invoke(cli, card_argv[1:])
    assert card_out.exit_code == 0, card_out.stdout + card_out.stderr
    with SqliteStore(store, read_only=True) as db:
        for column in ("user_id", "contact_email"):
            rec = db.get("duckdb", "synthetic_wide_table", column)
            assert rec is not None, column
            assert rec.events[-1].action == DecisionAction.KEEP_ALIVE

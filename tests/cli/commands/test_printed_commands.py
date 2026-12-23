# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Every printed dataprune command round-trips hostile names through the shell.

Each site builds its command from argv and quotes every argument, so a
name with spaces, separators, quotes, or substitutions stays one
argument. Commands print plainly, with no doubling: splitting the
printed line recovers the argv exactly, unless a table or column
value cannot copy exactly, in which case it becomes a placeholder.
"""

from __future__ import annotations

import html
import re
import shlex

import pytest

from dataprune.cli.commands._emit_context import (
    RunSelectionError,
    _resolve_store_table,
    select_store_run,
)
from dataprune.core.emit.gating import _command_spans
from dataprune.core.emit.withheld import _full_list_pointer
from dataprune.core.keep_alive.holds import (
    cli_command,
    lift_hint,
    rekey_command,
)
from dataprune.core.models import PipelineResult
from dataprune.core.text import (
    escape_comment_text,
    needs_reveal,
    placeholder_exact_note,
    shell_command,
)
from dataprune.notifiers.builtins import GChatNotifier, _escape_gchat_text

_GCHAT = GChatNotifier(
    webhook_url="https://hooks.example/x",
    action_url_base="https://example.com/action",
)

_HOSTILE = [
    "my table",
    "a;b",
    "a$(printf X)",
    "a`b`",
    "o'clock",
    'a"b',
    "a&b",
    "<x>",
    "a\nb",
    r"C:\new\tab.db",
    r"x\ny",
]


def _shown(value: str, placeholder: str) -> str:
    """The value as a printed command shows it: a placeholder when it cannot copy exactly."""
    return placeholder if needs_reveal(value) else value


def _unwrap_code_span(span: str) -> str:
    """Code span content, without its fence and padding."""
    match = re.match(r"(`+)(.*)\1$", span, re.DOTALL)
    assert match is not None, f"not a code span: {span!r}"
    body = match.group(2)
    if body.startswith(" ") and body.endswith(" "):
        body = body[1:-1]
    return body


def _command_in_backticks(text: str) -> str:
    """Backticked dataprune command; inner backticks stay intact."""
    start = text.index("`dataprune")
    end = text.rindex("`")
    assert start < end, f"no backticked command in {text!r}"
    return text[start + 1 : end]


def _gchat_result(table: str) -> PipelineResult:
    return PipelineResult(
        table=table,
        total_columns=1,
        prunable=["cold"],
        kept=[],
        needs_review=[],
    )


@pytest.mark.parametrize("table", _HOSTILE)
def test_shell_command_quotes_every_argument(table):
    """The helper itself round-trips a hostile value."""
    assert shlex.split(shell_command(["dataprune", "--table", table])) == [
        "dataprune",
        "--table",
        table,
    ]


@pytest.mark.parametrize("table", _HOSTILE)
def test_gchat_hint_round_trips(table):
    """Copying the plain-text hint verbatim protects the real table.

    The display escape changes the command for names with ``&``,
    ``<`` or ``>`` or a control character, so the hint shows a
    ``<TABLE>`` placeholder with the exact name next to it: a
    verbatim copy must never name a different table.
    """
    text = _GCHAT._build_gchat_text(_gchat_result(table))
    line = next(line.strip() for line in text.splitlines() if "dataprune hold add" in line)
    if "<TABLE>" in line:
        assert "--table <TABLE>" in line
        assert "copy the exact command from the card below" not in text
        assert _escape_gchat_text(placeholder_exact_note("Table", table)) in text
        return
    assert shlex.split(line) == [
        "dataprune",
        "hold",
        "add",
        "--table",
        table,
        "--column",
        "\uff1cCOLUMN\uff1e",
        "--reason",
        "I still need this for X",
        "--expires-at",
        "YYYY-MM-DD",
    ]


@pytest.mark.parametrize("table", _HOSTILE)
def test_gchat_card_command_round_trips(table):
    """The card's escaped command hands the shell exactly the table."""
    cards = _GCHAT._build_gchat_cards(_gchat_result(table))
    paragraph = cards[0]["card"]["sections"][2]["widgets"][0]["textParagraph"]["text"]
    framed = paragraph.split("<br>", 1)[1]
    escaped = framed.removeprefix('<font color="#80868b">').removesuffix("</font>")
    assert shlex.split(html.unescape(escaped)) == [
        "dataprune",
        "hold",
        "add",
        "--table",
        _shown(table, "<TABLE>"),
        "--column",
        "<COLUMN>",
        "--reason",
        "needed for Q2 report",
        "--expires-at",
        "YYYY-MM-DD",
    ]


@pytest.mark.parametrize("table", _HOSTILE)
@pytest.mark.parametrize("store", [None, "my store.db", "a;b.db"])
def test_gating_spans_round_trip(table, store):
    """Approve, force, and reopen spans hand the shell exactly the table."""
    approve, force, reopen = _command_spans(table, store)
    store_args = ["--store", store] if store else []
    for span, command in [
        (approve, ["dataprune", "approve"]),
        (force, ["dataprune", "approve", "--force"]),
        (reopen, ["dataprune", "reopen"]),
    ]:
        unwrapped = _unwrap_code_span(span)
        assert shlex.split(unwrapped) == (
            command
            + ["--table", _shown(table, "<TABLE>"), "--column", "<name>", "--reason", "<why>"]
            + store_args
        )


def test_placeholders_carry_the_exact_name():
    """A placeholder never stands alone: the exact name sits next to it.

    NBSP and zero-width names decide the placeholder with
    ``needs_reveal`` alone — a check on terminal-active characters
    only would print them raw and copyable-but-wrong.
    """
    table = "ord\u00a0ers"
    column = "x\u200by"
    hint = lift_hint(table, column, "s.db")
    assert "--table '<TABLE>'" in hint
    assert "--column '<COLUMN>'" in hint
    assert 'Table: ord\\u00a0ers (exact: "ord\\u00a0ers")' in hint
    assert 'Column: x\\u200by (exact: "x\\u200by")' in hint
    for span in _command_spans(table, "s.db"):
        assert "<TABLE>" in span


def test_full_list_pointer_carries_exact_table_note():
    pointer = _full_list_pointer("ord\u200bers")
    assert "<TABLE>" in pointer
    assert 'Table: ord\\u200bers (exact: "ord\\u200bers")' in pointer
    assert "exact:" not in _full_list_pointer("t")


def test_keep_lines_carry_exact_table_note():
    from dataprune.core.emit.markdown import _withheld_keep_lines

    lines = _withheld_keep_lines(["col_a"], "ord\u200bers", {"col_a": "PROPOSED"}, None, True)
    text = "\n".join(lines)
    assert "<TABLE>" in text
    assert 'Table: ord\\u200bers (exact: "ord\\u200bers")' in text
    plain = _withheld_keep_lines(["col_a"], "t", {"col_a": "PROPOSED"}, None, True)
    assert "exact:" not in "\n".join(plain)


def test_old_spelling_fix_with_carries_exact_table_note():
    from dataprune.core.keep_alive.holds import OldSpelling, old_spelling_refusal_message

    msg = old_spelling_refusal_message(
        "dbt",
        "ord\u200bers",
        [OldSpelling(table="orders", column="c", key="orders.c", kind="tag", reason=None)],
    )
    assert "<TABLE>" in msg
    assert 'Table: ord\\u200bers (exact: "ord\\u200bers")' in msg
    assert "Fix with:" in msg


@pytest.mark.parametrize("table", _HOSTILE)
def test_withheld_pointer_round_trips(table):
    """The checklist pointer hands the shell exactly the table."""
    pointer = _full_list_pointer(table)
    displayed = escape_comment_text(pointer)
    command = _command_in_backticks(displayed)
    assert shlex.split(command) == [
        "dataprune",
        "checklist",
        "--store",
        "<store>",
        "--table",
        _shown(table, "<TABLE>"),
    ]


@pytest.mark.parametrize("table", _HOSTILE)
def test_hold_remove_hints_round_trip(table):
    """Hold-remove hints hand the shell exactly the table, column, and store."""
    column = "co`l umn"
    store = "st;ore.db"
    hint = lift_hint(table, column, store)
    command = _command_in_backticks(hint)
    assert shlex.split(command) == [
        "dataprune",
        "hold",
        "remove",
        "--table",
        _shown(table, "<TABLE>"),
        "--column",
        _shown(column, "<COLUMN>"),
        "--store",
        store,
        "--reason",
        "<why>",
    ]


@pytest.mark.parametrize("table", _HOSTILE)
def test_cli_command_round_trips(table):
    """cli_command quotes raw argv: top-level and grouped shapes."""
    command = cli_command(
        "scan",
        "--adapter",
        "my adapter",
        "--table",
        table,
        "--store",
        "my store.db",
        config="my cfg.yml",
    )
    assert shlex.split(command) == [
        "dataprune",
        "scan",
        "--adapter",
        "my adapter",
        "--table",
        _shown(table, "<TABLE>"),
        "--store",
        "my store.db",
        "--config",
        "my cfg.yml",
    ]
    grouped = cli_command("add", "--table", table, config="my cfg.yml", group="hold")
    assert shlex.split(grouped) == [
        "dataprune",
        "hold",
        "add",
        "--table",
        _shown(table, "<TABLE>"),
        "--config",
        "my cfg.yml",
    ]


@pytest.mark.parametrize("table", _HOSTILE)
def test_hold_rekey_command_round_trips(table):
    """The hold rekey remedy hands the shell exactly the hostile names."""
    command = rekey_command(
        adapter="my adapter",
        table=table,
        from_table="old table",
        to_table="new;table",
        dry_run=True,
        store_path="my store.db",
        config="my cfg.yml",
    )
    assert shlex.split(command) == [
        "dataprune",
        "hold",
        "rekey",
        "--adapter",
        "my adapter",
        "--table",
        _shown(table, "<TABLE>"),
        "--from",
        "old table",
        "--to",
        "new;table",
        "--dry-run",
        "--store",
        "my store.db",
        "--config",
        "my cfg.yml",
    ]


@pytest.mark.parametrize("table", _HOSTILE)
def test_rescan_command_round_trips(table):
    """The re-scan remedies hand the shell exactly the hostile names.

    The old-spelling refusals build their re-scan through
    ``cli_command`` with this argv shape: a scan with adapter and
    table, matcher-input flags, and store.
    """
    command = cli_command(
        "scan",
        "--adapter",
        "my adapter",
        "--table",
        table,
        "--adapter-option",
        "manifest=some path.json",
        "--store",
        "my store.db",
        config="my cfg.yml",
    )
    assert shlex.split(command) == [
        "dataprune",
        "scan",
        "--adapter",
        "my adapter",
        "--table",
        _shown(table, "<TABLE>"),
        "--adapter-option",
        "manifest=some path.json",
        "--store",
        "my store.db",
        "--config",
        "my cfg.yml",
    ]


class _EmptyStore:
    """Store with no runs, for the record-selection messages."""

    def run_tables(self):
        return []

    def run_by_id(self, run_id, table=None):
        return None

    def list_runs(self, table=None, limit=None):
        return []


@pytest.mark.parametrize("store_path", ["my store.db", "a;b.db"])
def test_scan_hint_round_trips(store_path):
    """The no-runs message hands the shell exactly the store path."""
    with pytest.raises(RunSelectionError) as excinfo:
        _resolve_store_table(_EmptyStore(), None, store_path=store_path)
    command = _command_in_backticks(str(excinfo.value))
    assert shlex.split(command) == [
        "dataprune",
        "scan",
        "--store",
        store_path,
    ]
    assert command == shlex.join(["dataprune", "scan", "--store", store_path])


@pytest.mark.parametrize("table", _HOSTILE)
def test_runs_list_hint_round_trips(table):
    """The missing-run message hands the shell exactly the table."""
    with pytest.raises(RunSelectionError) as excinfo:
        select_store_run(
            _EmptyStore(),
            table=table,
            run_id="r1",
            require_latest=False,
            store_path="store.db",
        )
    command = _command_in_backticks(str(excinfo.value))
    assert shlex.split(command) == [
        "dataprune",
        "runs",
        "list",
        "--table",
        _shown(table, "<TABLE>"),
    ]


@pytest.mark.parametrize("store_path", ["my store.db", "a;b.db"])
def test_latest_run_hint_round_trips(store_path):
    """The no-latest-run message hands the shell exactly the store path."""
    with pytest.raises(RunSelectionError) as excinfo:
        select_store_run(
            _EmptyStore(),
            table="t",
            run_id=None,
            require_latest=False,
            store_path=store_path,
        )
    command = _command_in_backticks(str(excinfo.value))
    assert shlex.split(command) == [
        "dataprune",
        "scan",
        "--store",
        store_path,
    ]


@pytest.mark.parametrize(
    "store_path",
    [
        r"x\ny.db",
        "x\ny.db",
    ],
)
def test_scan_hint_distinguishes_backslash_and_newline_store_paths(store_path):
    """The no-runs message prints a backslash and a newline differently.

    A literal backslash prints once, never doubled; a real newline
    stays inside the quoted argument. Splitting recovers the exact
    path either way, and the two paths never print the same command.
    """
    with pytest.raises(RunSelectionError) as excinfo:
        _resolve_store_table(_EmptyStore(), None, store_path=store_path)
    command = _command_in_backticks(str(excinfo.value))
    assert "\\\\" not in command
    assert shlex.split(command) == [
        "dataprune",
        "scan",
        "--store",
        store_path,
    ]
    assert f"dataprune scan --store '{store_path}'" in command or "\n" in command

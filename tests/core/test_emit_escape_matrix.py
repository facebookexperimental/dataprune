# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Escape coverage: every record field, refusal scenario, separator, format.

Each case injects a hostile payload into one record field and asserts the
rendered output cannot break out a statement: DDL parses to ALTER-only,
cleanup-list headers stay comments with valid JSON, and markdown grows no
new statement lines. Reverting any single escape site must fail a case.
"""

from __future__ import annotations

import json
import re

import pytest
from cmarkgfm import markdown_to_html
from markdown_it import MarkdownIt
from sqlglot import exp, parse

from dataprune.core.emit import comment_line, emit, escape_comment_text, escape_markdown_text
from dataprune.core.runs import RunRecord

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


def _payload(sep: str) -> str:
    return f"evil{sep}{INJECTION}"


def _base_kwargs() -> dict:
    return {
        "run_id": "run1",
        "recorded_at": "2026-09-10T00:00:00+00:00",
        "table": "events_wide",
        "adapter": "duckdb",
        "funnel": {"discovered": 2, "final_prunable": 2},
        "prunable": ["ok_col"],
        "halted": False,
        "halt_reason": None,
        "warnings": {},
        "not_evaluated": [],
        "not_applicable": [],
        "needs_review": [],
    }


def _with_field(field: str, payload: str) -> dict:
    kwargs = _base_kwargs()
    if field == "column":
        kwargs["prunable"] = ["ok_col", payload]
    elif field == "review_col":
        kwargs["needs_review"] = [payload]
    elif field == "guard_ne":
        kwargs["not_evaluated"] = [payload]
    elif field == "guard_na":
        kwargs["not_applicable"] = [payload]
    elif field == "table":
        kwargs["table"] = payload
    elif field == "run_id":
        kwargs["run_id"] = payload
    elif field == "adapter":
        kwargs["adapter"] = payload
    elif field == "recorded_at":
        kwargs["recorded_at"] = payload
    elif field == "halt_reason":
        kwargs["halted"] = True
        kwargs["halt_reason"] = payload
    elif field == "relation":
        kwargs["relation_name"] = payload
    elif field == "cleanup_path":
        kwargs["cleanup_list_path"] = payload
    elif field == "warn_key":
        # No forced not_evaluated: the not_evaluated scenario covers the
        # refusal path, other scenarios cover the checklist warnings list.
        kwargs["warnings"] = {payload: "note"}
    elif field == "warn_value":
        kwargs["warnings"] = {"note": payload}
    elif field == "funnel":
        kwargs["funnel"] = {payload: 1, "discovered": 1}
    else:
        raise AssertionError(f"unknown field {field}")
    return kwargs


KEEP_PARTIAL_STATES: dict[str, str | None] = {
    "keep_direct": "PROPOSED",
    "keep_reopen": "EMITTED",
    "keep_unknown": None,
}


def _apply_scenario(kwargs: dict, scenario: str, field: str) -> dict:
    """Apply a scenario; returns the record kwargs."""
    if scenario == "halted":
        kwargs["halted"] = True
        kwargs["halt_reason"] = kwargs.get("halt_reason") or "breaker tripped"
    elif scenario == "not_evaluated":
        kwargs["not_evaluated"] = kwargs.get("not_evaluated") or ["lineage"]
    elif scenario == "blocked_only":
        pass
    elif scenario == "empty_clean":
        kwargs["prunable"] = []
    elif scenario == "review_only":
        kwargs["prunable"] = []
        kwargs["needs_review"] = kwargs.get("needs_review") or ["rev_col"]
    elif scenario == "examplewh_cfg":
        kwargs["adapter"] = "examplewh"
        kwargs["not_applicable"] = kwargs.get("not_applicable") or ["cleanup_list"]
    elif scenario == "examplewh_ddl":
        kwargs["adapter"] = "examplewh"
    elif scenario == "dbt_relation":
        kwargs["adapter"] = "dbt"
    elif scenario == "empty_funnel":
        kwargs["funnel"] = {}
    elif scenario == "na_warn":
        kwargs["not_applicable"] = kwargs.get("not_applicable") or ["cleanup_list"]
    elif scenario == "many_parts":
        if field == "table":
            kwargs["table"] = f"a.b.c.{kwargs['table']}"
        elif field == "relation":
            kwargs["relation_name"] = f"a.b.c.{kwargs['relation_name']}"
    return kwargs


FIELDS = [
    "column",
    "review_col",
    "guard_ne",
    "guard_na",
    "table",
    "run_id",
    "adapter",
    "recorded_at",
    "halt_reason",
    "relation",
    "cleanup_path",
    "warn_key",
    "warn_value",
    "funnel",
]

SCENARIOS = [
    "success",
    "halted",
    "not_evaluated",
    "blocked_only",
    "empty_clean",
    "review_only",
    "examplewh_cfg",
    "examplewh_ddl",
    "dbt_relation",
    "empty_funnel",
    "na_warn",
    "many_parts",
    "keep_blocked",
    "keep_direct",
    "keep_reopen",
    "keep_unknown",
]

# Fields whose raw payload may legally appear (quoted DDL identifiers).
RAW_OK_IN_DDL = {"column", "review_col", "table", "relation"}


def _assert_safe(output: str, fmt: str, field: str, payload: str, label: str) -> None:
    refused = "Refusing to emit" in output
    if fmt == "ddl":
        statements = [st for st in parse(output, read="duckdb") if st is not None]
        for statement in statements:
            assert isinstance(statement, (exp.Alter, exp.Semicolon)), (label, output)
        if refused or field not in RAW_OK_IN_DDL:
            assert payload not in output, (label, output)
    elif fmt == "cleanup-list":
        if "{" in output:
            for line in output.split("{", 1)[0].splitlines():
                assert line.startswith("#"), (label, line)
            json.loads(output[output.find("{") :])
        elif output.startswith("Refusing: cleanup-list snippet"):
            # A record naming a cleanup list, on an adapter with no
            # snippet hook: the whole refusal, and nothing else.
            assert output == (
                "Refusing: cleanup-list snippet for table 'events_wide': "
                "the record names a cleanup list, but the adapter supplies no "
                "cleanup-list snippet; use an adapter that supplies one for "
                "this list\n"
            ), (label, output)
            assert not any(line.startswith("DROP TABLE") for line in output.splitlines()), (
                label,
                output,
            )
        else:
            assert "Refusing to emit" in output or output.startswith("Cannot emit"), (
                label,
                output,
            )
            assert not any(line.startswith("DROP TABLE") for line in output.splitlines()), (
                label,
                output,
            )
        assert payload not in output, (label, output)
        assert not any(c != "\n" and (ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F) for c in output), (
            label,
            repr(output),
        )
    else:
        assert not any(line.startswith("DROP TABLE") for line in output.splitlines()), (
            label,
            output,
        )
        assert payload not in output, (label, output)
        # Checklist output carries no raw control bytes (identifiers never
        # print raw here), so ANSI stripping has nothing to strip.
        assert not any(c != "\n" and (ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F) for c in output), (
            label,
            repr(output),
        )


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("fmt", ["ddl", "cleanup-list", "markdown"])
def test_escape_matrix(field: str, scenario: str, fmt: str):
    for sep_name in sorted(SEPARATORS):
        payload = _payload(SEPARATORS[sep_name])
        label = f"separator {sep_name}"
        kwargs = _apply_scenario(_with_field(field, payload), scenario, field)
        keep_cols: list[str] | None = None
        states: dict[str, str] | None = None
        store_path: str | None = None
        if scenario == "blocked_only":
            approved: list[str] | None = []
        elif scenario == "keep_blocked":
            approved = []
            keep_cols = list(dict.fromkeys([*kwargs["prunable"], *kwargs["needs_review"]]))
            states = {c: "PROPOSED" for c in keep_cols}
            store_path = f"store-{payload}-<br>.db"
        elif scenario in KEEP_PARTIAL_STATES:
            if field in ("column", "review_col"):
                approved = ["ok_col"]
                keep_cols = [payload]
            else:
                if "zz_ok" not in kwargs["prunable"]:
                    kwargs["prunable"] = [*kwargs["prunable"], "zz_ok"]
                approved = [c for c in kwargs["prunable"] if c != "zz_ok"]
                keep_cols = ["zz_ok"]
            state = KEEP_PARTIAL_STATES[scenario]
            states = {c: state for c in keep_cols} if state else None
            store_path = f"store-{payload}-<br>.db"
        elif field == "review_col" and scenario == "success":
            approved = ["ok_col", payload]
        else:
            approved = ["ok_col"]
        rec = RunRecord(**kwargs)
        output = emit(
            rec,
            rec.to_dict(),
            fmt,
            approved_columns=approved,
            keep_verdict_columns=keep_cols,
            column_states=states,
            store_path=store_path,
        )
        _assert_safe(output, fmt, field, payload, label)


def test_cleanup_path_snippet_success_stays_a_comment(monkeypatch):
    """A snippet hook makes the cleanup path print: escaped, in the header.

    The matrix records name a list on an adapter with no hook, so
    that field only ever refuses there; a supplying adapter covers
    the printed path.
    """
    from cleanup_list_fake import register_flat_cleanup_list_adapter

    adapter = register_flat_cleanup_list_adapter(monkeypatch)
    for sep_name in sorted(SEPARATORS):
        payload = _payload(SEPARATORS[sep_name])
        kwargs = _with_field("cleanup_path", payload)
        kwargs["adapter"] = adapter
        rec = RunRecord(**kwargs)
        output = emit(rec, rec.to_dict(), "cleanup-list", approved_columns=["ok_col"])
        _assert_safe(output, "cleanup-list", "cleanup_path", payload, f"separator {sep_name}")
        assert json.loads(output[output.find("{") :]) == {"index": ["ok_col"]}


def test_escape_helper_covers_each_separator_class():
    assert escape_comment_text("a\nb") == "a\\nb"
    assert escape_comment_text("a\rb") == "a\\rb"
    assert escape_comment_text("a\u2028b") == "a\\u2028b"
    assert escape_comment_text("a\u2029b") == "a\\u2029b"
    assert escape_comment_text("a\u0085b") == "a\\u0085b"
    assert escape_comment_text("a\u0080b") == "a\\u0080b"
    assert escape_comment_text("a\x1bb") == "a\\u001bb"
    assert escape_comment_text("a\x0bb") == "a\\u000bb"
    assert escape_comment_text("a\x7fb") == "a\\u007fb"
    assert escape_comment_text("a\tb") == "a\\tb"
    assert escape_comment_text("plain") == "plain"


def test_command_prints_plainly_and_pastes_back_exactly():
    """Printed commands use no doubling: splitting recovers the argv."""
    import shlex

    from dataprune.core.text import shell_command

    argv = ["dataprune", "scan", "--store", "C:\\new\\tab.db"]
    assert shlex.split(shell_command(argv)) == argv
    assert shell_command(argv) == "dataprune scan --store 'C:\\new\\tab.db'"
    plain = ["dataprune", "hold", "add", "--table", "t", "--column", "a\\b"]
    assert shlex.split(shell_command(plain)) == plain


def test_command_placeholders_follow_needs_reveal():
    """A value that cannot copy exactly becomes <TABLE> or <COLUMN>."""
    from dataprune.core.text import substitute_placeholders

    assert substitute_placeholders(["dataprune", "--table", "evil\u202ecol"]) == [
        "dataprune",
        "--table",
        "<TABLE>",
    ]
    assert substitute_placeholders(["dataprune", "--column", "a\u00a0b", "--table", "t"]) == [
        "dataprune",
        "--column",
        "<COLUMN>",
        "--table",
        "t",
    ]
    assert substitute_placeholders(["dataprune", "--table", "plain"]) == [
        "dataprune",
        "--table",
        "plain",
    ]


def test_comment_line_escapes_whole_text():
    assert comment_line("--", "a\nb") == "-- a\\nb"
    assert comment_line("#", "x\ry") == "# x\\ry"
    assert comment_line("--", "ok") == "-- ok"


def test_markdown_helper_escapes_live_syntax():
    assert escape_markdown_text("![x](https://e/x.png)") == "&#33;&#91;x](https://e/x.png)"
    assert escape_markdown_text("[t](http://e)") == "&#91;t](http://e)"
    assert escape_markdown_text("a&b") == "a&amp;b"
    assert escape_markdown_text("a\\b") == "a\\\\b"
    assert escape_markdown_text("a<b") == "a&lt;b"
    assert escape_markdown_text("a`b") == "a&#96;b"


@pytest.mark.parametrize(
    "scenario",
    [
        "success",
        "blocked_only",
        "keep_direct",
        "keep_reopen",
        "keep_unknown",
        "halted",
        "not_evaluated",
        "empty_clean",
    ],
)
@pytest.mark.parametrize("field", FIELDS)
def test_markdown_breaks_inline_html(field: str, scenario: str):
    value = "x<br>y"
    kwargs = _apply_scenario(_with_field(field, value), scenario, field)
    store_path: str | None = None
    if scenario == "blocked_only":
        approved: list[str] | None = []
        keep_cols = None
        states = None
    elif scenario in KEEP_PARTIAL_STATES:
        approved = ["ok_col"]
        keep_cols = [value] if field in ("column", "review_col") else ["zz_ok"]
        if field not in ("column", "review_col"):
            kwargs["prunable"] = [*kwargs["prunable"], "zz_ok"]
            approved = [c for c in kwargs["prunable"] if c != "zz_ok"]
        state = KEEP_PARTIAL_STATES[scenario]
        states = {c: state for c in keep_cols} if state else None
        store_path = "store-<br>.db"
    else:
        approved = ["ok_col", value] if field == "review_col" else ["ok_col"]
        keep_cols = None
        states = None
        store_path = None
    rec = RunRecord(**kwargs)
    output = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=approved,
        keep_verdict_columns=keep_cols,
        column_states=states,
        store_path=store_path,
    )
    # Spans render brackets literally, so strip them (no backticks or
    # newlines inside this test's values) and require prose to break HTML.
    assert "<br>" not in _prose(output), output


def _prose(output: str) -> str:
    """Markdown output with code spans removed."""
    return re.sub(r"`+[^`\n]*`+", "", output)


def _assert_renders_no_html(output: str) -> None:
    """Parsed markdown must contain no raw HTML tags, nested or not."""
    stack = list(MarkdownIt().parse(output))
    while stack:
        token = stack.pop()
        assert token.type not in ("html_inline", "html_block"), output
        stack.extend(token.children or ())


def _assert_renders_no_links(output: str) -> None:
    """Parsed markdown must contain no links or images, nested or not."""
    stack = list(MarkdownIt().parse(output))
    while stack:
        token = stack.pop()
        assert token.type not in ("link_open", "image"), output
        stack.extend(token.children or ())
    html = markdown_to_html(output)
    assert "<a" not in html and "<img" not in html, html


@pytest.mark.parametrize("value", ["![x](https://e/x.png)", "[t](http://e)", "a](http://e)"])
@pytest.mark.parametrize("field", ["table", "column"])
@pytest.mark.parametrize("keep_state", ["none", "PROPOSED", "EMITTED", "unknown"])
def test_markdown_link_syntax_renders_no_links(field: str, value: str, keep_state: str):
    kwargs = _with_field(field, value)
    if keep_state == "none":
        keep_cols = None
        states = None
    else:
        keep_cols = [value] if field == "column" else ["zz_keep"]
        if field != "column":
            kwargs["prunable"] = [*kwargs["prunable"], "zz_keep"]
        states = None if keep_state == "unknown" else {c: keep_state for c in keep_cols}
    rec = RunRecord(**kwargs)
    blocked = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=[],
        keep_verdict_columns=keep_cols,
        column_states=states,
        store_path="rec.db",
    )
    _assert_renders_no_links(blocked)
    if field == "column":
        kwargs["prunable"] = ["ok_col", value]
    checklist = emit(
        RunRecord(**kwargs),
        RunRecord(**kwargs).to_dict(),
        "markdown",
        approved_columns=["ok_col"],
        keep_verdict_columns=keep_cols,
        column_states=states,
        store_path="rec.db",
    )
    _assert_renders_no_links(checklist)


@pytest.mark.parametrize(
    "scenario", ["not_evaluated", "blocked_only", "keep_direct", "keep_reopen"]
)
@pytest.mark.parametrize("field", FIELDS)
def test_markdown_backtick_payload_renders_no_html(field: str, scenario: str):
    value = "x`<br>y"
    kwargs = _apply_scenario(_with_field(field, value), scenario, field)
    if scenario == "blocked_only":
        approved: list[str] | None = []
        keep_cols = None
        states = None
        store_path: str | None = "s`<br>.db"
    elif scenario in KEEP_PARTIAL_STATES:
        approved = ["ok_col"]
        keep_cols = [value] if field in ("column", "review_col") else ["zz_ok"]
        if field not in ("column", "review_col"):
            kwargs["prunable"] = [*kwargs["prunable"], "zz_ok"]
            approved = [c for c in kwargs["prunable"] if c != "zz_ok"]
        state = KEEP_PARTIAL_STATES[scenario]
        states = {c: state for c in keep_cols} if state else None
        store_path = "s`<br>.db"
    else:
        approved = ["ok_col"]
        keep_cols = None
        states = None
        store_path = None
    rec = RunRecord(**kwargs)
    output = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=approved,
        keep_verdict_columns=keep_cols,
        column_states=states,
        store_path=store_path,
    )
    _assert_renders_no_html(output)


@pytest.mark.parametrize("state", ["PROPOSED", "REJECTED", "EMITTED", None])
@pytest.mark.parametrize("field", FIELDS)
def test_markdown_blocked_keep_breaks_html(field: str, state: str | None):
    value = "x<br>y"
    rec = RunRecord(**_with_field(field, value))
    blocked = [*rec.prunable, *[r for r in rec.needs_review if r not in rec.prunable]]
    states = {c: state for c in blocked} if state else None
    output = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=[],
        keep_verdict_columns=blocked,
        column_states=states,
        store_path="store-<br>.db",
    )
    assert "<br>" not in _prose(output), output


def test_markdown_hint_spans_show_raw_quoted_table_and_store():
    kwargs = _base_kwargs()
    kwargs["table"] = "t<x> y"
    kwargs["prunable"] = ["ok_col", "x", "y"]
    rec = RunRecord(**kwargs)
    store = "s<y> z.db"
    blocked = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=[],
        keep_verdict_columns=["x"],
        column_states={"x": "EMITTED", "y": "PROPOSED", "ok_col": "PROPOSED"},
        store_path=store,
    )
    # Nothing approved: the checklist renders, with the reopen and force
    # hints for the EMITTED KEEP column carrying the raw quoted names.
    reopen = (
        "`dataprune reopen --table 't<x> y' --column '<name>' --reason '<why>' --store 's<y> z.db'`"
    )
    assert reopen in blocked, blocked
    force_hint = (
        "`dataprune approve --force --table 't<x> y' --column '<name>' "
        "--reason '<why>' --store 's<y> z.db'`"
    )
    assert force_hint in blocked, blocked
    checklist = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=["ok_col"],
        keep_verdict_columns=["x"],
        column_states={"x": "EMITTED", "y": "PROPOSED"},
        store_path=store,
    )
    force = (
        "`dataprune approve --force --table 't<x> y' --column '<name>' "
        "--reason '<why>' --store 's<y> z.db'`"
    )
    assert force in checklist, checklist
    _assert_renders_no_html(blocked)
    _assert_renders_no_html(checklist)


def test_checklist_bucket_lists_show_raw_brackets():
    kwargs = _base_kwargs()
    kwargs["prunable"] = ["ok_col", "p<1", "k<2", "d<3", "r<4", "u<5"]
    rec = RunRecord(**kwargs)
    output = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=["ok_col"],
        keep_verdict_columns=["k<2", "d<3", "r<4", "u<5"],
        column_states={"d<3": "PROPOSED", "r<4": "EMITTED"},
        store_path="rec.db",
    )
    # Pending shows once; each KEEP column shows in its bucket and the KEEP
    # list, so reverting any one list site drops a count.
    assert output.count("- `p<1`") == 1
    assert output.count("- `k<2`") == 2
    assert output.count("- `d<3`") == 2
    assert output.count("- `r<4`") == 2
    assert output.count("- `u<5`") == 2
    _assert_renders_no_html(output)


@pytest.mark.parametrize("keep_state", ["none", "PROPOSED", "EMITTED", "unknown"])
def test_blocked_lists_show_single_backslash(keep_state: str):
    hostile = ["C:\\Users\\x", "a\nb"]
    kwargs = _base_kwargs()
    kwargs["table"] = "t"
    kwargs["prunable"] = ["ok_col", *hostile]
    if keep_state == "none":
        keep_cols = None
        states = None
    else:
        keep_cols = list(hostile)
        states = None if keep_state == "unknown" else {c: keep_state for c in hostile}
    rec = RunRecord(**kwargs)
    output = emit(
        rec,
        rec.to_dict(),
        "markdown",
        approved_columns=[],
        keep_verdict_columns=keep_cols,
        column_states=states,
        store_path="rec.db",
    )
    # Checklist withheld sections list one column per line; the items
    # must not double their backslashes first. (The CLI stack's
    # comma-joined form belongs to the blocked page, which the
    # checklist no longer renders for approval-blocked records.)
    if keep_state == "none":
        assert "- `C:\\Users\\x`" in output, output
        assert "- `a\\nb`" in output, output
        assert "C:\\\\Users" not in output
    else:
        assert output.count("- `C:\\Users\\x`") == 2, output
        assert output.count("- `a\\nb`") == 2, output
        label = {
            "PROPOSED": "PROPOSED or REJECTED columns override",
            "EMITTED": "APPROVED or EMITTED columns run",
            "unknown": "Override the KEEP verdict",
        }[keep_state]
        assert label in output, output
    html = markdown_to_html(output)
    assert "C:\\Users\\x" in html and "a\\nb" in html, html


def test_blocked_ddl_lists_show_readable_names():
    kwargs = _base_kwargs()
    kwargs["table"] = "t"
    kwargs["prunable"] = ["ok_col", "C:\\Users\\x", "a\nb"]
    rec = RunRecord(**kwargs)
    output = emit(
        rec,
        rec.to_dict(),
        "ddl",
        approved_columns=[],
        keep_verdict_columns=None,
        column_states=None,
        store_path="rec.db",
    )
    assert output.startswith("-- ")
    assert "C:\\Users\\x, a\\nb, ok_col" in output, output


def test_withheld_summary_pointer_names_table():
    from dataprune.core.emit.withheld import _withheld_summary

    out = _withheld_summary([f"c{i:02d}" for i in range(12)], "my_table")
    assert "dataprune checklist --store '<store>' --table my_table" in out


def test_withheld_summary_pointer_quotes_table():
    from dataprune.core.emit.withheld import _withheld_summary

    out = _withheld_summary([f"c{i:02d}" for i in range(12)], "my table; rm -rf /")
    assert "--table 'my table; rm -rf /'" in out


def test_withheld_summary_escapes_names():
    from dataprune.core.emit.withheld import _withheld_summary

    for sep_name in sorted(SEPARATORS):
        payload = _payload(SEPARATORS[sep_name])
        assert payload not in _withheld_summary(["ok_col", payload], "t"), sep_name


def test_dbt_refusals_escape_table():
    from dataprune.core.emit.gating import _emit_refusal

    for sep_name in sorted(SEPARATORS):
        payload = _payload(SEPARATORS[sep_name])
        kwargs = _base_kwargs()
        kwargs["table"] = f"model.proj.{payload}"
        kwargs["adapter"] = "dbt"
        dbt = _emit_refusal(RunRecord(**kwargs), "ddl", {})
        assert dbt is not None and payload not in dbt, sep_name


@pytest.mark.parametrize("field", ["table", "run_id", "adapter", "guard_na"])
def test_na_warning_escapes_each_field(field: str):
    from dataprune.core.emit.gating import not_applicable_warning

    for sep_name in sorted(SEPARATORS):
        payload = _payload(SEPARATORS[sep_name])
        kwargs = _with_field(field, payload)
        kwargs["not_applicable"] = kwargs.get("not_applicable") or ["cleanup_list"]
        warning = not_applicable_warning(RunRecord(**kwargs))
        assert warning is not None, sep_name
        assert payload not in warning, sep_name
        assert "\n" not in warning and "\r" not in warning, sep_name

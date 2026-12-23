# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list snippet: comment lines, then one JSON document.

Every snippet shape starts with the fixed declaration lines, carries
only comment lines above the payload, and ends with exactly one JSON
document. Consumers strip the comments and parse the rest as JSON:
a name outside the Basic Multilingual Plane is a surrogate pair that
only a JSON parser joins back into the real character.
"""

from __future__ import annotations

import json
import re
from typing import Any

from helpers import make_run_record

from dataprune.core.emit import emit_cleanup_list

_COOKIE = "# -*- coding: utf-8 -*-"
_DECLARATION = "# DataPrune cleanup-list snippet: comment lines, then one JSON document"
_NON_BMP_COLUMN = "col_\U0001f600"
_TAG_SEQUENCE = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"


def _record(prunable: list[str], **overrides: Any):
    fields: dict[str, Any] = {
        "run_id": "run_format_1",
        "recorded_at": "2026-09-10T00:00:00+00:00",
        "table": "t",
        "adapter": "duckdb",
    }
    fields.update(overrides)
    return make_run_record(prunable, **fields)


def _check_snippet(out: str) -> Any:
    """Check the declared shape; return the one parsed JSON document."""
    lines = out.splitlines()
    assert lines[0] == _COOKIE
    assert lines[1] == _DECLARATION
    # The declaration must not trip an encoding-cookie scan on lines 1-2.
    assert not re.search(r"coding\s*[:=]", lines[1]), lines[1]
    first_payload = next(i for i, line in enumerate(lines) if not line.startswith("#"))
    assert first_payload >= 2
    for line in lines[:first_payload]:
        assert line.startswith("#")
    payload_text = "\n".join(lines[first_payload:]) + "\n"
    assert all(ord(ch) < 128 for ch in payload_text), "snippet JSON must stay ASCII"
    parsed, end = json.JSONDecoder().raw_decode(payload_text)
    assert payload_text[end:].strip() == "", "exactly one JSON document, nothing after it"
    return parsed


def test_normal_snippet_is_comments_then_one_json_document():
    columns = ["col_a", _NON_BMP_COLUMN, _TAG_SEQUENCE]
    rec = _record(columns)
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=columns)
    parsed = _check_snippet(out)
    assert parsed == {"index": sorted(columns)}
    assert _NON_BMP_COLUMN in parsed["index"]
    assert _TAG_SEQUENCE in parsed["index"]
    assert "\\ud83d\\ude00" in out[out.index("{") :]


def test_empty_snippet_is_comments_then_one_json_document():
    rec = _record([])
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=[])
    assert _check_snippet(out) == {"index": []}


def test_withheld_lines_stay_in_the_comment_lines():
    rec = _record(["col_a"])
    out = emit_cleanup_list(
        rec,
        rec.to_dict(),
        approved_columns=["col_a"],
        kept_on_request_columns={"h": "team hold"},
    )
    assert _check_snippet(out) == {"index": ["col_a"]}
    assert "# Withheld h: team hold" in out


def test_already_emitted_note_stays_in_the_comment_lines():
    rec = _record(["col_a", "col_old"])
    out = emit_cleanup_list(
        rec,
        rec.to_dict(),
        approved_columns=["col_a", "col_old"],
        already_emitted={"col_old": ("2026-09-01", "teammate")},
    )
    assert _check_snippet(out) == {"index": ["col_a"]}
    assert "Already emitted (2026-09-01 UTC by teammate): col_old" in out


def test_scheduled_verdict_comment_stays_in_the_comment_lines():
    rec = _record(
        ["col_a"],
        already_scheduled=["c_list"],
        already_scheduled_sources={"c_list": "lists/cleanup"},
    )
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert _check_snippet(out) == {"index": ["col_a"]}
    assert "# already scheduled by lists/cleanup: c_list" in out


def test_adapter_header_note_stays_in_the_comment_lines():
    rec = make_run_record(
        ["col_a"],
        run_id="run_format_1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="DB.SCH.ORDERS",
        adapter="snowflake",
        relation_name="DB.SCH.ORDERS",
    )
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["col_a"])
    assert _check_snippet(out) == {"index": ["col_a"]}
    assert "Snowflake usage backing this recommendation" in out

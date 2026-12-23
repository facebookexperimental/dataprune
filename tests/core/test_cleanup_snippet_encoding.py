# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list snippet: no user text on lines 1-2.

The first two lines are fixed, so a hostile table or cleanup path
cannot plant an encoding declaration there. User text in later header
fields still has its encoding-cookie token neutralized, and the
snippet must decode as utf-8 and run without side effects even when
a column name carries a UTF-7 payload.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest
from cleanup_list_fake import FLAT_CLEANUP_ADAPTER, register_flat_cleanup_list_adapter
from helpers import make_run_record

from dataprune.core.emit import emit_cleanup_list


def _record(table: str, path: str | None, prunable: list[str]):
    rec = make_run_record(
        prunable,
        run_id="run_snippet_1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table=table,
        adapter=FLAT_CLEANUP_ADAPTER,
    )
    rec.cleanup_list_path = path
    return rec


@pytest.fixture(autouse=True)
def _flat_cleanup(monkeypatch):
    register_flat_cleanup_list_adapter(monkeypatch)


def _encoding_of(out: str) -> str:
    readline = io.BytesIO(out.encode("utf-8")).readline
    encoding, _ = tokenize.detect_encoding(readline)
    return encoding


def _check_fixed_lines(out: str) -> list[str]:
    lines = out.splitlines()
    assert lines[0] == "# -*- coding: utf-8 -*-"
    assert lines[1] == "# DataPrune cleanup-list snippet: comment lines, then one JSON document"
    # No user text on lines 1-2: the hostile names must not appear there.
    for line in lines[:2]:
        assert "orders" not in line
        assert "cleanup/list" not in line
        assert "a+ACI" not in line
    # Header fields past line 2 never carry a live encoding cookie.
    for line in lines[2:]:
        if line.startswith("{"):
            break
        assert not re.search(r"coding\s*[:=]", line), line
    return lines


def test_hostile_names_cannot_reach_lines_one_and_two(tmp_path: Path):
    pwn = tmp_path / "PWNED"
    column = f"a+ACI-, open('{pwn}', 'w'), +ACI-b"
    rec = _record(
        "orders -*- coding:utf-7 -*-",
        "cleanup/list -*- coding: utf_7 -*-",
        [column],
    )
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=[column])
    _check_fixed_lines(out)
    assert _encoding_of(out) == "utf-8"
    tree = ast.parse(out.encode("utf-8"))
    assert len(tree.body) == 1
    stmt = tree.body[0]
    assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Dict)
    assert ast.literal_eval(stmt.value) == {"index": [column]}
    exec(compile(out, "snippet.py", "exec"), {})
    assert not pwn.exists()
    assert "orders" in out
    assert "cleanup/list" in out


def test_nothing_to_emit_snippet_has_fixed_lines(tmp_path: Path):
    rec = _record(
        "orders -*- coding:utf-7 -*-",
        "cleanup/list -*- coding: utf_7 -*-",
        [],
    )
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=[])
    _check_fixed_lines(out)
    assert _encoding_of(out) == "utf-8"
    tree = ast.parse(out.encode("utf-8"))
    assert len(tree.body) == 1
    assert ast.literal_eval(tree.body[0].value) == {"index": []}
    exec(compile(out, "snippet.py", "exec"), {})

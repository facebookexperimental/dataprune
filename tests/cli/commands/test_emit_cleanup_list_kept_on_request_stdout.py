# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Whole stdout of `emit --format cleanup-list` must be a safe snippet.

Kept on request columns print as comments, so a kept_on_request column carrying an encoding
declaration must never land on lines 1–2: with two kept_on_request lines the first
could declare ``unicode_escape``, and the JSON payload's ``\\\"`` would
then decode to a quote and turn a column name into code. The snippet's
fixed lines lead the whole stdout, kept_on_request lines follow the snippet, and
every kept_on_request line has its encoding-cookie token neutralized.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.runs import RunRecord

COOKIE_HELD = "h1 -*- coding: unicode_escape -*-"
PLAIN_HELD = "h2_plain"


def _record(prunable: list[str]) -> RunRecord:
    return RunRecord(
        run_id="run1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="t",
        adapter="duckdb",
        funnel={"discovered": len(prunable), "final_prunable": len(prunable)},
        prunable=prunable,
        halted=False,
        halt_reason=None,
        warnings={},
        not_evaluated=[],
    )


def _store(store_path: Path, columns: list[str], *, held: list[str]) -> Path:
    store = SqliteStore(store_path)
    try:
        for name in columns:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
            if name in held:
                store.decide("duckdb", "t", name, actor="u", action="keep_alive", reason="hold")
            else:
                store.decide("duckdb", "t", name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


@pytest.mark.parametrize("held_count", [0, 1, 2])
def test_cleanup_list_stdout_with_kept_on_request_lines_is_safe_python(tmp_path, held_count):
    pwned = tmp_path / "PWNED"
    # Under unicode_escape, the JSON payload's \" decodes to ", so this
    # column name becomes an open() call unless the snippet decodes as utf-8.
    approved = f"a\", open('{pwned}', 'w'), \"b"
    kept_on_request = [COOKIE_HELD, PLAIN_HELD][:held_count]
    columns = kept_on_request + [approved]
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the approvals must come after.
    seed_run(store_path, _record(columns))
    _store(store_path, columns, held=kept_on_request)
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "# -*- coding: utf-8 -*-"
    assert lines[1] == "# DataPrune cleanup-list snippet: comment lines, then one JSON document"
    snippet = tmp_path / "cleanup_snippet.py"
    snippet.write_text(result.output)
    with snippet.open("rb") as f:
        assert tokenize.detect_encoding(f.readline)[0] == "utf-8"
    ast.parse(result.output)
    assert "coding: unicode_escape" not in result.output
    if held_count:
        assert "coding - unicode_escape" in result.output
    proc = subprocess.run(
        [sys.executable, str(snippet)], cwd=tmp_path, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert not pwned.exists()

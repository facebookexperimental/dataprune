# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list snippet: the flat default, and the named-list refusal.

A record that names no cleanup list keeps the flat ``index``. A
record that names one needs the adapter's snippet hook: core never
guesses a shape for a list that may feed other tables, and the
refusal waits until after the approval gate.
"""

from __future__ import annotations

import json

from helpers import make_run_record

from dataprune.core.emit import emit_cleanup_list


def _record(path: str | None = None, prunable: list[str] | None = None):
    return make_run_record(
        ["low_col"] if prunable is None else prunable,
        run_id="run_scope_1",
        recorded_at="2026-09-10T00:00:00+00:00",
        table="events_wide",
        adapter="duckdb",
        cleanup_list_path=path,
    )


def _payload(out: str) -> dict:
    return json.loads(out[out.index("{") :])


def test_snippet_without_a_named_list_stays_flat():
    rec = _record()
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=["low_col"])
    assert _payload(out) == {"index": ["low_col"]}


def test_named_list_with_no_snippet_hook_refuses_even_with_nothing_to_emit():
    rec = _record("custom/cleanup", prunable=[])
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=[])
    assert "names a cleanup list" in out
    assert "supplies no cleanup-list snippet" in out
    assert '"index"' not in out


def test_approval_refusal_comes_before_the_named_list_refusal():
    rec = _record("custom/cleanup")
    out = emit_cleanup_list(rec, rec.to_dict(), approved_columns=[])
    assert "pending human approval" in out
    assert "supplies no cleanup-list snippet" not in out

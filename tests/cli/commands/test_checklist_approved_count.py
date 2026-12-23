# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The checklist must not present an approved count it never checked."""

from __future__ import annotations

from pathlib import Path

from helpers import make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.emit import emit_markdown
from dataprune.core.runs import RunRecord


def _record() -> RunRecord:
    return make_run_record(["col_a", "col_b", "col_c"], run_id="run_check", table="events_wide")


def test_approved_count_zero_without_approval_selection():
    unchecked = emit_markdown(_record(), _record().to_dict(), approved_columns=None)
    assert "**Approved columns:** 0" in unchecked
    assert "**Approved columns:** 3" not in unchecked
    checked = emit_markdown(_record(), _record().to_dict(), approved_columns=["col_a"])
    assert "**Approved columns:** 1" in checked


def test_checklist_with_no_approvals_says_zero(tmp_path: Path):
    """A seeded run with no approvals shows 0, never the prunable count."""
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record())
    result = StrictCliRunner().invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 0, result.output
    assert "**Approved columns:** 0" in result.output
    assert "**Approved columns:** 3" not in result.output


def test_checklist_with_store_shows_checked_count(tmp_path: Path):
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    seed_run(store_path, _record())
    store = SqliteStore(store_path)
    try:
        for name in ["col_a", "col_b", "col_c"]:
            store.propose(
                "duckdb", "events_wide", name, schema_fingerprint="fp", run_id="run_check"
            )
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert result.exit_code == 0, result.output
    assert "**Approved columns:** 1" in result.output

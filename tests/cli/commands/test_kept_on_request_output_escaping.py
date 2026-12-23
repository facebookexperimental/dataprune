# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Kept on request-column lines keep hostile names and hold text on one line."""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction
from dataprune.core.runs import RunRecord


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


def _store_with_absent(store_path: Path, kept_on_request: str) -> Path:
    store = SqliteStore(store_path)
    try:
        for name in ["ok", kept_on_request]:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "ok", actor="u", action="approve", reason="ok")
        store.record_observation(
            "duckdb",
            "t",
            {"ok": "INT"},
            schema_fingerprint="fp",
            run_id="run1",
        )
    finally:
        store.close()
    return store_path


@pytest.mark.parametrize("fmt", ["ddl", "cleanup-list"])
@pytest.mark.parametrize("sep", ["\n", "\r", "\u2028", "\u0085", "\x1b"])
def test_emit_held_column_stays_in_comment(tmp_path: Path, fmt: str, sep: str):
    hostile = f"evil{sep}DROP TABLE users; --"
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store_path, _record(["ok", hostile]))
    _store_with_absent(store_path, hostile)
    result = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            fmt,
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Withheld" in result.output
    assert hostile not in result.output
    assert not any(line.startswith("DROP TABLE") for line in result.output.splitlines()), (
        result.output
    )


@pytest.mark.parametrize("sep", ["\n", "\r", "\u2028", "\u0085", "\x1b", "<br>", "`"])
def test_checklist_held_column_stays_in_quote(tmp_path: Path, sep: str):
    hostile = f"evil{sep}DROP TABLE users; --"
    from helpers import seed_run

    store_path = tmp_path / "rec.db"
    # Seed first: seeding re-proposes, so the decisions must come after.
    seed_run(store_path, _record(["ok", hostile]))
    _store_with_absent(store_path, hostile)
    result = StrictCliRunner().invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert result.exit_code == 0, result.output
    assert "Withheld" in result.output
    assert hostile not in result.output
    assert not any(line.startswith("DROP TABLE") for line in result.output.splitlines()), (
        result.output
    )


@pytest.mark.parametrize("sep", ["\n", "\x1b"])
def test_approve_hostile_hold_actor_stays_escaped(tmp_path: Path, sep: str):
    hostile = f"evil{sep}actor"
    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide(
            "duckdb",
            "t",
            "x",
            actor=hostile,
            action=DecisionAction.KEEP_ALIVE,
            reason="needed",
        )
    finally:
        store.close()
    result = StrictCliRunner().invoke(
        cli,
        [
            "approve",
            "--table",
            "t",
            "--column",
            "x",
            "--reason",
            "ok",
            "--store",
            str(store_path),
        ],
    )
    assert result.exit_code != 0
    assert "Refusing to approve" in result.output
    assert hostile not in result.output

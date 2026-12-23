# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""REVIEW approvals emit like any other approval: no pre-upgrade gate.

A needs_review column with an APPROVED recommendation prints removal
instructions. Dropping store_meta (the write-probe table) heals it;
PRUNE approvals still emit.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from helpers import make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.runs import RunRecord


def _record(prunable: list[str], needs_review: list[str]) -> RunRecord:
    return make_run_record(
        prunable,
        needs_review=needs_review,
        funnel={"discovered": len(prunable) + len(needs_review)},
    )


def _seed(store_path: Path, prunable: list[str], needs_review: list[str]) -> None:
    from helpers import seed_run

    # Seed first: seeding re-proposes, so the approvals must come after.
    seed_run(store_path, _record(prunable, needs_review))


def _approve(store_path: Path, names: list[str]) -> None:
    store = SqliteStore(store_path)
    try:
        for name in names:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
            store.decide("duckdb", "t", name, actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _drop_store_meta(store_path: Path) -> None:
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("DROP TABLE IF EXISTS store_meta")
        conn.commit()
    finally:
        conn.close()


def _emit(store_path: Path, fmt: str = "ddl"):
    return StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            fmt,
            "--store",
            str(store_path),
        ],
    )


def test_fresh_store_review_approval_emits(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, [], ["r"])
    _approve(store_path, ["r"])
    out = _emit(store_path)
    assert out.exit_code == 0, out.output
    assert 'DROP COLUMN "r"' in out.output


def test_prune_approval_emits_after_store_meta_dropped(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["p"], [])
    _approve(store_path, ["p"])
    _drop_store_meta(store_path)
    out = _emit(store_path)
    assert out.exit_code == 0, out.output
    assert 'DROP COLUMN "p"' in out.output

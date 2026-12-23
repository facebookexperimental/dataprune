# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""emit_removal_instructions records an approval, then skips the already-emitted column on re-emit."""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import open_sqlite_services
from dataprune.cli.commands.emit import emit_removal_instructions
from dataprune.core.recommendations import RecommendationState


def _seed_approved(store_path: Path) -> None:
    seed_run(str(store_path), make_run_record(["c"], run_id="run1", table="t"))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _emit(store_path: Path):
    emit_removal_instructions(
        output_format="ddl",
        dialect=None,
        store_path=str(store_path),
        config_path=None,
        table="t",
        run_id=None,
        include_emitted=False,
        acknowledge_unevaluated=None,
        reason=None,
        open_services=open_sqlite_services,
    )


def _state(store_path: Path) -> RecommendationState | None:
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
    finally:
        store.close()
    return rec.state if rec is not None else None


def test_emit_approved_then_reemit_skips_recorded(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
):
    """The first emit records the DROP; the second skips the already-emitted column."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    _seed_approved(store_path)
    _emit(store_path)
    assert "DROP COLUMN" in capsys.readouterr().out
    assert _state(store_path) == RecommendationState.EMITTED
    _emit(store_path)
    out = capsys.readouterr().out
    assert "Already emitted" in out
    assert "pass --include-emitted to reprint" in out
    assert _state(store_path) == RecommendationState.EMITTED

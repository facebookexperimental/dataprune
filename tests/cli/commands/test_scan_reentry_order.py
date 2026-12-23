# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan prints the keep-alive re-entry line before a rejection check's warning.

Main printed the keep-alive line, then ran the rejection loop (whose
check failures warn). The service move combined both loops into one
call, so the rejection warning printed before the keep-alive line.
The scan calls the keep-alive re-entry, prints its line, then calls
the rejection re-entry: this test pins that order in the failure path.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

import dataprune.cli.commands.scan as scan_mod
import dataprune.services.recommendations as recs_mod
from dataprune.cli.app import cli
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    PipelineResult,
    Verdict,
)
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.services.recommendations import RecommendationService

TABLE = "t1"
PAST = "2000-01-01"


def _result(table: str) -> PipelineResult:
    cards = [
        EvidenceCard(
            column=ColumnMetadata(
                name=name,
                table=table,
                query_count=0,
                created_date="2020-01-01",
                data_type="VARCHAR",
            ),
            verdict=Verdict.PRUNE,
            checks=[],
        )
        for name in ("a", "b")
    ]
    return PipelineResult(
        table=table,
        total_columns=2,
        funnel=[FunnelStage(name="discovered", count=2, columns=["a", "b"])],
        evidence_cards=cards,
        prunable=["a", "b"],
        kept=[],
        needs_review=[],
        halted=False,
    )


def _config(tmp_path: Path) -> str:
    p = tmp_path / "dataprune.yml"
    p.write_text(yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": TABLE}]}))
    return str(p)


def _scan(tmp_path: Path, path: Path):
    return StrictCliRunner().invoke(
        cli,
        ["scan", "--config", _config(tmp_path), "--no-notify", "--store", str(path)],
    )


def test_scan_keep_alive_line_before_rejection_warning(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "rec.db"

    def _run(self, table, clock=None):
        return _result(table)

    monkeypatch.setattr(DataPrunePipeline, "run", _run)
    first = _scan(tmp_path, path)
    assert first.exit_code == 0, first.output
    # "a" holds an expired keep-alive; "b" holds an expired rejection.
    # decide() refuses already-past expiries, so lapsed decisions go
    # in through the shared helpers.
    from helpers import insert_lapsed_keep_alive_hold, insert_lapsed_rejection

    store = SqliteStore(path)
    try:
        insert_lapsed_keep_alive_hold(store, "duckdb", TABLE, "a", PAST)
        insert_lapsed_rejection(store, "duckdb", TABLE, "b", PAST, actor="tester", reason="unused")
    finally:
        store.close()

    events: list[tuple[str, str]] = []
    monkeypatch.setattr(
        scan_mod.console,
        "print",
        lambda *args, **kwargs: events.append(("print", str(args[0]) if args else "")),
    )
    monkeypatch.setattr(
        recs_mod.logger,
        "warning",
        lambda msg, *args: events.append(("log", msg % args if args else str(msg))),
    )
    calls: dict[str, int] = {}
    orig_get = RecommendationService.get

    def _counting_get(self, adapter, table, column):
        calls[column] = calls.get(column, 0) + 1
        # The rejection loop's read of "b" fails; the keep-alive loop's
        # reads succeed, so only the rejection check warns.
        if column == "b" and calls[column] == 2:
            raise RuntimeError("store read down")
        return orig_get(self, adapter, table, column)

    monkeypatch.setattr(RecommendationService, "get", _counting_get)
    second = _scan(tmp_path, path)
    assert second.exit_code == 0, second.output
    line = next(
        i
        for i, (kind, text) in enumerate(events)
        if kind == "print" and "Keep-alive expired for" in text
    )
    warning = next(
        i
        for i, (kind, text) in enumerate(events)
        if kind == "log" and "Failed to check rejection expiry" in text
    )
    assert line < warning

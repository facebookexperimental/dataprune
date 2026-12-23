# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""runs export refuses unfinished runs and writes finished runs oldest first."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import make_run_record

from dataprune.cli.commands.runs import export_runs
from dataprune.core.runs import StoredRun
from dataprune.services.bundle import Services
from dataprune.services.recommendation_resolvers import RecommendationResolver


class _FakeRunService:
    """A RunService over canned StoredRuns (newest first, like the store)."""

    def __init__(self, runs: list[StoredRun]) -> None:
        self._runs = runs

    def list_runs(self, table: str | None = None, limit: int | None = None) -> list[StoredRun]:
        runs = self._runs
        return runs[:limit] if limit is not None else runs

    def run_by_id(self, run_id: str, table: str | None = None) -> StoredRun | None:
        for stored in self._runs:
            if stored.record.run_id == run_id and (table is None or stored.record.table == table):
                return stored
        return None

    def runs_for_id(self, run_id: str) -> list[StoredRun]:
        return [stored for stored in self._runs if stored.record.run_id == run_id]


def _factory_for(runs: list[StoredRun]):
    bundle = Services(
        runs=_FakeRunService(runs),  # type: ignore[arg-type]
        recommendations=None,  # type: ignore[arg-type]
        check_writable=lambda: None,
        close=lambda: None,
    )

    def _factory(
        path: object,
        *,
        read_only: bool = False,
        busy_timeout_seconds: float | None = None,
        resolver: RecommendationResolver | None = None,
    ) -> Services:
        return bundle

    return _factory


def _stored(run_id: str, seq: int, evidence_status: str) -> StoredRun:
    return StoredRun(
        seq=seq,
        record=make_run_record(run_id=run_id),
        attempt=1,
        evidence_status=evidence_status,  # type: ignore[arg-type]
        proposals_status="saved",
    )


def test_runs_export_refuses_unfinished_runs(tmp_path: Path, capsys: pytest.CaptureFixture):
    """Without --include-unfinished, an unfinished run refuses with both lines."""
    store_path = tmp_path / "store.db"
    store_path.write_bytes(b"")
    with pytest.raises(SystemExit) as exc:
        export_runs(
            table=None,
            run_id=None,
            latest=False,
            output=None,
            include_unfinished=False,
            store_path=str(store_path),
            config_path=None,
            open_services=_factory_for([_stored("run1", 1, "pending")]),
        )
    assert exc.value.code == 1
    out = capsys.readouterr().err
    assert "Refusing to export unfinished runs" in out
    assert "run run1 for table 't': evidence pending" in out


def test_runs_export_writes_oldest_first(tmp_path: Path):
    """The export file lists runs oldest first (list_runs returns newest first)."""
    store_path = tmp_path / "store.db"
    store_path.write_bytes(b"")
    out_path = tmp_path / "export.jsonl"
    export_runs(
        table=None,
        run_id=None,
        latest=False,
        output=str(out_path),
        include_unfinished=False,
        store_path=str(store_path),
        config_path=None,
        open_services=_factory_for(
            [_stored("run-new", 2, "saved"), _stored("run-old", 1, "saved")]
        ),
    )
    run_ids = [json.loads(line)["run_id"] for line in out_path.read_text().splitlines()]
    assert run_ids == ["run-old", "run-new"]

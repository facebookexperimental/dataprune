# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A notification is a recorded run step: a resume re-sends once."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import yaml
from store_harness import SqliteStore

import dataprune.cli.commands.scan as scan_mod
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
RUN_ID = "run-1"


def _result(table: str) -> PipelineResult:
    return PipelineResult(
        table=table,
        total_columns=1,
        funnel=[FunnelStage(name="discovered", count=1, columns=["a"])],
        evidence_cards=[
            EvidenceCard(
                column=ColumnMetadata(
                    name="a",
                    table=table,
                    query_count=0,
                    created_date="2020-01-01",
                    data_type="VARCHAR",
                ),
                verdict=Verdict.PRUNE,
                checks=[],
            )
        ],
        prunable=["a"],
        kept=[],
        needs_review=[],
        halted=False,
    )


def _config(tmp_path: Path) -> str:
    p = tmp_path / "dataprune.yml"
    p.write_text(yaml.safe_dump({"adapter": {"type": "duckdb"}, "tables": [{"name": TABLE}]}))
    return str(p)


def _patch_pipeline_run(monkeypatch, behaviour) -> None:
    def _run(self, table, clock=None):
        out = behaviour(table)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(DataPrunePipeline, "run", _run)


def _scan(cli_runner, tmp_path: Path, path: Path, run_id: str):
    return cli_runner.invoke(
        cli,
        [
            "scan",
            "--config",
            _config(tmp_path),
            "--store",
            str(path),
            "--run-id",
            run_id,
        ],
    )


def _attempts(path: Path, run_id: str):
    store = SqliteStore(path, read_only=True)
    try:
        return store.runs_for_id(run_id)
    finally:
        store.close()


def _notify_steps(path: Path) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT step, status, error, columns_json FROM run_steps"
            " WHERE step = 'notify' ORDER BY id"
        ).fetchall()
    finally:
        conn.close()


class _FailOnce:
    """Notifier failing the first send, delivering after."""

    def __init__(self, monkeypatch) -> None:
        self.calls: list = []
        self.deliveries: list = []
        self.failing = True
        orig_notify = scan_mod.notify_all

        def _notify(result, cfg, due, remedy_args=None):
            self.calls.append(due)
            if self.failing:
                raise RuntimeError("webhook down")
            self.deliveries.append(due)
            return orig_notify(result, cfg, due, remedy_args=remedy_args)

        monkeypatch.setattr(scan_mod, "notify_all", _notify)

    def heal(self) -> None:
        self.failing = False


def _fail_proposals_once(monkeypatch) -> None:
    _fail_proposals(monkeypatch, 1)


def _fail_proposals(monkeypatch, times: int) -> None:
    orig_apply = RecommendationService.apply_proposals
    calls = {"n": 0}

    def _failing(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= times:
            raise RuntimeError("proposals store down")
        return orig_apply(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing)


def test_failed_notify_records_failed_step_and_owed(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    notifier = _FailOnce(monkeypatch)
    _fail_proposals_once(monkeypatch)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert first.exit_code == 1, first.output
    assert len(notifier.calls) == 1
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].proposals_status == "failed"
    assert attempts[0].notify_status == "failed"
    assert attempts[0].notify_error is not None
    assert attempts[0].notify_owed == ["a"]
    steps = _notify_steps(path)
    assert len(steps) == 1
    assert steps[0][1] == "failed"
    assert json.loads(steps[0][3]) == ["a"]


def test_resume_resend_appends_saved_step(tmp_path: Path, monkeypatch, cli_runner) -> None:
    notifier = _FailOnce(monkeypatch)
    _fail_proposals_once(monkeypatch)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert first.exit_code == 1, first.output
    notifier.heal()
    second = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert second.exit_code == 0, second.output
    assert len(notifier.calls) == 2
    assert len(notifier.deliveries) == 1
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].notify_status == "saved"
    assert attempts[0].notify_error is None
    assert attempts[0].notify_owed == []
    steps = _notify_steps(path)
    assert [step[1] for step in steps] == ["failed", "saved"]


def test_second_resume_and_next_scan_send_nothing(tmp_path: Path, monkeypatch, cli_runner) -> None:
    notifier = _FailOnce(monkeypatch)
    _fail_proposals_once(monkeypatch)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert first.exit_code == 1, first.output
    notifier.heal()
    second = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert second.exit_code == 0, second.output
    third = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert third.exit_code == 0, third.output
    assert len(notifier.calls) == 2
    assert len(notifier.deliveries) == 1
    fourth = _scan(cli_runner, tmp_path, path, "run-2")
    assert fourth.exit_code == 0, fourth.output
    assert len(notifier.calls) == 2
    assert len(notifier.deliveries) == 1


def _result_ab(table: str) -> PipelineResult:
    return PipelineResult(
        table=table,
        total_columns=2,
        funnel=[FunnelStage(name="discovered", count=2, columns=["a", "b"])],
        evidence_cards=[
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
        ],
        prunable=["a", "b"],
        kept=[],
        needs_review=[],
        halted=False,
    )


class _PartialFailure(RuntimeError):
    """A routed send that delivered some columns and failed the rest."""

    def __init__(self, message: str, undelivered: list[str]) -> None:
        super().__init__(message)
        self.undelivered = undelivered


def test_second_failed_resend_narrows_owed(tmp_path: Path, monkeypatch, cli_runner) -> None:
    due_calls: list = []
    script = [
        None,
        RuntimeError("webhook down"),
        _PartialFailure("route b down", ["b"]),
        None,
    ]
    orig_notify = scan_mod.notify_all

    def _notify(result, cfg, due, remedy_args=None):
        due_calls.append(set(due) if due is not None else due)
        action = script[len(due_calls) - 1]
        if action is None:
            return orig_notify(result, cfg, due, remedy_args=remedy_args)
        raise action

    monkeypatch.setattr(scan_mod, "notify_all", _notify)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    setup = _scan(cli_runner, tmp_path, path, "run-0")
    assert setup.exit_code == 0, setup.output
    _patch_pipeline_run(monkeypatch, _result_ab)
    _fail_proposals(monkeypatch, 2)
    first = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert first.exit_code == 1, first.output
    second = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert second.exit_code == 1, second.output
    assert len(due_calls) == 3
    attempts = _attempts(path, RUN_ID)
    assert len(attempts) == 1
    assert attempts[0].notify_status == "failed"
    assert attempts[0].notify_owed == ["b"]
    assert "route b down" in (attempts[0].notify_error or "")
    exported = cli_runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--store",
            str(path),
            "--run-id",
            RUN_ID,
            "--include-unfinished",
        ],
    )
    assert exported.exit_code == 0, exported.output
    line = json.loads(exported.stdout.strip().splitlines()[-1])
    assert line["notify_undelivered"] == ["b"]
    assert "route b down" in (line["notify_error"] or "")
    third = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert third.exit_code == 0, third.output
    assert len(due_calls) == 4
    assert due_calls[3] == {"b"}


def test_export_shows_latest_notify_outcome(tmp_path: Path, monkeypatch, cli_runner) -> None:
    notifier = _FailOnce(monkeypatch)
    _fail_proposals_once(monkeypatch)
    _patch_pipeline_run(monkeypatch, _result)
    path = tmp_path / "rec.db"
    first = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert first.exit_code == 1, first.output
    notifier.heal()
    second = _scan(cli_runner, tmp_path, path, RUN_ID)
    assert second.exit_code == 0, second.output
    exported = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--run-id", RUN_ID])
    assert exported.exit_code == 0, exported.output
    line = json.loads(exported.stdout.strip().splitlines()[-1])
    assert line["notify_error"] is None
    assert line["notify_undelivered"] == []

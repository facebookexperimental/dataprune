# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""notification.notify_on: a table notifies only when its scan flags something new."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig, NotificationConfig
from dataprune.core.models import ColumnMetadata, EvidenceCard, PipelineResult, Verdict
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.notifiers.protocol import NotifyError
from dataprune.services.scan import _due_columns, _undelivered_columns

TABLE = "t1"
SENT = "[notify:stdout] Notification summary"
SKIPPED = "No new recommendations for table 't1'"
FLAGGED = SimpleNamespace(scan_verdict="prune")


def _result(prunable: list[str], *, halted: bool = False) -> PipelineResult:
    return PipelineResult(
        table=TABLE,
        total_columns=len(prunable),
        evidence_cards=[
            EvidenceCard(
                column=ColumnMetadata(
                    name=name,
                    table=TABLE,
                    query_count=0,
                    created_date="2020-01-01",
                    data_type="VARCHAR",
                ),
                verdict=Verdict.PRUNE,
                checks=[],
            )
            for name in prunable
        ],
        # A halted run moves its would-be prunable columns to kept, as the pipeline does.
        prunable=[] if halted else list(prunable),
        kept=list(prunable) if halted else [],
        needs_review=[],
        halted=halted,
        halt_reason="breaker" if halted else None,
    )


def _scan(
    tmp_path: Path,
    monkeypatch,
    result: PipelineResult,
    *,
    store: bool = True,
    flags: tuple[str, ...] = (),
    **notif,
):
    monkeypatch.setattr(DataPrunePipeline, "run", lambda self, table, clock=None: result)
    cfg: dict[str, Any] = {"adapter": {"type": "duckdb"}, "tables": [{"name": TABLE}]}
    if notif:
        cfg["notification"] = notif
    if store:
        cfg["store"] = {"path": str(tmp_path / "rec.db")}
    path = tmp_path / "dataprune.yml"
    path.write_text(yaml.safe_dump(cfg))
    return StrictCliRunner().invoke(cli, ["scan", "--config", str(path), *flags])


def _failing_send(monkeypatch) -> None:
    def fail(
        result: PipelineResult,
        config: NotificationConfig,
        due: frozenset[str] | None,
        remedy_args=None,
    ) -> str:
        raise NotifyError("stdout notification failed to send: webhook down")

    monkeypatch.setattr("dataprune.cli.commands.scan.notify_all", fail)


def test_a_failed_send_is_retried_on_the_next_scan_until_it_is_delivered(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        _failing_send(patch)
        failed = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert failed.exit_code == 3, failed.output
    retry = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert retry.exit_code == 0, retry.output
    assert SENT in retry.output
    after = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert SENT not in after.output
    assert SKIPPED in after.output


def test_a_no_notify_scan_keeps_a_failed_send_owed(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        _failing_send(patch)
        _scan(tmp_path, monkeypatch, _result(["a"]))
    quiet = _scan(tmp_path, monkeypatch, _result(["a"]), flags=("--no-notify",))
    assert quiet.exit_code == 0, quiet.output
    retry = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert SENT in retry.output, retry.output


def test_a_column_first_flagged_by_a_no_notify_scan_notifies_on_the_next_scan(
    tmp_path, monkeypatch
):
    quiet = _scan(tmp_path, monkeypatch, _result(["a"]), flags=("--no-notify",))
    assert quiet.exit_code == 0, quiet.output
    assert SENT not in quiet.output
    nxt = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert nxt.exit_code == 0, nxt.output
    assert SENT in nxt.output


def test_first_scan_notifies_and_identical_rescan_does_not(tmp_path, monkeypatch):
    first = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert first.exit_code == 0, first.output
    assert SENT in first.output
    second = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert second.exit_code == 0, second.output
    assert SENT not in second.output
    assert SKIPPED in second.output


def test_rescan_with_a_newly_flagged_column_notifies(tmp_path, monkeypatch):
    assert SENT in _scan(tmp_path, monkeypatch, _result(["a"])).output
    second = _scan(tmp_path, monkeypatch, _result(["a", "b"]))
    assert second.exit_code == 0, second.output
    assert SENT in second.output


def test_a_column_kept_last_scan_and_flagged_now_notifies(tmp_path, monkeypatch):
    kept = _result([])
    kept.total_columns = 1
    kept.evidence_cards = [
        EvidenceCard(
            column=ColumnMetadata(
                name="a",
                table=TABLE,
                query_count=5,
                created_date="2020-01-01",
                data_type="VARCHAR",
            ),
            verdict=Verdict.KEEP,
            checks=[],
        )
    ]
    kept.kept = ["a"]
    first = _scan(tmp_path, monkeypatch, kept)
    assert first.exit_code == 0, first.output
    second = _scan(tmp_path, monkeypatch, _result(["a"]))
    assert second.exit_code == 0, second.output
    assert SENT in second.output
    assert SKIPPED not in second.output


def test_notify_on_every_scan_notifies_every_scan(tmp_path, monkeypatch):
    for _ in range(2):
        result = _scan(tmp_path, monkeypatch, _result(["a"]), notify_on="every_scan")
        assert SENT in result.output, result.output


@pytest.mark.parametrize("value", ["always", True, "new"])
def test_notify_on_rejects_other_values(value):
    with pytest.raises(ValidationError, match="notify_on"):
        NotificationConfig.model_validate({"notify_on": value})


def test_without_a_store_every_scan_notifies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        result = _scan(tmp_path, monkeypatch, _result(["a"]), store=False)
        assert SENT in result.output, result.output


def test_halted_run_always_notifies(tmp_path, monkeypatch):
    _scan(tmp_path, monkeypatch, _result(["a"]))
    halted = _scan(tmp_path, monkeypatch, _result(["a"], halted=True))
    assert SENT in halted.output, halted.output


def _run(undelivered: list[str], *, crashed: bool = False) -> Any:
    record = SimpleNamespace(error="RuntimeError: boom" if crashed else None)
    return SimpleNamespace(record=record, notify_owed=undelivered)


def _services(known: dict[str, Any] | Exception, runs: list[Any] | None = None) -> Any:
    def latest_by_column(adapter: str, table: str) -> dict[str, Any]:
        if isinstance(known, Exception):
            raise known
        return known

    newest_first = runs or []
    return SimpleNamespace(
        recommendations=SimpleNamespace(latest_by_column=latest_by_column),
        runs=SimpleNamespace(
            latest_run=lambda adapter, table: newest_first[0] if newest_first else None,
            list_runs=lambda adapter, table: newest_first,
        ),
    )


@pytest.mark.parametrize(
    ("known", "flagged", "undelivered", "expected"),
    [
        ({"a": FLAGGED}, ["a"], frozenset(), frozenset()),
        ({"a": FLAGGED}, ["a", "b"], frozenset(), {"b"}),
        ({"a": FLAGGED, "b": FLAGGED}, ["a", "b"], frozenset({"b"}), {"b"}),
        ({}, [], frozenset(), frozenset()),
        (OSError("store unreadable"), ["a"], frozenset(), None),
        ({"a": FLAGGED}, ["a"], None, None),
        # Kept, or no verdict recorded, last time: flagged now is new.
        ({"a": SimpleNamespace(scan_verdict="keep")}, ["a"], frozenset(), {"a"}),
        ({"a": SimpleNamespace(scan_verdict=None)}, ["a"], frozenset(), {"a"}),
        ({"a": SimpleNamespace(scan_verdict=" Review ")}, ["a"], frozenset(), frozenset()),
    ],
)
def test_due_columns(known, flagged, undelivered, expected):
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "duckdb"}})
    result = _result(flagged)
    due = _due_columns(result, _services(known), "duckdb", TABLE, cfg, undelivered)
    assert due == expected


def test_needs_review_columns_count_as_flagged():
    cfg = DataPruneConfig.model_validate({"adapter": {"type": "duckdb"}})
    result = _result([])
    result.needs_review = ["r"]
    assert _due_columns(result, _services({}), "duckdb", TABLE, cfg, frozenset()) == {"r"}


def test_a_crashed_run_does_not_clear_columns_owed_by_the_run_before_it():
    runs = [_run([], crashed=True), _run(["a"])]
    assert _undelivered_columns(_services({}, runs), "duckdb", TABLE) == {"a"}

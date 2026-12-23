# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Approve reads the same keep-alive sources as the scan's record.

The approval gate used to read one repo (the flag, else the
configured file, else the default) and never the file the scan
recorded. A hold landing in the recorded file after the scan was
approved, and only withheld later at emit. Approve now resolves
the record's sources, refuses the unreadable-record cases, and
counts live holds from the sources its primary repo does not
read.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState

TABLE = "model.test.orders"


def _dbt_setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    TABLE: {
                        "unique_id": TABLE,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "test",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"c": {"name": "c"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as c",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "config.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    return cfg, tmp_path / "store.db", manifest


def _streams(result) -> tuple[int, str, str]:
    """(exit_code, stdout, stderr): stream reads stay in the helpers."""
    return result.exit_code, result.stdout, result.stderr


def _scan(cli_runner, cfg: Path, store: Path, *extra: str) -> tuple[int, str, str]:
    return _streams(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "dbt",
                "--table",
                TABLE,
                "--config",
                str(cfg),
                "--store",
                str(store),
                "--no-notify",
                *extra,
            ],
        )
    )


def _approve(cli_runner, cfg: Path, store: Path, *extra: str) -> tuple[int, str, str]:
    return _streams(
        cli_runner.invoke(
            cli,
            [
                "approve",
                "--config",
                str(cfg),
                "--store",
                str(store),
                "--table",
                TABLE,
                "--column",
                "c",
                "--reason",
                "go",
                *extra,
            ],
        )
    )


def _state(store: Path) -> RecommendationState:
    store_db = SqliteStore(store)
    try:
        seen = store_db.list(table=TABLE)
    finally:
        store_db.close()
    assert len(seen) == 1
    return seen[0].state


def test_approve_without_run_record_is_unchanged(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Guard: with no run record for the table, approve behaves as today."""
    monkeypatch.chdir(tmp_path)
    cfg, store, _manifest = _dbt_setup(tmp_path)
    store_db = SqliteStore(store)
    try:
        store_db.propose("dbt", TABLE, "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store_db.close()
    exit_code, stdout, stderr = _approve(cli_runner, cfg, store)
    assert exit_code == 0, stdout + stderr
    assert _state(store) == RecommendationState.APPROVED


def test_approve_recorded_default_absent_is_unchanged(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Guard: a recorded default file, absent, changes nothing."""
    monkeypatch.chdir(tmp_path)
    cfg, store, _manifest = _dbt_setup(tmp_path)
    exit_code, stdout, stderr = _scan(cli_runner, cfg, store)
    assert exit_code == 0, stdout + stderr
    exit_code, stdout, stderr = _approve(cli_runner, cfg, store)
    assert exit_code == 0, stdout + stderr
    assert _state(store) == RecommendationState.APPROVED


def _replay_service():
    """A seeded recommendation service over the in-memory fakes."""
    from fakes_storage import FakeDecisionRepo

    from dataprune.services.recommendations import RecommendationService

    service = RecommendationService(FakeDecisionRepo())
    service.record_observation(
        "duckdb", "t", {"c": "VARCHAR"}, schema_fingerprint="fp", run_id="run1"
    )
    return service


def _replay_command(**overrides):
    from dataprune.core.recommendations import DecisionAction
    from dataprune.services.recommendations import DecisionCommand

    values = {
        "table": "t",
        "column": "c",
        "action": DecisionAction.APPROVE,
        "actor": "u",
        "reason": "ok",
        "adapter": "duckdb",
        "request_id": "req-1",
    }
    values.update(overrides)
    return DecisionCommand(**values)


def test_approve_replay_stays_idempotent() -> None:
    """Guard: an identical approve re-run still replays.

    Service-level: replay needs a request id, which the CLI
    never sends, so no CLI re-run can replay.
    """
    service = _replay_service()
    first = service.decide(_replay_command())
    assert first.replayed is False
    replayed = service.decide(_replay_command())
    assert replayed.replayed is True
    assert replayed.event is None
    assert replayed.recommendation.id == first.recommendation.id

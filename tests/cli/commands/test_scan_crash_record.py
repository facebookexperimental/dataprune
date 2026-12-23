# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Crash records land even when their text, or the first write, is hostile."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

import dataprune.cli.commands.scan as scan_mod
from dataprune.adapters.protocols import AdapterError
from dataprune.cli.app import cli
from dataprune.core.pipeline import DataPrunePipeline
from dataprune.services.runs import RunService
from dataprune.storage.contracts import StoreBusyError

TABLE = "synthetic_wide_table"

CONFIG = "\n".join(
    [
        "adapter: {type: duckdb}",
        "table: synthetic_wide_table",
        "keep_alive_guard:",
        "  enabled: true",
        "cleanup_list_guard:",
        "  enabled: true",
        "  columns: []",
        "usage_guard:",
        "  max_queries: 2",
        "  window_days: 30",
        "recency_guard:",
        "  min_age_days: 90",
        "lineage_guard:",
        "  enabled: true",
        "critical_guard:",
        "  protected_columns: [user_id, account_id, id]",
        '  protected_patterns: [".*_id$", ".*pii.*", ".*password.*", ".*secret.*"]',
        "pii_guard:",
        "  enabled: true",
        "circuit_breaker:",
        "  enabled: true",
        "  max_prune_fraction: 0.5",
        "notification:",
        "  type: stdout",
    ]
)


def _scan_args(cfg: Path, path: Path) -> list[str]:
    return ["scan", "--config", str(cfg), "--no-notify", "--store", str(path)]


def _write_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "crash_tester")
    cfg = tmp_path / "demo.yml"
    cfg.write_text(CONFIG)
    return cfg, tmp_path / "rec.db"


def _latest(path: Path):
    store = SqliteStore(path, read_only=True)
    try:
        return store.latest_run("duckdb", TABLE)
    finally:
        store.close()


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def test_surrogate_crash_is_recorded_and_emit_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """A crash whose text holds a lone surrogate still lands; emit refuses it."""
    cfg, path = _write_config(tmp_path, monkeypatch)
    clean = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert clean.exit_code == 0, clean.stdout
    latest = _latest(path)
    assert latest is not None
    assert latest.record.prunable
    column = latest.record.prunable[0]
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            column,
            "--reason",
            "looks dead",
            "--store",
            str(path),
        ],
    )
    assert approved.exit_code == 0, approved.stdout
    before = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert before.exit_code == 0, before.stdout
    assert "DROP" in before.stdout + before.stderr

    def _boom(self, *args, **kwargs):
        raise RuntimeError("bad \udcff value")

    monkeypatch.setattr(DataPrunePipeline, "discover", _boom)
    crashed = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert crashed.exit_code == 1, crashed.stdout
    stored = _latest(path)
    assert stored is not None
    assert stored.record.error is not None and "bad \\udcff value" in stored.record.error
    refused = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert refused.exit_code != 0
    assert "DROP" not in refused.stdout + refused.stderr
    assert "the scan crashed" in refused.stdout + refused.stderr


def test_busy_crash_write_retries_identical_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, caplog: pytest.LogCaptureFixture
) -> None:
    """When the crash write fails busy once, the identical record lands and emit refuses."""
    cfg, path = _write_config(tmp_path, monkeypatch)
    orig_record = scan_mod._TableSaveSink.record
    calls = 0

    def _flaky(self, rec):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise StoreBusyError("database is locked")
        return orig_record(self, rec)

    monkeypatch.setattr(scan_mod._TableSaveSink, "record", _flaky)

    def _boom(self, *args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(DataPrunePipeline, "discover", _boom)
    with caplog.at_level(logging.WARNING, logger="dataprune.core.pipeline"):
        crashed = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert crashed.exit_code == 1, crashed.stdout
    assert calls == 2
    stored = _latest(path)
    assert stored is not None
    assert stored.record.error == "ValueError: boom"
    assert stored.record.failed_stage == "discover"
    assert stored.record.table == TABLE
    assert stored.record.adapter == "duckdb"
    assert any(TABLE in msg and "database is locked" in msg for msg in _warnings(caplog))
    refused = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(path)])
    assert refused.exit_code != 0
    assert "DROP" not in refused.stdout + refused.stderr
    assert "the scan crashed" in refused.stdout + refused.stderr


def test_encode_failure_retry_keeps_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """When the crash write fails on encoding once, the retry keeps the original error."""
    cfg, path = _write_config(tmp_path, monkeypatch)
    orig_record = scan_mod._TableSaveSink.record
    calls = 0

    def _flaky(self, rec):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise UnicodeEncodeError("utf-8", "x", 0, 1, "cannot encode")
        return orig_record(self, rec)

    monkeypatch.setattr(scan_mod._TableSaveSink, "record", _flaky)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("bad \udcff value")

    monkeypatch.setattr(DataPrunePipeline, "discover", _boom)
    crashed = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert crashed.exit_code == 1, crashed.stdout
    assert calls == 2
    stored = _latest(path)
    assert stored is not None
    assert stored.record.error == "RuntimeError: bad \\udcff value"


def test_committed_crash_write_skips_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    """When the crash row lands but a later step fails, no second crash attempt lands."""
    cfg, path = _write_config(tmp_path, monkeypatch)
    orig_save_evidence = RunService.save_evidence
    calls = 0

    def _flaky(self, stored):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("evidence step blew up")
        return orig_save_evidence(self, stored)

    monkeypatch.setattr(RunService, "save_evidence", _flaky)

    def _boom(self, *args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(DataPrunePipeline, "discover", _boom)
    crashed = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert crashed.exit_code == 1, crashed.stdout
    store = SqliteStore(path, read_only=True)
    try:
        rows = store.list_runs(table=TABLE)
    finally:
        store.close()
    assert len(rows) == 1
    assert rows[0].record.error == "ValueError: boom"


def test_failed_crash_retry_reraises_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, caplog: pytest.LogCaptureFixture
) -> None:
    """When the store cannot be written at all, the original crash still surfaces."""
    cfg, path = _write_config(tmp_path, monkeypatch)

    def _broken(self, rec):
        raise OSError("no disk")

    monkeypatch.setattr(scan_mod._TableSaveSink, "record", _broken)

    def _boom(self, *args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(DataPrunePipeline, "discover", _boom)
    with caplog.at_level(logging.WARNING, logger="dataprune.core.pipeline"):
        crashed = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert crashed.exit_code == 1, crashed.stdout
    assert "boom" in crashed.stdout + crashed.stderr
    assert _latest(path) is None
    assert any(TABLE in msg and "no disk" in msg for msg in _warnings(caplog))


def test_failed_crash_retry_warns_once_naming_the_run_emit_uses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_runner, caplog: pytest.LogCaptureFixture
) -> None:
    """When the retry fails too, the scan warns once, naming the run emit will use."""
    cfg, path = _write_config(tmp_path, monkeypatch)
    seeded = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert_ok(seeded)
    seed = _latest(path)
    assert seed is not None
    assert seed.record.error is None
    calls = 0

    def _broken(self, rec):
        nonlocal calls
        calls += 1
        raise OSError("no disk")

    monkeypatch.setattr(scan_mod._TableSaveSink, "record", _broken)

    def _boom(self, *args, **kwargs):
        raise AdapterError("boom")

    monkeypatch.setattr(DataPrunePipeline, "discover", _boom)
    with caplog.at_level(logging.DEBUG, logger="dataprune.core.pipeline"):
        crashed = cli_runner.invoke(cli, _scan_args(cfg, path))
    assert_refused(
        crashed,
        code=1,
        message=f"Warning: the crash of table '{TABLE}' was not recorded (OSError: no disk)",
    )
    assert calls == 2
    assert (
        f"the store's latest run for it is still {seed.record.run_id} "
        f"(recorded {seed.record.recorded_at}), so emit and evidence will use that run."
    ) in crashed.stderr
    assert crashed.stderr.count("was not recorded") == 1
    latest = _latest(path)
    assert latest is not None
    assert latest.record.run_id == seed.record.run_id
    # The first failure stays a WARNING log; the final one reaches the
    # user once, as the scan's warning, so its own log line stays below
    # WARNING.
    assert any(TABLE in msg and "no disk" in msg for msg in _warnings(caplog))
    assert not [msg for msg in _warnings(caplog) if "retry" in msg]

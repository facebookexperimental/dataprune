# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scan judges store holds and proposal carries at the scan clock.

A hold lapsed on the live clock still holds when live at the
scan clock, and proposal saves (fresh or resumed) receive the
scanning instant, never the live clock.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from helpers import TESTS_DIR, insert_lapsed_keep_alive_hold, insert_lapsed_rejection
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.models import Verdict

ROOT = TESTS_DIR.parent
TABLE = "synthetic_wide_table"


def _invoke(args: list[str]):
    """Run a CLI command and return its result."""
    return StrictCliRunner().invoke(cli, args)


def _scan(*, config: Path, store: Path) -> None:
    """Scan with the given config and store."""
    result = _invoke(["scan", "--config", str(config), "--store", str(store), "--no-notify"])
    assert result.exit_code == 0, result.output


def _export_latest(*, config: Path, store: Path) -> dict:
    """Export the latest stored run record as a dict."""
    result = _invoke(["runs", "export", "--latest", "--config", str(config), "--store", str(store)])
    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.strip().splitlines() if line.strip().startswith("{")]
    return json.loads(lines[-1])


def test_scan_judges_decision_hold_at_scan_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_clock
) -> None:
    """A hold lapsed on the live clock still holds when live at the scan clock."""
    import dataprune.cli.commands.scan as scan_command
    from dataprune.core.clock import ScanClock

    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    config = tmp_path / "dataprune.yml.example"
    store = tmp_path / "s.db"

    _scan(config=config, store=store)
    held = _export_latest(config=config, store=store)["prunable"][0]

    # The live clock reads 2098 (fixed_clock); the scan clock reads
    # 2026. The hold expired between them: live-lapsed, scan-live.
    scan_now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    expiry = datetime(2027, 6, 1, 12, 0, tzinfo=UTC)
    db = SqliteStore(store)
    try:
        insert_lapsed_keep_alive_hold(db, "duckdb", TABLE, held, expires_at=expiry.isoformat())
    finally:
        db.close()
    frozen = ScanClock(now=scan_now, today=scan_now.astimezone().date())
    monkeypatch.setattr(scan_command.ScanClock, "capture", classmethod(lambda cls: frozen))

    _scan(config=config, store=store)
    record = _export_latest(config=config, store=store)
    assert held not in record["prunable"]
    db = SqliteStore(store)
    try:
        latest = db.latest_run("duckdb", TABLE)
        assert latest is not None
        evidence = db.evidence_for_run(latest)
        assert evidence is not None
        (card,) = [c for c in evidence.payload.evidence_cards if c.column.name == held]
        assert card.verdict == Verdict.KEEP
        check = next(c for c in card.checks if c.guard == "keep_alive")
        assert not check.passed
        assert "protected until" in (check.reason or "")
    finally:
        db.close()


def test_scan_save_hands_scan_clock_to_proposals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_clock
) -> None:
    """The scan's proposal save judges the carry at the scan clock."""
    import dataprune.cli.commands.scan as scan_command
    from dataprune.core.clock import ScanClock
    from dataprune.services.recommendations import RecommendationService

    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    config = tmp_path / "dataprune.yml.example"
    store = tmp_path / "s.db"

    _scan(config=config, store=store)

    scan_now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    frozen = ScanClock(now=scan_now, today=scan_now.astimezone().date())
    monkeypatch.setattr(scan_command.ScanClock, "capture", classmethod(lambda cls: frozen))
    seen: list = []
    real_apply = RecommendationService.apply_proposals

    def _spy(self, run, cards, *, no_refresh=(), now=None):
        seen.append(now)
        return real_apply(self, run, cards, no_refresh=no_refresh, now=now)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _spy)

    _scan(config=config, store=store)
    assert seen, "no proposal save ran"
    assert all(value == scan_now for value in seen)


def test_resumed_save_hands_scan_clock_to_proposals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_clock
) -> None:
    """A resumed save judges the carry at the resuming scan's clock.

    The first attempt saves its evidence but its proposals step fails;
    the retry with the same run id resumes from the stored evidence (no
    warehouse reads) and applies the proposals, which must receive the
    retry's scan instant, distinct here from the live clock.
    """
    import dataprune.cli.commands.scan as scan_command
    from dataprune.core.clock import ScanClock
    from dataprune.services.recommendations import RecommendationService

    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    config = tmp_path / "dataprune.yml.example"
    store = tmp_path / "s.db"
    scan = ["scan", "--config", str(config), "--store", str(store), "--no-notify"]
    scan += ["--run-id", "resume-clock"]
    seen: list = []
    real_apply = RecommendationService.apply_proposals

    def _failing_once(self, run, cards, *, no_refresh=(), now=None):
        seen.append(now)
        if len(seen) == 1:
            raise RuntimeError("proposals store down")
        return real_apply(self, run, cards, no_refresh=no_refresh, now=now)

    monkeypatch.setattr(RecommendationService, "apply_proposals", _failing_once)
    first = _invoke(scan)
    assert first.exit_code == 1, first.output
    assert "Failed to propose recommendations" in first.output

    scan_now = fixed_clock + timedelta(hours=1)
    frozen = ScanClock(now=scan_now, today=scan_now.astimezone().date())
    monkeypatch.setattr(scan_command.ScanClock, "capture", classmethod(lambda cls: frozen))
    second = _invoke(scan)
    assert second.exit_code == 0, second.output
    assert "Resuming table" in second.output, second.output
    resumed = seen[1:]
    assert resumed, "the resumed attempt applied no proposals"
    assert all(value == scan_now for value in resumed)


def test_scan_reentry_judges_hold_expiry_at_scan_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_clock
) -> None:
    """A hold lapsing mid-scan is kept with no re-entry note until a later scan."""
    import dataprune.cli.commands.scan as scan_command
    from dataprune.core.clock import ScanClock
    from dataprune.core.recommendations import (
        DecisionAction,
        DecisionOrigin,
        RecommendationState,
    )

    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    config = tmp_path / "dataprune.yml.example"
    store = tmp_path / "s.db"
    scan = ["scan", "--config", str(config), "--store", str(store), "--no-notify"]

    _scan(config=config, store=store)
    held = _export_latest(config=config, store=store)["prunable"][0]

    # The live clock reads 2098 (fixed_clock); the scan clock reads
    # 2026. The hold lapses between them: live-lapsed, scan-live.
    scan_now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    expiry = datetime(2027, 6, 1, 12, 0, tzinfo=UTC)
    db = SqliteStore(store)
    try:
        insert_lapsed_keep_alive_hold(db, "duckdb", TABLE, held, expires_at=expiry.isoformat())
    finally:
        db.close()

    def _scan_at(instant):
        frozen = ScanClock(now=instant, today=instant.astimezone().date())
        monkeypatch.setattr(scan_command.ScanClock, "capture", classmethod(lambda cls: frozen))
        result = _invoke(scan)
        assert result.exit_code == 0, result.output
        return result

    second = _scan_at(scan_now)
    record = _export_latest(config=config, store=store)
    assert held not in record["prunable"]
    assert "back to review" not in second.output
    db = SqliteStore(store)
    try:
        rec = db.get("duckdb", TABLE, held)
        assert rec is not None and rec.state == RecommendationState.REJECTED
        assert [
            event
            for event in rec.events
            if event.origin == DecisionOrigin.EXPIRY and event.action == DecisionAction.PROPOSE
        ] == []
    finally:
        db.close()

    # A later scan past the expiry re-enters it, with a live timestamp.
    third = _scan_at(datetime(2028, 1, 1, 12, 0, tzinfo=UTC))
    assert "back to review" in third.output
    db = SqliteStore(store)
    try:
        rec = db.get("duckdb", TABLE, held)
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        noted = rec.events[-1]
        assert noted.action == DecisionAction.PROPOSE and noted.origin == DecisionOrigin.EXPIRY
        assert "keep-alive expired" in (noted.reason or "")
        assert (noted.recorded_at or "").startswith("2098-")
    finally:
        db.close()


def test_scan_reentry_judges_rejection_expiry_at_scan_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_clock
) -> None:
    """A rejection lapsing mid-scan is kept with no re-entry note until a later scan."""
    import dataprune.cli.commands.scan as scan_command
    from dataprune.core.clock import ScanClock
    from dataprune.core.recommendations import (
        DecisionAction,
        DecisionOrigin,
        RecommendationState,
    )

    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "dataprune.yml.example", tmp_path / "dataprune.yml.example")
    config = tmp_path / "dataprune.yml.example"
    store = tmp_path / "s.db"
    scan = ["scan", "--config", str(config), "--store", str(store), "--no-notify"]

    _scan(config=config, store=store)
    held = _export_latest(config=config, store=store)["prunable"][0]

    # The live clock reads 2098 (fixed_clock); the scan clock reads
    # 2026. The rejection lapses between them: live-lapsed, scan-live.
    scan_now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    expiry = datetime(2027, 6, 1, 12, 0, tzinfo=UTC)
    db = SqliteStore(store)
    try:
        insert_lapsed_rejection(db, "duckdb", TABLE, held, expires_at=expiry.isoformat())
    finally:
        db.close()

    def _scan_at(instant):
        frozen = ScanClock(now=instant, today=instant.astimezone().date())
        monkeypatch.setattr(scan_command.ScanClock, "capture", classmethod(lambda cls: frozen))
        result = _invoke(scan)
        assert result.exit_code == 0, result.output
        return result

    second = _scan_at(scan_now)
    record = _export_latest(config=config, store=store)
    assert held not in record["prunable"]
    assert "back to review" not in second.output
    db = SqliteStore(store)
    try:
        rec = db.get("duckdb", TABLE, held)
        assert rec is not None and rec.state == RecommendationState.REJECTED
        assert [
            event
            for event in rec.events
            if event.origin == DecisionOrigin.EXPIRY and event.action == DecisionAction.PROPOSE
        ] == []
    finally:
        db.close()

    # A later scan past the expiry re-enters it, with a live timestamp.
    third = _scan_at(datetime(2028, 1, 1, 12, 0, tzinfo=UTC))
    assert "back to review" in third.output
    db = SqliteStore(store)
    try:
        rec = db.get("duckdb", TABLE, held)
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        noted = rec.events[-1]
        assert noted.action == DecisionAction.PROPOSE and noted.origin == DecisionOrigin.EXPIRY
        assert "reject expired" in (noted.reason or "")
        assert (noted.recorded_at or "").startswith("2098-")
    finally:
        db.close()

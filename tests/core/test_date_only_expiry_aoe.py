# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Date-only keep-alive expiry: holds through the end of the day, everywhere.

A date-only expiry D used to mean two different things: the decision
store treated it as ending at 00:00 UTC on D, while the tag path
treated it as inclusive through D in local time. On the last day the
store re-entered the column for review, so approve plus emit could
produce DROP COLUMN while the tag path still held it.

One shared rule now governs both paths: a date-only expiry D holds
through the end of D everywhere on Earth ("Anywhere on Earth"), i.e.
it expires at D+1 12:00 UTC. That is timezone-independent and fails
closed.

FAILS on unfixed code, PASSES after the fix.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from helpers import _future_expiry, deny_notify
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.expiry import decision_expired, expiry_sort_key
from dataprune.core.guards.keep_alive import _tag_expiry_order_key
from dataprune.core.models import KeepAliveTag
from dataprune.core.recommendations import DecisionAction, hold_run_candidates

TABLE = "e2e_lifecycle_table"

CONFIG = """\
adapter: {type: duckdb}
table: e2e_lifecycle_table
keep_alive_guard:
  enabled: true
cleanup_list_guard:
  enabled: true
  columns: []
usage_guard:
  max_queries: 2
  window_days: 30
recency_guard:
  min_age_days: 90
lineage_guard:
  enabled: true
critical_guard:
  protected_columns: []
  protected_patterns: []
pii_guard:
  enabled: true
circuit_breaker:
  enabled: true
  max_prune_fraction: 1.0
"""

DAY = "2030-06-01"
DEADLINE = datetime(2030, 6, 2, 12, 0, tzinfo=UTC)


def test_date_only_expiry_ranks_by_aoe_deadline():
    """Hold ordering ranks a date-only D by D+1 12:00 UTC, not D 00:00.

    With a date-only hold and a datetime hold on the same day, the
    date-only hold outlives a datetime earlier than D+1 12:00 UTC, so
    it must rank as the longest hold (it governs the carry after a
    schema change, the 'protected until' text, and the longer-tag note).
    """
    from datetime import date

    assert expiry_sort_key("2030-06-10") > expiry_sort_key(
        "2030-06-10T18:00:00Z"
    )  # date-literal: parse-only
    assert expiry_sort_key("2030-06-10") == expiry_sort_key(
        "2030-06-11T12:00:00Z"
    )  # date-literal: parse-only
    assert expiry_sort_key(date(2030, 6, 10)) == expiry_sort_key(
        "2030-06-10"
    )  # date-literal: parse-only
    noon = datetime(2030, 6, 10, 12, 0, tzinfo=UTC)  # date-literal: parse-only
    assert _tag_expiry_order_key(date(2030, 6, 10)) > _tag_expiry_order_key(
        noon
    )  # date-literal: parse-only
    assert _tag_expiry_order_key(date(2030, 6, 10)) == datetime(
        2030, 6, 11, 12, tzinfo=UTC
    )  # date-literal: parse-only


def test_mixed_holds_carry_longest_after_schema_change(tmp_path):
    """A schema change carries the date-only hold, not the shorter timed one."""
    from datetime import date, time

    day = _future_expiry()
    store = SqliteStore(tmp_path / "rec.db")
    try:
        store.propose(
            "duckdb",
            "orders",
            "status",
            schema_fingerprint="fp1",
            run_id="run1",
            verdict="prune",
        )
        store.decide(
            "duckdb",
            "orders",
            "status",
            actor="alice",
            action=DecisionAction.KEEP_ALIVE,
            reason="date-only hold",
            expires_at=day,
        )
        store.decide(
            "duckdb",
            "orders",
            "status",
            actor="bob",
            action=DecisionAction.KEEP_ALIVE,
            reason="datetime hold",
            expires_at=f"{day}T18:00:00Z",
        )
        store.propose(
            "duckdb",
            "orders",
            "status",
            schema_fingerprint="fp2",
            run_id="run2",
            verdict="prune",
        )
        gen1 = store.get("duckdb", "orders", "status")
        carried = [e for e in hold_run_candidates(gen1.events)]
        assert [e.expires_at for e in carried] == [day]
        # At 19:00Z the timed hold has lapsed but the carried date-only hold is live.
        evening = datetime.combine(date.fromisoformat(day), time(19, 0), tzinfo=UTC)
        assert decision_expired(carried[0].expires_at, now=evening) is False
    finally:
        store.close()


def test_no_argument_tag_check_uses_utc_instant(monkeypatch):
    """is_expired() with no arguments compares the UTC instant (AoE).

    This is the path emit, approve and the keep-alive guard
    use. It must not fall back to the local calendar day: a revert to
    ``date.today() > D`` fails this test (with a far-future D, the local
    day is always before D, so the hold would never lapse).
    """
    import dataprune.core.models as models_mod

    class _FrozenDatetime(datetime):
        _frozen: datetime | None = None

        @classmethod
        def now(cls, tz=None):
            assert cls._frozen is not None
            return cls._frozen

    tag = KeepAliveTag.from_raw({"tag": "hold", "reason": "x", "expires_at": "2099-01-01"})
    monkeypatch.setattr(models_mod, "datetime", _FrozenDatetime)
    _FrozenDatetime._frozen = datetime(2099, 1, 2, 11, 59, 59, tzinfo=UTC)
    assert tag.is_expired() is False
    _FrozenDatetime._frozen = datetime(2099, 1, 2, 12, 0, tzinfo=UTC)
    assert tag.is_expired() is True


def test_date_only_expiry_instant_is_next_day_noon_utc():
    from datetime import date

    from dataprune.core.expiry import date_only_expiry_instant

    assert date_only_expiry_instant(date(2030, 6, 1)) == DEADLINE  # date-literal: parse-only


def test_decision_and_tag_paths_agree_around_aoe_boundary():
    tag = KeepAliveTag.from_raw({"tag": "hold", "reason": "x", "expires_at": DAY})
    grid = [
        datetime(2030, 6, 1, 0, 0, tzinfo=UTC),
        datetime(2030, 6, 1, 12, 0, tzinfo=UTC),
        datetime(2030, 6, 2, 0, 0, tzinfo=UTC),
        datetime(2030, 6, 2, 11, 59, 59, tzinfo=UTC),
        DEADLINE - timedelta(seconds=1),
        DEADLINE,
        DEADLINE + timedelta(seconds=1),
        datetime(2030, 6, 3, 0, 0, tzinfo=UTC),
    ]
    for instant in grid:
        expected = instant >= DEADLINE
        assert decision_expired(DAY, now=instant) is expected, instant
        assert tag.is_expired(now=instant) is expected, instant
        assert decision_expired(f"{DAY}Z", now=instant) is expected, instant


def _scan(tmp_path: Path, monkeypatch, track_name: str) -> tuple[Path, Path, dict]:
    cfg = tmp_path / "dataprune-e2e.yml"
    cfg.write_text(CONFIG)
    track = tmp_path / track_name
    store = tmp_path / "dataprune.db"
    deny_notify(monkeypatch)
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--config",
            str(cfg),
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    lines = [ln for ln in track.read_text().splitlines() if ln.strip()]
    assert lines, "track store recorded nothing"
    return track, store, json.loads(lines[-1])


def test_last_day_approve_emit_withheld_without_tag_file(tmp_path, monkeypatch):
    """Same-day approve/emit must not emit DROP with no holds file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "aoe_reviewer")
    _track1, store, rec = _scan(tmp_path, monkeypatch, "track1.jsonl")
    assert rec["prunable"], "seeded run must yield prunable columns"
    col = rec["prunable"][0]
    runner = StrictCliRunner()

    today = datetime.now(UTC).date().isoformat()
    kept_on_request = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            col,
            "--reason",
            "hold through today",
            "--expires-at",
            today,
            "--store",
            str(store),
        ],
    )
    assert kept_on_request.exit_code == 0, (
        f"keep-alive failed: {kept_on_request.output}\n{kept_on_request.exception}"
    )
    # Only the store hold protects the column.
    _track2, _store2, _rec2 = _scan(tmp_path, monkeypatch, "track2.jsonl")

    refused = runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", col, "--reason", "ok", "--store", str(store)],
    )
    assert refused.exit_code != 0, f"approve must refuse a live hold: {refused.output}"
    assert "Refusing to approve" in refused.output

    # With no approval recorded, emit must not produce a DROP for the
    # held column (it refuses outright when nothing is approved).
    emitted = runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
        ],
    )
    assert f'DROP COLUMN "{col}"' not in emitted.output

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Expiry validation on the CLI paths: one validator, every command.

Refusals fire before any store read, so these tests need no seeded
recommendation: the expiry check precedes the decision write.
"""

from __future__ import annotations

from pathlib import Path

from helpers import _future_expiry, future_iso
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli


def _reject(expires_at: str):
    return StrictCliRunner().invoke(
        cli,
        [
            "reject",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "hold",
            "--expires-at",
            expires_at,
        ],
    )


def test_reject_refuses_unparsable_expiry() -> None:
    result = _reject("next March")
    assert result.exit_code == 2
    assert "unparsable" in result.output.lower()


def test_reject_refuses_naive_datetime() -> None:
    result = _reject(future_iso(365, suffix=""))
    assert result.exit_code == 2
    assert "unparsable" in result.output.lower()


def test_reject_refuses_basic_format() -> None:
    result = _reject(_future_expiry(365).replace("-", ""))
    assert result.exit_code == 2
    assert "unparsable" in result.output.lower()


def test_reject_past_expiry_points_at_no_expiry() -> None:
    result = _reject("2000-01-01")
    assert result.exit_code == 2
    assert "already in the past" in result.output
    assert "--no-expiry" in result.output


def test_reject_refuses_fullwidth_digits() -> None:
    result = _reject("２０２０-０１-０１")
    assert result.exit_code == 2
    assert "unparsable" in result.output.lower()
    assert "Traceback" not in result.output


def test_reject_refuses_past_expiry() -> None:
    result = _reject("2000-01-01")
    assert result.exit_code == 2
    assert "already in the past" in result.output


DBT_TABLE = "model.jaffle_shop.orders"


def _seed_dbt_scan(tmp_path: Path, monkeypatch, store: Path) -> None:
    from helpers import TESTS_DIR, deny_notify, fixture_path

    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = TESTS_DIR.parent / "examples" / "dbt.yml"
    scanned = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--config",
            str(cfg),
            "--table",
            DBT_TABLE,
            "--adapter-option",
            f"manifest={fixture_path('dbt_manifest.json')}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output


def test_maximum_date_accepted_by_each_command(tmp_path: Path, monkeypatch) -> None:
    store = tmp_path / "rec.db"
    _seed_dbt_scan(tmp_path, monkeypatch, store)
    runner = StrictCliRunner()
    rejected = runner.invoke(
        cli,
        [
            "reject",
            "--table",
            DBT_TABLE,
            "--column",
            "status",
            "--reason",
            "hold",
            "--expires-at",
            "9999-12-31",
            "--store",
            str(store),
        ],
    )
    assert rejected.exit_code == 0, rejected.output
    assert "Traceback" not in rejected.output
    held = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            DBT_TABLE,
            "--column",
            "order_amount",
            "--reason",
            "hold",
            "--expires-at",
            "9999-12-31",
            "--store",
            str(store),
        ],
    )
    assert held.exit_code == 0, held.output
    assert "Traceback" not in held.output
    added = runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            DBT_TABLE,
            "--column",
            "order_id",
            "--reason",
            "hold",
            "--expires-at",
            "9999-12-31",
            "--store",
            str(store),
        ],
    )
    assert added.exit_code == 0, added.output
    assert "Traceback" not in added.output


def test_reject_expiry_that_lapses_before_the_decision_refuses_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An expiry the parse accepted but the decision sees as past refuses as one line.

    The expiry can lapse between the command's own check and the
    decision (for example after a busy-store wait): that still
    refuses with the plain line at exit 1 and records nothing,
    never through the unexpected-error path.
    """
    from helpers import make_run_record, seed_run
    from outcomes import assert_refused
    from store_harness import SqliteStore

    import dataprune.services.recommendation_decisions as decisions
    from dataprune.core.expiry import PastExpiryError
    from dataprune.core.recommendations import RecommendationState

    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "store.db"
    seed_run(store_path, make_run_record(["c"], table="t", adapter="duckdb", run_id="run1"))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    lapsed = "2026-01-01T00:00:00+00:00"

    def _lapsed(expires_at):
        raise PastExpiryError(lapsed)

    monkeypatch.setattr(decisions, "_normalize_expiry", _lapsed)
    result = cli_runner.invoke(
        cli,
        [
            "reject",
            "--adapter",
            "duckdb",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "hold",
            "--expires-at",
            _future_expiry(365),
            "--store",
            str(store_path),
        ],
    )
    assert_refused(result, code=1, message=f"expiry {lapsed!r} is already in the past")
    assert "Error: PastExpiryError" not in result.stderr
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
    finally:
        store.close()
    assert rec is not None
    assert rec.state == RecommendationState.PROPOSED

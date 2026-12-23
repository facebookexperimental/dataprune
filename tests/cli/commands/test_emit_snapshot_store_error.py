# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An unmapped store error at the snapshot/verify boundary names the recovery.

After the EMIT events are recorded, a store error the existing
mapping does not cover (unavailable, unreadable) refuses with exit
1, the refusal and the ``--include-emitted`` recovery line, instead
of tracebacks with nothing printed. Busy and read-only stores keep
their existing lines (pinned in test_emit_storage_passthrough.py).
"""

from __future__ import annotations

from pathlib import Path

from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.storage.contracts import StoreUnavailableError, StoreUnreadableError


def _seed_approved(store_path: Path) -> None:
    seed_run(store_path, make_run_record(["x"]))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _fail_listing_with(monkeypatch, method_name: str, exc: BaseException):
    """Raise `exc` from the decision listing once `method_name` starts."""
    from dataprune.services.recommendations import RecommendationService

    real_latest = RecommendationService.latest_by_column
    state = {"fail": False}

    def _latest(self, adapter, table):
        if state["fail"]:
            raise exc
        return real_latest(self, adapter, table)

    monkeypatch.setattr(RecommendationService, "latest_by_column", _latest)
    real_method = getattr(RecommendationService, method_name)

    def _wrapped(self, *args, **kwargs):
        state["fail"] = True
        return real_method(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, method_name, _wrapped)


def _assert_refusal_with_recovery(result, store_path: Path, *, reason: str) -> None:
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert "Traceback" not in result.stderr
    assert f"Refusing: {reason}" in result.stderr, result.stderr
    assert "Already recorded in this emit: EMIT for x" in result.stderr, result.stderr
    assert "--include-emitted" in result.stderr, result.stderr
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.EMITTED
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_snapshot_unavailable_refuses_with_recovery(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "snapshot_emit_batch", StoreUnavailableError("disk I/O error"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_refusal_with_recovery(result, store_path, reason="disk I/O error")


def test_verify_unavailable_refuses_with_recovery(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "verify_emit_snapshot", StoreUnavailableError("disk I/O error"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_refusal_with_recovery(result, store_path, reason="disk I/O error")


def test_snapshot_unreadable_refuses_with_recovery(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "snapshot_emit_batch", StoreUnreadableError("corrupt row"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_refusal_with_recovery(result, store_path, reason="corrupt row")


def test_verify_unreadable_refuses_with_recovery(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "verify_emit_snapshot", StoreUnreadableError("corrupt row"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_refusal_with_recovery(result, store_path, reason="corrupt row")

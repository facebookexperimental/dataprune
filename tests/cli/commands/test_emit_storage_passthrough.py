# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pins for the storage pass-through and catch widths at the emit boundary.

A storage error in the snapshot/verify decision listing keeps its
existing mapping (busy and read-only lines, via the publication
boundary and the CLI group) instead of becoming a batch refusal:
deleting the ``StorageError`` pass-through in the listing
conversion must fail the tests below. A ``KeyboardInterrupt`` at
the schema-reset, snapshot or verify reads still exits 130:
widening any of those catches to ``BaseException`` must fail the
tests below.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.cli.commands._emit_context import schema_reset_columns_from_history
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.storage.contracts import StoreBusyError, StoreReadOnlyError


def _seed_approved(store_path: Path) -> None:
    seed_run(store_path, make_run_record(["x"]))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _fail_listing_with(monkeypatch, method_name: str, exc: BaseException):
    """Raise `exc` from the decision listing once `method_name` starts.

    The load and the recording loop read before the flag is set, so
    only the snapshot/verify listing fails: the EMIT events are
    already recorded when the failure lands.
    """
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


def _assert_emitted(store_path: Path) -> None:
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.EMITTED
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def _assert_no_refusal(result) -> None:
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert "Refusing:" not in result.stderr, result.stderr
    assert "Traceback" not in result.stderr


def test_snapshot_busy_keeps_busy_mapping(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "snapshot_emit_batch", StoreBusyError("store is busy"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_no_refusal(result)
    assert "could not publish the emission: store is busy" in result.stderr, result.stderr
    assert "Already recorded in this emit: EMIT for x" in result.stderr, result.stderr
    _assert_emitted(store_path)


def test_verify_busy_keeps_busy_mapping(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "verify_emit_snapshot", StoreBusyError("store is busy"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_no_refusal(result)
    assert "could not publish the emission: store is busy" in result.stderr, result.stderr
    assert "Already recorded in this emit: EMIT for x" in result.stderr, result.stderr
    _assert_emitted(store_path)


def test_snapshot_read_only_keeps_read_only_mapping(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(
        monkeypatch,
        "snapshot_emit_batch",
        StoreReadOnlyError("read-only", definitive=True),
    )
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_no_refusal(result)
    assert "Store is read-only — make the store file and its directory writable" in result.stderr, (
        result.stderr
    )
    _assert_emitted(store_path)


def test_verify_read_only_keeps_read_only_mapping(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(
        monkeypatch,
        "verify_emit_snapshot",
        StoreReadOnlyError("read-only", definitive=True),
    )
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_no_refusal(result)
    assert "Store is read-only — make the store file and its directory writable" in result.stderr, (
        result.stderr
    )
    _assert_emitted(store_path)


class _InterruptStore:
    def list(self, adapter=None, table=None):
        raise KeyboardInterrupt("simulated ctrl-c")


def test_schema_reset_keyboard_interrupt_propagates() -> None:
    with pytest.raises(KeyboardInterrupt):
        schema_reset_columns_from_history(_InterruptStore(), "duckdb", "t")


def _run_main(argv: list[str], monkeypatch) -> int:
    import sys

    from dataprune.cli.app import main

    monkeypatch.setattr(sys, "argv", ["dataprune", *argv])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert isinstance(excinfo.value.code, int)
    return excinfo.value.code


def test_schema_reset_keyboard_interrupt_exits_130(tmp_path: Path, monkeypatch) -> None:
    import dataprune.cli.commands.emit as emit_module

    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    real_schema_reset = schema_reset_columns_from_history

    class _InterruptProxy:
        def __init__(self, real):
            self._real = real

        def list(self, adapter=None, table=None):
            raise KeyboardInterrupt("simulated ctrl-c")

        def __getattr__(self, name):
            return getattr(self._real, name)

    def _schema_reset(store, adapter, table):
        return real_schema_reset(_InterruptProxy(store), adapter, table)

    monkeypatch.setattr(emit_module, "schema_reset_columns_from_history", _schema_reset)
    code = _run_main(["emit", "--format", "ddl", "--store", str(store_path)], monkeypatch)
    assert code == 130


def test_snapshot_keyboard_interrupt_exits_130(tmp_path: Path, monkeypatch) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "snapshot_emit_batch", KeyboardInterrupt("simulated ctrl-c"))
    code = _run_main(["emit", "--format", "ddl", "--store", str(store_path)], monkeypatch)
    assert code == 130


def test_verify_keyboard_interrupt_exits_130(tmp_path: Path, monkeypatch) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_with(monkeypatch, "verify_emit_snapshot", KeyboardInterrupt("simulated ctrl-c"))
    code = _run_main(["emit", "--format", "ddl", "--store", str(store_path)], monkeypatch)
    assert code == 130

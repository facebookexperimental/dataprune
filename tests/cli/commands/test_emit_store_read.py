# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit-internal store reads refuse as ``store_read``, never a traceback.

A non-storage listing failure in the emit/checklist/evidence
``latest_by_column`` reads (and the schema-reset history read) is one
escaped stderr line naming the table and the failure, exit 1, and
nothing recorded. A storage failure inside ``load_emit_context``
still passes through to the existing store-error mapping.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.cli.commands._emit_context import (
    _column_states,
    _emitted_info,
    is_force_guidance_allowed,
    newer_store_run_ids,
    refuse_place_mismatch,
    schema_reset_columns_from_history,
)
from dataprune.cli.store import BUSY_MESSAGE, BUSY_READ_MESSAGE
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.services.emit_readiness import store_read_refusal
from dataprune.services.errors import DecisionTargetReadError
from dataprune.storage.contracts import (
    StoreBusyError,
    StoreReadOnlyError,
    StoreUnavailableError,
)

_LINE = "could not read decisions for table 't': ValueError: listing failed"


class _FailingStore:
    def list(self, adapter=None, table=None):
        raise ValueError("listing failed")


class _BusyStore:
    def list(self, adapter=None, table=None):
        raise StoreBusyError("store is busy")


def _rec(**overrides):
    fields = {
        "column": "x",
        "state": RecommendationState.APPROVED,
        "last_seen_run_id": "run1",
        "generation": 1,
        "schema_fingerprint": "fp",
        "events": [],
        "relation_name": None,
        "source_digest": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_store_read_refusal_names_table_and_failure_escaped() -> None:
    refusal = store_read_refusal(table="t", exc=ValueError("listing failed"))
    assert refusal.kind == "store_read"
    assert refusal.exit_code == 1
    assert refusal.message == _LINE


def test_store_read_refusal_escapes_hostile_failure() -> None:
    refusal = store_read_refusal(table="t", exc=ValueError("evil\n\x1b[31mred"))
    assert "\n" not in refusal.message
    assert "\x1b" not in refusal.message
    assert "evil" in refusal.message


def test_column_states_listing_failure_is_store_read() -> None:
    with pytest.raises(DecisionTargetReadError, match="ValueError: listing failed"):
        _column_states(_FailingStore(), "duckdb", "t")


def test_column_states_storage_failure_passes_through() -> None:
    with pytest.raises(StoreBusyError):
        _column_states(_BusyStore(), "duckdb", "t")


def test_emitted_info_listing_failure_is_store_read() -> None:
    with pytest.raises(DecisionTargetReadError, match="ValueError: listing failed"):
        _emitted_info(_FailingStore(), "duckdb", "t")


def test_emitted_info_storage_failure_passes_through() -> None:
    with pytest.raises(StoreBusyError):
        _emitted_info(_BusyStore(), "duckdb", "t")


def test_newer_store_run_ids_listing_failure_is_store_read() -> None:
    rec = make_run_record(["x"])
    with pytest.raises(DecisionTargetReadError, match="ValueError: listing failed"):
        newer_store_run_ids(_FailingStore(), rec, ["x"])


def test_newer_store_run_ids_storage_failure_passes_through() -> None:
    rec = make_run_record(["x"])
    with pytest.raises(StoreBusyError):
        newer_store_run_ids(_BusyStore(), rec, ["x"])


def test_refuse_place_mismatch_storage_failure_passes_through() -> None:
    rec = make_run_record(["x"])
    with pytest.raises(StoreBusyError):
        refuse_place_mismatch(_BusyStore(), rec, ["x"])


def test_force_guidance_storage_failure_passes_through() -> None:
    rec = make_run_record(["x"])
    with pytest.raises(StoreBusyError):
        is_force_guidance_allowed(_BusyStore(), rec, ["x"])


def test_schema_reset_storage_failure_passes_through() -> None:
    with pytest.raises(StoreBusyError):
        schema_reset_columns_from_history(_BusyStore(), "duckdb", "t")


def test_refuse_place_mismatch_listing_failure_is_store_read() -> None:
    rec = make_run_record(["x"])
    with pytest.raises(DecisionTargetReadError, match="ValueError: listing failed"):
        refuse_place_mismatch(_FailingStore(), rec, ["x"])


def test_force_guidance_listing_failure_is_store_read() -> None:
    rec = make_run_record(["x"])
    with pytest.raises(DecisionTargetReadError, match="ValueError: listing failed"):
        is_force_guidance_allowed(_FailingStore(), rec, ["x"])


def test_schema_reset_listing_failure_is_store_read() -> None:
    with pytest.raises(DecisionTargetReadError, match="ValueError: listing failed"):
        schema_reset_columns_from_history(_FailingStore(), "duckdb", "t")


def _seed_approved(store_path: Path) -> None:
    seed_run(store_path, make_run_record(["x"]))
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _failing_latest(monkeypatch, *, fail_from_call: int):
    import dataprune.cli.commands._emit_context as emit_context_mod

    real = emit_context_mod.latest_by_column
    calls: list[int] = []

    def _latest(store, adapter, table):
        calls.append(1)
        if len(calls) >= fail_from_call:
            raise ValueError("listing failed")
        return real(store, adapter, table)

    monkeypatch.setattr(emit_context_mod, "latest_by_column", _latest)
    return calls


def _assert_store_read(result, store_path: Path) -> None:
    assert result.exit_code == 1, result.output
    assert result.stdout == "", result.output
    assert "Traceback" not in result.output
    assert _LINE in result.stderr.splitlines(), result.output
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_emit_load_listing_failure_is_store_read(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _failing_latest(monkeypatch, fail_from_call=1)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_store_read(result, store_path)


def test_emit_post_load_listing_failure_is_store_read(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _failing_latest(monkeypatch, fail_from_call=3)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_store_read(result, store_path)


def test_checklist_load_listing_failure_is_store_read(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _failing_latest(monkeypatch, fail_from_call=1)
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert "Traceback" not in result.stderr
    assert _LINE in result.stderr.splitlines(), result.stderr


def test_checklist_post_load_listing_failure_is_store_read(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _failing_latest(monkeypatch, fail_from_call=3)
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert "Traceback" not in result.stderr
    assert _LINE in result.stderr.splitlines(), result.stderr


# --- StorageError keeps its existing mapping ---


def _raising_latest(monkeypatch, exc: BaseException, *, fail_from_call: int = 3):
    import dataprune.cli.commands._emit_context as emit_context_mod

    real = emit_context_mod.latest_by_column
    calls: list[int] = []

    def _latest(store, adapter, table):
        calls.append(1)
        if len(calls) >= fail_from_call:
            raise exc
        return real(store, adapter, table)

    monkeypatch.setattr(emit_context_mod, "latest_by_column", _latest)
    return calls


def test_emit_post_load_busy_keeps_busy_line(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _raising_latest(monkeypatch, StoreBusyError("store is busy"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert BUSY_MESSAGE in result.stderr.splitlines(), result.stderr
    assert _LINE not in result.stderr


def test_emit_post_load_read_only_keeps_read_only_line(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _raising_latest(monkeypatch, StoreReadOnlyError("read-only", definitive=True))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert (
        "Store is read-only — make the store file and its directory writable"
        in result.stderr.splitlines()
    )
    assert _LINE not in result.stderr


def test_emit_post_load_unavailable_is_recommendations_read(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _raising_latest(monkeypatch, StoreUnavailableError("disk I/O error"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert isinstance(result.exception, SystemExit), result.stderr
    assert "Could not read recommendations: disk I/O error" in result.stderr.splitlines(), (
        result.stderr
    )
    assert _LINE not in result.stderr


def test_checklist_post_load_busy_keeps_busy_line(tmp_path: Path, monkeypatch, cli_runner) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _raising_latest(monkeypatch, StoreBusyError("store is busy"))
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert BUSY_READ_MESSAGE in result.stderr.splitlines(), result.stderr
    assert _LINE not in result.stderr


def test_checklist_post_load_read_only_keeps_read_only_line(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _raising_latest(monkeypatch, StoreReadOnlyError("read-only", definitive=True))
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert (
        "Store is read-only — make the store file and its directory writable"
        in result.stderr.splitlines()
    )
    assert _LINE not in result.stderr


def test_checklist_post_load_unavailable_is_recommendations_read(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _raising_latest(monkeypatch, StoreUnavailableError("disk I/O error"))
    result = cli_runner.invoke(cli, ["checklist", "--store", str(store_path)])
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert isinstance(result.exception, SystemExit), result.stderr
    assert "Could not read recommendations: disk I/O error" in result.stderr.splitlines(), (
        result.stderr
    )
    assert _LINE not in result.stderr


# --- Snapshot/verify listing failures refuse with the recovery line ---


def _fail_listing_in(monkeypatch, method_name: str):
    """Fail the next decision listing once `method_name` starts running.

    The load and the recording loop read before the flag is set, so
    only the snapshot/verify listing fails: the EMIT events are
    already recorded when the refusal lands.
    """
    from dataprune.services.recommendations import RecommendationService

    real_latest = RecommendationService.latest_by_column
    state = {"fail": False}

    def _latest(self, adapter, table):
        if state["fail"]:
            raise ValueError("listing failed")
        return real_latest(self, adapter, table)

    monkeypatch.setattr(RecommendationService, "latest_by_column", _latest)
    real_method = getattr(RecommendationService, method_name)

    def _wrapped(self, *args, **kwargs):
        state["fail"] = True
        return real_method(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, method_name, _wrapped)


def _assert_batch_refusal_with_recovery(result, store_path: Path) -> None:
    assert result.exit_code == 1, result.stderr
    assert result.stdout == "", result.stderr
    assert "Traceback" not in result.stderr
    assert "Refusing: listing failed" in result.stderr, result.stderr
    assert "--include-emitted" in result.stderr, result.stderr
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.EMITTED
        assert [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_snapshot_listing_failure_refuses_with_recovery(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_in(monkeypatch, "snapshot_emit_batch")
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_batch_refusal_with_recovery(result, store_path)


def test_verify_listing_failure_refuses_with_recovery(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)
    _fail_listing_in(monkeypatch, "verify_emit_snapshot")
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    _assert_batch_refusal_with_recovery(result, store_path)


def test_keyboard_interrupt_at_store_read_site_exits_130(tmp_path: Path, monkeypatch) -> None:
    """Ctrl-C at a store_read site still exits 130, never a store_read refusal.

    The store_read catches cover ``Exception`` only: widening one to
    ``BaseException`` would swallow the interrupt into an exit-1
    refusal, and this test fails.
    """
    import sys

    import dataprune.cli.commands._emit_context as emit_context_mod
    from dataprune.cli.app import main

    store_path = tmp_path / "rec.db"
    _seed_approved(store_path)

    def _boom(store, adapter, table):
        raise KeyboardInterrupt("simulated ctrl-c")

    monkeypatch.setattr(emit_context_mod, "latest_by_column", _boom)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dataprune", "emit", "--format", "ddl", "--store", str(store_path)],
    )
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 130

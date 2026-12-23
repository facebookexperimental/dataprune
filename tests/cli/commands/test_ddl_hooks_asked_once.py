# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DDL emit asks the adapter's DDL hooks once, so the gate, the output and the record agree."""

from __future__ import annotations

from pathlib import Path

from helpers import make_run_record, seed_run
from outcomes import assert_ok
from store_harness import SqliteStore

from dataprune.adapters._registry import ADAPTER_REGISTRY
from dataprune.adapters.duckdb_adapter import DuckDBAdapter
from dataprune.adapters.protocols import DdlTarget
from dataprune.cli.app import cli


def _store_with_approved_column(tmp_path: Path, adapter: str) -> Path:
    store = tmp_path / "rec.db"
    seed_run(store, make_run_record(["x"], table="t", adapter=adapter))
    with SqliteStore(store) as db:
        db.propose(adapter, "t", "x", schema_fingerprint="fp", run_id="run1")
        db.decide(adapter, "t", "x", actor="u", action="approve", reason="ok")
    return store


def _emit_recorded(store: Path, adapter: str) -> bool:
    with SqliteStore(store, read_only=True) as db:
        rec = db.get(adapter, "t", "x")
        assert rec is not None
        return any(event.action.value == "emit" for event in rec.events)


def test_ddl_target_is_asked_once_and_drives_output_and_record(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    calls: list[str | None] = []

    class _SecondAskRefuses(DuckDBAdapter):
        @classmethod
        def ddl_target(cls, record, dialect):
            calls.append(dialect)
            if len(calls) == 1:
                return DdlTarget(dialect="duckdb", relation="main.t")
            return "refused on a second ask"

    monkeypatch.setitem(ADAPTER_REGISTRY, "second-ask-target", _SecondAskRefuses)
    store = _store_with_approved_column(tmp_path, "second-ask-target")
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert_ok(result)
    assert len(calls) == 1
    assert "DROP COLUMN" in result.stdout
    assert "main" in result.stdout
    assert "refused on a second ask" not in result.stdout
    assert "refused on a second ask" not in result.stderr
    assert _emit_recorded(store, "second-ask-target")


def test_ddl_emit_refusal_is_asked_once_and_drives_output_and_record(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    calls: list[str] = []

    class _SecondAskRefuses(DuckDBAdapter):
        @classmethod
        def emit_refusal(cls, record, fmt, context):
            if fmt != "ddl":
                return None
            calls.append(fmt)
            return None if len(calls) == 1 else "refused on a second ask"

    monkeypatch.setitem(ADAPTER_REGISTRY, "second-ask-refusal", _SecondAskRefuses)
    store = _store_with_approved_column(tmp_path, "second-ask-refusal")
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert_ok(result)
    assert len(calls) == 1
    assert "DROP COLUMN" in result.stdout
    assert "refused on a second ask" not in result.stdout
    assert "refused on a second ask" not in result.stderr
    assert _emit_recorded(store, "second-ask-refusal")

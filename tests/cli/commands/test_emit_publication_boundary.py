# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Emit failures after EMIT is recorded name the recorded columns.

Once an EMIT event lands, a store failure, an unexpected error or
Ctrl-C before the statements print must say which columns were
recorded and how to re-print them, instead of a bare error that
strands them.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from helpers import TESTS_DIR, make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import StoreUnreadableError


def _approved_store(tmp_path: Path) -> Path:
    store_path = tmp_path / "store.db"
    record = make_run_record(["col_a", "col_b"], table="t", adapter="duckdb", run_id="run1")
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        for column in ("col_a", "col_b"):
            store.propose("duckdb", "t", column, schema_fingerprint="fp", run_id="run1")
            store.decide("duckdb", "t", column, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _state(store_path: Path, column: str) -> RecommendationState:
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", column)
    finally:
        store.close()
    assert rec is not None
    return rec.state


def test_boundary_store_error_names_recorded_columns(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _approved_store(tmp_path)

    def _boom(*args, **kwargs):
        raise StoreUnreadableError("store unreadable")

    monkeypatch.setattr("dataprune.cli.commands.emit.hold_publication_boundary", _boom)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "store unreadable" in result.stderr
    assert "Already recorded in this emit: EMIT for col_a; EMIT for col_b" in result.stderr
    assert "--include-emitted" in result.stderr
    assert "Traceback" not in result.stderr
    assert _state(store_path, "col_a") == RecommendationState.EMITTED


def test_boundary_ctrl_c_names_recorded_columns(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _approved_store(tmp_path)

    def _boom(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("dataprune.cli.commands.emit.hold_publication_boundary", _boom)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    # Click's test runner folds the interrupt into SystemExit;
    # main() maps it to 130 (pinned by the boundary tests).
    assert isinstance(result.exception, (KeyboardInterrupt, SystemExit)), repr(result.exception)
    assert result.stdout == ""
    assert "Already recorded in this emit: EMIT for col_a; EMIT for col_b" in result.stderr
    assert "--include-emitted" in result.stderr


def test_record_loop_store_error_names_recorded_columns(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _approved_store(tmp_path)
    from dataprune.services.recommendations import RecommendationService

    original = RecommendationService.record_emit_once

    def _flaky(self, adapter, table, column, **kwargs):
        if column == "col_b":
            raise StoreUnreadableError("store unreadable")
        return original(self, adapter, table, column, **kwargs)

    monkeypatch.setattr(RecommendationService, "record_emit_once", _flaky)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "store unreadable" in result.stderr
    assert "Already recorded in this emit: EMIT for col_a" in result.stderr
    assert "--include-emitted" in result.stderr
    assert "Traceback" not in result.stderr
    assert _state(store_path, "col_a") == RecommendationState.EMITTED
    assert _state(store_path, "col_b") == RecommendationState.APPROVED


def test_record_loop_ctrl_c_names_recorded_columns(tmp_path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _approved_store(tmp_path)
    from dataprune.services.recommendations import RecommendationService

    original = RecommendationService.record_emit_once

    def _flaky(self, adapter, table, column, **kwargs):
        if column == "col_b":
            raise KeyboardInterrupt
        return original(self, adapter, table, column, **kwargs)

    monkeypatch.setattr(RecommendationService, "record_emit_once", _flaky)
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    # Click's test runner folds the interrupt into SystemExit;
    # main() maps it to 130 (pinned by the boundary tests).
    assert isinstance(result.exception, (KeyboardInterrupt, SystemExit)), repr(result.exception)
    assert result.stdout == ""
    assert "Already recorded in this emit: EMIT for col_a" in result.stderr
    assert "--include-emitted" in result.stderr


def _emit_event_columns(store_path: Path) -> list[str]:
    store = SqliteStore(store_path)
    try:
        columns = []
        for column in ("col_a", "col_b"):
            rec = store.get("duckdb", "t", column)
            assert rec is not None
            columns.extend(column for e in rec.events if e.action == DecisionAction.EMIT)
        return columns
    finally:
        store.close()


def _fail_recording(monkeypatch, failing_column: str, exc: Exception | None = None) -> None:
    original = RecommendationService.record_emit_once

    def _flaky(self, adapter, table, column, **kwargs):
        if column == failing_column:
            raise exc if exc is not None else RuntimeError("record boom")
        return original(self, adapter, table, column, **kwargs)

    monkeypatch.setattr(RecommendationService, "record_emit_once", _flaky)


class _RaisingStrError(RuntimeError):
    """Error whose message cannot be read."""

    def __str__(self) -> str:
        raise ValueError("message unavailable")


def test_record_loop_unexpected_error_names_recorded_columns(
    tmp_path, monkeypatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _approved_store(tmp_path)
    _fail_recording(monkeypatch, "col_b")
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "could not record emission for col_b: RuntimeError: record boom" in result.stderr
    assert "Already recorded in this emit: EMIT for col_a" in result.stderr
    assert "--include-emitted" in result.stderr
    assert "Traceback" not in result.stderr
    assert _emit_event_columns(store_path) == ["col_a"]
    assert _state(store_path, "col_b") == RecommendationState.APPROVED


def test_record_loop_error_whose_str_raises_names_recorded_columns(
    tmp_path, monkeypatch, cli_runner
) -> None:
    monkeypatch.chdir(tmp_path)
    store_path = _approved_store(tmp_path)
    _fail_recording(monkeypatch, "col_b", _RaisingStrError("hidden"))
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store_path)])
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "could not record emission for col_b: _RaisingStrError." in result.stderr
    assert "Already recorded in this emit: EMIT for col_a" in result.stderr
    assert _emit_event_columns(store_path) == ["col_a"]


def test_record_loop_unexpected_error_on_first_column_propagates(
    tmp_path, monkeypatch, cli_runner
) -> None:
    # Nothing recorded yet, so there is no recovery line to add: the
    # error propagates to main(), whose generic Error: line the
    # subprocess test below pins.
    monkeypatch.chdir(tmp_path)
    store_path = _approved_store(tmp_path)
    _fail_recording(monkeypatch, "col_a")
    result = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store_path)],
        expect_exception=RuntimeError,
    )
    assert isinstance(result.exception, RuntimeError), repr(result.exception)
    assert str(result.exception) == "record boom"
    assert result.stdout == ""
    assert _emit_event_columns(store_path) == []


def run_emit_with_record_failure(
    tmp_path: Path, store_path: Path, failing_column: str
) -> subprocess.CompletedProcess:
    """Run emit through the real entry point, recording failing on one column."""
    script = (
        "import sys\n"
        "from dataprune.services.recommendations import RecommendationService\n"
        "_original = RecommendationService.record_emit_once\n"
        "_failing = sys.argv[1]\n"
        "def _flaky(self, adapter, table, column, **kwargs):\n"
        "    if column == _failing:\n"
        "        raise RuntimeError('record boom')\n"
        "    return _original(self, adapter, table, column, **kwargs)\n"
        "RecommendationService.record_emit_once = _flaky\n"
        "sys.argv = ['dataprune', *sys.argv[2:]]\n"
        "from dataprune._entry import main\n"
        "main()\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(TESTS_DIR.parent / "src"), str(TESTS_DIR.parent)])
    env.pop("COLUMNS", None)
    env.pop("DATAPRUNE_DEBUG", None)
    env.pop("PYTHONWARNINGS", None)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            failing_column,
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=60,
        check=False,
    )


def test_unexpected_record_error_subprocess_names_recorded_columns(tmp_path: Path) -> None:
    store_path = _approved_store(tmp_path)
    result = run_emit_with_record_failure(tmp_path, store_path, "col_b")
    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    assert "could not record emission for col_b: RuntimeError: record boom" in result.stderr
    assert "Already recorded in this emit: EMIT for col_a" in result.stderr
    assert "--include-emitted" in result.stderr
    assert "Traceback" not in result.stderr
    assert _emit_event_columns(store_path) == ["col_a"]
    assert _state(store_path, "col_b") == RecommendationState.APPROVED


def test_unexpected_record_error_on_first_column_subprocess_is_generic(tmp_path: Path) -> None:
    store_path = _approved_store(tmp_path)
    result = run_emit_with_record_failure(tmp_path, store_path, "col_a")
    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    assert result.stderr == "Error: RuntimeError: record boom\n"
    assert _emit_event_columns(store_path) == []

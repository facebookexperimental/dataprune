# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list emit: the adapter supplies a named list's snippet.

A flat ``index`` entry applies to every table the list feeds, so
guessing a snippet for a record that names a cleanup list can
remove same-named columns from tables that were never scanned or
approved. The adapter that named the list supplies the snippet;
with no hook, emit refuses instead of guessing. A record that
names no list keeps the flat default.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.cli.app import cli
from dataprune.core.recommendations import RecommendationState

_TABLE = "t"
_RUN_ID = "run1"


class _TableQualifiedAdapter:
    """Adapter whose snippet hook supplies a table-qualified payload."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("emit hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def cleanup_snippet_data(cls, record, columns):
        return {"tables": {record.table: sorted(columns)}}


@pytest.fixture
def _registered(monkeypatch):
    monkeypatch.setitem(ADAPTER_REGISTRY, "tablequalified", _TableQualifiedAdapter)


def _seed_store(tmp_path: Path, *, adapter: str = "duckdb", **record_overrides: object) -> Path:
    """Seed a store with one run and one approved column.

    The record names a cleanup list unless a test passes
    ``cleanup_list_path=None``: the snippet question exists only
    for a record that names a list.
    """
    if "cleanup_list_path" not in record_overrides:
        record_overrides["cleanup_list_path"] = "custom/cleanup"
    store_path = tmp_path / "store.db"
    record = make_run_record(
        ["col_a"],
        table=_TABLE,
        adapter=adapter,
        run_id=_RUN_ID,
        **record_overrides,
    )
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose(adapter, _TABLE, "col_a", schema_fingerprint="fp", run_id=_RUN_ID)
        store.decide(adapter, _TABLE, "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _state(store_path: Path, adapter: str = "duckdb") -> RecommendationState | None:
    store = SqliteStore(store_path)
    try:
        rec = store.get(adapter, _TABLE, "col_a")
    finally:
        store.close()
    return rec.state if rec is not None else None


def _emit_cleanup_list(cli_runner, store_path: Path) -> tuple[int, str, str]:
    result = cli_runner.invoke(
        cli, ["emit", "--format", "cleanup-list", "--store", str(store_path)]
    )
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert "Traceback" not in result.stderr
    return result.exit_code, result.stdout, result.stderr


def test_cleanup_list_emit_refuses_a_named_list_with_no_snippet_hook(
    tmp_path, monkeypatch, cli_runner
):
    """A named list and no snippet hook: refuse, record nothing."""
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(tmp_path)
    exit_code, stdout, stderr = _emit_cleanup_list(cli_runner, store_path)
    assert exit_code == 1
    assert stdout == ""
    assert stderr.strip().startswith("Refusing:")
    assert "names a cleanup list" in stderr
    assert "supplies no cleanup-list snippet" in stderr
    assert stderr == (
        "Refusing: cleanup-list snippet for table 't': the record names a cleanup "
        "list, but the adapter supplies no cleanup-list snippet; use an adapter "
        "that supplies one for this list\n"
    )
    assert len(stderr.strip().splitlines()) == 1
    assert _state(store_path) == RecommendationState.APPROVED


@pytest.mark.usefixtures("_registered")
def test_cleanup_list_emit_prints_table_qualified_snippet_the_hook_supplies(
    tmp_path, monkeypatch, cli_runner
):
    """A named list: the hook's table-qualified payload prints."""
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(tmp_path, adapter="tablequalified")
    exit_code, stdout, stderr = _emit_cleanup_list(cli_runner, store_path)
    assert exit_code == 0, stderr
    assert stderr == ""
    payload = json.loads(stdout[stdout.index("{") :])
    assert payload == {"tables": {_TABLE: ["col_a"]}}
    assert _state(store_path, "tablequalified") == RecommendationState.EMITTED


def test_cleanup_list_emit_keeps_flat_snippet_when_no_list_is_named(
    tmp_path, monkeypatch, cli_runner
):
    """No cleanup list named and no hook: the flat snippet still prints."""
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(tmp_path, cleanup_list_path=None)
    exit_code, stdout, stderr = _emit_cleanup_list(cli_runner, store_path)
    assert exit_code == 0, stderr
    assert stderr == ""
    payload = json.loads(stdout[stdout.index("{") :])
    assert payload == {"index": ["col_a"]}
    assert _state(store_path) == RecommendationState.EMITTED

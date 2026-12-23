# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cleanup-list emit records exactly what it prints.

The decision to record and the printed snippet come from one
computation, so an adapter hook sees one record and one column
list: a refusal records nothing and exits non-zero, and a printed
snippet is the snippet whose columns were recorded.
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


class _RecordShapeAdapter:
    """Refusal hook reading the shape facts it recorded in ``adapter_data``."""

    refusal_calls = 0

    def __init__(self, *args, **kwargs):
        raise AssertionError("emit hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def emit_refusal(cls, record, fmt, context=None):
        cls.refusal_calls += 1
        if fmt != "cleanup-list":
            return None
        flat = record.adapter_data.get("flat")
        if flat is None:
            return (
                "Cannot emit cleanup-list snippet: this record does not say "
                "whether the cleanup list may use the flat shape; re-scan "
                "to compute the snippet shape."
            )
        if flat:
            return None
        covers = record.adapter_data.get("covers")
        if covers is not False:
            return (
                "Cannot emit cleanup-list snippet: a table-qualified entry "
                "would shadow the flat entries covering this table."
            )
        return None


class _SnippetShapeAdapter:
    """Snippet hook that rejects the full approved list, not the new columns.

    The hook answers a malformed result when the column list holds
    both columns, so probing it with any list other than the one
    the snippet prints changes the emit decision.
    """

    def __init__(self, *args, **kwargs):
        raise AssertionError("emit hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    snippet_calls = 0

    @classmethod
    def cleanup_snippet_data(cls, record, columns):
        cls.snippet_calls += 1
        if set(columns) == {"col_a", "col_old"}:
            return "not-a-dict"
        return {"index": sorted(columns)}


class _RaisingSnippetAdapter:
    """Snippet hook that raises an ordinary error instead of answering."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("emit hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def cleanup_snippet_data(cls, record, columns):
        raise RuntimeError("snippet hook exploded")


@pytest.fixture
def _registered(monkeypatch):
    _RecordShapeAdapter.refusal_calls = 0
    _SnippetShapeAdapter.snippet_calls = 0
    monkeypatch.setitem(ADAPTER_REGISTRY, "recordshape", _RecordShapeAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "snippetshape", _SnippetShapeAdapter)
    monkeypatch.setitem(ADAPTER_REGISTRY, "raisingsnippet", _RaisingSnippetAdapter)


def _seed_store(
    tmp_path: Path,
    *,
    adapter: str,
    columns: list[str],
    approved: list[str],
    **record_overrides: object,
) -> Path:
    """Seed a store with one run, proposals, and the named approvals."""
    store_path = tmp_path / "store.db"
    record = make_run_record(
        columns,
        table=_TABLE,
        adapter=adapter,
        run_id=_RUN_ID,
        **record_overrides,
    )
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        for column in columns:
            store.propose(adapter, _TABLE, column, schema_fingerprint="fp", run_id=_RUN_ID)
        for column in approved:
            store.decide(adapter, _TABLE, column, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _approve(store_path: Path, adapter: str, column: str) -> None:
    store = SqliteStore(store_path)
    try:
        store.decide(adapter, _TABLE, column, actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _state(store_path: Path, adapter: str, column: str) -> RecommendationState | None:
    store = SqliteStore(store_path)
    try:
        rec = store.get(adapter, _TABLE, column)
    finally:
        store.close()
    return rec.state if rec is not None else None


def _payload(stdout: str) -> dict:
    return json.loads(stdout[stdout.index("{") :])


def _emit_cleanup_list(cli_runner, store_path: Path) -> tuple[int, str, str]:
    result = cli_runner.invoke(
        cli, ["emit", "--format", "cleanup-list", "--store", str(store_path)]
    )
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert "Traceback" not in result.stderr
    return result.exit_code, result.stdout, result.stderr


@pytest.mark.usefixtures("_registered")
def test_cleanup_list_emit_prints_the_snippet_it_records(tmp_path, monkeypatch, cli_runner):
    """A record whose flags allow the flat shape emits and records its snippet."""
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(
        tmp_path,
        adapter="recordshape",
        columns=["col_a"],
        approved=["col_a"],
        adapter_data={"flat": True, "covers": True},
    )
    exit_code, stdout, stderr = _emit_cleanup_list(cli_runner, store_path)
    assert exit_code == 0, stderr
    assert stderr == ""
    assert _payload(stdout) == {"index": ["col_a"]}
    assert _state(store_path, "recordshape", "col_a") == RecommendationState.EMITTED
    assert _RecordShapeAdapter.refusal_calls == 1


@pytest.mark.usefixtures("_registered")
def test_cleanup_list_emit_refusal_records_nothing(tmp_path, monkeypatch, cli_runner):
    """A shape refusal prints to stderr, exits non-zero, and records nothing."""
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(
        tmp_path,
        adapter="recordshape",
        columns=["col_a"],
        approved=["col_a"],
    )
    exit_code, stdout, stderr = _emit_cleanup_list(cli_runner, store_path)
    assert exit_code == 1
    assert stdout == ""
    assert "does not say" in stderr
    assert _state(store_path, "recordshape", "col_a") == RecommendationState.APPROVED


@pytest.mark.usefixtures("_registered")
def test_cleanup_list_emit_snippet_hook_sees_only_the_printed_columns(
    tmp_path, monkeypatch, cli_runner
):
    """The snippet hook is asked once, for the columns the snippet prints.

    ``col_old`` is already emitted, so the second emit prints only
    ``col_a``; asking the hook about both columns would refuse an
    emit whose printed snippet is well-formed.
    """
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(
        tmp_path,
        adapter="snippetshape",
        columns=["col_a", "col_old"],
        approved=["col_old"],
    )
    first_exit, _first_stdout, first_stderr = _emit_cleanup_list(cli_runner, store_path)
    assert first_exit == 0, first_stderr
    assert _state(store_path, "snippetshape", "col_old") == RecommendationState.EMITTED

    _approve(store_path, "snippetshape", "col_a")
    _SnippetShapeAdapter.snippet_calls = 0
    exit_code, stdout, stderr = _emit_cleanup_list(cli_runner, store_path)
    assert exit_code == 0, stderr
    assert stderr == ""
    assert _payload(stdout) == {"index": ["col_a"]}
    assert _state(store_path, "snippetshape", "col_a") == RecommendationState.EMITTED
    assert _SnippetShapeAdapter.snippet_calls == 1


@pytest.mark.usefixtures("_registered")
def test_cleanup_list_emit_raising_snippet_hook_fails_cleanly(tmp_path, monkeypatch, cli_runner):
    """A snippet hook raising an ordinary error exits 1 and records nothing."""
    monkeypatch.chdir(tmp_path)
    store_path = _seed_store(
        tmp_path,
        adapter="raisingsnippet",
        columns=["col_a"],
        approved=["col_a"],
    )
    exit_code, stdout, stderr = _emit_cleanup_list(cli_runner, store_path)
    assert exit_code == 1
    assert stdout == ""
    assert "Failed to emit cleanup-list" in stderr
    assert _state(store_path, "raisingsnippet", "col_a") == RecommendationState.APPROVED

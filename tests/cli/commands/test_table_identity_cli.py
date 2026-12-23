# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Stored spellings an adapter cannot place; grammar repair paths."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.adapters.protocols import AdapterError, SchemaColumn
from dataprune.cli.app import cli


class _Simple:
    adapter_api_version = 1
    declared_capabilities = {"column_kind": False}
    grammar = None
    transient = False

    def __init__(self, table_name=""):
        self.table_name = table_name

    @classmethod
    def quoted_identifier_refusal(cls, table):
        if cls.grammar == "raise":
            raise RuntimeError("grammar boom")
        if cls.grammar == "bad-type":
            return 42
        if cls.grammar == "blank":
            return " "
        return "bad quotes" if "_bad" in table else None

    def canonical_table(self, table):
        if self.transient and table in ("bad", "T"):
            raise AdapterError("warehouse connection dropped")
        return table.lower()

    def get_all_columns(self, table):
        return [SchemaColumn(name="cold")]

    def get_column_usage(self, table, window_days):
        return []


def _plugin_scan(tmp_path, monkeypatch, cli_runner, tables=("t",)):
    monkeypatch.setitem(ADAPTER_REGISTRY, "identityscan", _Simple)
    monkeypatch.chdir(tmp_path)
    cfg, store = tmp_path / "cfg.yml", tmp_path / "s.db"
    cfg.write_text(
        "adapter:\n  type: identityscan\ntables:\n" + "".join(f"  - name: {t}\n" for t in tables)
    )
    result = cli_runner.invoke(
        cli, ["scan", "--no-notify", "--config", str(cfg), "--store", str(store)]
    )
    return result, cfg, store


@pytest.mark.parametrize("grammar", ["raise", "bad-type", "blank"])
def test_broken_grammar_hook_fails_closed(monkeypatch, grammar):
    """A raising or malformed grammar hook fails closed, never a traceback."""
    from dataprune.core.table_identity import grammar_refusal

    monkeypatch.setitem(ADAPTER_REGISTRY, "identityscan", _Simple)
    monkeypatch.setattr(_Simple, "grammar", grammar)
    refused = grammar_refusal("identityscan", "t")
    assert refused is not None
    assert refused.startswith("identifier grammar could not be read")


def test_reopen_retires_malformed_row(tmp_path, monkeypatch, cli_runner):
    """Reopen never runs the grammar check."""
    monkeypatch.setattr(_Simple, "grammar", None)
    monkeypatch.setattr(_Simple, "transient", False)
    result, cfg, store = _plugin_scan(tmp_path, monkeypatch, cli_runner)
    assert_ok(result)
    rejected = cli_runner.invoke(
        cli,
        [
            "reject",
            "--adapter",
            "identityscan",
            "--table",
            "t",
            "--column",
            "cold",
            "--reason",
            "needed",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert_ok(rejected)
    with closing(sqlite3.connect(store)) as conn:
        conn.execute("UPDATE recommendations SET table_name='t_bad'")
        conn.commit()
    result = cli_runner.invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "identityscan",
            "--table",
            "t_bad",
            "--column",
            "cold",
            "--reason",
            "retire",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert_ok(result)
    assert "grammar" not in result.stdout + result.stderr


def test_transient_probe_other_keeps_scan_tables_distinct(tmp_path, monkeypatch, cli_runner):
    """Dedupe keeps a transient failure as written; input fails only it."""
    monkeypatch.setattr(_Simple, "grammar", None)
    monkeypatch.setattr(_Simple, "transient", True)
    result, _cfg, store = _plugin_scan(tmp_path, monkeypatch, cli_runner, tables=("bad", "good"))
    assert_refused(result, message="warehouse connection dropped")
    assert "dropping duplicate" not in result.stdout + result.stderr
    with SqliteStore(store, read_only=True) as db:
        runs = db.list_runs(adapter="identityscan")
        assert [run.record.table for run in runs] == ["good"]
        assert db.get("identityscan", "bad", "cold") is None


def test_transient_probe_other_never_splits_one_table(tmp_path, monkeypatch, cli_runner):
    """Two spellings of one table, one failing transiently: never scanned twice.

    Dedupe cannot tell the failing spelling is the same table, so it
    keeps it as written; the run loop's input-role call then fails
    that spelling cleanly, and the table is scanned once.
    """
    monkeypatch.setattr(_Simple, "grammar", None)
    monkeypatch.setattr(_Simple, "transient", True)
    result, _cfg, store = _plugin_scan(tmp_path, monkeypatch, cli_runner, tables=("T", "t"))
    assert_refused(result, message="warehouse connection dropped")
    assert "dropping duplicate" not in result.stdout + result.stderr
    with SqliteStore(store, read_only=True) as db:
        runs = db.list_runs(adapter="identityscan")
        assert [run.record.table for run in runs] == ["t"]
        assert db.get("identityscan", "T", "cold") is None

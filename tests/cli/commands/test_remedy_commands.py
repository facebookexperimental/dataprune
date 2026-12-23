# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Printed remedies act on the run's config and store."""

from __future__ import annotations

import re
import shlex

from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

from dataprune.cli.app import cli

T = "synthetic_wide_table"


def paste_cmd(cli_runner, text, needle="dataprune"):
    commands = re.findall(r"`([^`]+)`", text)
    command = next(c for c in commands if needle in c)
    args = shlex.split(command)[1:]
    return cli_runner.invoke(cli, [a if a != "<why>" else "pasted" for a in args])


def _duck(tmp_path, monkeypatch, cli_runner, *, config_store=False):
    monkeypatch.chdir(tmp_path)
    cfg, store = tmp_path / "other.yml", tmp_path / "other.db"
    cfg.write_text(
        "adapter:\n  type: duckdb\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
        + (f"store:\n  path: {store}\n" if config_store else "")
    )
    common = ["--config", str(cfg)]
    if not config_store:
        common += ["--store", str(store)]
    assert_ok(cli_runner.invoke(cli, ["scan", "--table", T, "--no-notify", *common]))
    with SqliteStore(store, read_only=True) as db:
        column = db.latest_run("duckdb", T).record.prunable[0]
    return cfg, store, common, column


def hold_add_cmd(cli_runner, common, column, *extra):
    return cli_runner.invoke(
        cli,
        ["hold", "add", "--table", T, "--column", column, "--reason", "needed", *extra, *common],
    )


def test_hold_add_and_refusal_remove_hints(tmp_path, monkeypatch, cli_runner):
    """Follow-up and refusal lifts paste to same store/config."""
    _cfg, store, common, column = _duck(tmp_path, monkeypatch, cli_runner)
    assert_ok(hold_add_cmd(cli_runner, common, column, "--expires-at", "2099-01-01"))
    result = hold_add_cmd(cli_runner, common, column, "--expires-at", "2098-01-01")
    assert_ok(result)
    assert "--config" in result.stdout and "--store" in result.stdout
    assert_ok(paste_cmd(cli_runner, result.stdout, "dataprune hold remove"))
    with SqliteStore(store, read_only=True) as db:
        assert db.get("duckdb", T, column).events[-1].action.value == "lift"
    # Decision refusal
    assert_ok(hold_add_cmd(cli_runner, common, column))
    result = cli_runner.invoke(
        cli, ["approve", "--table", T, "--column", column, "--reason", "x", *common]
    )
    assert_refused(result, message="live keep-alive hold")
    assert_ok(paste_cmd(cli_runner, result.stdout + result.stderr, "dataprune hold remove"))
    with SqliteStore(store, read_only=True) as db:
        assert db.get("duckdb", T, column).events[-1].action.value == "lift"


def test_store_hold_reentry_note_pastes_lift(tmp_path, monkeypatch, cli_runner):
    """A store-hold re-entry note pastes to a hold remove on the run's store."""
    from dataprune.cli.commands.scan import _format_reentry_note
    from dataprune.core.keep_alive.holds import remedy_context
    from dataprune.services.recommendations import ReentryNote

    cfg, store, common, column = _duck(tmp_path, monkeypatch, cli_runner)
    remedy = remedy_context(config=str(cfg), store=str(store), store_source="flag")
    note = ReentryNote(kind="store-hold", column=column, owner="alice")
    line = _format_reentry_note(note, table=T, store_path=str(store), remedy=remedy)
    assert_ok(hold_add_cmd(cli_runner, common, column))
    assert_ok(paste_cmd(cli_runner, line, "dataprune hold remove"))


def test_defaults_config_store_and_env(tmp_path, monkeypatch, cli_runner):
    """Defaults minimal; config store only config; env store printed."""
    from dataprune.core.keep_alive.holds import RemedyContext, lift_hint

    assert lift_hint("t", "c", RemedyContext()) == (
        "`dataprune hold remove --table t --column c --reason '<why>'`"
    )
    assert lift_hint("t", "c", RemedyContext(store="<store>")) == (
        "`dataprune hold remove --table t --column c --store '<store>' --reason '<why>'`"
    )
    _cfg, _store, common, column = _duck(tmp_path, monkeypatch, cli_runner, config_store=True)
    assert_ok(hold_add_cmd(cli_runner, common, column, "--expires-at", "2099-01-01"))
    result = hold_add_cmd(cli_runner, common, column, "--expires-at", "2098-01-01")
    assert_ok(result)
    command = next(
        c for c in re.findall(r"`([^`]+)`", result.stdout) if "dataprune hold remove" in c
    )
    assert "--config" in command and "--store" not in command
    assert_ok(paste_cmd(cli_runner, result.stdout, "dataprune hold remove"))


def test_env_store(tmp_path, monkeypatch, cli_runner):
    """Env store is printed as given."""
    _cfg, store, common, column = _duck(tmp_path, monkeypatch, cli_runner)
    common = [x for x in common if x not in ("--store", str(store))]
    (tmp_path / "rel.db").write_bytes(store.read_bytes())
    monkeypatch.setenv("DATAPRUNE_STORE", "rel.db")
    assert_ok(hold_add_cmd(cli_runner, common, column, "--expires-at", "2099-01-01"))
    result = hold_add_cmd(cli_runner, common, column, "--expires-at", "2098-01-01")
    assert_ok(result)
    assert "--store rel.db" in result.stdout
    monkeypatch.delenv("DATAPRUNE_STORE")
    assert_ok(paste_cmd(cli_runner, result.stdout, "dataprune hold remove"))


def _databricks(tmp_path, monkeypatch, cli_runner, defaults=True):
    from databricks_canned import fixture_rows, inventory_handler, make_adapter

    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.adapters.databricks.statements import RECENCY_SQL

    monkeypatch.chdir(tmp_path)
    if defaults:
        monkeypatch.setenv("DATABRICKS_CATALOG", "cat")
        monkeypatch.setenv("DATABRICKS_SCHEMA", "sch")
    else:
        monkeypatch.delenv("DATABRICKS_CATALOG", raising=False)
        monkeypatch.delenv("DATABRICKS_SCHEMA", raising=False)
    adapter, _ = make_adapter(
        inventory_handler(
            on_sql=lambda sql, _p: fixture_rows("recency-demo.json") if sql == RECENCY_SQL else None
        )
    )
    monkeypatch.setattr(DatabricksAdapter, "from_options", lambda options, table_name="": adapter)
    cfg, store = tmp_path / "cfg.yml", tmp_path / "s.db"
    cfg.write_text("adapter:\n  type: databricks\nrecency_guard:\n  min_age_days: 3\n")
    scan_common = ["--config", str(cfg), "--store", str(store)]
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "databricks",
                "--table",
                "cat.sch.orders",
                "--no-notify",
                "--max-prune-fraction",
                "1.0",
                *scan_common,
            ],
        )
    )
    return cfg, store, scan_common


def _expire_rejection(store):
    """Time-travel: the column's rejection lapsed after it was recorded."""
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(store)) as conn:
        conn.execute("UPDATE decision_events SET expires_at='2020-01-01' WHERE action='reject'")
        conn.commit()


def test_scan_reentry_note_pastes_to_the_run_sources(tmp_path, monkeypatch, cli_runner):
    """A real scan's re-entry note carries the scan's config and store."""
    cfg, store, common, column = _duck(tmp_path, monkeypatch, cli_runner)
    # A rejection recorded over a live hold: when it lapses, the hold remains.
    assert_ok(hold_add_cmd(cli_runner, common, column, "--expires-at", "2099-06-01"))
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "reject",
                "--table",
                T,
                "--column",
                column,
                "--reason",
                "x",
                "--expires-at",
                "2099-01-01",
                "--config",
                str(cfg),
                "--store",
                str(store),
            ],
        )
    )
    _expire_rejection(store)
    scanned = cli_runner.invoke(cli, ["scan", "--table", T, "--no-notify", *common])
    assert_ok(scanned)
    output = scanned.stdout + scanned.stderr
    assert f"Rejection expired for {column} but" in output
    pasted = paste_cmd(cli_runner, output, "dataprune hold remove")
    assert_ok(pasted)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("duckdb", T, column).events[-1].action.value == "lift"


def test_storeless_scan_reentry_note_keeps_the_store_placeholder():
    """A storeless scan's lift hint still prints the '<store>' placeholder, byte for byte."""
    from dataprune.cli.commands.scan import _format_reentry_note
    from dataprune.core.keep_alive.holds import remedy_context
    from dataprune.services.recommendations import ReentryNote

    remedy = remedy_context(store="<store>", store_source="flag")
    note = ReentryNote(kind="store-hold", column="c", owner="alice")
    line = _format_reentry_note(note, table="t", store_path=None, remedy=remedy)
    assert line.endswith(
        "To lift it: `dataprune hold remove --table t --column c --store '<store>' --reason '<why>'`"
    )


def test_default_store_prints_no_store_flag(tmp_path, monkeypatch, cli_runner):
    """A store resolved by default prints no --store; the pasted lift finds the same store."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text(
        "adapter:\n  type: duckdb\ncircuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    assert_ok(
        cli_runner.invoke(cli, ["scan", "--table", T, "--no-notify", "--store", "dataprune.db"])
    )
    with SqliteStore(tmp_path / "dataprune.db", read_only=True) as db:
        column = db.latest_run("duckdb", T).record.prunable[0]
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                T,
                "--column",
                column,
                "--reason",
                "n",
                "--expires-at",
                "2099-01-01",
            ],
        )
    )
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            T,
            "--column",
            column,
            "--reason",
            "n",
            "--expires-at",
            "2098-01-01",
        ],
    )
    assert_ok(kept)
    command = next(c for c in re.findall(r"`([^`]+)`", kept.stdout) if "dataprune hold remove" in c)
    assert "--store" not in command and "--config" not in command
    assert_ok(paste_cmd(cli_runner, kept.stdout, "dataprune hold remove"))
    with SqliteStore(tmp_path / "dataprune.db", read_only=True) as db:
        assert db.get("duckdb", T, column).events[-1].action.value == "lift"


def test_notifier_remedy_args_match_printed_remedies():
    """The notifier's hold-add carries the run's store/config like other remedies."""
    from dataprune.core.keep_alive.holds import remedy_args, remedy_context

    assert remedy_args(remedy_context(config=None, store="s.db", store_source="flag")) == (
        "--store",
        "s.db",
    )
    assert remedy_args(
        remedy_context(config="c.yml", store="s.db", store_source="environment")
    ) == ("--store", "s.db", "--config", "c.yml")
    assert remedy_args(remedy_context(config="c.yml", store="s.db", store_source="config")) == (
        "--config",
        "c.yml",
    )
    assert remedy_args(remedy_context(config=None, store="<store>", store_source="flag")) == (
        "--store",
        "<store>",
    )
    assert remedy_args(None) == ()

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Short flags parse as their long forms, on every command that takes them."""

from __future__ import annotations

import pytest
from helpers import _future_expiry, make_run_record, seed_run

from dataprune.cli.app import cli


def _all_commands(group):
    """Every command, descending into groups (e.g. hold)."""
    for name, cmd in group.commands.items():
        yield name, cmd
        if hasattr(cmd, "commands"):
            yield from _all_commands(cmd)


def _seed_order(tmp_path):
    store = tmp_path / "rec.db"
    seed_run(store, make_run_record(prunable=["col_a"], table="orders"))
    return store


def _approve(cli_runner, store) -> None:
    out = cli_runner.invoke(
        cli,
        ["approve", "--table", "orders", "--column", "col_a", "-r", "ok", "--store", str(store)],
    )
    assert out.exit_code == 0, out.stdout + out.stderr


def test_config_option_has_no_short_form() -> None:
    """-c is --column everywhere; --config has no short form on any command."""
    for name, cmd in _all_commands(cli):
        for p in cmd.params:
            if "--config" in getattr(p, "opts", []):
                assert "-c" not in p.opts, f"{name} --config still has -c"


def test_positional_evidence_table_is_refused(tmp_path, monkeypatch, cli_runner) -> None:
    """Evidence takes --table/-t; a positional table fails (exit 2)."""
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["evidence", "synthetic_wide_table"])
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "Missing option '--table'" in out.stdout + out.stderr


@pytest.mark.parametrize(
    "args_fn",
    [
        lambda store: [
            "approve",
            "--table",
            "orders",
            "--column",
            "col_a",
            "-r",
            "ok",
            "--store",
            str(store),
        ],
        lambda store: [
            "reject",
            "--table",
            "orders",
            "--column",
            "col_a",
            "-r",
            "no",
            "--store",
            str(store),
        ],
        lambda store: [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "col_a",
            "-r",
            "keep",
            "--store",
            str(store),
        ],
    ],
    ids=["approve", "reject", "hold-add"],
)
def test_short_flag_r_means_reason(tmp_path, monkeypatch, cli_runner, args_fn) -> None:
    """-r parses as --reason on the decision commands."""
    monkeypatch.chdir(tmp_path)
    store = _seed_order(tmp_path)
    out = cli_runner.invoke(cli, args_fn(store))
    assert out.exit_code == 0, out.stdout + out.stderr


def test_short_flag_r_on_reopen_and_hold_remove(tmp_path, monkeypatch, cli_runner) -> None:
    """-r parses as --reason on reopen and hold remove."""
    from dataprune.core.recommendations import DecisionAction

    monkeypatch.chdir(tmp_path)
    store = _seed_order(tmp_path)
    _approve(cli_runner, store)
    reopened = cli_runner.invoke(
        cli,
        ["reopen", "--table", "orders", "--column", "col_a", "-r", "undo", "--store", str(store)],
    )
    assert reopened.exit_code == 0, reopened.stdout + reopened.stderr
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "col_a",
            "-r",
            "keep",
            "--store",
            str(store),
        ],
    )
    assert kept.exit_code == 0, kept.stdout + kept.stderr
    removed = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "orders",
            "--column",
            "col_a",
            "-r",
            "done",
            "--store",
            str(store),
        ],
    )
    assert removed.exit_code == 0, removed.stdout + removed.stderr
    from store_harness import SqliteStore

    reader = SqliteStore(str(store), read_only=True)
    try:
        current = reader.get("duckdb", "orders", "col_a")
        assert current is not None
        assert DecisionAction.LIFT in [e.action for e in current.events]
    finally:
        reader.close()


def test_short_flag_r_on_emit(tmp_path, monkeypatch, cli_runner) -> None:
    """-r parses as --reason on emit (with --acknowledge-unevaluated)."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "rec.db"
    seed_run(
        store,
        make_run_record(prunable=["col_a"], table="orders", not_evaluated=["lineage"]),
    )
    _approve(cli_runner, store)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--acknowledge-unevaluated",
            "lineage",
            "-r",
            "why",
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert 'DROP COLUMN "col_a"' in out.stdout


@pytest.mark.parametrize(
    "args_fn",
    [
        lambda store: [
            "hold",
            "add",
            "--table",
            "orders",
            "--column",
            "col_a",
            "-r",
            "keep",
            "-e",
            _future_expiry(),
            "--store",
            str(store),
        ],
        lambda store: [
            "reject",
            "--table",
            "orders",
            "--column",
            "col_a",
            "-r",
            "no",
            "-e",
            _future_expiry(),
            "--store",
            str(store),
        ],
    ],
    ids=["hold-add", "reject"],
)
def test_short_flag_e_means_expires_at(tmp_path, monkeypatch, cli_runner, args_fn) -> None:
    """-e parses as --expires-at on the commands that take an expiry."""
    monkeypatch.chdir(tmp_path)
    store = _seed_order(tmp_path)
    out = cli_runner.invoke(cli, args_fn(store))
    assert out.exit_code == 0, out.stdout + out.stderr


@pytest.mark.parametrize(
    "args_fn",
    [
        lambda store: ["emit", "--format", "ddl", "-t", "orders", "--store", str(store)],
        lambda store: ["checklist", "-t", "orders", "--store", str(store)],
    ],
    ids=["emit", "checklist"],
)
def test_short_flag_t_means_table(tmp_path, monkeypatch, cli_runner, args_fn) -> None:
    """-t parses as --table on emit and checklist."""
    monkeypatch.chdir(tmp_path)
    store = _seed_order(tmp_path)
    _approve(cli_runner, store)
    out = cli_runner.invoke(cli, args_fn(store))
    assert out.exit_code == 0, out.stdout + out.stderr


def test_short_flag_t_on_evidence(tmp_path, monkeypatch, cli_runner) -> None:
    """-t parses as --table on evidence (fresh scan, no store)."""
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "-t",
            "synthetic_wide_table",
            "--adapter",
            "duckdb",
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr


def test_short_flag_c_is_column_on_evidence(tmp_path, monkeypatch, cli_runner) -> None:
    """-c parses as --column on evidence."""
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "-t",
            "synthetic_wide_table",
            "-c",
            "account_id",
            "--adapter",
            "duckdb",
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr


def test_evidence_c_never_means_config(tmp_path, monkeypatch, cli_runner) -> None:
    """-c on evidence is a column, never a config path."""
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(
        cli,
        [
            "evidence",
            "-t",
            "synthetic_wide_table",
            "-c",
            "cfg.yml",
            "--adapter",
            "duckdb",
            "--max-prune-fraction",
            "0.5",
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "No evidence card for column 'cfg.yml'" in out.stdout + out.stderr

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline options accepted and remedies carry them."""

import re
import shlex

from outcomes import assert_ok, assert_refused, assert_usage_error
from test_stale_spelling_without_manifest import COLUMN, NEW, _manifest

from dataprune.cli.app import cli
from dataprune.cli.config import offline_adapter_options
from dataprune.core.keep_alive.holds import remedy_adapter_options


def test_accepted_refused_secret(cli_runner, tmp_path):
    """Offline specs, secrets and unknowns."""
    assert offline_adapter_options("x", ("manifest=m", "project_dir=p"), adapter_name="dbt")
    assert offline_adapter_options("x", ("catalog=c",), adapter_name="databricks")
    for args in [
        ["hold", "rekey", "--adapter", "databricks", "--adapter-option", "token=sekret"],
        ["hold", "rekey", "--adapter", "dbt", "--adapter-option", "unknown=x"],
        ["hold", "rekey", "--adapter-option", "manifest=m"],
    ]:
        result = cli_runner.invoke(cli, args)
        assert_usage_error(result)
        assert "sekret" not in result.stdout + result.stderr
    options = remedy_adapter_options(
        "databricks", {"catalog": "c", "schema": "s"}, {"DATABRICKS_TOKEN": "sekret"}
    )
    assert "catalog=c" in options and all("sekret" not in x and "token" not in x for x in options)
    assert remedy_adapter_options("dbt", {}, {}) == ()


def _setup(tmp_path, monkeypatch, manifest_in_config=False):
    monkeypatch.chdir(tmp_path)
    _manifest(tmp_path / "target" / "manifest.json")
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        "adapter:\n  type: dbt\n"
        + ("  manifest: target/manifest.json\n" if manifest_in_config else "")
    )
    return cfg


def test_hold_add_remove_and_exact_usage(cli_runner, tmp_path, monkeypatch):
    """Hold add/remove; exact usage messages."""
    from store_harness import SqliteStore

    cfg = _setup(tmp_path, monkeypatch)
    store = tmp_path / "s.db"
    common = [
        "--config",
        str(cfg),
        "--store",
        str(store),
        "--adapter-option",
        "manifest=target/manifest.json",
    ]
    assert_ok(
        cli_runner.invoke(cli, ["scan", "--adapter", "dbt", "--table", NEW, "--no-notify", *common])
    )
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--adapter",
                "dbt",
                "--table",
                "fct_orders",
                "--column",
                COLUMN,
                "--reason",
                "x",
                *common,
            ],
        )
    )
    _s = SqliteStore(store)
    rows = _s.list()
    _s.close()
    assert {r.table for r in rows} == {NEW}
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "hold",
                "remove",
                "--adapter",
                "dbt",
                "--table",
                "fct_orders",
                "--column",
                COLUMN,
                "--reason",
                "x",
                *common,
            ],
        )
    )
    _s = SqliteStore(store)
    rows = _s.list()
    _s.close()
    assert any(e.action.value == "lift" for r in rows for e in r.events)
    result = cli_runner.invoke(
        cli, ["hold", "rekey", "--adapter", "dbt", "--adapter-option", "unknown=x"]
    )
    assert_usage_error(
        result, message="plus dbt's offline options apply to hold rekey (got: unknown)"
    )
    result = cli_runner.invoke(cli, ["hold", "rekey", "--adapter-option", "manifest=m"])
    assert_usage_error(
        result,
        message="rekey needs --adapter or adapter.type in config",
    )


def test_two_names_one_option(cli_runner, tmp_path, monkeypatch):
    """Catalog/database together refuse."""
    from test_remedy_commands import _databricks

    _cfg, _store, _common = _databricks(tmp_path, monkeypatch, cli_runner)
    # The option conflict is validated before any store read.
    common = ["--config", str(_cfg), "--store", str(_store)]
    before = _store.read_bytes()
    for command in (["hold", "add"], ["approve"]):
        for options in (
            ["--adapter-option", "catalog=cat", "--adapter-option", "database=other"],
            ["--adapter-option", "database=other", "--adapter-option", "catalog=cat"],
        ):
            result = cli_runner.invoke(
                cli,
                [
                    *command,
                    "--adapter",
                    "databricks",
                    "--table",
                    "cat.sch.orders",
                    "--column",
                    "user_id",
                    "--reason",
                    "x",
                    *common,
                    *options,
                ],
            )
            assert_usage_error(
                result,
                message="--adapter-option catalog= and database= name the same option; pass one",
            )
    assert _store.read_bytes() == before
    assert remedy_adapter_options("databricks", {"database": "cat"}, {}) == ("database=cat",)
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--adapter",
                "databricks",
                "--table",
                "cat.sch.orders",
                "--column",
                "user_id",
                "--reason",
                "x",
                *common,
                "--adapter-option",
                "database=cat",
            ],
        )
    )


def test_databricks_secret_cli(cli_runner, tmp_path, monkeypatch):
    """Catalog/schema print, token never."""
    from test_remedy_commands import _databricks

    monkeypatch.setenv("DATABRICKS_TOKEN", "sekret")
    _cfg, _store, _common = _databricks(tmp_path, monkeypatch, cli_runner)
    common = ["--config", str(_cfg), "--store", str(_store)]
    from store_harness import SqliteStore

    with SqliteStore(_store) as db:
        db.propose("databricks", "CAT.SCH.ORDERS", "user_id", schema_fingerprint="fp", run_id="r1")
        db.decide(
            "databricks",
            "CAT.SCH.ORDERS",
            "user_id",
            actor="u",
            action="reject",
            reason="x",
            expires_at="2099-01-01",
        )
    options = ["--adapter-option", "catalog=cat", "--adapter-option", "schema=sch"]
    refused_args = [
        ["scan", "--adapter", "databricks", "--table", "cat.sch.orders", "--no-notify"],
        [
            "hold",
            "add",
            "--adapter",
            "databricks",
            "--table",
            "cat.sch.orders",
            "--column",
            "user_id",
            "--reason",
            "x",
        ],
        [
            "approve",
            "--adapter",
            "databricks",
            "--table",
            "cat.sch.orders",
            "--column",
            "user_id",
            "--reason",
            "x",
        ],
        ["evidence", "--adapter", "databricks", "--table", "cat.sch.orders"],
    ]
    for args in refused_args:
        result = cli_runner.invoke(cli, [*args, *common, *options])
        assert_refused(result, code=1, message="old spellings")
        text = result.stdout + result.stderr
        commands = re.findall(r"`(dataprune hold rekey[^`]*)`", text)
        assert commands and all("catalog=cat" in c and "schema=sch" in c for c in commands)
        assert "sekret" not in text and "token" not in text
    dry = next(c for c in commands if "--dry-run" in c)
    assert_ok(cli_runner.invoke(cli, shlex.split(dry)[1:]))
    fix = next(c for c in commands if "--dry-run" not in c)
    assert_ok(cli_runner.invoke(cli, shlex.split(fix)[1:]))
    for args in [
        ["scan", "--adapter", "databricks", "--table", "cat.sch.orders", "--no-notify"],
        [
            "hold",
            "add",
            "--adapter",
            "databricks",
            "--table",
            "cat.sch.orders",
            "--column",
            "user_id",
            "--reason",
            "x",
        ],
        [
            "hold",
            "remove",
            "--adapter",
            "databricks",
            "--table",
            "cat.sch.orders",
            "--column",
            "user_id",
            "--reason",
            "x",
        ],
        [
            "approve",
            "--adapter",
            "databricks",
            "--table",
            "cat.sch.orders",
            "--column",
            "user_id",
            "--reason",
            "x",
        ],
        ["evidence", "--adapter", "databricks", "--table", "cat.sch.orders"],
    ]:
        assert_ok(cli_runner.invoke(cli, [*args, *common, *options]))

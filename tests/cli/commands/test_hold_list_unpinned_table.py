# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold list --table` with no adapter refuses a case or qualified variant.

With nothing pinning an adapter, the listing cannot canonicalize the
spelling, but a case or qualification variant of a stored table still
refuses, naming the stored spelling, instead of listing nothing.
"""

from __future__ import annotations

from pathlib import Path

from helpers import deny_notify
from outcomes import assert_ok, assert_refused

from dataprune.cli.app import cli

TABLE = "synthetic_wide_table"


def _setup(tmp_path: Path, monkeypatch, cli_runner) -> Path:
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "duckdb",
                "--no-notify",
                "--max-prune-fraction",
                "1.0",
                "--store",
                str(store),
            ],
        )
    )
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                TABLE,
                "--column",
                "user_id",
                "--reason",
                "kept",
                "--actor",
                "tester",
                "--store",
                str(store),
            ],
        )
    )
    return store


def test_case_variant_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A case variant of the stored table refuses, naming the stored spelling."""
    store = _setup(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(
        cli, ["hold", "list", "--table", "SYNTHETIC_WIDE_TABLE", "--store", str(store)]
    )
    assert_refused(
        result,
        message="'SYNTHETIC_WIDE_TABLE' is not a stored table key: "
        "list it as 'synthetic_wide_table', "
        "or pass --adapter to read the spelling through its adapter",
    )


def test_qualified_variant_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A qualified spelling of the stored table refuses, naming the stored spelling."""
    store = _setup(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(
        cli, ["hold", "list", "--table", "main.synthetic_wide_table", "--store", str(store)]
    )
    assert_refused(
        result,
        message="'main.synthetic_wide_table' is not a stored table key: "
        "list it as 'synthetic_wide_table', "
        "or pass --adapter to read the spelling through its adapter",
    )


def test_json_variant_refuses_with_clean_stdout(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A variant refuses under --format json too, with nothing on stdout."""
    store = _setup(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "list",
            "--table",
            "SYNTHETIC_WIDE_TABLE",
            "--format",
            "json",
            "--store",
            str(store),
        ],
    )
    assert_refused(
        result,
        message="'SYNTHETIC_WIDE_TABLE' is not a stored table key: "
        "list it as 'synthetic_wide_table', "
        "or pass --adapter to read the spelling through its adapter",
    )
    assert result.stdout == ""


def test_exact_spelling_lists(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The stored spelling itself lists the hold."""
    store = _setup(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(cli, ["hold", "list", "--table", TABLE, "--store", str(store)])
    assert_ok(result)
    assert f"{TABLE}.user_id" in result.stdout


def test_unrelated_table_lists_nothing(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A table unrelated to every stored table lists nothing."""
    store = _setup(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(
        cli, ["hold", "list", "--table", "other_table", "--store", str(store)]
    )
    assert_ok(result)
    assert "No live holds." in result.stdout

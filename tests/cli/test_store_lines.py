# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

"""Store: lines print home-relative paths: a home path carries the user name."""

from __future__ import annotations

import pytest
from helpers import make_run_record

from dataprune.cli.app import cli
from dataprune.cli.store import announce_store
from dataprune.core.text import display_path, expand_path


def test_display_path_shortens_home(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert display_path(str(tmp_path / "dataprune.db")) == "~/dataprune.db"
    assert display_path(str(tmp_path)) == "~"
    assert display_path("/tmp/elsewhere.db") == "/tmp/elsewhere.db"
    assert display_path("relative.db") == "relative.db"


def test_display_path_sibling_prefix_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A sibling sharing the home prefix is not under the home
    # directory: the sibling path must not shorten. The paths are
    # built from tmp_path so no real home path appears in the file.
    home = tmp_path / "u"
    monkeypatch.setenv("HOME", str(home))
    assert display_path(str(tmp_path / "u2" / "x")) == str(tmp_path / "u2" / "x")
    assert display_path(str(home / "x")) == "~/x"


def test_expand_path_only_leading_tilde_slash(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert expand_path("~/dataprune.db") == str(tmp_path / "dataprune.db")
    assert expand_path("~") == str(tmp_path)
    assert expand_path("~other/x") == "~other/x"
    assert expand_path(str(tmp_path / "u2" / "x")) == str(tmp_path / "u2" / "x")
    assert expand_path("relative.db") == "relative.db"


def test_announce_store_home_relative(monkeypatch: pytest.MonkeyPatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    announce_store(str(tmp_path / "dataprune.db"), "flag")
    assert "Store: ~/dataprune.db (flag)" in capsys.readouterr().out


def test_history_store_line_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli, ["history", "--table", "x", "--store", str(tmp_path / "dataprune.db")]
    )
    assert "Store: ~/dataprune.db" in result.stdout


def test_runs_export_store_line_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(cli, ["runs", "export", "--store", str(tmp_path / "dataprune.db")])
    assert "Store: ~/dataprune.db" in result.stderr


def test_store_not_found_line_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli, ["history", "--table", "x", "--store", str(tmp_path / "missing.db")]
    )
    assert "Store not found: ~/missing.db" in result.stderr


def test_emit_store_line_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    # The store comes from the config, so the source line prints on stderr.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataprune.yml").write_text("store:\n  path: ~/emit.db\n", encoding="utf-8")
    result = cli_runner.invoke(cli, ["emit", "--format", "ddl"])
    assert "Store: ~/emit.db (config: dataprune.yml)" in result.stderr


def test_scan_proposed_line_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1",
            "--store",
            "~/flag.db",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "to ~/flag.db" in result.stdout
    assert not (tmp_path / "~").exists()


def test_approve_store_line_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "check.db"
    from helpers import seed_run

    seed_run(store, make_run_record(["a"], table="t", run_id="run1"))
    (tmp_path / "dataprune.yml").write_text("store:\n  path: ~/check.db\n", encoding="utf-8")
    result = cli_runner.invoke(cli, ["approve", "--table", "t", "--column", "a", "--reason", "x"])
    assert result.exit_code == 0, result.output
    assert "store=~/check.db" in result.stdout


def test_checklist_store_line_home_relative(
    tmp_path, monkeypatch: pytest.MonkeyPatch, cli_runner
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "check.db"
    from helpers import seed_run

    seed_run(store, make_run_record(["a"], table="t", run_id="run1"))
    (tmp_path / "dataprune.yml").write_text("store:\n  path: ~/check.db\n", encoding="utf-8")
    result = cli_runner.invoke(cli, ["checklist"])
    assert "Store: ~/check.db (config: dataprune.yml)" in result.stderr

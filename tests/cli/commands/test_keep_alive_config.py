# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the store config block and unknown top-level keys.

An unknown block refuses at load whatever its value, before any
work runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from outcomes import assert_usage_error
from pydantic import ValidationError

from dataprune.cli.app import cli
from dataprune.core.config import DataPruneConfig, StoreConfig


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def _config(tmp_path: Path, body: str, name: str = "cfg.yml") -> Path:
    return _write(tmp_path / name, f"adapter: {{type: duckdb}}\ntable: orders\n{body}")


# --- Model defaults and validation -------------------------------------------


def test_defaults() -> None:
    cfg = DataPruneConfig()
    assert cfg.store.type == "sqlite"
    assert cfg.store.path is None


def test_store_path_alone() -> None:
    cfg = DataPruneConfig.model_validate({"store": {"path": "s.db"}})
    assert cfg.store.type == "sqlite"
    assert cfg.store.path == "s.db"


def test_store_type_sqlite_explicit() -> None:
    cfg = DataPruneConfig.model_validate({"store": {"type": "sqlite", "path": "s.db"}})
    assert cfg.store.type == "sqlite"
    assert cfg.store.path == "s.db"


def test_store_type_postgres_rejected() -> None:
    with pytest.raises(ValidationError, match="Unknown store\\.type"):
        DataPruneConfig.model_validate({"store": {"type": "postgres"}})
    with pytest.raises(ValidationError, match="Unknown store\\.type"):
        StoreConfig.model_validate({"type": "postgres"})


def test_tilde_user_paths_refused() -> None:
    """A path naming another user's home is refused, never passed through."""
    with pytest.raises(ValidationError, match="another user's home"):
        DataPruneConfig.model_validate({"store": {"path": "~other/db.db"}})


# --- unknown block through the commands --------------------------------------


@pytest.mark.parametrize(
    "block",
    [
        "bogus_section:\n  type: nope\n",
        "bogus_section:\n  type: file\n  bogus: 1\n",
        "bogus_section:\n  path: ''\n",
    ],
    ids=["unknown-type", "bad-key", "empty-path"],
)
@pytest.mark.parametrize(
    "command",
    [
        ["approve", "--table", "orders", "--column", "col_a", "--reason", "ok"],
        ["emit", "--format", "ddl"],
        ["checklist"],
        ["evidence", "--table", "orders"],
        ["scan", "--no-notify"],
    ],
    ids=["approve", "emit", "checklist", "evidence", "scan"],
)
def test_unknown_block_refuses_up_front(
    tmp_path: Path, monkeypatch, cli_runner, block: str, command: list[str]
) -> None:
    """An unknown block refuses at load, before any work."""
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, block)
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(prunable=["col_a"], table="orders"))
    args = [*command, "--config", str(cfg), "--store", str(store)]
    out = cli_runner.invoke(cli, args)
    assert_usage_error(out, message="could not be parsed")


def test_emit_with_malformed_config_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(prunable=["col_a"], table="orders"))
    (tmp_path / "dataprune.yml").write_text("store: [unclosed\n", encoding="utf-8")
    out = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", str(store)],
    )
    assert out.exit_code == 2, out.stdout + out.stderr
    assert "could not be parsed" in out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr


# --- store block through the commands ----------------------------------------


def test_store_path_from_config(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "store:\n  path: s.db\n")
    out = cli_runner.invoke(cli, ["runs", "list", "--config", str(cfg)])
    assert out.exit_code == 2
    assert "Store not found: s.db" in out.stdout + out.stderr


def test_store_type_sqlite_explicit_cli(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "store:\n  type: sqlite\n  path: s.db\n")
    out = cli_runner.invoke(cli, ["runs", "list", "--config", str(cfg)])
    assert out.exit_code == 2
    assert "Store not found: s.db" in out.stdout + out.stderr


def test_store_type_postgres_is_config_error(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "store:\n  type: postgres\n")
    out = cli_runner.invoke(cli, ["scan", "--config", str(cfg), "--no-notify"])
    assert out.exit_code == 2
    assert "Unknown store.type" in out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr


def test_store_flag_overrides_config_path(tmp_path: Path, monkeypatch, cli_runner) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "store:\n  path: a.db\n")
    out = cli_runner.invoke(cli, ["runs", "list", "--config", str(cfg), "--store", "b.db"])
    assert out.exit_code == 2
    assert "Store not found: b.db" in out.stdout + out.stderr


# --- Configured path counts as explicit ----------------------------------


def test_missing_default_file_means_no_tags(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Only the built-in default path means 'missing = no tags'."""
    monkeypatch.chdir(tmp_path)
    cfg = _config(tmp_path, "")
    store = tmp_path / "store.db"
    seed_run(store, make_run_record(prunable=["col_a"], table="orders"))
    out = cli_runner.invoke(
        cli,
        [
            "approve",
            "--config",
            str(cfg),
            "--table",
            "orders",
            "--column",
            "col_a",
            "--reason",
            "ok",
            "--store",
            str(store),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr


# --- Missing configured file errors on every read path ------------------------
# (list/remove legs deleted with those commands; the surviving net legs live
# in test_tag_source_net.py and test_tag_source_refusal.py.)

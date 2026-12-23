# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decision holds live in the store: readers see them from the store.

A keep decision lives only in the store, so every reader
(scan, approve, emit, checklist) takes the hold from the
store. These tests prove the checklist reader and the
old-spelling decision check.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from dataprune.cli.app import cli

TABLE = "model.test.orders"


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    TABLE: {
                        "unique_id": TABLE,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "test",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"c": {"name": "c"}, "d": {"name": "d"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as c, 2 as d",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "config.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    return cfg, tmp_path / "store.db"


def _invoke(cli_runner, *args: str):
    result = cli_runner.invoke(cli, list(args))
    assert result.exit_code == 0, result.output
    return result


def _scan(cli_runner, cfg: Path, store: Path) -> None:
    _invoke(
        cli_runner,
        "scan",
        "--adapter",
        "dbt",
        "--table",
        TABLE,
        "--config",
        str(cfg),
        "--store",
        str(store),
        "--no-notify",
    )


def _decide(cli_runner, cfg: Path, store: Path, action: str, column: str) -> None:
    argv = {"hold-add": ["hold", "add"], "hold-remove": ["hold", "remove"]}.get(action, [action])
    _invoke(
        cli_runner,
        *argv,
        "--config",
        str(cfg),
        "--store",
        str(store),
        "--table",
        TABLE,
        "--column",
        column,
        "--reason",
        "hold" if action == "hold-add" else "go",
    )


def test_checklist_withholds_column_held_only_by_store_decision(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Checklist withholds a store-held column."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _scan(cli_runner, cfg, store)
    _decide(cli_runner, cfg, store, "hold-add", "c")
    # No tag protects c: the decision in the store is the hold.
    listed = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--table",
            TABLE,
        ],
    )
    assert listed.exit_code == 0, listed.output
    assert "> Withheld c:" in listed.stdout
    assert "d" in listed.stdout


def test_old_spelling_hold_decision_refuses_emit_and_checklist(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A hold decision under an old spelling refuses emit and checklist, no tag needed."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    _scan(cli_runner, cfg, store)
    _decide(cli_runner, cfg, store, "approve", "c")
    _decide(cli_runner, cfg, store, "approve", "d")
    _decide(cli_runner, cfg, store, "hold-add", "c")
    # The hold decision now sits under the old alias spelling,
    # as an older build could have recorded it.
    conn = sqlite3.connect(store)
    try:
        conn.execute(
            "UPDATE recommendations SET table_name = 'orders' "
            "WHERE table_name = ? AND column_name = 'c'",
            (TABLE,),
        )
        conn.commit()
    finally:
        conn.close()
    emitted = cli_runner.invoke(
        cli,
        [
            "emit",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--table",
            TABLE,
            "--format",
            "ddl",
        ],
    )
    assert emitted.exit_code == 1, emitted.output
    assert "DROP" not in emitted.stdout
    listed = cli_runner.invoke(
        cli,
        [
            "checklist",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--table",
            TABLE,
        ],
    )
    assert listed.exit_code == 1, listed.output
    assert "DROP" not in listed.stdout

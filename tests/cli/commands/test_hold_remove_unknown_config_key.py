# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold remove refuses an unknown configured key before recording anything.

A config with an unknown key refuses with exit 2: the refusal
lands before the decision is recorded, so the history is
unchanged and no directory is created.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from dataprune.cli.app import cli

TABLE = "model.test.orders"


def _dbt_setup(tmp_path: Path) -> tuple[Path, Path]:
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
                        "columns": {"c": {"name": "c"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as c",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "config.yml"
    text = f"adapter:\n  type: dbt\n  manifest: {manifest}\n"
    cfg.write_text(text, encoding="utf-8")
    return cfg, tmp_path / "store.db"


def _scan_and_keep(cli_runner, cfg: Path, store: Path) -> None:
    scanned = cli_runner.invoke(
        cli,
        [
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
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--table",
            TABLE,
            "--column",
            "c",
            "--reason",
            "hold",
        ],
    )
    assert kept.exit_code == 0, kept.output


def _events(store: Path) -> list[str]:
    conn = sqlite3.connect(store)
    try:
        return [row[0] for row in conn.execute("SELECT action FROM decision_events ORDER BY seq")]
    finally:
        conn.close()


def _remove(cli_runner, cfg: Path, store: Path, *extra: str):
    return cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--table",
            TABLE,
            "--column",
            "c",
            "--reason",
            "done",
            *extra,
        ],
    )


def test_remove_with_unknown_configured_key_refuses_before_recording(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An unknown configured key: exit 2, history unchanged."""
    monkeypatch.chdir(tmp_path)
    configured = tmp_path / "configured" / "holds.json"
    cfg, store = _dbt_setup(tmp_path)
    _scan_and_keep(cli_runner, cfg, store)
    cfg.write_text(
        cfg.read_text(encoding="utf-8") + f"bogus_section:\n  path: {configured}\n",
        encoding="utf-8",
    )
    before = _events(store)
    result = _remove(cli_runner, cfg, store)
    assert result.exit_code == 2, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert _events(store) == before
    assert not configured.exists()
    assert not (tmp_path / "configured").exists()

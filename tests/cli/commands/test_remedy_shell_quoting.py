# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Printed remedy commands survive hostile names through the shell.

Every value a remedy interpolates — table, column, store path,
holds file, config path, --from/--to — is shell-quoted, so
splitting a printed line gives exactly the intended argv, even
for names with spaces, semicolons, substitutions, backticks and
quotes.
"""

from __future__ import annotations

import gzip
import json
import re
import shlex
import sqlite3
from pathlib import Path

import pytest
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.cli.commands._emit_context import RunSelectionError, _resolve_store_table
from dataprune.core.keep_alive.holds import cli_command, rekey_command

HOSTILE_TABLE = "ord;ers $(touch /tmp/pwn) `id`"
HOSTILE_COLUMN = "co'l;umn"
HOSTILE_STORE = "my store;$(id).db"
HOSTILE_FILE = "ta gs';x.json"
HOSTILE_CONFIG = "cf g`id`.yml"


def _argv(line: str) -> list[str]:
    return shlex.split(line)


def test_hold_rekey_command_quotes_every_value() -> None:
    line = rekey_command(
        adapter="dbt",
        table=HOSTILE_TABLE,
        from_table=HOSTILE_TABLE,
        to_table="model.demo.orders",
        store_path=HOSTILE_STORE,
        config=HOSTILE_CONFIG,
    )
    assert _argv(line) == [
        "dataprune",
        "hold",
        "rekey",
        "--adapter",
        "dbt",
        "--table",
        HOSTILE_TABLE,
        "--from",
        HOSTILE_TABLE,
        "--to",
        "model.demo.orders",
        "--store",
        HOSTILE_STORE,
        "--config",
        HOSTILE_CONFIG,
    ]


def test_cli_command_quotes_config_for_group_and_plain_commands() -> None:
    grouped = cli_command(
        "rekey",
        "--adapter",
        "dbt",
        "--table",
        HOSTILE_TABLE,
        config=HOSTILE_CONFIG,
        group="hold",
    )
    assert _argv(grouped) == [
        "dataprune",
        "hold",
        "rekey",
        "--adapter",
        "dbt",
        "--table",
        HOSTILE_TABLE,
        "--config",
        HOSTILE_CONFIG,
    ]
    plain = cli_command(
        "scan",
        "--adapter",
        "dbt",
        "--table",
        HOSTILE_TABLE,
        config=HOSTILE_CONFIG,
    )
    assert _argv(plain) == [
        "dataprune",
        "scan",
        "--adapter",
        "dbt",
        "--table",
        HOSTILE_TABLE,
        "--config",
        HOSTILE_CONFIG,
    ]


def test_no_runs_hint_quotes_hostile_store_path() -> None:
    class _EmptyStore:
        def run_tables(self) -> list[str]:
            return []

    with pytest.raises(RunSelectionError, match="dataprune scan") as exc:
        _resolve_store_table(_EmptyStore(), None, store_path=HOSTILE_STORE)
    line = re.search(r"`([^`]+)`", str(exc.value)).group(1)
    assert _argv(line) == ["dataprune", "scan", "--store", HOSTILE_STORE]


def _rewrite_run_table(store: Path, spelling: str) -> None:
    # sqlite3's context manager commits but never closes: close explicitly.
    conn = sqlite3.connect(store)
    try:
        for blob, row_id in conn.execute(
            "SELECT record_gzip, seq FROM scan_runs WHERE table_name = ?",
            ("model.demo.orders",),
        ).fetchall():
            data = json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
            data["table"] = spelling
            conn.execute(
                "UPDATE scan_runs SET table_name = ?, record_gzip = ? WHERE seq = ?",
                (
                    spelling,
                    gzip.compress(json.dumps(data, sort_keys=True).encode("utf-8")),
                    row_id,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def test_run_refusal_rescan_line_quotes_hostile_paths(tmp_path: Path, monkeypatch) -> None:
    """The re-scan printed for an old-spelling run splits to the intended argv."""
    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    "model.demo.orders": {
                        "unique_id": "model.demo.orders",
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    store = tmp_path / HOSTILE_STORE
    scanned = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.demo.orders",
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    _rewrite_run_table(store, "orders")
    refused = StrictCliRunner().invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0, refused.output
    assert "old spelling" in refused.output.lower()
    lines = [
        match.group(1)
        for match in re.finditer(r"`([^`]+)`", refused.output)
        if match.group(1).startswith("dataprune scan")
    ]
    assert len(lines) == 1
    assert _argv(lines[0]) == [
        "dataprune",
        "scan",
        "--adapter",
        "dbt",
        "--table",
        "model.demo.orders",
        "--store",
        str(store),
        "--config",
        str(cfg),
    ]

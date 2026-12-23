# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A stored hold whose key the identifier grammar refuses is never ignored.

Text after a closing quote cannot match the table its quoted
part spells, so the file tools refuse and name the key
instead of treating the column as unheld, and a decision
row stored under such a key refuses the offline readers.
"""

from __future__ import annotations

from pathlib import Path

from snowflake_canned import FakeConnection, FakeScript

from dataprune.adapters.snowflake import SnowflakeAdapter
from dataprune.cli.app import cli
from dataprune.core.table_identity import grammar_refusal

SNOW_TABLE = 'DB.SCH."orders_v2"'
SNOW_BAD = 'DB.SCH."orders"_v2'
DBX_TABLE = "cat.sch.orders_v2"
DBX_BAD = "cat.sch.`orders`_v2"
TAG = {"tag": "keep", "reason": "month-end report", "actor": "alice"}


def _snow_setup(tmp_path: Path, monkeypatch) -> tuple[Path, Path, Path]:
    monkeypatch.chdir(tmp_path)
    script = FakeScript(
        columns=["HELD", "FREE"],
        usage_agg_rows=[(SNOW_TABLE, "FREE", 5)],
        observed_rows=[(SNOW_TABLE, "HELD"), (SNOW_TABLE, "FREE")],
    )

    def fake_from_options(cls, options, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(script, table=table_name or None),
            max_concurrency=1,
        )

    def fake_from_cli(cls, table_name=""):
        return SnowflakeAdapter(
            table_name=table_name,
            connection=FakeConnection(script, table=table_name or None),
            max_concurrency=1,
        )

    monkeypatch.setattr(SnowflakeAdapter, "from_options", classmethod(fake_from_options))
    monkeypatch.setattr(SnowflakeAdapter, "from_cli", classmethod(fake_from_cli))
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        "adapter:\n  type: snowflake\nlineage_guard:\n  enabled: true\n"
        "circuit_breaker:\n  max_prune_fraction: 1.0\n",
        encoding="utf-8",
    )
    return cfg, tmp_path / "store.db"


def _common(cfg: Path, store: Path) -> list[str]:
    return ["--config", str(cfg), "--store", str(store)]


def _snow_scan(cli_runner, cfg: Path, store: Path):
    return cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "snowflake",
            "--table",
            SNOW_TABLE,
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            *_common(cfg, store),
        ],
    )


def test_decision_row_under_a_refused_key_refuses_checklist(tmp_path, monkeypatch, cli_runner):
    import sqlite3

    cfg, store = _snow_setup(tmp_path, monkeypatch)
    scanned = _snow_scan(cli_runner, cfg, store)
    assert scanned.exit_code == 0, scanned.output
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            SNOW_TABLE,
            "--column",
            "HELD",
            "--reason",
            "needed",
            *_common(cfg, store),
        ],
    )
    assert kept.exit_code == 0, kept.stdout + kept.stderr
    conn = sqlite3.connect(store)
    try:
        conn.execute(
            "UPDATE recommendations SET table_name = ? WHERE table_name = ? AND column_name = 'HELD'",
            (SNOW_BAD, SNOW_TABLE),
        )
        conn.commit()
    finally:
        conn.close()
    listed = cli_runner.invoke(cli, ["checklist", "--table", SNOW_TABLE, *_common(cfg, store)])
    assert listed.exit_code == 1, listed.stdout + listed.stderr
    assert SNOW_BAD in listed.stdout + listed.stderr


def _move_held_row_to_refused_key(store: Path, refused: str) -> None:
    import sqlite3

    conn = sqlite3.connect(store)
    try:
        conn.execute(
            "UPDATE recommendations SET table_name = ? WHERE table_name = ? AND column_name = 'HELD'",
            (refused, SNOW_TABLE),
        )
        conn.commit()
    finally:
        conn.close()


def _refused_setup(tmp_path, monkeypatch, cli_runner, refused: str) -> tuple[Path, Path]:
    cfg, store = _snow_setup(tmp_path, monkeypatch)
    scanned = _snow_scan(cli_runner, cfg, store)
    assert scanned.exit_code == 0, scanned.output
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            SNOW_TABLE,
            "--column",
            "HELD",
            "--reason",
            "needed",
            *_common(cfg, store),
        ],
    )
    assert kept.exit_code == 0, kept.stdout + kept.stderr
    assert grammar_refusal("snowflake", refused) is not None
    _move_held_row_to_refused_key(store, refused)
    return cfg, store


def test_refused_key_for_another_table_names_no_rekey(tmp_path, monkeypatch, cli_runner):
    """A refused key for another table gets the generic line, never a runnable rekey."""
    refused = 'PROD.SCH."orders_v2'
    cfg, store = _refused_setup(tmp_path, monkeypatch, cli_runner, refused)
    listed = cli_runner.invoke(cli, ["checklist", "--table", SNOW_TABLE, *_common(cfg, store)])
    assert listed.exit_code == 1, listed.stdout + listed.stderr
    assert refused in listed.stdout + listed.stderr
    assert "Rekey it explicitly to the table's correct spelling." in (listed.stdout + listed.stderr)
    assert "--from" not in listed.stdout + listed.stderr


def test_refused_key_suffixing_the_table_names_a_rekey(tmp_path, monkeypatch, cli_runner):
    """A refused key suffixing the table read keeps its runnable rekey."""
    refused = 'SCH."orders_v2'
    cfg, store = _refused_setup(tmp_path, monkeypatch, cli_runner, refused)
    listed = cli_runner.invoke(cli, ["checklist", "--table", SNOW_TABLE, *_common(cfg, store)])
    assert listed.exit_code == 1, listed.stdout + listed.stderr
    assert refused in listed.stdout + listed.stderr
    assert f"--from '{refused}'" in (listed.stdout + listed.stderr)
    assert f"--to '{SNOW_TABLE}'" in (listed.stdout + listed.stderr)
    assert "Rekey it explicitly to the table's correct spelling." not in (
        listed.stdout + listed.stderr
    )

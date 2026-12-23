# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end CLI: a keep-alive hold that the scan keeps must never reach emit.

Each test runs scan -> approve -> emit through the real CLI. The column
under test is held by a keep-alive mechanism whose protection was lost
before the fix, so on the old code the scan listed it prunable, approve
succeeded, and emit printed the DROP. After the fix the scan keeps it,
an unforced approve is refused, and emit prints no DROP for it.
"""

from __future__ import annotations

import json
from pathlib import Path

from helpers import deny_notify
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli

TABLE = "synthetic_wide_table"
COLUMN = "deleted_at"

CONFIG = """\
adapter: {type: duckdb}
table: synthetic_wide_table
keep_alive_guard:
  enabled: true
cleanup_list_guard:
  enabled: true
  columns: []
usage_guard:
  max_queries: 2
  window_days: 30
recency_guard:
  min_age_days: 90
lineage_guard:
  enabled: true
critical_guard:
  protected_columns: []
  protected_patterns: []
pii_guard:
  enabled: true
circuit_breaker:
  enabled: true
  max_prune_fraction: 1.0
"""


def _scan(
    tmp_path: Path,
    monkeypatch,
    config: str = CONFIG,
    expected_exit: int = 0,
) -> tuple[Path, Path, dict]:
    cfg = tmp_path / "dataprune-e2e.yml"
    cfg.write_text(config)
    track = tmp_path / "runs.jsonl"
    store = tmp_path / "dataprune.db"
    deny_notify(monkeypatch)
    args = [
        "scan",
        "--config",
        str(cfg),
        "--no-notify",
        "--store",
        str(store),
    ]
    result = StrictCliRunner().invoke(cli, args)
    assert result.exit_code == expected_exit, f"scan failed: {result.output}\n{result.exception}"
    exported = StrictCliRunner().invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            str(store),
            "--output",
            str(track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    lines = [ln for ln in track.read_text().splitlines() if ln.strip()]
    assert lines, "track store recorded nothing"
    return track, store, json.loads(lines[-1])


def _emit_without_drop(track: Path, store: Path, other: str) -> None:
    # The scan already stored the run; emit reads it from the store.
    args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store),
    ]
    out = StrictCliRunner().invoke(cli, args)
    assert out.exit_code == 0, f"emit failed: {out.output}\n{out.exception}"
    # The unheld approved column emits; the held one never reaches DROP.
    assert f'DROP COLUMN "{other}"' in out.output
    assert f'DROP COLUMN "{COLUMN}"' not in out.output


def test_adapter_hold_holds_through_emit(
    tmp_path: Path,
    monkeypatch,
):
    """A full adapter's hold is not dropped by an expired keep-alive tag."""
    from dataprune.adapters import register_adapter
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter
    from dataprune.adapters.protocols import ADAPTER_API_VERSION, Known

    class FullDuck:
        """DuckDB demo exposing keep-alive via is_keep_alive and tags."""

        adapter_api_version = ADAPTER_API_VERSION
        declared_capabilities = {"column_kind": False}
        HELD = {"deleted_at"}

        def __init__(self, table_name: str = "synthetic_wide_table"):
            self._inner = DuckDBAdapter(table_name)

        def get_all_columns(self, table):
            return self._inner.get_all_columns(table)

        def get_column_usage(self, table, window_days):
            return self._inner.get_column_usage(table, window_days)

        def get_downstream_consumers(self, table, column):
            return self._inner.get_downstream_consumers(table, column)

        def resolve_owner(self, table, column):
            return self._inner.resolve_owner(table, column)

        def is_on_cleanup_list(self, table, column):
            return self._inner.is_on_cleanup_list(table, column)

        def get_cleanup_list_version(self, table, column):
            return self._inner.get_cleanup_list_version(table, column)

        def is_keep_alive(self, table, column):
            return Known(column in self.HELD or self._inner.is_keep_alive(table, column).value)

        def get_keep_alive_tags(self, table, column):
            if column in self.HELD or self._inner.is_keep_alive(table, column).value:
                return Known([{"tag": "keep", "reason": "adapter hold"}])
            return Known([])

    register_adapter("fullduck", FullDuck)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "e2e_reviewer")
    config = CONFIG.replace("adapter: {type: duckdb}", "adapter: {type: fullduck}")
    track, store, rec = _scan(tmp_path, monkeypatch, config=config)
    assert COLUMN not in rec["prunable"]

    runner = StrictCliRunner()
    refused = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "probe",
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0
    other = rec["prunable"][0]
    approved = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            other,
            "--reason",
            "probe",
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, f"approve failed: {approved.output}"
    _emit_without_drop(track, store, other)


def test_broken_adapter_with_expired_file_tag_keeps_column_through_emit(
    tmp_path: Path,
    monkeypatch,
):
    """An adapter keep-alive outage plus an expired keep-alive tag keeps the column.

    The guard must record a provider error and leave the guard
    unevaluated, not pass the column as evaluated-and-unprotected.
    """
    from dataprune.adapters import register_adapter
    from dataprune.adapters.duckdb_adapter import DuckDBAdapter

    class FlakyDuck(DuckDBAdapter):
        """DuckDB demo whose keep-alive tag backend is down."""

        def is_keep_alive(self, table, column):
            raise RuntimeError("tag service timeout")

        def get_keep_alive_tags(self, table, column):
            raise RuntimeError("tag service timeout")

    register_adapter("flakyduck", FlakyDuck)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "e2e_reviewer")
    config = CONFIG.replace("adapter: {type: duckdb}", "adapter: {type: flakyduck}")
    # The keep-alive provider errors: a data-source failure, so the scan exits 1.
    track, store, rec = _scan(tmp_path, monkeypatch, config=config, expected_exit=1)
    assert COLUMN not in rec["prunable"]
    assert "keep_alive" in rec["not_evaluated"]

    runner = StrictCliRunner()
    refused = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "probe",
            "--store",
            str(store),
        ],
    )
    assert refused.exit_code != 0
    out = runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store),
        ],
    )
    assert f'DROP COLUMN "{COLUMN}"' not in out.output

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Commands refuse a damaged store with the missing parts named.

History and scan open the store and refuse exit 1 when a table is
missing: the message names the table and says to restore a backup,
with no traceback, and the file stays byte-identical.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import UnevaluatedAcknowledgement

TABLE = "synthetic_wide_table"
COLUMN = "attr_dxql_old_150"


def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "config.yml"
    cfg.write_text(
        "circuit_breaker:\n  max_prune_fraction: 1.0\nlineage_guard:\n  enabled: false\n",
        encoding="utf-8",
    )
    return cfg


def _damaged_store(tmp_path: Path) -> tuple[Path, str]:
    """Seeded store with the event log dropped; returns the path and its sha256."""
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.propose("duckdb", TABLE, COLUMN, schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", TABLE, COLUMN, actor="u", action="keep_alive", reason="needed")
        store.record_unevaluated_acknowledgement(
            UnevaluatedAcknowledgement(
                guard="lineage",
                reason="ok",
                actor="u",
                run_id="run1",
                adapter="duckdb",
                table=TABLE,
                columns=[COLUMN],
            )
        )
    finally:
        store.close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TABLE decision_events")
        conn.commit()
    finally:
        conn.close()
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_history_on_store_missing_decision_events_refuses(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """History on a damaged store exits 1 naming the table and the restore."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    path, before = _damaged_store(tmp_path)
    result = cli_runner.invoke(cli, ["history", "--table", TABLE, "--store", str(path)])
    assert result.exit_code == 1, result.stderr
    assert "decision_events" in result.stderr
    assert "restore" in result.stderr.lower()
    assert "Traceback" not in result.stdout + result.stderr
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_scan_on_store_missing_decision_events_refuses(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Scan on a damaged store exits 1 naming the table and the restore."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    path, before = _damaged_store(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--config",
            str(_config(tmp_path)),
            "--no-notify",
            "--store",
            str(path),
        ],
    )
    assert result.exit_code == 1, result.stderr
    assert "decision_events" in result.stderr
    assert "restore" in result.stderr.lower()
    assert "Traceback" not in result.stdout + result.stderr
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before

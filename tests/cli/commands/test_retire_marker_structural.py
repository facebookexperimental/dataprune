# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rekey retirements are marked structurally, not by reason text.

The removal report leaves out a row rekey retired. The mark
is the retire event's request id, never its reason: a manual
reopen whose reason happens to start with the retire wording
is ordinary pending work and stays listed. A column re-added
under the old spelling after the decision is a fresh
proposal there, so it still lists as undecided; the
decision stands on the canonical row.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli

UID = "model.demo.orders"
ALIAS = "orders"
COLUMN = "cold"


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    UID: {
                        "unique_id": UID,
                        "name": "orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {COLUMN: {"name": COLUMN}, "x": {"name": "x"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold, 2 as x",
                    }
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    return cfg, tmp_path / "store.db"


def _report_rows(cli_runner, store: Path) -> list[tuple[str, str, str]]:
    reported = cli_runner.invoke(cli, ["removal-report", "--store", str(store), "--json"])
    assert reported.exit_code == 0, reported.stdout + reported.stderr
    data = json.loads(reported.stdout)
    return [(row["table"], row["column"], row["bucket"]) for row in data["rows"]]


def test_manual_reopen_with_retire_wording_stays_listed(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A reason that looks like a retire marker does not hide the row."""
    monkeypatch.chdir(tmp_path)
    _cfg, store = _setup(tmp_path)
    with SqliteStore(store) as db:
        db.record_observation("dbt", UID, {COLUMN: "INT"}, schema_fingerprint="fp1", run_id="run1")
        db.decide(
            "dbt",
            UID,
            COLUMN,
            actor="alice",
            action="reject",
            reason="snooze",
            expires_at="2099-01-01",
        )
        db.decide(
            "dbt",
            UID,
            COLUMN,
            actor="alice",
            action="reopen",
            reason=f"rekey: subsumed by {UID}.{COLUMN}",
        )
    assert (UID, COLUMN, "undecided") in _report_rows(cli_runner, store)


def test_readded_generation_lists_as_undecided(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A re-added column under the old spelling is a new proposal."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", ALIAS, {COLUMN: "INT", "x": "INT"}, schema_fingerprint="fp1", run_id="run1"
        )
        db.decide(
            "dbt",
            ALIAS,
            COLUMN,
            actor="alice",
            action="reject",
            reason="short",
            expires_at="2098-01-01",
        )
        db.record_observation("dbt", ALIAS, {"x": "INT"}, schema_fingerprint="fp2", run_id="run2")
        db.record_observation(
            "dbt", ALIAS, {COLUMN: "INT", "x": "INT"}, schema_fingerprint="fp3", run_id="run3"
        )
        db.record_observation("dbt", UID, {COLUMN: "INT"}, schema_fingerprint="fp1", run_id="run1")
        db.decide(
            "dbt",
            UID,
            COLUMN,
            actor="bob",
            action="reject",
            reason="long",
            expires_at="2099-01-01",
        )
    moved = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--store",
            str(store),
        ],
    )
    assert moved.exit_code == 0, moved.stdout + moved.stderr
    rows = _report_rows(cli_runner, store)
    assert (ALIAS, COLUMN, "undecided") in rows
    assert any(table == UID and column == COLUMN for table, column, _bucket in rows)

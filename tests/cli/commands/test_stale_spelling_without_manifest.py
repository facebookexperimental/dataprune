# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline readers fail closed on stale spellings without a manifest.

A model renamed in the manifest leaves holds and decisions
under its stale node ID. Scanning with the manifest records
the approval; emitting or listing the checklist from a
directory with no manifest must refuse rather than print
DROP past a hold it cannot classify.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli

COLUMN = "cold"
NEW = "model.demo.fct_orders"
STALE = "model.demo.orders"


def _manifest(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    NEW: {
                        "unique_id": NEW,
                        "name": "fct_orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {COLUMN: {"name": COLUMN}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as cold",
                    }
                },
                "child_map": {},
            }
        )
    )
    return path


def _scan_approve_from_a(cli_runner, monkeypatch, dir_a: Path, store: Path) -> None:
    monkeypatch.chdir(dir_a)
    manifest = _manifest(dir_a / "target" / "manifest.json")
    cfg = dir_a / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n")
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            NEW,
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--no-notify",
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    approved = cli_runner.invoke(
        cli,
        [
            "approve",
            "--adapter",
            "dbt",
            "--table",
            NEW,
            "--column",
            COLUMN,
            "--reason",
            "ok",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert approved.exit_code == 0, approved.stdout + approved.stderr


def _emit_args(store: Path) -> list[str]:
    return [
        "emit",
        "--format",
        "ddl",
        "--table",
        NEW,
        "--store",
        str(store),
    ]


def _checklist_args(store: Path) -> list[str]:
    return [
        "checklist",
        "--table",
        NEW,
        "--store",
        str(store),
    ]


def _dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    return dir_a, dir_b, tmp_path / "store.db"


def test_rekey_without_manifest_refuses_stale_node_id_hold(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """Rekey cannot find stale spellings without a manifest, so it refuses."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        db.propose("dbt", STALE, COLUMN, schema_fingerprint="fp", run_id="run1")
        db.decide("dbt", STALE, COLUMN, actor="u", action="keep_alive", reason="hold")
    for extra in ([], ["--dry-run"]):
        result = cli_runner.invoke(
            cli,
            [
                "hold",
                "rekey",
                "--adapter",
                "dbt",
                "--store",
                str(store),
                *extra,
            ],
        )
        assert result.exit_code == 1, result.stdout + result.stderr
        assert (
            "rekey cannot find stale spellings for adapter dbt without more information:"
            in result.stderr
        )
        assert "Nothing to rekey" not in result.stdout + result.stderr


def test_stale_store_hold_refuses_emit_and_checklist_without_manifest(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A store hold under the stale node ID refuses offline readers too."""
    dir_a, dir_b, store = _dirs(tmp_path)
    _scan_approve_from_a(cli_runner, monkeypatch, dir_a, store)
    with SqliteStore(store) as db:
        db.propose(
            "dbt",
            STALE,
            COLUMN,
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
        db.decide(
            "dbt",
            STALE,
            COLUMN,
            actor="reviewer",
            action="keep_alive",
            reason="hold",
            expires_at="2099-12-31",
        )
    monkeypatch.chdir(dir_b)
    emitted = cli_runner.invoke(cli, _emit_args(store))
    assert emitted.exit_code == 1, emitted.stdout + emitted.stderr
    assert "Refusing" in emitted.stdout + emitted.stderr
    assert "cannot classify decision spellings" in (emitted.stdout + emitted.stderr).lower()
    assert "DROP" not in emitted.stdout
    listed = cli_runner.invoke(cli, _checklist_args(store))
    assert listed.exit_code == 1, listed.stdout + listed.stderr
    assert "Refusing" in listed.stdout + listed.stderr
    assert "DROP" not in listed.stdout

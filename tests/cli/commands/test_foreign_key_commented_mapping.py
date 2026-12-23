# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A key that may be another owner's gets no ready-to-run mapping.

A stale key whose package is absent from the manifest may
belong to another adapter or another project. Rekey says so
and prints its explicit mapping commented out, so pasting
the block runs nothing; the operator uncomments it only
after deciding the key is theirs.
"""

from __future__ import annotations

import json
from pathlib import Path

from dataprune.cli.app import cli


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": {
                    "model.demo.fct_orders": {
                        "unique_id": "model.demo.fct_orders",
                        "name": "fct_orders",
                        "resource_type": "model",
                        "package_name": "demo",
                        "schema": "analytics",
                        "database": "prod",
                        "alias": "orders",
                        "columns": {"email": {"name": "email"}, "cold": {"name": "cold"}},
                        "depends_on": {"nodes": []},
                        "compiled_code": "select 1 as email, 2 as cold",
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


def _rekey_args(cfg: Path, store: Path) -> list[str]:
    return [
        "hold",
        "rekey",
        "--adapter",
        "dbt",
        "--table",
        "model.demo.fct_orders",
        "--config",
        str(cfg),
        "--store",
        str(store),
    ]


def _seed_decision(store: Path, table: str, column: str) -> None:
    from store_harness import SqliteStore

    with SqliteStore(store) as db:
        db.record_observation(
            "dbt", table, {column: "VARCHAR"}, schema_fingerprint="fp", run_id="run1"
        )
        db.decide("dbt", table, column, actor="u", action="keep_alive", reason="hold")


def _mapping_lines(output: str) -> list[str]:
    return [
        line for line in output.splitlines() if "dataprune hold rekey" in line and "--from" in line
    ]


def test_foreign_stale_key_mapping_is_commented(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Another adapter's key: caveat printed, every mapping line commented."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.demo.fct_orders",
            "--no-notify",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    _seed_decision(store, "analysis.sales.orders", "email")
    result = cli_runner.invoke(cli, _rekey_args(cfg, store))
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "it may be another project's key" in result.stdout
    assert "Only if it is yours, map it explicitly" in result.stdout
    assert "analysis.sales.orders.email" in result.stdout
    lines = _mapping_lines(result.stdout)
    assert lines, result.stdout
    for line in lines:
        assert line.strip().startswith("# dataprune"), line


def test_foreign_stale_key_without_match_is_commented(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A stale key no table matches gets the caveat and no command line."""
    monkeypatch.chdir(tmp_path)
    cfg, store = _setup(tmp_path)
    scanned = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            "model.demo.fct_orders",
            "--no-notify",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    _seed_decision(store, "model.b.customers", "email")
    unscoped = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert unscoped.exit_code == 0, unscoped.stdout + unscoped.stderr
    assert "no table matches" in unscoped.stdout
    assert "another project's key" in unscoped.stdout
    assert "map it with --from/--to to its table" in unscoped.stdout
    assert _mapping_lines(unscoped.stdout) == []
    assert "<canonical>" not in unscoped.stdout

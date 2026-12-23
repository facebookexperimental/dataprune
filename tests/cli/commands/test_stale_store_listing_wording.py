# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Store rows under stale spellings list as another project's keys.

A decision row lives in this adapter's own store, so a
stale store key may be another project's — never another
adapter's. A stale key no table matches prints no mapping
command at all: there is no target to name, and a
placeholder command teaches nothing the header does not.
"""

from __future__ import annotations

import json
from pathlib import Path

from store_harness import SqliteStore

from dataprune.cli.app import cli

COLUMN = "c"


def _node(uid: str, name: str, alias: str) -> dict:
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": alias,
        "columns": {COLUMN: {"name": COLUMN}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as c",
    }


def _setup(tmp_path: Path, nodes: dict) -> tuple[Path, Path, Path]:
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    (proj / "target" / "manifest.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": nodes,
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    return proj, tmp_path / "store.db"


def _hold(store: Path, table: str) -> None:
    with SqliteStore(store) as db:
        db.propose("dbt", table, COLUMN, schema_fingerprint="fp", run_id="old", verdict="prune")
        db.decide(
            "dbt",
            table,
            COLUMN,
            actor="me",
            action="keep_alive",
            reason="my own hold",
            expires_at=None,
        )


def _rekey_dry_run_args(store: Path) -> list[str]:
    return [
        "hold",
        "rekey",
        "--adapter",
        "dbt",
        "--dry-run",
        "--store",
        str(store),
    ]


def test_stale_store_hold_names_no_adapter_and_no_placeholder(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An unmappable stale store hold: project wording, no command line."""
    proj, store = _setup(
        tmp_path, {"model.demo.sales": _node("model.demo.sales", "sales", "sales")}
    )
    monkeypatch.chdir(proj)
    _hold(store, "model.demo.orders")
    result = cli_runner.invoke(cli, _rekey_dry_run_args(store))
    output = result.stdout + result.stderr
    assert "model.demo.orders.c" in output
    assert "another project's key" in output
    assert "adapter's" not in output
    assert "<canonical>" not in output
    assert "dataprune hold rekey" not in output
    assert "map it with --from/--to to its table" in output


def test_ambiguous_stale_store_hold_keeps_commented_candidates(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An ambiguous stale store hold keeps commented candidate lines."""
    nodes = {
        "model.demo.fct_orders": _node("model.demo.fct_orders", "fct_orders", "orders"),
        "model.demo.orders_v2": _node("model.demo.orders_v2", "orders_v2", "orders"),
    }
    proj, store = _setup(tmp_path, nodes)
    monkeypatch.chdir(proj)
    _hold(store, "model.demo.orders")
    result = cli_runner.invoke(cli, _rekey_dry_run_args(store))
    output = result.stdout + result.stderr
    assert "another project's key" in output
    assert "adapter's" not in output
    mapping_lines = [line.strip() for line in output.splitlines() if "dataprune hold rekey" in line]
    assert mapping_lines
    assert all(line.startswith("# dataprune") for line in mapping_lines)

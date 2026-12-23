# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rekeyed rows take the ids their new table gives them."""

import json
import sqlite3
from contextlib import closing

from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    recommendation_id_for,
)

A = "model.demo.fct_orders"
B = "model.demo.orders_v2"


def _manifest(proj, models):
    nodes = {}
    for uid, alias in models:
        nodes[uid] = {
            "unique_id": uid,
            "name": uid.rsplit(".", 1)[-1],
            "resource_type": "model",
            "package_name": "demo",
            "schema": "analytics",
            "database": "prod",
            "alias": alias,
            "columns": {"cold": {"name": "cold"}, "hot": {"name": "hot"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1 as cold, 2 as hot",
        }
    path = proj / "target" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"
                },
                "nodes": nodes,
                "child_map": {},
            }
        )
    )


def test_reused_table_scans_after_rekey(tmp_path, monkeypatch, cli_runner):
    """A table spelling reused after a rekey scans; the moved decision keeps its history."""
    proj, store = tmp_path / "proj", tmp_path / "s.db"
    common = ["--store", str(store)]
    _manifest(proj, [(A, "orders")])
    monkeypatch.chdir(proj)
    assert (
        cli_runner.invoke(
            cli, ["scan", "--adapter", "dbt", "--table", A, *common, "--no-notify"]
        ).exit_code
        == 0
    )
    assert (
        cli_runner.invoke(
            cli,
            ["approve", "--table", A, "--column", "cold", "--reason", "unused", "--force", *common],
        ).exit_code
        == 0
    )
    _manifest(proj, [(B, "orders")])
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--from",
            A,
            "--to",
            B,
            *common,
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    _manifest(proj, [(B, "orders"), (A, "fct_orders_new")])
    scanned = cli_runner.invoke(
        cli, ["scan", "--adapter", "dbt", "--table", A, *common, "--no-notify"]
    )
    assert scanned.exit_code == 0, scanned.stdout + scanned.stderr
    with SqliteStore(store, read_only=True) as db:
        moved = db.get("dbt", B, "cold")
        reused = db.get("dbt", A, "cold")
    assert reused is not None
    assert moved is not None
    assert moved.id == recommendation_id_for(
        "dbt", B, "cold", moved.schema_fingerprint, moved.generation
    )
    assert reused.id == recommendation_id_for(
        "dbt", A, "cold", reused.schema_fingerprint, reused.generation
    )
    assert reused.id != moved.id
    # An approval moves as proposed (reset), its history carried.
    assert moved.state == RecommendationState.PROPOSED
    assert [event.action for event in moved.events] == [
        DecisionAction.PROPOSE,
        DecisionAction.APPROVE,
        DecisionAction.REOPEN,
    ]
    assert reused.state == RecommendationState.PROPOSED
    assert [event.action for event in reused.events] == [DecisionAction.PROPOSE]


def test_id_clash_message_names_cause(tmp_path, monkeypatch, cli_runner):
    """An id an earlier build's rekey left behind refuses once, naming why, changing nothing."""
    proj, store = tmp_path / "proj", tmp_path / "s.db"
    common = ["--store", str(store)]
    x = "model.demo.orders_old"
    _manifest(proj, [(A, "orders")])
    monkeypatch.chdir(proj)
    for args in (
        ["scan", "--adapter", "dbt", "--table", A, *common, "--no-notify"],
        ["approve", "--table", A, "--column", "cold", "--reason", "unused", "--force", *common],
    ):
        assert cli_runner.invoke(cli, args).exit_code == 0
    with SqliteStore(store, read_only=True) as db:
        rec_id = db.get("dbt", A, "cold").id
    with closing(sqlite3.connect(store)) as conn, conn:
        conn.execute("UPDATE recommendations SET table_name=? WHERE table_name=?", (B, A))
        conn.execute("UPDATE column_presence SET table_name=? WHERE table_name=?", (B, A))
    _manifest(proj, [(x, "orders_old"), (B, "orders")])
    for args in (
        ["scan", "--adapter", "dbt", "--table", x, *common, "--no-notify"],
        ["approve", "--table", x, "--column", "cold", "--reason", "unused", "--force", *common],
    ):
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 0, result.stdout + result.stderr
    with closing(sqlite3.connect(store)) as conn, conn:
        before = conn.execute("SELECT * FROM recommendations ORDER BY id").fetchall()
        events = conn.execute("SELECT * FROM decision_events ORDER BY seq").fetchall()
    _manifest(proj, [(A, "orders"), (B, "orders_v2")])
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--from",
            x,
            "--to",
            A,
            *common,
        ],
    )
    assert result.exit_code == 1, result.stdout + result.stderr
    expected = (
        f"could not rekey store rows: {x}.cold cannot move to {A}: its recommendation id "
        f"{rec_id} is already used by the row stored under {B}.cold, which an earlier "
        "DataPrune build rekeyed without changing its id. Nothing was changed. This store "
        "cannot be repaired automatically: move it aside and rescan "
        "(its decisions are not carried over)."
    )
    assert expected in result.stderr
    assert "Re-run" not in result.stderr
    with closing(sqlite3.connect(store)) as conn, conn:
        assert conn.execute("SELECT * FROM recommendations ORDER BY id").fetchall() == before
        assert conn.execute("SELECT * FROM decision_events ORDER BY seq").fetchall() == events

    scanned = cli_runner.invoke(
        cli, ["scan", "--adapter", "dbt", "--table", A, *common, "--no-notify"]
    )
    assert scanned.exit_code == 1, scanned.stdout + scanned.stderr
    clash = (
        f"recommendation id {rec_id} for {A}.cold is already used by the row stored under "
        f"{B}.cold, which an earlier DataPrune build rekeyed without changing its id. "
        f"No recommendations were recorded for {A}. This store cannot be repaired automatically: "
        "move it aside and rescan (its decisions are not carried over)."
    )
    assert clash in scanned.stderr
    assert "scan again" not in scanned.stderr.lower()
    with closing(sqlite3.connect(store)) as conn, conn:
        assert conn.execute("SELECT * FROM recommendations ORDER BY id").fetchall() == before
        assert conn.execute("SELECT * FROM decision_events ORDER BY seq").fetchall() == events
    store.rename(tmp_path / "aside.db")
    assert (
        cli_runner.invoke(
            cli, ["scan", "--adapter", "dbt", "--table", A, *common, "--no-notify"]
        ).exit_code
        == 0
    )

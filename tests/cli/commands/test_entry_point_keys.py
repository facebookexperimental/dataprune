# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run-id retries, and hold remove, look tables up by canonical key."""

from __future__ import annotations

import shlex

import pytest
from helpers import fixture_path
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

from dataprune.adapters import ADAPTER_REGISTRY
from dataprune.cli.app import cli
from dataprune.cli.commands.scan import _dedupe_scan_tables
from dataprune.core.config import DataPruneConfig, TableConfig

CANON = "model.jaffle_shop.stg_orders"


def _dbt(tmp_path, monkeypatch, body="table: stg_orders\n"):
    monkeypatch.chdir(tmp_path)
    cfg, store = tmp_path / "cfg.yml", tmp_path / "s.db"
    cfg.write_text(
        f"adapter:\n  type: dbt\n  manifest: {fixture_path('dbt_manifest.json')}\n"
        + body
        + "circuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    return cfg, store


def _common(cfg, store):
    return ["--config", str(cfg), "--store", str(store)]


def _scan(cli_runner, cfg, store, *extra):
    return cli_runner.invoke(cli, ["scan", "--no-notify", *extra, *_common(cfg, store)])


def test_dbt_shorthand_retry_and_runs_list(tmp_path, monkeypatch, cli_runner):
    """Shorthand folds canonical; retry and runs list agree."""
    cfg, store = _dbt(tmp_path, monkeypatch)
    assert_ok(_scan(cli_runner, cfg, store, "--run-id", "r1"))
    assert_ok(_scan(cli_runner, cfg, store, "--run-id", "r1"))
    with SqliteStore(store, read_only=True) as db:
        assert [r.record.table for r in db.runs_for_id("r1")] == [CANON]
    result = cli_runner.invoke(cli, ["runs", "list", "--store", str(store)])
    assert_ok(result)
    assert CANON in result.stdout


def test_shorthand_validation_owner_and_config_show(tmp_path, monkeypatch, cli_runner):
    """Fold validates, owner survives, config show keeps shorthand."""
    cfg_path, _store = _dbt(tmp_path, monkeypatch)
    cfg = DataPruneConfig.from_yaml(cfg_path)
    folded = _dedupe_scan_tables(
        cfg, object(), "dbt", [], {"manifest": str(fixture_path("dbt_manifest.json"))}
    )
    assert folded.resolved_tables() == [CANON]
    assert folded.tables[0].owner_team is None
    owned = DataPruneConfig(
        adapter={"type": "dbt"}, tables=[TableConfig(name="stg_orders", owner_team="analytics")]
    )
    deduped = _dedupe_scan_tables(
        owned,
        object(),
        "dbt",
        list(owned.tables),
        {"manifest": str(fixture_path("dbt_manifest.json"))},
    )
    assert [(t.name, t.owner_team) for t in deduped.tables] == [(CANON, "analytics")]
    result = cli_runner.invoke(cli, ["config", "show", "--config", str(cfg_path)])
    assert_ok(result)
    assert "stg_orders" not in result.stdout
    assert CANON not in result.stdout
    assert result.stdout.startswith(f"Config: {cfg_path}\nAdapter: dbt\n")


def test_owner_team_retry(tmp_path, monkeypatch, cli_runner):
    """A single non-canonical tables entry with an owner team retries cleanly.

    Both scans dedupe through the same path; the owner team's carry is
    pinned in test_shorthand_validation_owner_and_config_show.
    """
    cfg, store = _dbt(
        tmp_path, monkeypatch, "tables:\n  - name: stg_orders\n    owner_team: analytics\n"
    )
    first = _scan(cli_runner, cfg, store, "--run-id", "r1")
    assert_ok(first)
    assert_ok(_scan(cli_runner, cfg, store, "--run-id", "r1"))


def test_duckdb_shorthand_retry(tmp_path, monkeypatch, cli_runner):
    """A hookless adapter's shorthand retry is accepted, as on main (regression pin)."""
    monkeypatch.chdir(tmp_path)
    cfg, store = tmp_path / "cfg.yml", tmp_path / "s.db"
    cfg.write_text(
        "adapter:\n  type: duckdb\ntable: SYNTHETIC_WIDE_TABLE\n"
        "circuit_breaker:\n  max_prune_fraction: 1.0\n"
    )
    assert_ok(_scan(cli_runner, cfg, store, "--run-id", "r1"))
    assert_ok(_scan(cli_runner, cfg, store, "--run-id", "r1"))


def _hold_dbt(tmp_path, monkeypatch, cli_runner):
    cfg, store = _dbt(tmp_path, monkeypatch)
    assert_ok(_scan(cli_runner, cfg, store))
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--adapter",
                "dbt",
                "--table",
                "stg_orders",
                "--column",
                "order_id",
                "--reason",
                "needed",
                *_common(cfg, store),
            ],
        )
    )
    return cfg, store


def test_hold_remove_alias(tmp_path, monkeypatch, cli_runner):
    """Hold remove finds canonical hold through alias."""
    cfg, store = _hold_dbt(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--adapter",
            "dbt",
            "--table",
            "stg_orders",
            "--column",
            "order_id",
            "--reason",
            "over",
            *_common(cfg, store),
        ],
    )
    assert_ok(result)
    assert CANON in result.stdout
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", CANON, "order_id").events[-1].action.value == "lift"


@pytest.mark.parametrize(
    ("error", "message"),
    [(ValueError("no such table"), "no such table"), (RuntimeError("hook boom"), "hook boom")],
)
def test_input_refusal_before_store(tmp_path, monkeypatch, cli_runner, error, message):
    """Unresolvable and contract input refuse before store reads."""

    class Fake:
        @classmethod
        def canonical_table_offline(cls, table, options=None):
            raise error

    monkeypatch.setitem(ADAPTER_REGISTRY, "entryfake", Fake)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("adapter:\n  type: entryfake\n")
    args = [
        "hold",
        "remove",
        "--adapter",
        "entryfake",
        "--table",
        "t",
        "--column",
        "c",
        "--reason",
        "x",
    ]
    result = cli_runner.invoke(
        cli,
        [
            *args,
            "--config",
            str(cfg),
            "--store",
            str(tmp_path / "missing.db"),
        ],
    )
    assert_refused(result, message=message)


def test_hold_remove_without_adapter_flag_uses_the_config_adapter(
    tmp_path, monkeypatch, cli_runner
):
    """No --adapter: nothing under the typed alias, so the config adapter's key is tried."""
    cfg, store = _hold_dbt(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "stg_orders",
            "--column",
            "order_id",
            "--reason",
            "over",
            *_common(cfg, store),
        ],
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", CANON, "order_id").events[-1].action.value == "lift"


def test_hold_remove_without_adapter_flag_prefers_the_typed_spelling(
    tmp_path, monkeypatch, cli_runner
):
    """A row under the typed spelling wins, even when the config types another adapter."""
    cfg, store = _dbt(tmp_path, monkeypatch)
    with SqliteStore(store) as db:
        db.propose("duckdb", "stg_orders", "order_id", schema_fingerprint="fp", run_id="r1")
        db.decide(
            "duckdb",
            "stg_orders",
            "order_id",
            actor="u",
            action="keep_alive",
            reason="n",
            expires_at="2099-01-01",
        )
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "stg_orders",
            "--column",
            "order_id",
            "--reason",
            "over",
            *_common(cfg, store),
        ],
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("duckdb", "stg_orders", "order_id").events[-1].action.value == "lift"


@pytest.fixture
def dbx_hold(tmp_path, monkeypatch, cli_runner):
    """A Databricks scan of cat.sch.orders, with a live hold on its user_id column."""
    from databricks_canned import fixture_rows, inventory_handler, make_adapter

    from dataprune.adapters.databricks import DatabricksAdapter
    from dataprune.adapters.databricks.statements import RECENCY_SQL

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABRICKS_CATALOG", "cat")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "sch")
    adapter, _ = make_adapter(
        inventory_handler(
            on_sql=lambda sql, _p: fixture_rows("recency-demo.json") if sql == RECENCY_SQL else None
        )
    )
    monkeypatch.setattr(DatabricksAdapter, "from_options", lambda options, table_name="": adapter)
    cfg, store = tmp_path / "cfg.yml", tmp_path / "s.db"
    cfg.write_text("adapter:\n  type: databricks\nrecency_guard:\n  min_age_days: 3\n")
    common = _common(cfg, store)
    scan = ["scan", "--adapter", "databricks", "--table", "cat.sch.orders", "--no-notify"]
    assert_ok(cli_runner.invoke(cli, [*scan, "--max-prune-fraction", "1.0", *common]))

    def add_hold():
        decide = ["hold", "add", "--adapter", "databricks", "--table", "cat.sch.orders"]
        assert_ok(
            cli_runner.invoke(cli, [*decide, "--column", "user_id", "--reason", "n", *common])
        )

    return cfg, store, common, add_hold


@pytest.mark.parametrize(
    ("typed_table", "typed_column"),
    [
        pytest.param("cat.sch.orders", "USER_ID", id="column-case"),
        pytest.param("CAT.SCH.ORDERS", "user_id", id="table-case"),
        pytest.param("orders", "USER_ID", id="bare-name"),
        pytest.param("sch.orders", "user_id", id="two-part"),
    ],
)
def _hint(output, command):
    """The first printed `dataprune <command> …` command line, as argv after `dataprune`."""
    start = output.index(f"`dataprune {command} ")
    text = output[start + 1 : output.index("`", start + 1)]
    return [("done" if arg == "<why>" else arg) for arg in shlex.split(text)[1:]]


@pytest.mark.parametrize("with_adapter", [True, False], ids=["adapter", "config-adapter"])
def test_hold_remove_names_the_stored_column_spelling(dbx_hold, cli_runner, with_adapter):
    """A column that misses only by the adapter's matching names the stored spelling."""
    cfg, store, common, add_hold = dbx_hold
    add_hold()
    flags = ["--adapter", "databricks"] if with_adapter else []
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            *flags,
            "--table",
            "orders",
            "--column",
            "USER_ID",
            "--reason",
            "x",
            *common,
        ],
    )
    assert_refused(
        result,
        message=(
            "No recommendation for orders.USER_ID: the store records this column as "
            "cat.sch.orders.user_id for adapter databricks."
        ),
    )
    assert_ok(cli_runner.invoke(cli, _hint(result.stdout + result.stderr, "hold remove")))
    with SqliteStore(store, read_only=True) as db:
        assert db.get("databricks", "cat.sch.orders", "user_id").events[-1].action.value == "lift"


def _ambiguity_line(table: str) -> str:
    return (
        f"column order_id in table {table} has recommendations under multiple adapters: "
        "duckdb, snowflake — pass --adapter to disambiguate"
    )


def _propose_under_two_adapters(store, table: str) -> None:
    db = SqliteStore(store)
    try:
        for adapter in ("duckdb", "snowflake"):
            db.propose(adapter, table, "order_id", schema_fingerprint="fp", run_id="run1")
    finally:
        db.close()


@pytest.mark.parametrize(
    ("stored_table", "path"),
    [("stg_orders", "typed"), (CANON, "canonical")],
)
def test_hold_remove_ambiguous_adapter_refuses_with_the_ambiguity_line(
    tmp_path, monkeypatch, cli_runner, stored_table, path
):
    """Without --adapter, two adapters holding the column refuse with the exact line.

    The typed spelling is tried first, then the config adapter's
    canonical key; ambiguity on either path refuses the same way.
    """
    from outcomes import assert_usage_error

    cfg, store = _dbt(tmp_path, monkeypatch)
    _propose_under_two_adapters(store, stored_table)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "stg_orders",
            "--column",
            "order_id",
            "--reason",
            "over",
            *_common(cfg, store),
        ],
    )
    assert_usage_error(result, message=_ambiguity_line(stored_table))
    assert "Error: AmbiguousDecisionAdapterError" not in result.stderr


def test_hold_remove_with_adapter_flag_never_reads_as_ambiguous(tmp_path, monkeypatch, cli_runner):
    """--adapter picks the row: the two-adapter store never prints the ambiguity line."""
    cfg, store = _dbt(tmp_path, monkeypatch)
    _propose_under_two_adapters(store, "stg_orders")
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--adapter",
            "duckdb",
            "--table",
            "stg_orders",
            "--column",
            "order_id",
            "--reason",
            "over",
            *_common(cfg, store),
        ],
    )
    assert_refused(
        result,
        code=1,
        message="No live keep decision for stg_orders.order_id in ",
    )
    assert "multiple adapters" not in result.stderr

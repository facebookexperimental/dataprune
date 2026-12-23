# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold list` shows the live holds in the store, as text or holds JSON."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from helpers import _future_expiry, deny_notify
from outcomes import assert_ok, assert_refused, assert_usage_error
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.tag_keys import encode_tag_key

TABLE = "synthetic_wide_table"
ACTOR = "tester"
UID = "model.test.orders"


def _scan_duckdb(cli_runner, store: Path) -> None:
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "duckdb",
                "--no-notify",
                "--max-prune-fraction",
                "1.0",
                "--store",
                str(store),
            ],
        )
    )


def _hold_add(cli_runner, store: Path, table: str, column: str, reason: str, *extra: str) -> None:
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                table,
                "--column",
                column,
                "--reason",
                reason,
                "--actor",
                ACTOR,
                "--store",
                str(store),
                *extra,
            ],
        )
    )


def _write_manifest(tmp_path: Path) -> Path:
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            UID: {
                "unique_id": UID,
                "name": "orders",
                "resource_type": "model",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": "orders",
                "columns": {"amount": {"name": "amount", "data_type": "DECIMAL"}},
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _scan_dbt(cli_runner, store: Path, manifest: Path) -> None:
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "dbt",
                "--table",
                UID,
                "--adapter-option",
                f"manifest={manifest}",
                "--no-notify",
                "--store",
                str(store),
            ],
        )
    )


def _setup_two_adapters(tmp_path: Path, monkeypatch, cli_runner) -> tuple[Path, str, str]:
    """Scan duckdb and dbt, record three holds; return store and expiries."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    manifest = _write_manifest(tmp_path)
    _scan_dbt(cli_runner, store, manifest)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    short = _future_expiry(30)
    long = _future_expiry(365)
    _hold_add(cli_runner, store, TABLE, "user_id", "short hold", "--expires-at", short)
    _hold_add(cli_runner, store, TABLE, "user_id", "long hold", "--expires-at", long)
    _hold_add(
        cli_runner,
        store,
        UID,
        "amount",
        "dbt hold",
        "--adapter",
        "dbt",
        "--config",
        str(cfg),
    )
    return store, short, long


def test_list_text_orders_governing_first(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Text lists each hold once, governing first, across adapters."""
    store, short, long = _setup_two_adapters(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(result)
    long_line = f"{TABLE}.user_id: owner {ACTOR} | expires {long} | reason long hold | recorded "
    short_line = f"{TABLE}.user_id: owner {ACTOR} | expires {short} | reason short hold | recorded "
    dbt_line = f"{UID}.amount: owner {ACTOR} | no expiry | reason dbt hold | recorded "
    assert long_line in result.stdout
    assert short_line in result.stdout
    assert dbt_line in result.stdout
    assert result.stdout.index(long_line) < result.stdout.index(short_line)
    assert "adapter duckdb" in result.stdout
    assert "adapter dbt" in result.stdout


def test_list_json_is_deterministic_tag_format(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """JSON is hold-file format 2: codec keys sorted, marker last, entries exact."""
    store, short, long = _setup_two_adapters(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(result)
    duck_key = encode_tag_key(TABLE, "user_id")
    dbt_key = encode_tag_key(UID, "amount")
    assert result.stdout.startswith('{\n  "' + dbt_key + '": [\n')
    assert result.stdout.endswith(',\n  "__format__": 2\n}')
    assert not result.stdout.endswith("\n")
    assert result.stdout.index(dbt_key) < result.stdout.index(duck_key)
    assert json.loads(result.stdout) == {
        "__format__": 2,
        duck_key: [
            {
                "tag": "keep",
                "reason": "long hold",
                "expires_at": long,
                "actor": ACTOR,
                "adapter": "duckdb",
            },
            {
                "tag": "keep",
                "reason": "short hold",
                "expires_at": short,
                "actor": ACTOR,
                "adapter": "duckdb",
            },
        ],
        dbt_key: [{"tag": "keep", "reason": "dbt hold", "actor": ACTOR, "adapter": "dbt"}],
    }


def test_list_json_stdout_is_pure_json(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The JSON listing parses as one document: no store line on stdout."""
    store, _, _ = _setup_two_adapters(tmp_path, monkeypatch, cli_runner)
    result = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(result)
    json.loads(result.stdout)
    assert "Store:" in result.stderr


def test_list_empty_store(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An empty store lists no holds, in text and JSON."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    text = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(text)
    assert "No live holds." in text.stdout
    as_json = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(as_json)
    assert json.loads(as_json.stdout) == {"__format__": 2}


def test_list_expired_hold_is_absent(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An expired hold lists nothing: only standing live holds show."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    _hold_add(cli_runner, store, TABLE, "user_id", "brief", "--expires-at", _future_expiry(30))
    # Time passes: backdate the recorded expiry below the wall clock.
    conn = sqlite3.connect(store)
    try:
        conn.execute(
            "UPDATE decision_events SET expires_at = '2000-01-01' WHERE action = 'keep_alive'"
        )
        conn.commit()
    finally:
        conn.close()
    result = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(result)
    assert "No live holds." in result.stdout
    as_json = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(as_json)
    assert json.loads(as_json.stdout) == {"__format__": 2}


def test_list_table_filter(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """--table filters to one table; --adapter filters to one adapter."""
    store, _, _ = _setup_two_adapters(tmp_path, monkeypatch, cli_runner)
    filtered = cli_runner.invoke(
        cli, ["hold", "list", "--table", UID, "--adapter", "dbt", "--store", str(store)]
    )
    assert_ok(filtered)
    assert UID in filtered.stdout
    assert TABLE not in filtered.stdout
    duck = cli_runner.invoke(cli, ["hold", "list", "--adapter", "duckdb", "--store", str(store)])
    assert_ok(duck)
    assert TABLE in duck.stdout
    assert UID not in duck.stdout


def test_list_non_canonical_table_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """--table with a non-canonical spelling refuses, naming the canonical one."""
    store, _, _ = _setup_two_adapters(tmp_path, monkeypatch, cli_runner)
    manifest = _write_manifest(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    result = cli_runner.invoke(
        cli,
        ["hold", "list", "--table", "orders", "--config", str(cfg), "--store", str(store)],
    )
    assert_refused(
        result,
        message="'orders' is not the table key for adapter dbt: list it as 'model.test.orders'",
    )


def _write_ambiguous_manifest(tmp_path: Path) -> Path:
    nodes = {}
    for pkg in ("demo", "other"):
        uid = f"model.{pkg}.orders"
        nodes[uid] = {
            "unique_id": uid,
            "name": "orders",
            "resource_type": "model",
            "package_name": pkg,
            "schema": "analytics",
            "database": "prod",
            "alias": "orders",
            "columns": {"cold": {"name": "cold", "data_type": "INT"}},
            "depends_on": {"nodes": []},
            "compiled_code": "select 1",
        }
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": nodes,
        "child_map": {},
    }
    path = tmp_path / "ambiguous.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_list_duckdb_variant_refusal_names_recorded(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """--table with a DuckDB variant refuses, naming the recorded spelling to list."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "list",
            "--table",
            "SYNTHETIC_WIDE_TABLE",
            "--adapter",
            "duckdb",
            "--store",
            str(store),
        ],
    )
    assert_refused(
        result,
        message="'SYNTHETIC_WIDE_TABLE' is not the table key for adapter duckdb: "
        "list it as 'synthetic_wide_table'",
    )


def test_list_multi_suggestion_names_each(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Several recorded variants are all named as list candidates."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    with SqliteStore(store) as db:
        for table in ("orders", "ORDERS"):
            db.propose(
                "duckdb",
                table,
                "amount",
                schema_fingerprint="fp",
                run_id="run1",
                verdict="prune",
            )
    result = cli_runner.invoke(
        cli, ["hold", "list", "--table", "Orders", "--adapter", "duckdb", "--store", str(store)]
    )
    assert_refused(
        result,
        message="'Orders' is not the table key for adapter duckdb: "
        "list it as one of 'ORDERS', 'orders'",
    )


def test_list_ambiguous_table_is_usage_error(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """--table with an ambiguous alias exits 2 with the candidates."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    manifest = _write_ambiguous_manifest(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    store = tmp_path / "s.db"
    with SqliteStore(store) as db:
        db.propose(
            "dbt",
            "model.demo.orders",
            "cold",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "list",
            "--table",
            "orders",
            "--adapter",
            "dbt",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert_usage_error(result, message="'orders' is ambiguous")


def test_list_qualified_suffix_refusal_names_recorded(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A qualified spelling of a recorded DuckDB table refuses, naming it to list."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "list",
            "--table",
            "main.synthetic_wide_table",
            "--adapter",
            "duckdb",
            "--store",
            str(store),
        ],
    )
    assert_refused(
        result,
        message="'main.synthetic_wide_table' is not the table key for adapter duckdb: "
        "list it as 'synthetic_wide_table'",
    )

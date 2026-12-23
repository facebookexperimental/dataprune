# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold import` records each entry of a hold file as an audited hold."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import _future_expiry, _past_expiry, deny_notify
from outcomes import assert_ok, assert_refused, assert_usage_error
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    REKEY_RETIRE_REQUEST_PREFIX,
    REKEY_SUBSUMED_REASON_PREFIX,
    DecisionAction,
    RecommendationState,
    live_keep_alive_hold,
)
from dataprune.core.tag_keys import TAG_FORMAT_MARKER, encode_tag_key
from dataprune.services.recommendations import DecisionCommand

TABLE = "synthetic_wide_table"
COLUMN = "user_id"
ACTOR = "tester"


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


def _write_hold_file(path: Path, entries: dict[str, list[dict]]) -> Path:
    payload: dict = {TAG_FORMAT_MARKER: 2}
    payload.update(entries)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _entry(reason: str = "imported hold", **extra) -> dict:
    return {"tag": "keep", "reason": reason, "adapter": "duckdb", **extra}


def _import(cli_runner, hold_file: Path, store: Path, *extra: str):
    return cli_runner.invoke(
        cli,
        ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store), *extra],
    )


def test_import_makes_next_scan_keep_column(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An imported hold keeps the column on the next scan."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("scan keeps this")]},
    )
    assert_ok(_import(cli_runner, hold_file, store))
    _scan_duckdb(cli_runner, store)
    exported = cli_runner.invoke(cli, ["runs", "export", "--latest", "--store", str(store)])
    assert_ok(exported)
    lines = [
        json.loads(line) for line in exported.stdout.splitlines() if line.strip().startswith("{")
    ]
    assert lines, exported.stdout
    kept = [entry for entry in lines[-1]["kept_on_request"] if entry["name"] == COLUMN]
    assert len(kept) == 1
    assert kept[0]["source"] == "keep-alive"


def test_import_records_audited_hold(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Import records a KEEP_ALIVE event with the operator as actor."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    expiry = _future_expiry(60)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("audited", expires_at=expiry)]},
    )
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_ok(result)
    assert "recorded" in result.stdout
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    assert rec.state == RecommendationState.REJECTED
    assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
    assert rec.events[-1].actor == ACTOR
    assert rec.events[-1].reason == "audited"
    assert rec.events[-1].expires_at == expiry
    assert live_keep_alive_hold(rec) is not None


def _write_manifest(tmp_path: Path) -> Path:
    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "adapter_type": "duckdb",
        },
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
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


def test_import_non_canonical_dbt_key_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A dbt alias key refuses, naming the canonical node ID."""
    monkeypatch.chdir(tmp_path)
    manifest = _write_manifest(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    store = tmp_path / "s.db"
    with SqliteStore(store) as db:
        db.propose(
            "dbt",
            "model.test.orders",
            "amount",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key("orders", "amount"): [
                {"tag": "keep", "reason": "alias hold", "adapter": "dbt"}
            ]
        },
    )
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "import",
            str(hold_file),
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert_refused(
        result,
        message="'orders' is an old spelling for adapter dbt: "
        "record the hold under 'model.test.orders'",
    )


def test_import_duckdb_spelling_differing_from_recorded_refuses(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A DuckDB spelling that differs from the recorded one refuses, naming it."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key("SYNTHETIC_WIDE_TABLE", COLUMN): [
                {"tag": "keep", "reason": "upper hold", "adapter": "duckdb"}
            ]
        },
    )
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_refused(
        result,
        message="Adapter duckdb records this table as 'synthetic_wide_table': "
        "use 'synthetic_wide_table'",
    )


def test_import_duckdb_quote_variant_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A quoted spelling of a recorded DuckDB table refuses, naming the recorded one."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    with SqliteStore(store) as db:
        db.propose(
            "duckdb",
            "orders",
            "amount",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key('"orders"', "amount"): [
                {"tag": "keep", "reason": "quoted hold", "adapter": "duckdb"}
            ]
        },
    )
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_refused(
        result,
        message="Adapter duckdb records this table as 'orders': use 'orders'",
    )


def test_reimport_replays_without_recording(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A re-import replays: the store is unchanged and the summary says replayed."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("steady")]},
    )
    assert_ok(_import(cli_runner, hold_file, store))
    with SqliteStore(store, read_only=True) as db:
        before = db.get("duckdb", TABLE, COLUMN)
    assert before is not None
    events_before = list(before.events)
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_ok(result)
    assert "replayed" in result.stdout
    assert "Recorded 0, 1 replayed, 0 skipped." in result.stdout
    with SqliteStore(store, read_only=True) as db:
        after = db.get("duckdb", TABLE, COLUMN)
    assert after is not None
    assert list(after.events) == events_before


def test_partial_failure_imports_nothing(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """One bad entry among good ones refuses the whole import; the store is unchanged."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key(TABLE, COLUMN): [_entry("good")],
            encode_tag_key(TABLE, "amount"): [{"tag": "keep", "adapter": "duckdb"}],
        },
    )
    before = store.read_bytes()
    result = _import(cli_runner, hold_file, store)
    assert_refused(result, message="has no reason")
    assert store.read_bytes() == before
    with SqliteStore(store, read_only=True) as db:
        assert db.get("duckdb", TABLE, COLUMN) is not None
        rec = db.get("duckdb", TABLE, COLUMN)
        assert rec is not None
        assert rec.state == RecommendationState.PROPOSED


def test_import_missing_column_refuses_without_writing(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A column with no recommendation refuses after checks; the store is unchanged."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key(TABLE, COLUMN): [_entry("good")],
            encode_tag_key(TABLE, "no_such_column"): [_entry("missing")],
        },
    )
    before = store.read_bytes()
    result = _import(cli_runner, hold_file, store)
    assert_refused(result, message="no recommendation — scan first")
    assert store.read_bytes() == before


def test_list_import_list_round_trip_is_byte_identical(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """list json, import into a freshly scanned store, list json: byte-identical."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    first = tmp_path / "first.db"
    _scan_duckdb(cli_runner, first)
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "round trip",
            "--expires-at",
            _future_expiry(90),
            "--actor",
            ACTOR,
            "--store",
            str(first),
        ],
    )
    assert_ok(kept)
    listed = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(first)])
    assert_ok(listed)
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(listed.stdout, encoding="utf-8")
    second = tmp_path / "second.db"
    _scan_duckdb(cli_runner, second)
    assert_ok(_import(cli_runner, hold_file, second))
    relisted = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(second)])
    assert_ok(relisted)
    assert relisted.stdout == listed.stdout
    assert relisted.stdout.encode("utf-8") == hold_file.read_bytes()


def test_import_expired_entry_is_skipped(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An expired entry is skipped and listed; the live one records."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key(TABLE, COLUMN): [_entry("live")],
            encode_tag_key(TABLE, "amount"): [_entry("dead", expires_at=_past_expiry(10))],
        },
    )
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_ok(result)
    assert "skipped (expired" in result.stdout
    assert f"duckdb.{TABLE}.amount: skipped (expired " in result.stdout
    assert "Recorded 1, 0 replayed, 1 skipped." in result.stdout
    with SqliteStore(store, read_only=True) as db:
        live = db.get("duckdb", TABLE, COLUMN)
        dead = db.get("duckdb", TABLE, "amount")
    assert live is not None and live_keep_alive_hold(live) is not None
    assert dead is not None and live_keep_alive_hold(dead) is None


def test_import_reasonless_entry_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A reasonless entry refuses the whole import, naming the key."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [{"tag": "keep", "adapter": "duckdb"}]},
    )
    before = store.read_bytes()
    result = _import(cli_runner, hold_file, store)
    assert_refused(result, message=f"duckdb.{TABLE}.{COLUMN}: has no reason")
    assert store.read_bytes() == before


def test_import_unparsable_expiry_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An unparsable expiry refuses the whole import."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("bad date", expires_at="not-a-date")]},
    )
    before = store.read_bytes()
    result = _import(cli_runner, hold_file, store)
    assert_refused(result, message="unparsable expiry")
    assert store.read_bytes() == before


def test_import_stamp_adapter_conflict_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A stamp conflicting with --adapter refuses the whole import."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [{"tag": "keep", "reason": "stamped", "adapter": "dbt"}]},
    )
    before = store.read_bytes()
    result = _import(cli_runner, hold_file, store, "--adapter", "duckdb")
    assert_refused(result, message="stamped for adapter 'dbt' but --adapter names 'duckdb'")
    assert store.read_bytes() == before


def test_import_dry_run_writes_nothing(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """--dry-run reports what would record and leaves the store untouched."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("tentative")]},
    )
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli,
        ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store), "--dry-run"],
    )
    assert_ok(result)
    assert "would record" in result.stdout
    assert "nothing was written" in result.stdout
    assert store.read_bytes() == before


def test_import_refuses_missing_marker(tmp_path: Path, cli_runner) -> None:
    """A hold file without the marker refuses as malformed."""
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(
        json.dumps({f"{TABLE}.{COLUMN}": [{"tag": "keep", "reason": "flat"}]}), encoding="utf-8"
    )
    result = cli_runner.invoke(cli, ["hold", "import", str(hold_file)])
    assert_refused(result, message='"__format__": 2 marker is missing')


def test_import_refuses_duplicate_keys(tmp_path: Path, cli_runner) -> None:
    """Duplicate keys refuse instead of dropping one entry."""
    key = encode_tag_key(TABLE, COLUMN)
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(
        '{"__format__": 2, "' + key + '": [{"tag": "keep", "reason": "one"}], "' + key + '": []}',
        encoding="utf-8",
    )
    result = cli_runner.invoke(cli, ["hold", "import", str(hold_file)])
    assert_refused(result, message="duplicate keys are refused")


def test_import_refuses_newer_marker(tmp_path: Path, cli_runner) -> None:
    """A newer format marker refuses with the upgrade line."""
    hold_file = tmp_path / "holds.json"
    hold_file.write_text('{"__format__": 99}', encoding="utf-8")
    result = cli_runner.invoke(cli, ["hold", "import", str(hold_file)])
    assert_refused(result, message="written by a newer DataPrune")


def test_import_missing_file_is_usage_error(tmp_path: Path, cli_runner) -> None:
    """A missing FILE is a usage error."""
    result = cli_runner.invoke(cli, ["hold", "import", str(tmp_path / "absent.json")])
    assert_usage_error(result, message="does not exist")


def test_import_dry_run_replays_repeated_entry(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Dry-run replays a repeated entry, matching the real run's summary."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("dup"), _entry("dup")]},
    )
    dry = cli_runner.invoke(
        cli,
        ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store), "--dry-run"],
    )
    assert_ok(dry)
    assert "Would record 1, 1 replayed, 0 skipped; nothing was written." in dry.stdout
    real = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_ok(real)
    assert "Recorded 1, 1 replayed, 0 skipped." in real.stdout


def test_import_lists_key_and_target_refusals_together(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """One refusal names every bad entry: both key kinds and the missing column."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    manifest = _write_manifest(tmp_path)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    with SqliteStore(store) as db:
        db.propose(
            "dbt",
            "model.test.orders",
            "amount",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key("SYNTHETIC_WIDE_TABLE", COLUMN): [
                {"tag": "keep", "reason": "upper hold", "adapter": "duckdb"}
            ],
            encode_tag_key("orders", "amount"): [
                {"tag": "keep", "reason": "alias hold", "adapter": "dbt"}
            ],
            encode_tag_key("absent_table", "c"): [_entry("missing")],
            encode_tag_key(TABLE, COLUMN): [_entry("good")],
        },
    )
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "import",
            str(hold_file),
            "--actor",
            ACTOR,
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert_refused(result, message="3 of 4 entries refused")
    assert "records this table as" in result.stderr
    assert "duckdb.SYNTHETIC_WIDE_TABLE.user_id: Adapter duckdb records" in result.stderr
    assert "is an old spelling" in result.stderr
    assert "no recommendation" in result.stderr
    assert store.read_bytes() == before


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


def test_import_ambiguous_alias_refuses_per_entry(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An ambiguous alias refuses as a per-entry line; nothing records."""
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
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {
            encode_tag_key("orders", "cold"): [
                {"tag": "keep", "reason": "ambiguous hold", "adapter": "dbt"}
            ]
        },
    )
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "import",
            str(hold_file),
            "--actor",
            ACTOR,
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert_refused(result, message="1 of 1 entry refused")
    assert "dbt.orders.cold: 'orders' is ambiguous" in result.stderr
    assert store.read_bytes() == before


def test_import_qualified_suffix_refusal_names_recorded(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A qualified spelling of a recorded DuckDB table refuses, naming it."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key("main.synthetic_wide_table", COLUMN): [_entry("qualified")]},
    )
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_refused(result, message="may name 'synthetic_wide_table'")
    assert "duckdb.main.synthetic_wide_table.user_id: Adapter duckdb does not map" in result.stderr


def test_import_and_list_refuse_rekey_retired_spelling(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A spelling with only rekey-retired rows is not recorded: both refuse, naming the live one."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    with SqliteStore(store) as db:
        db.propose(
            "duckdb",
            "synthetic_wide_table",
            "user_id",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
        db.propose(
            "duckdb",
            "main.synthetic_wide_table",
            "user_id",
            schema_fingerprint="fp",
            run_id="run1",
            verdict="prune",
        )
        db.decide(
            "duckdb",
            "main.synthetic_wide_table",
            "user_id",
            actor="op",
            action=DecisionAction.KEEP_ALIVE,
            reason="held",
        )
        db._service.decide(
            DecisionCommand(
                adapter="duckdb",
                table="main.synthetic_wide_table",
                column="user_id",
                actor="op",
                action=DecisionAction.REOPEN,
                reason=f"{REKEY_SUBSUMED_REASON_PREFIX}synthetic_wide_table.user_id",
                request_id=f"{REKEY_RETIRE_REQUEST_PREFIX}seed:2:reopen",
            )
        )
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key("main.synthetic_wide_table", COLUMN): [_entry("retired hold")]},
    )
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", ACTOR, "--store", str(store)]
    )
    assert_refused(result, message="may name 'synthetic_wide_table'")
    listed = cli_runner.invoke(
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
        listed,
        message="'main.synthetic_wide_table' is not the table key for adapter duckdb: "
        "list it as 'synthetic_wide_table'",
    )


def test_import_garbage_store_fails_closed(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An import against a garbage store fails at open; nothing records."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    store.write_text("not sqlite", encoding="utf-8")
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("imported hold")]},
    )
    before = (store.read_bytes(), hold_file.read_bytes())
    result = _import(cli_runner, hold_file, store)
    assert_refused(result, message="could not be opened")
    assert (store.read_bytes(), hold_file.read_bytes()) == before


def test_import_emitted_column_refuses_with_reopen(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An emitted column reopens instead of importing; nothing records."""
    from store_harness import SqliteStore

    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    decided = SqliteStore(store)
    try:
        decided.decide("duckdb", TABLE, COLUMN, actor="u", action="approve", reason="ok")
        decided.decide("duckdb", TABLE, COLUMN, actor="u", action="emit", reason="shipped")
    finally:
        decided.close()
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("imported hold")]},
    )
    result = _import(cli_runner, hold_file, store)
    assert_refused(result, message="already emitted — reopen it")


def test_import_service_refusal_reports_entry_lines(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A target lost under the write lock refuses with the entry lines."""
    from dataprune.services.errors import HoldImportRefusedError
    from dataprune.services.recommendations import RecommendationService

    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan_duckdb(cli_runner, store)
    hold_file = _write_hold_file(
        tmp_path / "holds.json",
        {encode_tag_key(TABLE, COLUMN): [_entry("imported hold")]},
    )

    def _lost(*args, **kwargs):
        raise HoldImportRefusedError(
            "Refusing the hold import: 1 of 1 entry refused, nothing was recorded.\n"
            f"  duckdb.{TABLE}.{COLUMN}: no recommendation — scan first, "
            "or use the stored spelling"
        )

    monkeypatch.setattr(RecommendationService, "import_keep_alives", _lost)
    result = _import(cli_runner, hold_file, store)
    assert_refused(result, message="no recommendation — scan first")

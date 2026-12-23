# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold rekey`: the store-only, all-or-nothing rekey command.

One transaction (a conflict or a race rolls everything back),
no tag I/O, the unhooked (DuckDB) rules, and the options and
exit codes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from pathlib import Path

from helpers import deny_notify
from outcomes import assert_ok, assert_refused, assert_usage_error
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.keep_alive.owners import owner_of
from dataprune.core.recommendations import (
    DecisionAction,
    RecommendationState,
    live_keep_alive_hold,
)
from dataprune.core.tag_keys import TAG_FORMAT_MARKER, TAG_FORMAT_V2, encode_tag_key

OLD = "model.demo.orders"
OTHER = "model.demo.customers"
COLUMN = "cold"
HOT = "hot"
HOLD_UNTIL = "2099-01-01"
REJECT_UNTIL = "2099-06-01"
SHORT_UNTIL = "2098-01-01"
V5_FIXTURE = Path(__file__).resolve().parent.parent.parent / "fixtures" / "stores" / "v5_store.sql"


def _node(uid: str, name: str, alias: str) -> dict:
    return {
        "unique_id": uid,
        "name": name,
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": alias,
        "columns": {COLUMN: {"name": COLUMN}, HOT: {"name": HOT}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1",
    }


def _dbt_setup(tmp_path: Path, *, only_new: bool = False) -> tuple[Path, Path]:
    """A dbt config and a store path; the manifest knows OLD+OTHER, or only NEW."""
    if only_new:
        nodes = {"model.demo.new": _node("model.demo.new", "new", "orders")}
    else:
        nodes = {OLD: _node(OLD, "orders", "orders"), OTHER: _node(OTHER, "customers", "customers")}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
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
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    return cfg, tmp_path / "store.db"


def _seed(store: Path, adapter: str, table: str, *decisions, column: str = COLUMN) -> None:
    """Propose a column and record decisions (action, kwargs) on it."""
    with SqliteStore(store) as db:
        db.propose(adapter, table, column, schema_fingerprint="fp", run_id="run1")
        for action, extra in decisions:
            db.decide(adapter, table, column, actor="u", action=action, reason="legacy", **extra)


def _seed_place(store: Path, table: str, relation: str, *decisions) -> None:
    with SqliteStore(store) as db:
        db.propose(
            "dbt", table, COLUMN, schema_fingerprint="fp", run_id="run1", relation_name=relation
        )
        for action, extra in decisions:
            db.decide("dbt", table, COLUMN, actor="u", action=action, reason="legacy", **extra)


def _dump(store: Path) -> str:
    """The store dump with times and request ids masked, so two runs compare equal."""
    conn = sqlite3.connect(store)
    try:
        text = "\n".join(conn.iterdump())
    finally:
        conn.close()
    text = re.sub(
        r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2}(?::?\d{2})?)?",
        "<TIME>",
        text,
    )
    return re.sub(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        "<REQ>",
        text,
        flags=re.IGNORECASE,
    )


def _item_lines(result) -> list[str]:
    return [line for line in result.stdout.splitlines() if line.startswith("  ")]


def _out(result) -> str:
    """stdout of a wrapped invocation, for asserts in tests."""
    return result.stdout


def _err(result) -> str:
    """stderr of a wrapped invocation, for asserts in tests."""
    return result.stderr


def _hold(args: list[str], cli_runner):
    return cli_runner.invoke(cli, ["hold", "rekey", *args])


def _parity(
    tmp_path: Path,
    cli_runner,
    seed_fn,
    extra: list[str],
    adapter_args: list[str],
) -> tuple:
    """Run hold rekey on two copies of one store; assert identical dumps and lines."""
    base = tmp_path / "base.db"
    seed_fn(base)
    store_a = tmp_path / "a.db"
    store_b = tmp_path / "b.db"
    shutil.copy(base, store_a)
    shutil.copy(base, store_b)
    first = _hold([*adapter_args, "--store", str(store_a), *extra], cli_runner)
    second = _hold([*adapter_args, "--store", str(store_b), *extra], cli_runner)
    assert_ok(first)
    assert_ok(second)
    assert _dump(store_b) == _dump(store_a)
    assert _item_lines(second) == _item_lines(first)
    return first, second


HOLD = ("keep_alive", {"expires_at": HOLD_UNTIL})
REJECT = ("reject", {"expires_at": REJECT_UNTIL})
FORCE_APPROVE = ("approve", {"force": True})
EMIT = ("emit", {})


def _dbt_args(cfg: Path) -> list[str]:
    return ["--config", str(cfg), "--adapter", "dbt"]


def test_parity_hold_moves(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A hold under an alias moves to the node id on both commands."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", HOLD)

    _parity(tmp_path, cli_runner, seed, ["--table", OLD], _dbt_args(cfg))


EMITTED_MOVE_LINE = (
    "Emitted orders.cold -> model.demo.orders.cold "
    "(moved; still emitted as recorded; a later scan re-proposes it "
    "if it reads the table at a different relation)"
)


def _flat(output: str) -> str:
    """Output with all wrapping removed, so long lines compare exactly."""
    return "".join(output.split())


def test_emitted_move_line_parity(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Both commands print the exact moved-emitted line, dry run and apply alike."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", FORCE_APPROVE, EMIT)

    base = tmp_path / "base.db"
    seed(base)
    store_a = tmp_path / "a.db"
    store_b = tmp_path / "b.db"
    shutil.copy(base, store_a)
    shutil.copy(base, store_b)
    args = ["--table", OLD]
    dry_first = _hold([*_dbt_args(cfg), "--store", str(store_a), *args, "--dry-run"], cli_runner)
    dry_new = _hold([*_dbt_args(cfg), "--store", str(store_b), *args, "--dry-run"], cli_runner)
    assert_ok(dry_first)
    assert_ok(dry_new)
    assert _item_lines(dry_new) == _item_lines(dry_first)
    assert _flat(EMITTED_MOVE_LINE) in _flat(_out(dry_new))
    moved_first = _hold([*_dbt_args(cfg), "--store", str(store_a), *args], cli_runner)
    moved_new = _hold([*_dbt_args(cfg), "--store", str(store_b), *args], cli_runner)
    assert_ok(moved_first)
    assert_ok(moved_new)
    assert _item_lines(moved_new) == _item_lines(moved_first)
    assert _flat(EMITTED_MOVE_LINE) in _flat(_out(moved_new))
    assert _item_lines(moved_new) == _item_lines(dry_new)
    assert _dump(store_b) == _dump(store_a)


def test_scan_reproposes_at_different_relation(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A moved emission stands at the same relation and re-proposes at another."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed_place(store, "orders", "db.sch.a", FORCE_APPROVE, EMIT)
    result = _hold(
        ["--config", str(cfg), "--adapter", "dbt", "--table", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_ok(result)
    with SqliteStore(store) as db:
        same = db.propose(
            "dbt", OLD, COLUMN, schema_fingerprint="fp", run_id="run2", relation_name="db.sch.a"
        )
        assert same.state == RecommendationState.EMITTED
        other = db.propose(
            "dbt", OLD, COLUMN, schema_fingerprint="fp", run_id="run3", relation_name="db.sch.b"
        )
        assert other.state == RecommendationState.PROPOSED
        assert other.generation == same.generation + 1


def test_parity_rejection_moves(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A rejection under an alias moves on both commands."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", REJECT)

    _parity(tmp_path, cli_runner, seed, ["--table", OLD], _dbt_args(cfg))


def test_parity_emitted_moves_still_emitted(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An emitted row moves keeping EMITTED on both commands."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", FORCE_APPROVE, EMIT)

    old, new = _parity(tmp_path, cli_runner, seed, ["--table", OLD], _dbt_args(cfg))
    assert "still emitted" in _out(new)


def test_parity_approval_resets_with_live_hold(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An approval resets, its live hold staying live, on both commands."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", HOLD, FORCE_APPROVE)

    _parity(tmp_path, cli_runner, seed, ["--table", OLD], _dbt_args(cfg))


def test_parity_merge_hold_rejection_emitted(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A merge onto a bare proposal carries on both commands, for each decision kind."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)
    cases = [
        ("hold", [HOLD], "its keep-alive hold"),
        ("rejection", [REJECT], "its rejection"),
        ("emitted", [FORCE_APPROVE, EMIT], "its approval and emission"),
    ]
    for name, decisions, _ in cases:

        def seed(store: Path, decisions=decisions) -> None:
            _seed(store, "dbt", "customers", *decisions)
            _seed(store, "dbt", OTHER)

        old, new = _parity(tmp_path, cli_runner, seed, ["--table", OTHER], _dbt_args(cfg))
        assert "merged onto the target's proposed row" in _out(new), name


def test_parity_subsumed(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A shorter protection retires as subsumed on both commands."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", ("keep_alive", {"expires_at": SHORT_UNTIL}))
        _seed(store, "dbt", OLD, HOLD)

    old, new = _parity(tmp_path, cli_runner, seed, ["--table", OLD], _dbt_args(cfg))
    assert "already decided under" in _out(new)


def test_parity_two_spellings_one_target(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Two old spellings land on one target on both commands."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", HOLD)
        _seed(store, "dbt", "demo.orders", HOLD)

    old, new = _parity(tmp_path, cli_runner, seed, ["--table", OLD], _dbt_args(cfg))
    assert len(_item_lines(new)) == 2
    with SqliteStore(tmp_path / "b.db", read_only=True) as db:
        assert db.get("dbt", OLD, COLUMN) is not None


def test_parity_generations_and_absence_move(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Every generation plus the absence marker moves on both commands."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        with SqliteStore(store) as db:
            db.record_observation(
                "dbt", "orders", {COLUMN: "INT"}, schema_fingerprint="fp", run_id="run1"
            )
            db.decide(
                "dbt",
                "orders",
                COLUMN,
                actor="u",
                action="reject",
                reason="legacy",
                expires_at=REJECT_UNTIL,
            )
            db.record_observation(
                "dbt", "orders", {"other": "INT"}, schema_fingerprint="fp2", run_id="run2"
            )
            db.record_observation(
                "dbt", "orders", {COLUMN: "INT"}, schema_fingerprint="fp3", run_id="run3"
            )

    old, new = _parity(tmp_path, cli_runner, seed, ["--table", OLD], _dbt_args(cfg))
    with SqliteStore(tmp_path / "b.db", read_only=True) as db:
        rows = [r for r in db.list(adapter="dbt", table=OLD) if r.column == COLUMN]
        assert sorted(r.generation for r in rows) == [0, 1]


def test_parity_snowflake_case_variant(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A Snowflake lowercase spelling moves to the uppercase canonical key."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    target = "DATAPRUNE_DEMO.DEMO.WIDE_EVENTS"
    adapter_args = [
        "--adapter",
        "snowflake",
        "--adapter-option",
        "database=DATAPRUNE_DEMO",
        "--adapter-option",
        "schema=DEMO",
    ]

    def seed(store: Path) -> None:
        _seed(store, "snowflake", "dataprune_demo.demo.wide_events", HOLD, column="cold")

    _parity(tmp_path, cli_runner, seed, ["--table", target], adapter_args)


def test_parity_databricks_qualified_move(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A Databricks partial spelling moves to the qualified canonical key."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    target = "cat.sch.wide_events"
    adapter_args = [
        "--adapter",
        "databricks",
        "--adapter-option",
        "database=CAT",
        "--adapter-option",
        "schema=SCH",
    ]

    def seed(store: Path) -> None:
        _seed(store, "databricks", "wide_events", HOLD, column="cold")

    _parity(tmp_path, cli_runner, seed, ["--table", target], adapter_args)


def test_parity_table_alias(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A dbt --table alias canonicalizes and plans exactly like hold rekey."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", HOLD)

    _parity(tmp_path, cli_runner, seed, ["--table", "orders"], _dbt_args(cfg))


def test_default_store_moves_old_spelling(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """No --store uses ./dataprune.db, moving its old-spelled keep."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)
    store = tmp_path / "dataprune.db"
    _seed(store, "dbt", "orders", HOLD)
    result = _hold(["--config", str(cfg), "--adapter", "dbt", "--table", OLD], cli_runner)
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", OLD, COLUMN) is not None
        assert db.get("dbt", "orders", COLUMN) is None


def test_missing_default_store_refuses_like_hold_list(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """No store anywhere refuses exactly as hold list refuses a missing default store."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)
    new = _hold(["--config", str(cfg), "--adapter", "dbt", "--table", OLD], cli_runner)
    listed = cli_runner.invoke(cli, ["hold", "list", "--config", str(cfg), "--adapter", "dbt"])
    assert new.exit_code == listed.exit_code == 2
    assert _err(new) == _err(listed)


def test_parity_valid_explicit_mapping(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A valid --from/--to mapping matches hold rekey."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)

    def seed(store: Path) -> None:
        _seed(store, "dbt", "orders", HOLD)

    _parity(tmp_path, cli_runner, seed, ["--from", "orders", "--to", OLD], _dbt_args(cfg))


def _v5_file(tmp_path: Path) -> Path:
    path = tmp_path / "v5.db"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(V5_FIXTURE.read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
    return path


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def test_dry_run_v5_stays_byte_identical(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """hold rekey --dry-run on a v5 store reads only: version 5, identical bytes."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    before = store.read_bytes()
    result = _hold(["--dry-run", "--adapter", "duckdb", "--store", str(store)], cli_runner)
    assert_ok(result)
    assert store.read_bytes() == before
    assert _user_version(store) == 5


def _set_keep_owner(store: Path, adapter: str, table: str, column: str, owner: str) -> None:
    """Name the owner on a stored keep, as `hold add --owner` would have recorded it."""
    conn = sqlite3.connect(store)
    try:
        cursor = conn.execute(
            "UPDATE decision_events SET owner = ? WHERE action = 'keep_alive' AND "
            "recommendation_id IN (SELECT id FROM recommendations "
            "WHERE adapter = ? AND table_name = ? AND column_name = ?)",
            (owner, adapter, table, column),
        )
        assert cursor.rowcount == 1, f"expected one keep to own, updated {cursor.rowcount}"
        conn.commit()
    finally:
        conn.close()


def test_owner_carrying_merge_onto_cross_place_target(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A keep carries with its owner onto a cross-place target; approve+emit do not."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path, only_new=True)
    new = "model.demo.new"
    _seed_place(store, "model.demo.old", "db.sch.a", HOLD)
    _set_keep_owner(store, "dbt", "model.demo.old", COLUMN, "alice")
    with SqliteStore(store) as db:
        for action, extra in [FORCE_APPROVE, EMIT]:
            db.decide(
                "dbt",
                "model.demo.old",
                COLUMN,
                actor="bob",
                action=action,
                reason="legacy",
                **extra,
            )
    _seed_place(store, new, "db.sch.b")
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--from",
            "model.demo.old",
            "--to",
            new,
            "--store",
            str(store),
            "--actor",
            "op",
        ],
        cli_runner,
    )
    assert_ok(result)
    assert "approval and emission not carried" in _out(result)
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("dbt", new, COLUMN)
        keeps = [e for e in rec.events if e.action == DecisionAction.KEEP_ALIVE]
        assert keeps, "the keep carried onto the target"
        assert owner_of(keeps[-1]) == "alice"
        assert not ({e.action for e in rec.events} & {DecisionAction.APPROVE, DecisionAction.EMIT})


def test_conflict_rolls_back_everything(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """One conflict among two moves: exit 1, both lines, and the store untouched."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, ("keep_alive", {"expires_at": SHORT_UNTIL}), column=COLUMN)
    _seed(store, "dbt", OLD, column=HOT)
    _seed(store, "dbt", "orders", HOLD, column=COLUMN)
    _seed(store, "dbt", "orders", HOLD, column=HOT)
    before_bytes = store.read_bytes()
    before_dump = _dump(store)
    result = _hold(
        ["--config", str(cfg), "--adapter", "dbt", "--table", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="Nothing was changed.")
    lines = _item_lines(result)
    assert len(lines) == 2
    assert any("conflict" in line for line in lines)
    assert f"  Hold orders.hot -> {OLD}.hot (would merge onto the target's proposed row)" in lines
    assert not any("(moved" in line for line in lines)
    assert not any("merged onto" in line for line in lines)
    assert store.read_bytes() == before_bytes
    assert _dump(store) == before_dump


def test_plan_apply_race_rolls_back(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A proof stale since planning rolls back the whole apply with a re-run line."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    before_bytes = store.read_bytes()
    before_dump = _dump(store)
    import dataprune.core.rekey as store_rekey
    from dataprune.core.keep_alive.holds import RekeyRow

    real_proof = store_rekey.rekey_group_proof

    def stale_proof(group):
        return tuple(RekeyRow(row.rec_id, -1) for row in real_proof(group))

    monkeypatch.setattr(store_rekey, "rekey_group_proof", stale_proof)
    result = _hold(
        ["--config", str(cfg), "--adapter", "dbt", "--table", OLD, "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="Nothing was changed.")
    assert "Re-run `dataprune hold rekey" in _err(result)
    assert store.read_bytes() == before_bytes
    assert _dump(store) == before_dump


def _duckdb_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "duck.yml"
    cfg.write_text("adapter:\n  type: duckdb\n", encoding="utf-8")
    return cfg


def test_unhooked_qualified_refuses_then_paste_and_table_complete(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A qualified spelling among variants refuses with its --from/--to; both complete."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "ORDERS", HOLD, column=COLUMN)
    _seed(store, "duckdb", "main.orders", HOLD, column=HOT)
    _seed(store, "duckdb", "orders", HOLD, column="grill")
    before = _dump(store)
    refused = _hold(
        ["--config", str(cfg), "--adapter", "duckdb", "--table", "orders", "--store", str(store)],
        cli_runner,
    )
    assert_refused(refused, message="Nothing was changed.")
    assert "--from main.orders --to orders" in " ".join(_out(refused).split())
    assert _dump(store) == before
    pasted = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "duckdb",
            "--from",
            "main.orders",
            "--to",
            "orders",
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_ok(pasted)
    rerun = _hold(
        ["--config", str(cfg), "--adapter", "duckdb", "--table", "orders", "--store", str(store)],
        cli_runner,
    )
    assert_ok(rerun)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("duckdb", "orders", COLUMN) is not None
        assert db.get("duckdb", "orders", HOT) is not None
        assert db.get("duckdb", "orders", "grill") is not None


def test_no_neighbor_file_io(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """hold rekey leaves a neighboring JSON file alone."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    neighbor = tmp_path / "neighbor.json"
    neighbor.write_text(
        json.dumps(
            {
                TAG_FORMAT_MARKER: TAG_FORMAT_V2,
                encode_tag_key("orders", COLUMN): [{"tag": "keep", "reason": "hold"}],
            }
        ),
        encoding="utf-8",
    )
    _seed(store, "dbt", "orders", HOLD)

    before = neighbor.read_bytes()
    mtime = os.stat(neighbor).st_mtime_ns
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--table",
            OLD,
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_ok(result)
    assert neighbor.read_bytes() == before
    assert os.stat(neighbor).st_mtime_ns == mtime


def test_duckdb_case_variant_moves_and_scan_holds(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A DuckDB case variant moves, and the next scan holds the column."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "orders", HOLD)
    _seed(store, "duckdb", "ORDERS", HOLD, column="user_id")
    result = _hold(
        ["--config", str(cfg), "--adapter", "duckdb", "--table", "orders", "--store", str(store)],
        cli_runner,
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("duckdb", "orders", "user_id") is not None
        assert db.get("duckdb", "ORDERS", "user_id") is None
    scanned = cli_runner.invoke(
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
    assert_ok(scanned)
    with SqliteStore(store, read_only=True) as db:
        assert live_keep_alive_hold(db.get("duckdb", "orders", "user_id")) is not None


def test_duckdb_wrong_case_table_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A wrong-case --table refuses, naming the recorded spelling."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "Orders", HOLD)
    result = _hold(
        ["--config", str(cfg), "--adapter", "duckdb", "--table", "orders", "--store", str(store)],
        cli_runner,
    )
    assert_refused(result, message="'Orders'")
    assert "rekey to" not in _err(result)


def test_duckdb_from_to_same_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """--from X --to X refuses."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "orders", HOLD)
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "duckdb",
            "--from",
            "orders",
            "--to",
            "orders",
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_refused(result, message="to itself")


def test_duckdb_from_without_rows_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A --from with no rows refuses."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "orders", HOLD)
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "duckdb",
            "--from",
            "missing",
            "--to",
            "orders",
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_refused(result, message="no rows")


def test_duckdb_no_scope_prints_nothing(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """No --table and no --from prints Nothing to rekey."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "orders", HOLD)
    result = _hold(["--config", str(cfg), "--adapter", "duckdb", "--store", str(store)], cli_runner)
    assert_ok(result)
    assert "Nothing to rekey." in _out(result)


def test_duckdb_different_qualifiers_left_alone(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Rows under a.t and b.t are left alone by --table b.t."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg = _duckdb_cfg(tmp_path)
    store = tmp_path / "store.db"
    _seed(store, "duckdb", "a.t", HOLD)
    _seed(store, "duckdb", "b.t", HOLD)
    before = _dump(store)
    result = _hold(
        ["--config", str(cfg), "--adapter", "duckdb", "--table", "b.t", "--store", str(store)],
        cli_runner,
    )
    assert_ok(result)
    assert "Nothing to rekey." in _out(result)
    assert _dump(store) == before


def test_hooked_canonical_from_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A canonical --from refuses with today's text."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--from",
            OLD,
            "--to",
            OTHER,
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_refused(result, message="already a canonical table")


def test_hooked_noncanonical_to_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A non-canonical --to refuses, naming the known manifest names."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", "orders", HOLD)
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--from",
            "orders",
            "--to",
            "customers",
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert result.exit_code == 1
    assert (
        "cannot rekey to 'customers': it is not a canonical table. "
        "The canonical spelling is 'model.demo.customers'." in _err(result)
    )


def test_table_with_from_exits_2(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """--table with --from/--to is a usage error."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    result = _hold(
        ["--adapter", "dbt", "--table", OLD, "--from", "orders", "--to", OLD],
        cli_runner,
    )
    assert_usage_error(result, message="rekey takes --table or --from/--to, not both")


def test_lone_from_exits_2(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A lone --from is a usage error."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    result = _hold(["--adapter", "dbt", "--from", "orders"], cli_runner)
    assert_usage_error(result, message="rekey needs both --from and --to, or neither")


def test_no_adapter_exits_2(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """No adapter is a usage error."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    result = _hold(["--table", OLD], cli_runner)
    assert_usage_error(result, message="rekey needs --adapter or adapter.type in config")


def test_offline_manifest_option_accepted(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An L5 offline option (--adapter-option manifest=) is accepted."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)
    manifest = tmp_path / "manifest.json"
    bare = tmp_path / "bare.yml"
    bare.write_text("adapter:\n  type: dbt\n", encoding="utf-8")
    store = tmp_path / "store.db"
    _seed(store, "dbt", "orders", HOLD)
    result = _hold(
        [
            "--config",
            str(bare),
            "--adapter",
            "dbt",
            "--adapter-option",
            f"manifest={manifest}",
            "--table",
            OLD,
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        assert db.get("dbt", OLD, COLUMN) is not None


def test_missing_store_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A missing store refuses, naming the scan that creates it."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, _ = _dbt_setup(tmp_path)
    missing = tmp_path / "missing.db"
    result = _hold(
        ["--config", str(cfg), "--adapter", "dbt", "--table", OLD, "--store", str(missing)],
        cli_runner,
    )
    assert result.exit_code == 2
    assert f"Store not found: {missing}" in _err(result)


def test_explicit_from_quoted_key_moves_to_unquoted_target(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A quoted --from maps explicitly to its unquoted target."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", '"prod"."analytics"."orders"', HOLD)
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--from",
            '"prod"."analytics"."orders"',
            "--to",
            OLD,
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_ok(result)
    assert OLD in _out(result)


def test_explicit_from_foreign_spelling_refuses(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A --from no spelling names refuses as foreign."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path)
    _seed(store, "dbt", OLD, HOLD)
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--from",
            "a.b",
            "--to",
            OLD,
            "--store",
            str(store),
        ],
        cli_runner,
    )
    assert_refused(result, message="not a spelling")


def _rekey_lines(output: str) -> list[str]:
    """Every printed rekey command in one refusal output.

    Backticked remedies, plus the bare explicit-mapping lines
    (commented or not), which carry no backticks.
    """
    commands = [
        match
        for match in re.findall(r"`([^`]+)`", output)
        if "rekey" in match.split() and match.startswith("dataprune")
    ]
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            stripped = stripped[1:].strip()
        if stripped.startswith("dataprune ") and "rekey" in stripped.split():
            commands.append(stripped)
    return commands


def _assert_hold_remedies(output: str) -> None:
    """Every printed rekey remedy names hold rekey."""
    commands = _rekey_lines(output)
    assert commands, output
    for command in commands:
        assert command.startswith("dataprune hold rekey"), command


def test_printed_rekey_remedies_name_hold_rekey(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Every refusal's rekey remedy names hold rekey, on dbt and DuckDB."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                },
                "nodes": {
                    OLD: {
                        "unique_id": OLD,
                        "name": "orders",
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
        ),
        encoding="utf-8",
    )
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(f"adapter:\n  type: dbt\n  manifest: {manifest}\n", encoding="utf-8")
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        db.record_observation("dbt", "orders", {COLUMN: "INT"}, schema_fingerprint="fp", run_id="r")
        db.decide("dbt", "orders", COLUMN, actor="u", action="reject", reason="legacy")
        db.record_observation(
            "dbt", "orders", {"other": "INT"}, schema_fingerprint="fp", run_id="r"
        )
        db.decide("dbt", "orders", "other", actor="u", action="reject", reason="legacy")
    common = ["--config", str(cfg), "--store", str(store)]
    scanned = cli_runner.invoke(
        cli, ["scan", "--adapter", "dbt", "--table", OLD, "--no-notify", *common]
    )
    assert_refused(scanned, message="rekey")
    _assert_hold_remedies(_out(scanned) + _err(scanned))
    evidenced_store = tmp_path / "evidence.db"
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "dbt",
                "--table",
                OLD,
                "--no-notify",
                "--config",
                str(cfg),
                "--store",
                str(evidenced_store),
            ],
        )
    )
    with SqliteStore(evidenced_store) as db:
        db.record_observation(
            "dbt", "orders", {"other": "INT"}, schema_fingerprint="fp", run_id="r"
        )
        db.decide("dbt", "orders", "other", actor="u", action="reject", reason="legacy")
    evidenced = cli_runner.invoke(
        cli, ["evidence", "--table", OLD, "--config", str(cfg), "--store", str(evidenced_store)]
    )
    assert_refused(evidenced, message="rekey")
    _assert_hold_remedies(_out(evidenced) + _err(evidenced))
    kept_store = tmp_path / "kept.db"
    assert_ok(
        cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "dbt",
                "--table",
                OLD,
                "--no-notify",
                "--config",
                str(cfg),
                "--store",
                str(kept_store),
            ],
        )
    )
    with SqliteStore(kept_store) as db:
        db.record_observation("dbt", "orders", {COLUMN: "INT"}, schema_fingerprint="fp", run_id="r")
        db.decide("dbt", "orders", COLUMN, actor="u", action="reject", reason="legacy")
    kept = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            OLD,
            "--column",
            COLUMN,
            "--reason",
            "x",
            "--config",
            str(cfg),
            "--store",
            str(kept_store),
        ],
    )
    assert_refused(kept, message="rekey")
    _assert_hold_remedies(_out(kept) + _err(kept))

    duck = tmp_path / "duck"
    duck.mkdir()
    monkeypatch.chdir(duck)
    deny_notify(monkeypatch)
    dcfg = _duckdb_cfg(duck)
    dstore = duck / "store.db"
    _seed(dstore, "duckdb", "ORDERS", HOLD, column=COLUMN)
    _seed(dstore, "duckdb", "main.orders", HOLD, column=HOT)
    _seed(dstore, "duckdb", "orders", HOLD, column="grill")
    blocked = _hold(
        ["--config", str(dcfg), "--adapter", "duckdb", "--table", "orders", "--store", str(dstore)],
        cli_runner,
    )
    assert_refused(blocked, message="Nothing was changed.")
    _assert_hold_remedies(_out(blocked) + _err(blocked))


def test_rekey_error_text_drops_own_rerun_sentence():
    """A trailing re-run sentence is dropped since rekey appends its own."""
    from dataprune.cli.commands._rekey_common import _rekey_error_text

    assert _rekey_error_text(Exception("boom. Re-run the command.")) == "boom"
    assert _rekey_error_text(Exception("boom.")) == "boom"


def test_carried_hold_keeps_owner_when_operator_is_owner(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A carried keep names its owner even when the rekey operator is the owner."""
    import json as _json

    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    cfg, store = _dbt_setup(tmp_path, only_new=True)
    new = "model.demo.new"
    with SqliteStore(store) as db:
        db.propose(
            "dbt",
            "model.demo.old",
            COLUMN,
            schema_fingerprint="fp",
            run_id="run1",
            relation_name="db.sch.a",
        )
        db.decide(
            "dbt",
            "model.demo.old",
            COLUMN,
            actor="bob",
            action="keep_alive",
            reason="audit keep",
            expires_at=HOLD_UNTIL,
        )
    _set_keep_owner(store, "dbt", "model.demo.old", COLUMN, "alice")
    _seed_place(store, new, "db.sch.b")
    result = _hold(
        [
            "--config",
            str(cfg),
            "--adapter",
            "dbt",
            "--from",
            "model.demo.old",
            "--to",
            new,
            "--store",
            str(store),
            "--actor",
            "alice",
        ],
        cli_runner,
    )
    assert_ok(result)
    as_json = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(as_json)
    assert _json.loads(as_json.stdout) == {
        "__format__": 2,
        encode_tag_key(new, COLUMN): [
            {
                "tag": "keep",
                "reason": "audit keep",
                "expires_at": HOLD_UNTIL,
                "actor": "alice",
                "adapter": "dbt",
            }
        ],
    }
    text = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(text)
    assert "owner alice" in text.stdout
    conn = sqlite3.connect(store)
    try:
        (owner,) = conn.execute(
            "SELECT owner FROM decision_events WHERE action = 'keep_alive' "
            "AND carried_from_seq IS NOT NULL"
        ).fetchone()
    finally:
        conn.close()
    assert owner == "alice"
    holds_file = tmp_path / "holds.json"
    holds_file.write_text(as_json.stdout, encoding="utf-8")
    imported = cli_runner.invoke(
        cli,
        [
            "hold",
            "import",
            str(holds_file),
            "--config",
            str(cfg),
            "--store",
            str(store),
            "--actor",
            "alice",
        ],
    )
    assert_ok(imported)
    assert "Recorded 0, 1 replayed, 0 skipped." in imported.stdout


def test_plain_keep_with_equal_owner_stores_null(tmp_path: Path, monkeypatch) -> None:
    """A non-carried keep whose owner equals its actor stores NULL."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _seed(store, "dbt", OLD, HOLD)
    conn = sqlite3.connect(store)
    try:
        (owner,) = conn.execute(
            "SELECT owner FROM decision_events WHERE action = 'keep_alive'"
        ).fetchone()
    finally:
        conn.close()
    assert owner is None

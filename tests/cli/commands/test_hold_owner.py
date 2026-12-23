# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Hold ownership: `hold add --owner`, import mapping, and owner display."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from helpers import deny_notify, insert_lapsed_keep_alive_hold
from outcomes import assert_ok, assert_refused, assert_usage_error
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.keep_alive.owners import owner_of
from dataprune.core.recommendations import DecisionAction, original_hold_parts
from dataprune.core.tag_keys import TAG_FORMAT_MARKER, encode_tag_key

TABLE = "synthetic_wide_table"
COLUMN = "user_id"


def _scan(cli_runner, store: Path) -> None:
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


def _add(cli_runner, store: Path, *extra: str):
    return cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "held",
            "--store",
            str(store),
            *extra,
        ],
    )


def test_hold_add_owner_round_trip(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """hold add --owner stores the owner; the list shows it."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice", "--owner", "bob"))
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
    assert rec.events[-1].actor == "alice"
    assert rec.events[-1].owner == "bob"
    listed = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(listed)
    assert "owner bob" in listed.stdout
    as_json = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(as_json)
    key = encode_tag_key(TABLE, COLUMN)
    assert json.loads(as_json.stdout)[key] == [
        {"tag": "keep", "reason": "held", "actor": "bob", "adapter": "duckdb"}
    ]


def test_hold_add_owner_equal_actor_stores_null(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """--owner naming the actor stores nothing: the actor is the owner."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice", "--owner", "alice"))
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    assert rec.events[-1].owner is None


def test_hold_add_blank_owner_is_usage_error(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A blank --owner is a usage error."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    result = _add(cli_runner, store, "--owner", "  ")
    assert_usage_error(result, message="--owner must not be blank")


def test_hold_add_same_owner_replays(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Repeating a hold add with the same owner replays instead of recording."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice", "--owner", "bob"))
    again = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "held",
            "--store",
            str(store),
            "--actor",
            "alice",
            "--owner",
            "bob",
        ],
    )
    assert_ok(again)
    assert "already recorded" in again.stdout
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    assert len([e for e in rec.events if e.action == DecisionAction.KEEP_ALIVE]) == 1


def test_hold_add_different_owner_records_new_keep(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """The same hold for a different owner records a new keep, not a replay."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice", "--owner", "bob"))
    second = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "held",
            "--store",
            str(store),
            "--actor",
            "alice",
            "--owner",
            "carol",
        ],
    )
    assert_ok(second)
    assert "already recorded" not in second.stdout
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    keeps = [e for e in rec.events if e.action == DecisionAction.KEEP_ALIVE]
    assert [e.owner for e in keeps] == ["bob", "carol"]


def _write_hold_file(path: Path, actor: str | None) -> Path:
    entry: dict = {"tag": "keep", "reason": "imported", "adapter": "duckdb"}
    if actor is not None:
        entry["actor"] = actor
    path.write_text(
        json.dumps({TAG_FORMAT_MARKER: 2, encode_tag_key(TABLE, COLUMN): [entry]}),
        encoding="utf-8",
    )
    return path


def test_import_preserves_owner(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An import records the entry's owner with the operator as actor."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    hold_file = _write_hold_file(tmp_path / "holds.json", "bob")
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "alice", "--store", str(store)]
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    assert rec.events[-1].actor == "alice"
    assert rec.events[-1].owner == "bob"
    listed = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(listed)
    assert "owner bob" in listed.stdout


def test_import_by_owner_records_no_owner(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """An import by the entry's owner stores nothing: the actor is the owner."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    hold_file = _write_hold_file(tmp_path / "holds.json", "alice")
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "alice", "--store", str(store)]
    )
    assert_ok(result)
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    assert rec.events[-1].owner is None


def test_cross_operator_round_trip_is_byte_identical(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """list json, import by another operator, list json: byte-identical."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    first = tmp_path / "first.db"
    _scan(cli_runner, first)
    assert_ok(_add(cli_runner, first, "--actor", "alice", "--owner", "bob"))
    listed = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(first)])
    assert_ok(listed)
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(listed.stdout, encoding="utf-8")
    second = tmp_path / "second.db"
    _scan(cli_runner, second)
    imported = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "carol", "--store", str(second)]
    )
    assert_ok(imported)
    relisted = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(second)])
    assert_ok(relisted)
    assert relisted.stdout == listed.stdout


def test_reimport_same_owner_replays(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A re-import with the same owner replays instead of recording."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    hold_file = _write_hold_file(tmp_path / "holds.json", "bob")
    first = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "alice", "--store", str(store)]
    )
    assert_ok(first)
    with SqliteStore(store, read_only=True) as db:
        before = db.get("duckdb", TABLE, COLUMN)
    assert before is not None
    events_before = list(before.events)
    second = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "alice", "--store", str(store)]
    )
    assert_ok(second)
    assert "Recorded 0, 1 replayed, 0 skipped." in second.stdout
    with SqliteStore(store, read_only=True) as db:
        after = db.get("duckdb", TABLE, COLUMN)
    assert after is not None
    assert list(after.events) == events_before


def test_reimport_different_owner_records_new_keep(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A re-import with a different owner is not a replay: it records."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    first = _write_hold_file(tmp_path / "first.json", "bob")
    assert_ok(
        cli_runner.invoke(
            cli, ["hold", "import", str(first), "--actor", "alice", "--store", str(store)]
        )
    )
    second = _write_hold_file(tmp_path / "second.json", "carol")
    result = cli_runner.invoke(
        cli, ["hold", "import", str(second), "--actor", "alice", "--store", str(store)]
    )
    assert_ok(result)
    assert "Recorded 1, 0 replayed, 0 skipped." in result.stdout
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", TABLE, COLUMN)
    assert rec is not None
    keeps = [e for e in rec.events if e.action == DecisionAction.KEEP_ALIVE]
    assert [e.owner for e in keeps] == ["bob", "carol"]


def test_history_shows_actor_and_owner(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """history shows the actor and, on a held-for keep, the owner."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice", "--owner", "bob"))
    result = cli_runner.invoke(
        cli, ["history", "--table", TABLE, "--column", COLUMN, "--store", str(store)]
    )
    assert_ok(result)
    assert "alice" in result.stdout
    assert "owner=bob" in result.stdout
    plain = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            "amount",
            "--reason",
            "plain",
            "--actor",
            "alice",
            "--store",
            str(store),
        ],
    )
    assert_ok(plain)
    history = cli_runner.invoke(
        cli, ["history", "--table", TABLE, "--column", "amount", "--store", str(store)]
    )
    assert_ok(history)
    assert "owner=" not in history.stdout


def test_hold_add_owner_confirmation_names_owner(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """hold add --owner confirms with owner=<name>."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            TABLE,
            "--column",
            COLUMN,
            "--reason",
            "held",
            "--store",
            str(store),
            "--actor",
            "alice",
            "--owner",
            "bob",
        ],
    )
    assert_ok(result)
    assert "owner=bob" in result.stdout


def test_carried_hold_shows_original_owner_and_reason(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A schema-change carry keeps the original owner and reason in list and JSON."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice"))
    with SqliteStore(store) as db:
        carried = db.record_observation(
            "duckdb", TABLE, {COLUMN: "INT"}, schema_fingerprint="fp2", run_id="run2"
        )[0]
        assert carried.generation == 1
    listed = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(listed)
    assert "owner alice" in listed.stdout
    assert "reason held" in listed.stdout
    assert "carried from gen" not in listed.stdout
    as_json = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(as_json)
    payload = json.loads(as_json.stdout)
    entries = [tag for tags in payload.values() if isinstance(tags, list) for tag in tags]
    assert entries == [
        {
            "tag": "keep",
            "reason": "held",
            "actor": "alice",
            "adapter": "duckdb",
        }
    ]


def test_rekey_merged_hold_shows_original_owner_and_reason(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A rekey merge by another operator keeps the original owner and reason."""
    from dataprune.core.keep_alive.holds import RekeyItem, rekey_group_proof

    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    with SqliteStore(store) as db:
        db.propose(
            "duckdb", "old_table", "c", schema_fingerprint="fp", run_id="run1", verdict="prune"
        )
        db.decide(
            "duckdb",
            "old_table",
            "c",
            actor="alice",
            action=DecisionAction.KEEP_ALIVE,
            reason="original hold",
        )
        db.propose(
            "duckdb", "new_table", "c", schema_fingerprint="fp", run_id="run1", verdict="prune"
        )
        group = list(db.list(adapter="duckdb", table="old_table"))
        assert len(group) == 1
        applied = db._service.rekey_rows(
            "duckdb",
            [
                RekeyItem(
                    table="old_table",
                    column="c",
                    kind="hold",
                    source="store",
                    target="new_table",
                    status="merge",
                    rows=rekey_group_proof(group),
                )
            ],
            actor="bob",
        )
        assert [item.status for item in applied] == ["merge"]
    listed = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(listed)
    assert "owner alice" in listed.stdout
    assert "reason original hold" in listed.stdout
    assert "carried from" not in listed.stdout


def test_migrated_v5_carried_keep_shows_original_owner(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """A v5 store holding a carried keep migrates and shows the original owner."""
    import sqlite3

    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    fixture = Path(__file__).resolve().parent.parent.parent / "fixtures" / "stores" / "v5_store.sql"
    store = tmp_path / "s.db"
    conn = sqlite3.connect(store)
    try:
        conn.executescript(fixture.read_text(encoding="utf-8"))
        conn.execute(
            "INSERT INTO recommendations (id, adapter, table_name, column_name,"
            " schema_fingerprint, generation, run_id, created_at, last_seen_run_id)"
            " VALUES ('rec_carried', 'duckdb', 'carried_table', 'c', 'fp', 1, 'run2',"
            " '2026-01-01T00:00:00+00:00', 'run2')"
        )
        conn.execute(
            "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
            " reason, prev_state, new_state, origin)"
            " VALUES ('rec_carried', 'system', '2026-01-01T00:00:00+00:00', 'propose',"
            " 'proposed by scan run run2', NULL, 'proposed', 'scan')"
        )
        propose_seq = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO decision_events (recommendation_id, actor, recorded_at, action,"
            " reason, prev_state, new_state, origin, carried_from_seq)"
            " VALUES ('rec_carried', 'system', '2026-01-01T00:00:00+00:00', 'keep_alive',"
            " 'carried from gen 0: alice ''kept for audit''"
            " (2026-01-01T00:00:00+00:00)', 'proposed', 'rejected', 'scan', ?)",
            (propose_seq,),
        )
        conn.commit()
    finally:
        conn.close()
    with SqliteStore(store) as db:
        db.propose("duckdb", "t", "fresh", schema_fingerprint="fp", run_id="run2", verdict="prune")
    conn = sqlite3.connect(store)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 6
    finally:
        conn.close()
    listed = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(listed)
    assert "owner alice" in listed.stdout
    assert "reason kept for audit" in listed.stdout


def test_reimport_exported_carried_hold_replays(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Re-importing an exported carried hold replays instead of recording."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice"))
    with SqliteStore(store) as db:
        db.record_observation(
            "duckdb", TABLE, {COLUMN: "INT"}, schema_fingerprint="fp2", run_id="run2"
        )
        before = len(list(db.events("duckdb", TABLE, COLUMN)))
    listed = cli_runner.invoke(cli, ["hold", "list", "--format", "json", "--store", str(store)])
    assert_ok(listed)
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(listed.stdout, encoding="utf-8")
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "alice", "--store", str(store)]
    )
    assert_ok(result)
    assert "1 replayed" in result.stdout
    with SqliteStore(store, read_only=True) as db:
        assert len(list(db.events("duckdb", TABLE, COLUMN))) == before


def _v5_file(tmp_path: Path, name: str = "v5.db") -> Path:
    import sqlite3

    fixture = Path(__file__).resolve().parent.parent.parent / "fixtures" / "stores" / "v5_store.sql"
    path = tmp_path / name
    conn = sqlite3.connect(path)
    try:
        conn.executescript(fixture.read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
    return path


def _user_version(path: Path) -> int:
    import sqlite3

    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def test_hold_add_owner_on_v5_migrates_and_stores_owner(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """The first write on v5 migrates and records together; the owner echoes and stores."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "hold over reject",
            "--actor",
            "alice",
            "--owner",
            "bob",
            "--store",
            str(store),
        ],
    )
    assert_ok(result)
    assert "owner=bob" in result.stdout
    assert _user_version(store) == 6
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", "t", "c")
        assert rec is not None
        assert rec.events[-1].owner == "bob"


def test_owned_keep_reads_back_after_cache_warmed_on_v5(tmp_path: Path) -> None:
    """In one process: read events, write an owned keep, read it back with the owner."""
    from dataprune.services.recommendations import DecisionCommand

    path = _v5_file(tmp_path)
    with SqliteStore(path) as db:
        rec = db.get("duckdb", "t", "a")
        assert rec is not None
        assert rec.events[-1].owner is None
        db.propose("duckdb", "t", "fresh", schema_fingerprint="fp", run_id="run2", verdict="prune")
        db._service.decide(
            DecisionCommand(
                adapter="duckdb",
                table="t",
                column="fresh",
                actor="alice",
                action=DecisionAction.KEEP_ALIVE,
                reason="held",
                owner="bob",
            )
        )
        kept = db.get("duckdb", "t", "fresh")
        assert kept is not None
        assert kept.events[-1].owner == "bob"
    assert _user_version(path) == 6


@pytest.mark.parametrize(("owner", "expected"), [(None, "alice"), ("carol", "carol")])
def test_scan_clock_carry_keeps_owner_and_reason(
    tmp_path: Path, monkeypatch, cli_runner, owner: str | None, expected: str
) -> None:
    """A carry at a scan instant when the keep was live keeps owner and reason.

    Alice's keep, ownerless or owned by carol, lapsed by the live
    clock but was live at the scan instant: the carry at that as_of
    carries it, and the carried event keeps the owner with the
    original reason. The carried hold inherits the lapsed expiry,
    so the live-clock list shows no live holds.
    """
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    with SqliteStore(store) as db:
        insert_lapsed_keep_alive_hold(
            db,
            "duckdb",
            TABLE,
            COLUMN,
            expires_at="2020-06-01",
            actor="alice",
            reason="held",
            owner=owner,
        )
        carried = db.record_observation(
            "duckdb",
            TABLE,
            {COLUMN: "INT"},
            schema_fingerprint="fp2",
            run_id="run2",
            now=datetime(2019, 1, 1),
        )[0]
        assert carried.generation == 1
        keeps = [e for e in carried.events if e.action == DecisionAction.KEEP_ALIVE]
        assert len(keeps) == 1
        assert owner_of(keeps[0]) == expected
        if owner is not None:
            assert keeps[0].owner == owner
        assert original_hold_parts(keeps[0])[1] == "held"
    listed = cli_runner.invoke(cli, ["hold", "list", "--store", str(store)])
    assert_ok(listed)
    assert "No live holds." in listed.stdout


def test_approve_refusal_names_hold_owner(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Approve on someone else's hold names the owner and the recorder."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    _scan(cli_runner, store)
    assert_ok(_add(cli_runner, store, "--actor", "alice", "--owner", "bob"))
    refused = cli_runner.invoke(
        cli,
        ["approve", "--table", TABLE, "--column", COLUMN, "--reason", "x", "--store", str(store)],
    )
    assert_refused(refused, message="keep-alive hold for bob (recorded by alice)")


def test_emit_withheld_line_names_hold_owner(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """Emit withholds someone else's held column under the owner's name."""
    from helpers import make_run_record, seed_run

    from dataprune.services.recommendations import DecisionCommand

    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = tmp_path / "s.db"
    seed_run(store, make_run_record(["user_id"], table="t"))
    with SqliteStore(store) as db:
        db.propose("duckdb", "t", "user_id", schema_fingerprint="fp", run_id="run1")
        db.decide("duckdb", "t", "user_id", actor="u", action="approve", reason="ok")
        db._service.decide(
            DecisionCommand(
                adapter="duckdb",
                table="t",
                column="user_id",
                actor="alice",
                action=DecisionAction.KEEP_ALIVE,
                reason="held",
                owner="bob",
            )
        )
    emitted = cli_runner.invoke(cli, ["emit", "--format", "ddl", "--store", str(store)])
    assert_refused(emitted, message="withheld")
    assert "keep-alive hold for bob (recorded by alice)" in emitted.stdout + emitted.stderr

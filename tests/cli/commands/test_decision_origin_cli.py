# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Decisions are told apart by their recorded origin, never by actor name.

- A rekey records the operator who ran it (`--actor`, else
  `DATAPRUNE_ACTOR`, else the login) on every event it appends.
- Evidence reuse counts a person's decision whatever its actor name,
  `system` included; only tool-recorded events are ignored.
- A carried decision is recognized by its origin and its link to the
  original, so a person's event can't pass for one.
- A reopen notes a hold that still protects the column.
"""

from __future__ import annotations

import json

import pytest
from outcomes import assert_ok
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    DecisionEvent,
    DecisionOrigin,
    RecommendationState,
    original_hold_parts,
)

T = "synthetic_wide_table"
OLD, NEW = "model.demo.old", "model.demo.new"


def _event(origin, reason, carried=1):
    return DecisionEvent(
        "x",
        "system",
        "2098-02-02",
        DecisionAction.KEEP_ALIVE,
        RecommendationState.REJECTED,
        reason=reason,
        origin=origin,
        carried_from_seq=carried,
    )


@pytest.mark.parametrize(
    ("origin", "reason", "carried", "parts"),
    [
        pytest.param(
            DecisionOrigin.SCAN,
            "carried from gen 0: alice 'too hot' (2098-01-01)",
            1,
            ("alice", "too hot", "2098-01-01"),
            id="scan-carry",
        ),
        pytest.param(
            DecisionOrigin.REKEY,
            "rekey: carried from old.c: alice 'too hot' (2098-01-01)",
            1,
            ("alice", "too hot", "2098-01-01"),
            id="rekey-carry",
        ),
        pytest.param(
            DecisionOrigin.HUMAN,
            "carried from gen 0: alice 'too hot' (2098-01-01)",
            1,
            ("system", "carried from gen 0: alice 'too hot' (2098-01-01)", "2098-02-02"),
            id="person-typed-carry-text",
        ),
        pytest.param(
            None,
            "carried from gen 0: alice 'too hot' (2098-01-01)",
            1,
            ("system", "carried from gen 0: alice 'too hot' (2098-01-01)", "2098-02-02"),
            id="no-origin",
        ),
        pytest.param(
            DecisionOrigin.SCAN,
            "carried from gen 0: alice 'too hot' (2098-01-01)",
            None,
            ("system", "carried from gen 0: alice 'too hot' (2098-01-01)", "2098-02-02"),
            id="no-link-to-original",
        ),
    ],
)
def test_carried_decision_is_recognized_by_origin(origin, reason, carried, parts):
    """Only a scan or rekey carry linked to its original unwraps to the original's parts."""
    assert original_hold_parts(_event(origin, reason, carried)) == parts


@pytest.fixture
def duckdb_env(tmp_path, monkeypatch, cli_runner):
    """A scanned DuckDB sample: the store and a prunable column."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_ACTOR", raising=False)
    store = tmp_path / "s.db"
    (tmp_path / "dataprune.yml").write_text(
        f"adapter: {{type: duckdb}}\ntable: {T}\ncircuit_breaker:\n  max_prune_fraction: 0.5\n",
        encoding="utf-8",
    )
    common = ["--store", str(store)]
    assert_ok(cli_runner.invoke(cli, ["scan", "--table", T, "--no-notify", *common]))
    with SqliteStore(store, read_only=True) as db:
        run = db.latest_run("duckdb", T)
    column = run.record.prunable[0]

    def invoke(*args, env=None):
        return cli_runner.invoke(cli, [*args, *common], env=env)

    return invoke, store, column, run.record.run_id


def _fresh_scan_line(action, column, run_id):
    return (
        f"evidence: {action} decision by system for column '{column}' "
        f"is newer than scan {run_id} — running a fresh scan"
    )


def test_evidence_counts_a_decision_recorded_as_system(duckdb_env):
    """An approval under the actor name system is a person's decision: a fresh scan."""
    invoke, _store, column, run_id = duckdb_env
    approve = ("approve", "--table", T, "--column", column, "--reason", "x", "--actor", "system")
    assert_ok(invoke(*approve))
    result = invoke("evidence", "--table", T)
    assert_ok(result)
    assert _fresh_scan_line("approve", column, run_id) in result.stdout + result.stderr


def test_evidence_counts_a_reopen_by_the_system_environment_actor(duckdb_env):
    """DATAPRUNE_ACTOR=system names a person too."""
    invoke, _store, column, run_id = duckdb_env
    as_system = {"DATAPRUNE_ACTOR": "system"}
    assert_ok(invoke("reject", "--table", T, "--column", column, "--reason", "x", env=as_system))
    assert_ok(invoke("reopen", "--table", T, "--column", column, "--reason", "y", env=as_system))
    result = invoke("evidence", "--table", T)
    assert_ok(result)
    assert _fresh_scan_line("reopen", column, run_id) in result.stdout + result.stderr


def test_reopen_without_a_hold_prints_no_hold_note(duckdb_env):
    """No hold, nothing lifted: no note at all."""
    invoke, _store, column, _run_id = duckdb_env
    assert_ok(invoke("reject", "--table", T, "--column", column, "--reason", "x"))
    result = invoke("reopen", "--table", T, "--column", column, "--reason", "again")
    assert_ok(result)
    assert "Note:" not in result.stdout
    assert "Reopen lifted hold" not in result.stdout


@pytest.fixture
def dbt_env(tmp_path, monkeypatch):
    """A dbt project whose manifest knows only NEW, and a store path."""
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    node = {
        "unique_id": NEW,
        "name": "new",
        "resource_type": "model",
        "package_name": "demo",
        "schema": "analytics",
        "database": "prod",
        "alias": "orders",
        "columns": {"cold": {"name": "cold"}},
        "depends_on": {"nodes": []},
        "compiled_code": "select 1 as cold",
    }
    (proj / "target" / "manifest.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {NEW: node},
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    monkeypatch.delenv("DATAPRUNE_ACTOR", raising=False)
    return tmp_path / "s.db"


def _seed(store, table, *decisions):
    with SqliteStore(store) as db:
        db.propose("dbt", table, "cold", schema_fingerprint="fp", run_id="r1")
        for action, extra in decisions:
            db.decide("dbt", table, "cold", actor="u", action=action, reason="x", **extra)


def _rekey_events(store):
    """Every event the rekey appended, on both spellings, oldest first."""
    with SqliteStore(store, read_only=True) as db:
        events = [
            event
            for table in (OLD, NEW)
            if (rec := db.get("dbt", table, "cold")) is not None
            for event in rec.events
        ]
    return sorted((e for e in events if e.origin == DecisionOrigin.REKEY), key=lambda e: e.seq or 0)


@pytest.mark.parametrize(
    ("args", "env", "login", "expected"),
    [
        pytest.param([], {"DATAPRUNE_ACTOR": "alice"}, "carol", "alice", id="environment"),
        pytest.param(["--actor", "bob"], {"DATAPRUNE_ACTOR": "alice"}, "carol", "bob", id="flag"),
        pytest.param([], {}, "carol", "carol", id="login"),
    ],
)
@pytest.mark.parametrize(
    ("target", "decisions", "actions"),
    [
        pytest.param(False, [("approve", {"force": True})], [DecisionAction.REOPEN], id="reset"),
        pytest.param(
            True,
            [("keep_alive", {"expires_at": "2099-01-01"})],
            [DecisionAction.KEEP_ALIVE, DecisionAction.REOPEN],
            id="merge",
        ),
    ],
)
def test_rekey_records_the_operator(
    dbt_env, cli_runner, monkeypatch, args, env, login, expected, target, decisions, actions
):
    """Every event a rekey appends names who ran it, resolved like every decision command."""
    store = dbt_env
    monkeypatch.setattr("getpass.getuser", lambda: login)
    if target:
        _seed(store, NEW)
    _seed(store, OLD, *decisions)
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            "--from",
            OLD,
            "--to",
            NEW,
            *args,
            "--store",
            str(store),
        ],
        env=env,
    )
    assert_ok(result)
    appended = _rekey_events(store)
    assert [e.action for e in appended] == actions
    assert {e.actor for e in appended} == {expected}

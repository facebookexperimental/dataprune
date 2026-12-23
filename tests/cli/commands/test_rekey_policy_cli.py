# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`hold rekey` moves decisions by one policy, the same in the dry run and the rekey.

- An approval always resets to proposed, even a forced approval over
  a live hold; the hold moves with the row and stays live.
- An emitted row moves keeping EMITTED.
- When the canonical key holds only a proposal, the old row's
  standing decision is carried onto it, recorded as a rekey with the
  original decision's seq, and the old row retires with its history
  kept: not a conflict.
"""

from __future__ import annotations

import json

import pytest
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    REKEY_CARRIED_REASON_PREFIX,
    REKEY_MERGED_REASON_PREFIX,
    REKEY_RETIRE_REQUEST_PREFIX,
    DecisionAction,
    DecisionOrigin,
    RecommendationState,
    live_keep_alive_hold,
)

OLD, NEW = "model.demo.old", "model.demo.new"
HOLD_UNTIL, REJECT_UNTIL = "2099-01-01", "2099-06-01"
RETIRED = "the old row is retired, its history kept"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A dbt project whose manifest knows only NEW, and a store path."""
    proj = tmp_path / "proj"
    (proj / "target").mkdir(parents=True)
    (proj / "target" / "manifest.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                    "adapter_type": "duckdb",
                },
                "nodes": {
                    NEW: {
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
                },
                "child_map": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    return tmp_path / "s.db"


def seed(store, table, *decisions):
    """Propose ``table.cold`` and record ``decisions`` (action, extra kwargs) on it."""
    with SqliteStore(store) as db:
        db.propose("dbt", table, "cold", schema_fingerprint="fp", run_id="r1")
        for action, extra in decisions:
            db.decide("dbt", table, "cold", actor="u", action=action, reason="x", **extra)


def seed_place(store, table, relation_name, *decisions):
    """Propose ``table.cold`` for one relation and record ``decisions`` on it."""
    with SqliteStore(store) as db:
        db.propose(
            "dbt",
            table,
            "cold",
            schema_fingerprint="fp",
            run_id="r1",
            relation_name=relation_name,
        )
        for action, extra in decisions:
            db.decide("dbt", table, "cold", actor="u", action=action, reason="x", **extra)


def latest(store, table):
    """The latest generation of ``table.cold``."""
    with SqliteStore(store, read_only=True) as db:
        return db.get("dbt", table, "cold")


def rekey(cli_runner, store, *args):
    """Run hold rekey for the dbt adapter against the store."""
    return cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--adapter",
            "dbt",
            *args,
            "--store",
            str(store),
        ],
    )


def item_lines(result):
    """The report's item lines."""
    return [line for line in result.stdout.splitlines() if line.startswith("  ")]


def rekey_explicit(cli_runner, store):
    """Dry run, then rekey OLD -> NEW; both succeed with the same item lines."""
    dry = rekey(cli_runner, store, "--from", OLD, "--to", NEW, "--dry-run")
    assert_ok(dry)
    applied = rekey(cli_runner, store, "--from", OLD, "--to", NEW)
    assert_ok(applied)
    assert item_lines(dry) == item_lines(applied)
    return applied


def line(verb, detail):
    """One store item line, OLD -> NEW."""
    return f"  {verb} {OLD}.cold -> {NEW}.cold ({detail})"


HOLD = ("keep_alive", {"expires_at": HOLD_UNTIL})
REJECT = ("reject", {"expires_at": REJECT_UNTIL})
FORCE_APPROVE = ("approve", {"force": True})
EMIT = ("emit", {})


def test_forced_approval_over_a_hold_resets_and_the_hold_stays_live(env, cli_runner):
    """An approval never moves as approved, even over a live hold, which stays live."""
    store = env
    seed(store, OLD, HOLD, FORCE_APPROVE)
    result = rekey_explicit(cli_runner, store)
    assert item_lines(result) == [line("Approval", "approval reset: needs approving again")]
    rec = latest(store, NEW)
    assert rec.state == RecommendationState.PROPOSED
    assert rec.events[-1].action == DecisionAction.REOPEN
    assert rec.events[-1].origin == DecisionOrigin.REKEY
    hold = live_keep_alive_hold(rec)
    assert hold is not None and hold.expires_at == HOLD_UNTIL


def test_emitted_row_moves_still_emitted(env, cli_runner):
    """An emitted row keeps EMITTED: no reset, and emit still sees it as emitted."""
    store = env
    seed(store, OLD, FORCE_APPROVE, EMIT)
    before = latest(store, OLD)
    result = rekey_explicit(cli_runner, store)
    assert item_lines(result) == [
        line(
            "Emitted",
            "moved; still emitted as recorded; a later scan re-proposes it "
            "if it reads the table at a different relation",
        )
    ]
    rec = latest(store, NEW)
    assert rec.state == RecommendationState.EMITTED
    assert [e.seq for e in rec.events] == [e.seq for e in before.events]
    with SqliteStore(store, read_only=True) as db:
        assert list(db.approved_columns("dbt", NEW, include_emitted=True)) == ["cold"]
        assert list(db.approved_columns("dbt", NEW)) == []


def _assert_retired(store, merged):
    """OLD.cold retired to proposed by the merge, its history kept, no hold left."""
    rec = latest(store, OLD)
    assert rec.state == RecommendationState.PROPOSED
    assert live_keep_alive_hold(rec) is None
    reopen = next(e for e in rec.events if e.action == DecisionAction.REOPEN)
    assert reopen.origin == DecisionOrigin.REKEY
    assert reopen.request_id is not None
    assert reopen.request_id.startswith(REKEY_RETIRE_REQUEST_PREFIX)
    assert reopen.reason == f"{REKEY_MERGED_REASON_PREFIX}{NEW}.cold"
    assert [e.seq for e in rec.events[: len(merged.events)]] == [e.seq for e in merged.events]


@pytest.mark.parametrize(
    ("decisions", "verb", "what", "carried", "state"),
    [
        pytest.param(
            [HOLD],
            "Hold",
            "its keep-alive hold",
            [DecisionAction.KEEP_ALIVE],
            RecommendationState.REJECTED,
            id="hold",
        ),
        pytest.param(
            [REJECT],
            "Rejection",
            "its rejection",
            [DecisionAction.REJECT],
            RecommendationState.REJECTED,
            id="rejection",
        ),
        pytest.param(
            [REJECT, HOLD],
            "Hold",
            "its rejection and keep-alive hold",
            [DecisionAction.REJECT, DecisionAction.KEEP_ALIVE],
            RecommendationState.REJECTED,
            id="hold-over-rejection",
        ),
        pytest.param(
            [FORCE_APPROVE, EMIT],
            "Emitted",
            "its approval and emission",
            [DecisionAction.APPROVE, DecisionAction.EMIT],
            RecommendationState.EMITTED,
            id="emitted",
        ),
    ],
)
def test_decision_merges_onto_a_proposed_target(
    env, cli_runner, decisions, verb, what, carried, state
):
    """A standing decision lands on a canonical row that only has a proposal."""
    store = env
    seed(store, NEW)
    seed(store, OLD, *decisions)
    source = latest(store, OLD)
    result = rekey_explicit(cli_runner, store)
    assert item_lines(result) == [
        line(verb, f"merged onto the target's proposed row: {what}; {RETIRED}")
    ]
    rec = latest(store, NEW)
    assert rec.state == state
    landed = rec.events[-len(carried) :]
    originals = {e.action: e for e in source.events}
    assert [e.action for e in landed] == carried
    for event in landed:
        original = originals[event.action]
        assert event.origin == DecisionOrigin.REKEY
        assert event.carried_from_seq == original.seq
        assert event.expires_at == original.expires_at
        assert event.force == original.force
        assert event.reason is not None
        assert event.reason.startswith(f"{REKEY_CARRIED_REASON_PREFIX}{OLD}.cold: u 'x' (")
    _assert_retired(store, source)
    # The old spelling holds no decision any more: re-running refuses.
    again = rekey(cli_runner, store, "--from", OLD, "--to", NEW, "--dry-run")
    assert_refused(again, message="no rows")
    assert (
        f"closest recorded spelling: '{NEW}' "
        "(the --to table: a completed move leaves no rows under the old spelling)"
    ) in again.stderr


def test_forced_approval_over_a_hold_merges_only_the_hold(env, cli_runner):
    """Onto a proposed target, the hold is carried; the approval resets."""
    store = env
    seed(store, NEW)
    seed(store, OLD, HOLD, FORCE_APPROVE)
    source = latest(store, OLD)
    result = rekey_explicit(cli_runner, store)
    assert item_lines(result) == [
        line(
            "Approval",
            "approval reset: needs approving again; merged onto the target's proposed row: "
            f"its keep-alive hold; {RETIRED}",
        )
    ]
    rec = latest(store, NEW)
    assert rec.state == RecommendationState.REJECTED
    hold = live_keep_alive_hold(rec)
    assert hold is not None and hold.origin == DecisionOrigin.REKEY
    assert hold.expires_at == HOLD_UNTIL
    assert not any(e.action == DecisionAction.APPROVE for e in rec.events)
    _assert_retired(store, source)


def test_approval_onto_a_proposed_target_resets(env, cli_runner):
    """An approval alone carries nothing: the canonical row stays as it was."""
    store = env
    seed(store, NEW)
    seed(store, OLD, FORCE_APPROVE)
    source, target = latest(store, OLD), latest(store, NEW)
    result = rekey_explicit(cli_runner, store)
    assert item_lines(result) == [
        line("Approval", f"approval reset: needs approving again; {RETIRED}")
    ]
    rec = latest(store, NEW)
    assert rec.state == RecommendationState.PROPOSED
    assert [e.seq for e in rec.events] == [e.seq for e in target.events]
    _assert_retired(store, source)


def test_two_old_spellings_onto_one_proposed_target(env, cli_runner):
    """The first spelling merges; the plan then sees the merged hold, as the rekey does."""
    store = env
    seed(store, NEW)
    seed(store, "orders", HOLD)
    seed(store, "prod.analytics.orders", ("keep_alive", {"expires_at": "2098-06-01"}))
    dry = rekey(cli_runner, store, "--dry-run")
    assert_ok(dry)
    applied = rekey(cli_runner, store)
    assert_ok(applied)
    assert item_lines(dry) == item_lines(applied)
    assert item_lines(applied) == [
        f"  Hold orders.cold -> {NEW}.cold "
        f"(merged onto the target's proposed row: its keep-alive hold; {RETIRED})",
        f"  Hold prod.analytics.orders.cold -> {NEW}.cold "
        f"(already decided under {NEW} for at least as long; "
        "old row retired, its history kept)",
    ]
    hold = live_keep_alive_hold(latest(store, NEW))
    assert hold is not None and hold.expires_at == HOLD_UNTIL


@pytest.mark.parametrize(
    ("decisions", "verb", "what", "state"),
    [
        pytest.param(
            [HOLD], "Hold", "its keep-alive hold", RecommendationState.REJECTED, id="hold"
        ),
        pytest.param(
            [REJECT], "Rejection", "its rejection", RecommendationState.REJECTED, id="rejection"
        ),
        pytest.param(
            [FORCE_APPROVE, EMIT],
            "Emitted",
            "its approval and emission",
            RecommendationState.EMITTED,
            id="emitted",
        ),
    ],
)
def test_reset_then_decision_onto_a_new_key_plans_what_it_applies(
    env, cli_runner, decisions, verb, what, state
):
    """A reset approval leaves the key proposed, so the next spelling merges, in the plan too."""
    store = env
    seed(store, "orders", FORCE_APPROVE)
    seed(store, "prod.analytics.orders", *decisions)
    dry = rekey(cli_runner, store, "--dry-run")
    assert_ok(dry)
    applied = rekey(cli_runner, store)
    assert_ok(applied)
    assert item_lines(dry) == item_lines(applied)
    assert item_lines(applied) == [
        f"  Approval orders.cold -> {NEW}.cold (approval reset: needs approving again)",
        f"  {verb} prod.analytics.orders.cold -> {NEW}.cold "
        f"(merged onto the target's proposed row: {what}; {RETIRED})",
    ]
    assert latest(store, NEW).state == state


def test_emitted_row_with_a_hold_under_it_merges_the_hold_too(env, cli_runner):
    """A hold under an emitted row's forced approval is carried, not dropped by the retire."""
    store = env
    seed(store, NEW)
    seed(store, OLD, HOLD, FORCE_APPROVE, EMIT)
    result = rekey_explicit(cli_runner, store)
    assert item_lines(result) == [
        line(
            "Emitted",
            "merged onto the target's proposed row: "
            f"its keep-alive hold, approval and emission; {RETIRED}",
        )
    ]
    rec = latest(store, NEW)
    assert rec.state == RecommendationState.EMITTED
    assert [e.action for e in rec.events[-3:]] == [
        DecisionAction.KEEP_ALIVE,
        DecisionAction.APPROVE,
        DecisionAction.EMIT,
    ]
    hold = live_keep_alive_hold(rec)
    assert hold is not None and hold.expires_at == HOLD_UNTIL


@pytest.mark.parametrize("hold", [False, True])
def test_emission_different_relation_not_carried(env, cli_runner, hold):
    """Different relation: emission not carried."""
    store = env
    seed_place(store, OLD, "db.sch.a", *((HOLD,) if hold else ()), FORCE_APPROVE, EMIT)
    seed_place(store, NEW, "db.sch.b")
    source = latest(store, OLD)
    result = rekey_explicit(cli_runner, store)
    detail = (
        "approval and emission not carried: the canonical row is for a different "
        "relation or source; "
        + ("merged onto the target's proposed row: its keep-alive hold; " if hold else "")
        + RETIRED
    )
    assert item_lines(result) == [line("Emitted", detail)]
    rec = latest(store, NEW)
    assert rec.state == (RecommendationState.REJECTED if hold else RecommendationState.PROPOSED)
    assert not {e.action for e in rec.events} & {DecisionAction.APPROVE, DecisionAction.EMIT}
    _assert_retired(store, source)


def test_emission_same_relation_carried(env, cli_runner):
    """Same known relation: the approval and emission still carry, line unchanged."""
    store = env
    seed_place(store, OLD, "db.sch.a", FORCE_APPROVE, EMIT)
    seed_place(store, NEW, "db.sch.a")
    source = latest(store, OLD)
    result = rekey_explicit(cli_runner, store)
    assert item_lines(result) == [
        line(
            "Emitted",
            f"merged onto the target's proposed row: its approval and emission; {RETIRED}",
        )
    ]
    rec = latest(store, NEW)
    assert rec.state == RecommendationState.EMITTED
    assert [e.action for e in rec.events[-2:]] == [DecisionAction.APPROVE, DecisionAction.EMIT]
    _assert_retired(store, source)

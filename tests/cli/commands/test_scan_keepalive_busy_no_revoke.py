# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A lock blip during the keep-alive check must not revoke approvals.

Scenario: scan1 proposes; approve 3
PRUNE columns; scan2 runs while a second connection holds BEGIN
EXCLUSIVE only during the first store-backed keep-alive read. The
guard short-circuit marks the rest not attempted (KEEP verdict,
store_busy), but the recommendation stage must not refresh their verdicts:
approvals stand, and the record still carries not_evaluated
keep_alive so emit refuses it.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from helpers import TESTS_DIR
from store_harness import SqliteStore

import dataprune.core.keep_alive.providers as providers_mod
from dataprune.cli.app import cli


@pytest.fixture
def demo_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPRUNE_ACTOR", "blip_tester")
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.2")
    monkeypatch.chdir(tmp_path)
    tree = TESTS_DIR.parent
    return {
        "config": str(tree / "dataprune.yml.example"),
        "store": str(tmp_path / "rec.db"),
        "tmp": tmp_path,
    }


def _scan(cli_runner, paths, track, expected_exit=0):
    # Returns (result, revoked_lines): stream reads stay in this
    # helper, since the stream guard only allows .stdout/.stderr on
    # direct cli_runner.invoke(...) results inside test functions.
    # A blip scan exits 1 (data-source failure), a clean scan exits 0.
    out = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--config",
            paths["config"],
            "--no-notify",
            "--store",
            paths["store"],
        ],
    )
    assert out.exit_code == expected_exit, out.stdout + out.stderr
    exported = cli_runner.invoke(
        cli,
        [
            "runs",
            "export",
            "--latest",
            "--store",
            paths["store"],
            "--output",
            str(paths["tmp"] / track),
        ],
    )
    assert exported.exit_code == 0, exported.output
    return out, [ln for ln in (out.stdout + out.stderr).splitlines() if "revoked" in ln.lower()]


def _targets(store_path):
    store = SqliteStore(store_path)
    try:
        prune = [r for r in store.list() if (r.scan_verdict or "").lower() == "prune"]
        assert len(prune) >= 3
        return prune[0].table, [r.column for r in prune][-3:]
    finally:
        store.close()


def _states(store_path, table, columns):
    store = SqliteStore(store_path)
    try:
        return {
            c: (lambda rec: rec.state.value if rec is not None else None)(
                store.get("duckdb", table, c)
            )
            for c in columns
        }
    finally:
        store.close()


def test_busy_keepalive_check_revokes_no_approvals(demo_paths, monkeypatch, cli_runner):
    paths = demo_paths
    _scan(cli_runner, paths, "runs1.jsonl")
    table, targets = _targets(paths["store"])
    store = SqliteStore(paths["store"])
    try:
        for c in targets:
            store.decide("duckdb", table, c, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    assert _states(paths["store"], table, targets) == {c: "approved" for c in targets}

    orig = providers_mod.DecisionKeepAliveProvider.is_keep_alive
    calls = {"n": 0}

    def blip(self, t, column):
        calls["n"] += 1
        if calls["n"] == 1:
            holder = sqlite3.connect("rec.db", timeout=0, isolation_level=None)
            holder.execute("BEGIN EXCLUSIVE")
            try:
                return orig(self, t, column)
            finally:
                holder.execute("ROLLBACK")
                holder.close()
        return orig(self, t, column)

    monkeypatch.setattr(providers_mod.DecisionKeepAliveProvider, "is_keep_alive", blip)
    _scan2, revoked = _scan(cli_runner, paths, "runs2.jsonl", expected_exit=1)
    assert revoked == []
    assert _states(paths["store"], table, targets) == {c: "approved" for c in targets}

    # The record still carries not_evaluated keep_alive, so emit refuses it.
    record = json.loads((paths["tmp"] / "runs2.jsonl").read_text().splitlines()[-1])
    assert record["not_evaluated"] == ["keep_alive"]
    emit = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            paths["store"],
        ],
    )
    assert emit.exit_code == 1
    assert "keep_alive" in emit.stdout + emit.stderr

    # A clean rescan restores the verdict but must not have revoked anything:
    # approvals stand throughout.
    _scan(cli_runner, paths, "runs3.jsonl")
    assert _states(paths["store"], table, targets) == {c: "approved" for c in targets}


def test_first_scan_blip_stores_keep_verdict(demo_paths, monkeypatch, cli_runner):
    """A blip on a fresh store still records KEEP for new rows.

    Not-attempted columns with no prior row have no approval to lose,
    so they record the card verdict (KEEP) instead of NULL: without
    it, approve without --force is wrongly accepted because the KEEP
    gate is skipped.
    """
    paths = demo_paths
    orig = providers_mod.DecisionKeepAliveProvider.is_keep_alive
    calls = {"n": 0}

    def blip(self, t, column):
        calls["n"] += 1
        if calls["n"] == 1:
            holder = sqlite3.connect("rec.db", timeout=0, isolation_level=None)
            holder.execute("BEGIN EXCLUSIVE")
            try:
                return orig(self, t, column)
            finally:
                holder.execute("ROLLBACK")
                holder.close()
        return orig(self, t, column)

    monkeypatch.setattr(providers_mod.DecisionKeepAliveProvider, "is_keep_alive", blip)
    _scan(cli_runner, paths, "runs1.jsonl", expected_exit=1)[0]
    assert calls["n"] >= 1
    conn = sqlite3.connect(paths["store"])
    try:
        total = conn.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
        nulls = conn.execute(
            "SELECT COUNT(*) FROM recommendations WHERE scan_verdict IS NULL"
        ).fetchone()[0]
    finally:
        conn.close()
    assert total > 0
    assert nulls == 0
    # user_id is KEEP in a clean scan; approve without --force is refused.
    # Every row is not-attempted after a first-call blip, so all cards
    # are KEEP: take the table from any row, not from prune rows.
    probe_store = SqliteStore(paths["store"])
    try:
        table = probe_store.list()[0].table
    finally:
        probe_store.close()
    approve = cli_runner.invoke(
        cli,
        [
            "approve",
            "--table",
            table,
            "--column",
            "user_id",
            "--reason",
            "ok",
            "--store",
            paths["store"],
        ],
    )
    assert approve.exit_code != 0
    assert "KEEP" in approve.stdout + approve.stderr
    assert "force" in (approve.stdout + approve.stderr).lower()
    # Emit of the blip record is still refused (not_evaluated keep_alive).
    emit = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            paths["store"],
        ],
    )
    assert emit.exit_code == 1
    assert "keep_alive" in emit.stdout + emit.stderr
    # A clean rescan keeps the KEEP verdict with nothing to revoke.
    _scan2, revoked = _scan(cli_runner, paths, "runs2.jsonl")
    assert revoked == []
    store = SqliteStore(paths["store"])
    try:
        rec = store.get("duckdb", table, "user_id")
        assert rec is not None and rec.state.value == "proposed"
        assert rec.scan_verdict == "keep"
    finally:
        store.close()


def test_raising_column_keeps_approval(demo_paths, monkeypatch, cli_runner):
    """The column whose OWN read hit the lock keeps its approval.

    Excluding the raising column from not_attempted (sorting
    skipped instead) would refresh its verdict to KEEP and revoke
    its approval, failing this test.
    """
    paths = demo_paths
    _scan(cli_runner, paths, "runs1.jsonl")[0]
    table, targets = _targets(paths["store"])
    target = targets[0]
    store = SqliteStore(paths["store"])
    try:
        store.decide("duckdb", table, target, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    orig = providers_mod.DecisionKeepAliveProvider.is_keep_alive
    hit = {"done": False}

    def blip(self, t, column):
        if column == target and not hit["done"]:
            hit["done"] = True
            holder = sqlite3.connect("rec.db", timeout=0, isolation_level=None)
            holder.execute("BEGIN EXCLUSIVE")
            try:
                return orig(self, t, column)
            finally:
                holder.execute("ROLLBACK")
                holder.close()
        return orig(self, t, column)

    monkeypatch.setattr(providers_mod.DecisionKeepAliveProvider, "is_keep_alive", blip)
    _scan2, revoked = _scan(cli_runner, paths, "runs2.jsonl", expected_exit=1)
    assert hit["done"] is True
    assert revoked == []
    store = SqliteStore(paths["store"])
    try:
        rec = store.get("duckdb", table, target)
        assert rec is not None and rec.state.value == "approved"
        assert rec.scan_verdict == "prune"
    finally:
        store.close()


def test_checked_keepalive_hold_still_supersedes(demo_paths, monkeypatch, cli_runner):
    """A hold found by a check that DID run still supersedes an approval.

    One approved column gets a store hold. The next clean scan's
    guard finds the hold, refreshes that column's verdict to KEEP, and
    revokes its approval — while the other approved columns stay
    APPROVED. The no-refresh path is only for checks that did not
    complete, not a blanket exemption from supersession.
    """
    paths = demo_paths
    _scan(cli_runner, paths, "runs1.jsonl")[0]
    table, targets = _targets(paths["store"])
    kept_on_request, *others = targets
    store = SqliteStore(paths["store"])
    try:
        for c in others:
            store.decide("duckdb", table, c, actor="u", action="approve", reason="ok")
        store.decide(
            "duckdb", table, kept_on_request, actor="u", action="keep_alive", reason="hold"
        )
        store.decide(
            "duckdb",
            table,
            kept_on_request,
            actor="u",
            action="approve",
            reason="ok",
            force=True,
        )
    finally:
        store.close()
    _scan2, revoked = _scan(cli_runner, paths, "runs2.jsonl")
    assert revoked != []
    assert _states(paths["store"], table, [kept_on_request]) == {kept_on_request: "proposed"}
    assert _states(paths["store"], table, others) == {c: "approved" for c in others}

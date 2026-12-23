# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Human approval and keep-alive flow end to end, via the CLI.

Every behaviour here is reached through a public entry point — ``dataprune
scan`` (propose), ``dataprune approve`` / ``reject`` / ``hold add`` /
``hold remove`` / ``reopen`` (decide), ``dataprune emit --store``
(approval gate) — or
through the store Protocol methods the pipeline itself calls
(``record_observation`` / ``decide``). Nothing pokes private helpers:
a test that reaches past the public surface proves nothing about whether a
user can reach the behaviour.

Scans use a tiny crafted dbt manifest (3 columns, milliseconds) instead of
the 500-column DuckDB demo (~15s): the propose path under test is identical,
only the adapter feeding it differs.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest import mock

import pytest
from helpers import fixture_path, make_run_record
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import (
    DecisionAction,
    IllegalTransitionError,
    RecommendationNotFoundError,
    RecommendationState,
    resolve_actor,
    schema_fingerprint_for_table,
)
from dataprune.core.runs import RunRecord
from dataprune.services.errors import DecisionInputError

TABLE = "orders"
UID = "model.test.orders"
COLUMNS = {"amount": "DECIMAL", "status": "VARCHAR", "customer_id": "BIGINT"}


def _write_manifest(tmp_path: Path, columns: dict[str, str] | None = None) -> Path:
    cols = columns if columns is not None else COLUMNS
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
                "relation_name": "db.sch.orders",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": "orders",
                "columns": {
                    name: {"name": name, "data_type": dtype} for name, dtype in cols.items()
                },
                "depends_on": {"nodes": []},
                "compiled_code": "select 1",
            },
        },
        "child_map": {},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _scan(tmp_path: Path, manifest: Path) -> Path:
    """Run a CLI scan that proposes into a fresh store; return the store path."""
    store = tmp_path / "dataprune.db"
    runner = StrictCliRunner()
    result = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            TABLE,
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    assert store.exists()
    return store


def _decide(
    store: Path,
    action: str,
    column: str,
    reason: str,
    force: bool = False,
):
    runner = StrictCliRunner()
    argv = {"hold-add": ["hold", "add"], "hold-remove": ["hold", "remove"]}.get(action, [action])
    args = [*argv, "--table", UID, "--column", column, "--reason", reason, "--store", str(store)]
    if force:
        args += ["--force"]
    return runner.invoke(cli, args)


def _clean_record(prunable: list[str], **kwargs) -> RunRecord:
    kwargs.setdefault("run_id", "run_approval_gate")
    # A real scan resolves the relation from the manifest and
    # records that manifest; synthetic records carry both so emit
    # can confirm dbt builds the model.
    kwargs.setdefault("relation_name", "prod.analytics.orders")
    if "adapter_data" not in kwargs:
        manifest = Path.cwd() / "manifest.json"
        if not manifest.is_file():
            manifest = _write_manifest(Path.cwd())
        kwargs["adapter_data"] = {"manifest": str(manifest), "adapter_type": "duckdb"}
    return make_run_record(prunable, table=UID, adapter="dbt", discovered=3, **kwargs)


# --- scan proposes (recommendation identity + evidence refs) ---


def test_scan_proposes_recommendations_via_cli(tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    store_path = _scan(tmp_path, manifest)

    store = SqliteStore(store_path)
    try:
        recs = store.list(table=UID)
        assert sorted(r.column for r in recs) == sorted(COLUMNS)
        for rec in recs:
            assert rec.state == RecommendationState.PROPOSED
            assert rec.adapter == "dbt"
            assert rec.schema_fingerprint  # pinned to the scanned schema
            assert rec.run_id  # durable link back to tracking history
            # Evidence reference: the run that produced it, and the tree it ran on.
            assert rec.events and rec.events[0].action == DecisionAction.PROPOSE
    finally:
        store.close()


def test_fingerprint_is_order_insensitive_but_type_sensitive():
    assert schema_fingerprint_for_table(
        {"a": "INT", "b": "VARCHAR"},
    ) == schema_fingerprint_for_table(
        {"b": "VARCHAR", "a": "INT"},
    )
    assert schema_fingerprint_for_table({"a": "INT"}) != schema_fingerprint_for_table(
        {"a": "BIGINT"},
    )
    assert schema_fingerprint_for_table({"a": "INT"}) != schema_fingerprint_for_table(
        {"a": "INT", "b": "VARCHAR"},
    )
    # Unknown types still pin the inventory instead of erroring.
    assert schema_fingerprint_for_table({"a": None})


# --- dropped and re-added column is a NEW recommendation ---


def test_dropped_and_readded_column_is_new_recommendation(tmp_path: Path):
    """Same fingerprint after an absence must not resume the old decision.

    Staged through the store Protocol (the entry point the pipeline calls):
    schema evolution between scans cannot be staged through the demo
    adapters' fixed synthetic schemas, so the observation rounds are driven
    directly — no private helpers involved.
    """
    store = SqliteStore(tmp_path / "rec.db")
    try:
        fp = schema_fingerprint_for_table({"a": "INT", "b": "INT"})
        first = store.record_observation(
            "duckdb",
            "t",
            {"a": "INT", "b": "INT"},
            schema_fingerprint=fp,
            run_id="run1",
        )
        old_a = next(r for r in first if r.column == "a")
        store.decide("duckdb", "t", "a", actor="owner", action="approve", reason="looks dead")

        # Column a is dropped: one scan observes only b.
        store.record_observation(
            "duckdb",
            "t",
            {"b": "INT"},
            schema_fingerprint=schema_fingerprint_for_table({"b": "INT"}),
            run_id="run2",
        )

        # Column a is re-added with a byte-identical schema: same fingerprint.
        third = store.record_observation(
            "duckdb",
            "t",
            {"a": "INT", "b": "INT"},
            schema_fingerprint=fp,
            run_id="run3",
        )
        new_a = next(r for r in third if r.column == "a")
        assert new_a.id != old_a.id
        assert new_a.generation == old_a.generation + 1
        assert new_a.state == RecommendationState.PROPOSED
        # The old decision is history, not resumed and not destroyed.
        generations = [r.generation for r in store.list(table="t") if r.column == "a"]
        assert sorted(generations) == [0, 1]
    finally:
        store.close()


def test_changed_schema_is_new_recommendation(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        v1 = schema_fingerprint_for_table({"a": "INT"})
        v2 = schema_fingerprint_for_table({"a": "BIGINT"})
        r1 = store.propose("duckdb", "t", "a", schema_fingerprint=v1, run_id="run1")
        r2 = store.propose("duckdb", "t", "a", schema_fingerprint=v2, run_id="run2")
        assert r1.id != r2.id
        assert r2.generation == 1
        # Same schema re-scanned is idempotent: no new row, state kept.
        r3 = store.propose("duckdb", "t", "a", schema_fingerprint=v2, run_id="run3")
        assert r3.id == r2.id
    finally:
        store.close()


# --- decisions via CLI: actor, transitions, audit ---


def test_approve_reject_reversal_via_cli(tmp_path: Path):
    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    actor = resolve_actor()
    assert actor

    approved = _decide(store_path, "approve", "amount", "owner confirmed unused")
    assert approved.exit_code == 0, approved.output
    assert "approved" in approved.output and actor in approved.output

    store = SqliteStore(store_path)
    try:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert rec.events[-1].actor == actor
        assert rec.events[-1].reason == "owner confirmed unused"

        # Reversal is a new event, not an edit.
        rejected = _decide(store_path, "reject", "amount", "found a nightly export")
        assert rejected.exit_code == 0, rejected.output
        rec2 = store.get("dbt", UID, "amount")
        assert rec2 is not None and rec2.state == RecommendationState.REJECTED
        assert len(rec2.events) == 3  # propose, approve, reject
        assert [e.action for e in rec2.events] == [
            DecisionAction.PROPOSE,
            DecisionAction.APPROVE,
            DecisionAction.REJECT,
        ]
    finally:
        store.close()


def test_illegal_transition_fails_via_cli(tmp_path: Path):
    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    first = _decide(store_path, "approve", "amount", "yes")
    assert first.exit_code == 0, first.output
    # Approving an approved recommendation is illegal: raise, don't silently pass.
    second = _decide(store_path, "approve", "amount", "yes again")
    assert second.exit_code != 0
    assert "cannot approve" in second.output


def test_illegal_transitions_raise(tmp_path: Path):
    store = SqliteStore(tmp_path / "rec.db")
    try:
        fp = schema_fingerprint_for_table({"a": "INT"})
        store.propose("duckdb", "t", "a", schema_fingerprint=fp, run_id="run1")
        # Proposed -> emitted skips approval: illegal.
        with pytest.raises(IllegalTransitionError):
            store.decide("duckdb", "t", "a", actor="u", action="emit", reason="skip")
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        # Approving an approved recommendation: illegal.
        with pytest.raises(IllegalTransitionError):
            store.decide("duckdb", "t", "a", actor="u", action="approve", reason="again")
        store.decide("duckdb", "t", "a", actor="u", action="emit", reason="emitted")
        # Emitted is terminal for human decisions, but re-recording EMIT
        # is an idempotent no-op (stays EMITTED) so repeated emits never raise.
        with pytest.raises(IllegalTransitionError):
            store.decide("duckdb", "t", "a", actor="u", action="approve", reason="changed mind")
        re_emitted = store.decide(
            "duckdb",
            "t",
            "a",
            actor="u",
            action="emit",
            reason="emitted again",
        )
        assert re_emitted.state == RecommendationState.EMITTED
        # Unknown column: not found, not a transition.
        with pytest.raises(RecommendationNotFoundError):
            store.decide("duckdb", "t", "nope", actor="u", action="approve", reason="x")
        # Unsigned decisions are not audit. The store raises its own
        # bare refusal; the service layer's typed refusal is its own type.
        with pytest.raises(ValueError):
            store.decide("duckdb", "t", "a", actor="u", action="reject", reason="  ")
        from dataprune.errors import DataPruneError

        assert isinstance(DecisionInputError("x"), DataPruneError)
        assert not isinstance(DecisionInputError("x"), ValueError)
    finally:
        store.close()


def test_actor_flag_names_the_actor(tmp_path: Path):
    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    runner = StrictCliRunner()

    result = runner.invoke(cli, ["approve", "--help"])
    assert result.exit_code == 0
    assert "--actor" in result.output

    decided = runner.invoke(
        cli,
        [
            "approve",
            "--table",
            UID,
            "--column",
            "amount",
            "--reason",
            "x",
            "--store",
            str(store_path),
            "--actor",
            "ceo",
        ],
    )
    assert decided.exit_code == 0, decided.output
    shown = runner.invoke(
        cli,
        ["history", "--table", UID, "--column", "amount", "--store", str(store_path)],
    )
    assert shown.exit_code == 0, shown.output
    assert "ceo" in shown.output

    # The env var still works when no flag is given.
    import os

    os.environ["DATAPRUNE_ACTOR"] = "ci-bot"
    try:
        assert resolve_actor() == "ci-bot"
    finally:
        del os.environ["DATAPRUNE_ACTOR"]


# --- hold flow ---


def test_hold_add_decision_blocks_emit(tmp_path: Path):
    store_path = _scan(tmp_path, _write_manifest(tmp_path))

    result = _decide(store_path, "hold-add", "amount", "needed for Q2")
    assert result.exit_code == 0, result.output

    store = SqliteStore(store_path)
    try:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.REJECTED
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE
    finally:
        store.close()

    # Emit-level protection: a clean record still withholds the kept column.
    from helpers import seed_run

    seed_run(store_path, _clean_record(["amount", "status"]))
    runner = StrictCliRunner()
    emitted = runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert emitted.exit_code != 0, emitted.output
    assert "DROP COLUMN" not in emitted.output.upper()
    assert "amount" in emitted.output  # named as withheld, not emitted


def test_hold_add_database_failure_records_nothing(tmp_path: Path, cli_runner):
    store_path = _scan(tmp_path, _write_manifest(tmp_path))

    # Storage-boundary injection: the decide record fails at the
    # backend event append, so nothing is recorded. The failure
    # takes the shape the backend raises there (a sqlite3 error,
    # translated to a store error the command refuses cleanly).
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    with mock.patch.object(
        SqliteDecisionTx,
        "append_event",
        side_effect=sqlite3.OperationalError("disk I/O error"),
    ):
        result = cli_runner.invoke(
            cli,
            [
                "hold",
                "add",
                "--table",
                UID,
                "--column",
                "amount",
                "--reason",
                "needed for Q2",
                "--store",
                str(store_path),
            ],
        )

    assert result.exit_code == 1
    assert "could not be read: disk I/O error" in result.stderr
    with SqliteStore(store_path) as store:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED


def test_hold_add_retry_replays_without_duplicate_history(tmp_path: Path):
    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    args = (store_path, "hold-add", "amount", "needed for Q2")

    assert _decide(*args).exit_code == 0
    replayed = _decide(*args)
    assert replayed.exit_code == 0, replayed.output
    assert "already recorded" in replayed.output
    assert "projection" not in replayed.output
    with SqliteStore(store_path) as store:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None
        assert [event.action for event in rec.events] == [
            DecisionAction.PROPOSE,
            DecisionAction.KEEP_ALIVE,
        ]


def test_scan_uses_store_keep_alive_without_a_tag_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    manifest = _write_manifest(tmp_path)
    store_path = _scan(tmp_path, manifest)
    with SqliteStore(store_path) as store:
        store.decide(
            "dbt",
            UID,
            "amount",
            actor="owner",
            action=DecisionAction.KEEP_ALIVE,
            reason="needed for Q2",
        )

    monkeypatch.chdir(tmp_path)
    report = tmp_path / "report.md"
    result = StrictCliRunner().invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--adapter-option",
            f"manifest={str(manifest)}",
            "--no-notify",
            "--store",
            str(store_path),
            "--output",
            str(report),
        ],
    )

    assert result.exit_code == 0, f"scan failed: {result.output}\n{result.exception}"
    assert not (tmp_path / "holds.json").exists()
    markdown = report.read_text()
    assert "### amount — keep" in markdown
    assert "keep-alive tag present" in markdown


def test_reopen_returns_keep_alive_decision_to_review(tmp_path: Path, monkeypatch):
    """Audited keep-alive has an undo: reopen returns it to review.

    The store decision is canonical — the column stays protected until a reversal
    event returns it to PROPOSED. Before reopen existed, a mistaken
    keep-alive (e.g. a far-future expiry typo) had no user-facing
    undo: approve would have marked the column approved-for-removal
    instead of back to review.
    """
    monkeypatch.chdir(tmp_path)
    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    ok = _decide(store_path, "hold-add", "amount", "contract hold")
    assert ok.exit_code == 0, ok.output
    with SqliteStore(store_path) as store:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.REJECTED
        assert rec.events[-1].action == DecisionAction.KEEP_ALIVE

    reopened = _decide(store_path, "reopen", "amount", "contract ended")
    assert reopened.exit_code == 0, reopened.output
    with SqliteStore(store_path) as store:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        assert rec.events[-1].action == DecisionAction.REOPEN

    # Reopen from PROPOSED is a no-op rejection, not a silent duplicate event.
    again = _decide(store_path, "reopen", "amount", "already back")
    assert again.exit_code != 0


def test_reopen_ambiguous_table_refuses(tmp_path: Path, monkeypatch):
    """An ambiguous typed spelling refuses at reopen instead of reporting not found."""
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "store.db"
    with SqliteStore(store):
        pass
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(
        f"adapter:\n  type: dbt\n  manifest: {fixture_path('dbt_manifest.json')}\n",
        encoding="utf-8",
    )
    runner = StrictCliRunner()
    result = runner.invoke(
        cli,
        [
            "reopen",
            "--adapter",
            "dbt",
            "--table",
            "orders",
            "--column",
            "cold",
            "--reason",
            "x",
            "--config",
            str(cfg),
            "--store",
            str(store),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "ambiguous" in result.output


def test_hold_add_needs_table_column_reason(tmp_path: Path):
    runner = StrictCliRunner()
    missing = runner.invoke(cli, ["hold", "add", "--table", UID])
    assert missing.exit_code != 0


# --- approval gate on emission ---


def test_approved_but_evidence_failing_does_not_emit(tmp_path: Path):
    """Approval is ADDITIONAL, never a replacement: failing evidence gates win."""
    from helpers import seed_run

    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    failing = RunRecord(
        run_id="run_seeded",
        recorded_at="2026-09-10T00:00:00+00:00",
        table=UID,
        adapter="dbt",
        funnel={"discovered": 3, "final_prunable": 1},
        prunable=["amount"],
        halted=False,
        halt_reason=None,
        warnings={"lineage": "lineage guard disabled — lineage NOT EVALUATED"},
        not_evaluated=["lineage"],
        relation_name="db.sch.orders",
    )
    seed_run(store_path, failing)
    ok = _decide(store_path, "approve", "amount", "owner confirmed")
    assert ok.exit_code == 0, ok.output

    runner = StrictCliRunner()
    for fmt in ("ddl", "cleanup-list"):
        emitted = runner.invoke(
            cli,
            [
                "emit",
                "--format",
                fmt,
                "--store",
                str(store_path),
            ],
        )
        assert emitted.exit_code != 0, emitted.output
        assert "lineage" in emitted.output.lower()
        assert "DROP COLUMN" not in emitted.output.upper()
    shown = runner.invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert shown.exit_code != 0, shown.output
    assert "lineage" in shown.output.lower()
    assert "DROP COLUMN" not in shown.output.upper()


def test_approval_gates_emit_partially(tmp_path: Path):
    """Clean evidence + one approval: only the approved column emits."""
    from helpers import seed_run

    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    seed_run(
        store_path,
        _clean_record(["amount", "status"], run_id="run_seeded"),
    )
    ok = _decide(store_path, "approve", "amount", "owner confirmed")
    assert ok.exit_code == 0, ok.output

    runner = StrictCliRunner()
    emitted = runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert emitted.exit_code == 0, emitted.output
    assert emitted.output.upper().count("DROP COLUMN") == 1
    assert "amount" in emitted.output
    assert "Withheld pending approval" in emitted.output


def test_emit_records_emit_and_second_emit_skips_emitted(tmp_path: Path):
    """Emit IS the emission event: first emit moves APPROVED->EMITTED.

    A second emit of the same record must not raise — an EMITTED column
    prints no DDL, is listed in a comment instead, stays EMITTED, and
    adds no new event.
    """
    from helpers import seed_run

    store_path = _scan(tmp_path, _write_manifest(tmp_path))
    seed_run(
        store_path,
        _clean_record(["amount"], run_id="run_seeded"),
    )
    ok = _decide(store_path, "approve", "amount", "owner confirmed")
    assert ok.exit_code == 0, ok.output

    runner = StrictCliRunner()
    args = [
        "emit",
        "--format",
        "ddl",
        "--store",
        str(store_path),
    ]
    first = runner.invoke(cli, args)
    assert first.exit_code == 0, first.output
    assert "DROP COLUMN" in first.output.upper()

    store = SqliteStore(store_path)
    try:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.EMITTED
        emit_events = [e for e in rec.events if e.action == DecisionAction.EMIT]
        assert len(emit_events) == 1
    finally:
        store.close()

    second = runner.invoke(cli, args)
    assert second.exit_code == 0, second.output
    assert "DROP COLUMN" not in second.output.upper()
    assert "Already emitted (" in second.output
    assert "amount — pass --include-emitted to reprint" in second.output

    store = SqliteStore(store_path)
    try:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.EMITTED
        emit_events = [e for e in rec.events if e.action == DecisionAction.EMIT]
        assert len(emit_events) == 1
    finally:
        store.close()


def test_emit_without_store_is_usage_error(tmp_path: Path, cli_runner):
    """Emit without a store refuses (exit 2), for ddl and cleanup-list."""
    for fmt in ("ddl", "cleanup-list"):
        refused = cli_runner.invoke(cli, ["emit", "--format", fmt])
        assert refused.exit_code == 2, refused.stdout + refused.stderr
        assert refused.stdout == ""
        assert "emit requires a store" in refused.stderr
        assert "DROP COLUMN" not in refused.stderr.upper()
    # An explicitly empty store is missing, not a silent default.
    empty = cli_runner.invoke(
        cli,
        ["emit", "--format", "ddl", "--store", ""],
    )
    assert empty.exit_code == 2, empty.stdout + empty.stderr
    assert empty.stdout == ""
    assert "emit requires a store" in empty.stderr


# --- scan verdict recorded with proposals; approve on KEEP needs --force ---


def _write_manifest_with_consumer(tmp_path: Path) -> Path:
    """orders.amount read by a downstream model -> KEEP verdict for amount."""
    manifest = {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json"},
        "nodes": {
            "model.test.orders": {
                "unique_id": "model.test.orders",
                "name": "orders",
                "resource_type": "model",
                "package_name": "test",
                "schema": "analytics",
                "database": "prod",
                "alias": "orders",
                "columns": {n: {"name": n} for n in ("amount", "status")},
                "depends_on": {"nodes": []},
                "compiled_code": "select amount, status from upstream",
            },
            "model.test.summary": {
                "unique_id": "model.test.summary",
                "name": "summary",
                "resource_type": "model",
                "columns": {"amount": {"name": "amount"}},
                "depends_on": {"nodes": ["model.test.orders"]},
                "compiled_code": "select amount from orders",
            },
        },
        "child_map": {"model.test.orders": ["model.test.summary"]},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_scan_records_verdict_with_each_proposal(tmp_path: Path):
    review_store = _scan(tmp_path, _write_manifest(tmp_path))
    with SqliteStore(review_store) as store:
        rec = store.get("dbt", UID, "amount")
        assert rec is not None and rec.scan_verdict == "review"

    keep_store = tmp_path / "keep.db"
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--adapter-option",
            f"manifest={str(_write_manifest_with_consumer(tmp_path))}",
            "--no-notify",
            "--store",
            str(keep_store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output
    with SqliteStore(keep_store) as store:
        kept = store.get("dbt", UID, "amount")
        assert kept is not None and kept.scan_verdict == "keep"


def test_approve_on_keep_verdict_refuses_without_force(tmp_path: Path):
    store = tmp_path / "dataprune.db"
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--adapter-option",
            f"manifest={str(_write_manifest_with_consumer(tmp_path))}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output

    refused = _decide(store, "approve", "amount", "looks unused to me")
    assert refused.exit_code != 0
    assert "Refusing to approve" in refused.output
    assert "KEEP" in refused.output
    assert "--force" in refused.output
    with SqliteStore(store) as s:
        rec = s.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.PROPOSED

    forced = _decide(store, "approve", "amount", "owner override", force=True)
    assert forced.exit_code == 0, forced.output
    assert "KEEP scan verdict" in forced.output
    with SqliteStore(store) as s:
        rec = s.get("dbt", UID, "amount")
        assert rec is not None and rec.state == RecommendationState.APPROVED


def test_reject_and_keep_alive_on_keep_verdict_unchanged(tmp_path: Path):
    """Only approve is gated on the verdict; reject/keep-alive never need --force."""
    store = tmp_path / "dataprune.db"
    runner = StrictCliRunner()
    scanned = runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "dbt",
            "--table",
            UID,
            "--adapter-option",
            f"manifest={str(_write_manifest_with_consumer(tmp_path))}",
            "--no-notify",
            "--store",
            str(store),
        ],
    )
    assert scanned.exit_code == 0, scanned.output

    rejected = _decide(store, "reject", "amount", "still used")
    assert rejected.exit_code == 0, rejected.output

    kept = _decide(
        store,
        "hold-add",
        "status",
        "protect",
    )
    assert kept.exit_code == 0, kept.output


def test_verdict_absent_for_pre_verdict_stores(tmp_path: Path):
    """Recommendations proposed without a verdict read back as None and
    approve without --force, as before."""
    store_path = tmp_path / "recs.db"
    with SqliteStore(store_path) as store:
        rec = store.propose("duckdb", "t", "a", schema_fingerprint="fp", run_id="run1")
        assert rec.scan_verdict is None

    runner = StrictCliRunner()
    approved = runner.invoke(
        cli,
        ["approve", "--table", "t", "--column", "a", "--reason", "ok", "--store", str(store_path)],
    )
    assert approved.exit_code == 0, approved.output


def test_illegal_transition_error_is_a_typed_internal_error() -> None:
    """An illegal decision transition is an internal error, never ValueError."""
    from dataprune.core.recommendations import IllegalTransitionError
    from dataprune.errors import DataPruneError

    assert issubclass(IllegalTransitionError, DataPruneError)
    assert not issubclass(IllegalTransitionError, ValueError)

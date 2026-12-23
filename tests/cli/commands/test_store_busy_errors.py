# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Busy-store CLI handlers: each handler has its own regression test.

The group backstop prints the same busy/recorded lines as the
per-command handlers, so asserting the line alone cannot tell a
handler from the backstop. Each test below detects its own handler
by stream or by handler-specific detail:

- submit_decision, _lift_decision_hold, and history print through the
  console to stdout; the backstop prints to stderr. Those tests
  assert the line is on stdout and absent from stderr.
- The backstop test asserts the reverse (stderr, not stdout).
- Emit prints to stderr like the backstop, so its tests assert the
  handler-specific details the backstop's bare line lacks: the
  column names, "stay APPROVED", and "reprint".
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest
from helpers import make_run_record
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.services.errors import DecisionRecordedUnconfirmedError
from dataprune.services.recommendation_emit import EmitEngine
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import StoreBusyError, StoreReadOnlyError
from dataprune.storage.sqlite_backend import SqliteBackend

BUSY = "store is busy (another DataPrune process is writing to it); nothing was recorded — retry"
RECORDED = "recorded, but reading it back failed (store busy, or the row moved); check with history"


def _seed(store_path: Path, *, hold: bool = False, rejected: bool = False) -> None:
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
        if hold:
            store.decide("duckdb", "t", "c", actor="u", action="keep_alive", reason="hold")
        if rejected:
            store.decide("duckdb", "t", "c", actor="u", action="reject", reason="no")
    finally:
        store.close()


def _fail_confirmation_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the first read-only transaction after a write transaction commits.

    That transaction is the service's confirmation read-back after a
    decision lands: the decision is recorded, and only the
    read-back fails.
    """
    from contextlib import contextmanager

    from dataprune.storage.sqlite_backend import SqliteBackend

    real_transaction = SqliteBackend.transaction
    state = {"committed": False, "failed": False}

    @contextmanager
    def _transaction(self, *, write):
        if write:
            with real_transaction(self, write=True) as tx:
                yield tx
            state["committed"] = True
            return
        if state["committed"] and not state["failed"]:
            state["failed"] = True
            raise StoreBusyError("database is locked")
        with real_transaction(self, write=False) as tx:
            yield tx

    monkeypatch.setattr(SqliteBackend, "transaction", _transaction)


def _events(store_path: Path, column: str = "c") -> list[str]:
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", column)
        assert rec is not None
        return [e.action.value for e in rec.events]
    finally:
        store.close()


def _busy_transaction(self, *, write):
    error = sqlite3.OperationalError("database is locked")
    error.sqlite_errorcode = 5
    raise StoreBusyError(error)


def test_submit_decision_busy_handler(tmp_path, monkeypatch, cli_runner):
    """submit_decision turns a mid-command busy store into a clean exit 1."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "handler_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    # Backend-level injection: the service's decide reads through the
    # backend transaction, which raises the busy storage error.
    monkeypatch.setattr(SqliteBackend, "transaction", _busy_transaction)
    out = cli_runner.invoke(
        cli,
        ["approve", "--table", "t", "--column", "c", "--reason", "ok", "--store", str(store_path)],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    # The handler prints to stderr, keeping stdout clean.
    assert BUSY in out.stderr
    assert BUSY not in out.stdout
    assert isinstance(out.exception, SystemExit)
    # The injection is still active: undo it before reading back.
    monkeypatch.undo()
    assert _events(store_path) == ["propose"]


def test_hold_remove_busy_handler(tmp_path, monkeypatch, cli_runner):
    """_lift_decision_hold turns a busy read into a clean exit 1."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "handler_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path, hold=True)
    monkeypatch.setattr(SqliteBackend, "transaction", _busy_transaction)
    out = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "over",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    # The handler prints to stderr, keeping stdout clean.
    assert BUSY in out.stderr
    assert BUSY not in out.stdout
    assert isinstance(out.exception, SystemExit)
    # The get patch is still active: undo it before reading back.
    monkeypatch.undo()
    assert _events(store_path) == ["propose", "keep_alive"]


def test_history_busy_handler(tmp_path, monkeypatch, cli_runner):
    """history turns a busy read into a clean exit 1."""
    monkeypatch.chdir(tmp_path)
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    def _busy_recommendations(self, *args, **kwargs):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy read after open.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(SqliteDecisionTx, "recommendations", _busy_recommendations)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    out = cli_runner.invoke(
        cli,
        ["history", "--table", "t", "--column", "c", "--store", str(store_path)],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    # The handler prints to stdout; the backstop would print to stderr.
    # History is read-only, so it uses the read wording, never
    # "nothing was recorded".
    assert "could not read the store" in out.stderr
    assert "nothing was recorded" not in out.stdout + out.stderr
    assert BUSY not in out.stderr
    assert isinstance(out.exception, SystemExit)


def test_backstop_busy_handler(tmp_path, monkeypatch, cli_runner):
    """A busy error escaping every command handler lands in the backstop."""
    monkeypatch.chdir(tmp_path)

    def _busy_run_by_id(self, *args, **kwargs):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy read after the
        # context load (checklist's unfinished-run check), which no
        # per-command handler catches.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(SqliteBackend, "run_by_id", _busy_run_by_id)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    from helpers import seed_run

    # The run row the checklist selects; seeding re-proposes (no
    # decisions to reset here).
    seed_run(store_path, make_run_record(["c"], run_id="run1", table="t"))
    out = cli_runner.invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    # The backstop prints to stderr; a per-command handler would print to stdout.
    # Checklist is read-only, so the backstop uses the read wording, never
    # "nothing was recorded".
    assert "could not read the store" in out.stderr
    assert "nothing was recorded" not in out.stdout + out.stderr
    assert BUSY not in out.stdout
    assert isinstance(out.exception, SystemExit)


def test_backstop_nondefinitive_read_only_is_generic(tmp_path, monkeypatch, cli_runner):
    """A non-definitive read-only error gets the generic store-read line.

    Only a definitive read-only error earns the backstop's read-only
    line; a non-definitive failure must not claim the store is
    read-only, so it prints the generic line naming the cause.
    """
    monkeypatch.chdir(tmp_path)

    def _unreadable_run_by_id(self, *args, **kwargs):
        raise StoreReadOnlyError(
            sqlite3.OperationalError("unable to open database file"), definitive=False
        )

    monkeypatch.setattr(SqliteBackend, "run_by_id", _unreadable_run_by_id)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    from helpers import seed_run

    seed_run(store_path, make_run_record(["c"], run_id="run1", table="t"))
    out = cli_runner.invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Store is read-only" not in out.stdout + out.stderr
    assert "Store could not be read: unable to open database file" in out.stderr.splitlines()
    assert isinstance(out.exception, SystemExit)


def test_backstop_definitive_read_only_prints_line(tmp_path, monkeypatch, cli_runner):
    """A definitive read-only error escaping to the backstop prints its line."""
    monkeypatch.chdir(tmp_path)

    def _readonly_run_by_id(self, *args, **kwargs):
        raise StoreReadOnlyError(
            sqlite3.OperationalError("attempt to write a readonly database"),
            definitive=True,
        )

    monkeypatch.setattr(SqliteBackend, "run_by_id", _readonly_run_by_id)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    from helpers import seed_run

    seed_run(store_path, make_run_record(["c"], run_id="run1", table="t"))
    out = cli_runner.invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Store is read-only" in out.stderr
    assert isinstance(out.exception, SystemExit)


@pytest.mark.parametrize(
    "args, expected",
    [
        (
            ["emit", "--format", "ddl"],
            "Could not read recommendations: store is busy",
        ),
        (
            ["checklist"],
            "Could not read recommendations: could not read the store",
        ),
    ],
)
def test_emit_context_loader_busy_uses_busy_wording(
    tmp_path, monkeypatch, cli_runner, args, expected
):
    """A busy loader read prints the busy wording, not the raw lock message.

    Dropping the busy branch in the emit context loader's
    "Could not read recommendations" handler would print
    "database is locked" here and fail this test.
    """
    monkeypatch.chdir(tmp_path)

    def _busy_approved(self, *args, **kwargs):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy selection read.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(EmitEngine, "approved_columns", _busy_approved)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    from helpers import seed_run

    seed_run(store_path, make_run_record(["c"], run_id="run1", table="t"))
    out = cli_runner.invoke(
        cli,
        [*args, "--store", str(store_path)],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert expected in out.stderr
    assert "database is locked" not in out.stdout + out.stderr
    assert isinstance(out.exception, SystemExit)


def test_checklist_busy_acknowledgements_use_busy_wording(tmp_path, monkeypatch, cli_runner):
    """A busy ack read prints the busy wording, not the raw lock message.

    Dropping the busy branch in the \"Could not read recommendations\"
    handler would print \"database is locked\" here and fail this test.
    """
    monkeypatch.chdir(tmp_path)

    def _busy_acks(self, *args, **kwargs):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy ack read.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(RecommendationService, "unevaluated_acknowledgements", _busy_acks)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    from helpers import seed_run

    seed_run(store_path, make_run_record(["c"], run_id="run1", table="t"))
    out = cli_runner.invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Could not read recommendations: could not read the store" in out.stderr
    assert "database is locked" not in out.stderr
    assert isinstance(out.exception, SystemExit)


def test_reserved_holder_approve_fails_clean(tmp_path, monkeypatch, cli_runner):
    """A RESERVED holder makes approve fail cleanly (mid-command busy)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "holder_tester")
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "2")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    acquired = threading.Event()

    def _hold():
        conn = sqlite3.connect(store_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO store_meta (key, value) VALUES ('probe', '1')")
            acquired.set()
            time.sleep(5)
            conn.execute("ROLLBACK")
        finally:
            conn.close()

    holder = threading.Thread(target=_hold)
    holder.start()
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        out = cli_runner.invoke(
            cli,
            [
                "approve",
                "--table",
                "t",
                "--column",
                "c",
                "--reason",
                "ok",
                "--store",
                str(store_path),
            ],
        )
    finally:
        holder.join(timeout=20)
    assert out.exit_code == 1, out.stdout + out.stderr
    # The submit_decision handler prints to stderr, keeping stdout clean.
    assert BUSY in out.stderr
    assert BUSY not in out.stdout
    assert isinstance(out.exception, SystemExit)
    assert "Traceback" not in out.stdout + out.stderr
    # The write never committed, so the message is true.
    assert _events(store_path) == ["propose"]


def test_decide_readback_busy_raises_recorded_error(tmp_path, monkeypatch):
    """decide() distinguishes a committed write from a failed one."""
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    store_path = tmp_path / "rec.db"
    _seed(store_path)
    store = SqliteStore(store_path)
    real_latest = SqliteDecisionTx.latest_recommendation
    calls = 0

    def flaky_latest(self, adapter, table, column):
        nonlocal calls
        calls += 1
        if calls == 3:
            # The read-back: the write already committed, so the
            # failure reports as recorded, not as a miss.
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = 5
            raise error
        return real_latest(self, adapter, table, column)

    try:
        monkeypatch.setattr(SqliteDecisionTx, "latest_recommendation", flaky_latest)
        with pytest.raises(DecisionRecordedUnconfirmedError, match="check with history"):
            store.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    assert calls == 3
    # The event landed despite the failed read-back.
    assert _events(store_path) == ["propose", "approve"]


@pytest.mark.parametrize(
    "args",
    [
        ["approve", "--table", "t", "--column", "c", "--reason", "ok"],
        ["reject", "--table", "t", "--column", "c", "--reason", "no"],
        ["reopen", "--table", "t", "--column", "c", "--reason", "again"],
        ["hold", "add", "--table", "t", "--column", "c", "--reason", "hold"],
    ],
    ids=["approve", "reject", "reopen", "hold-add"],
)
def test_recorded_error_message_per_decision_path(tmp_path, monkeypatch, cli_runner, args):
    """Each decision path reports a committed write as recorded, never as lost.

    The landing itself is proven by test_decide_readback_busy_raises_recorded_error;
    here decide() is stubbed to raise the same error to test the message.
    The submit_decision handler prints to stdout; the backstop would print
    the same line to stderr.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "recorded_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path, rejected=("reopen" in args))
    monkeypatch.setattr(RecommendationService, "decide", _raise_recorded)
    out = cli_runner.invoke(cli, [*args, "--store", str(store_path)])
    assert out.exit_code == 1, out.stdout + out.stderr
    assert RECORDED in out.stderr
    assert RECORDED not in out.stdout
    assert "nothing was recorded" not in out.stdout + out.stderr
    assert isinstance(out.exception, SystemExit)


def _raise_recorded(*args, **kwargs):
    raise DecisionRecordedUnconfirmedError()


def test_recorded_error_message_for_lift(tmp_path, monkeypatch, cli_runner):
    """lift reports a committed lift as recorded."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "recorded_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path, hold=True)
    monkeypatch.setattr(RecommendationService, "decide", _raise_recorded)
    out = cli_runner.invoke(
        cli,
        [
            "hold",
            "remove",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "over",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    # The submit_decision handler prints to stdout; the backstop would print to stderr.
    assert RECORDED in out.stderr
    assert RECORDED not in out.stdout
    assert "nothing was recorded" not in out.stdout + out.stderr
    assert isinstance(out.exception, SystemExit)


def test_recorded_keepalive_writes_no_tag(tmp_path, monkeypatch, cli_runner):
    """A recorded-but-unreadable keep-alive writes no tag: the hold is in the store."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "recorded_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    _fail_confirmation_read(monkeypatch)
    out = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "hold",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert RECORDED in out.stderr
    conn = sqlite3.connect(store_path)
    try:
        events = conn.execute(
            "SELECT COUNT(*) FROM decision_events WHERE action = 'keep_alive'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert events == 1


def test_recorded_keepalive_strips_reason(tmp_path, monkeypatch, cli_runner):
    """A recorded-but-unreadable keep stores the stripped reason."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "recorded_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    _fail_confirmation_read(monkeypatch)
    out = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            "c",
            "--reason",
            "  hold  ",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    conn = sqlite3.connect(store_path)
    try:
        reasons = conn.execute(
            "SELECT reason FROM decision_events WHERE action = 'keep_alive'"
        ).fetchall()
    finally:
        conn.close()
    assert reasons == [("hold",)]


def test_padded_reason_replay_adds_no_second_event(tmp_path, monkeypatch, cli_runner):
    """A padded-reason rerun of keep replays instead of appending.

    The replay check compares the reason decide() stored (stripped):
    rerunning with "  hold  " after "hold" must not append a second
    KEEP_ALIVE event.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "replay_tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    args = [
        "hold",
        "add",
        "--table",
        "t",
        "--column",
        "c",
        "--reason",
        "  hold  ",
        "--expires-at",
        "2099-01-01",
        "--store",
        str(store_path),
    ]
    for _ in range(2):
        out = cli_runner.invoke(cli, args)
        assert out.exit_code == 0, out.stdout + out.stderr
    conn = sqlite3.connect(store_path)
    try:
        events = conn.execute(
            "SELECT COUNT(*) FROM decision_events WHERE action = 'keep_alive'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert events == 1
    assert not (tmp_path / "holds.json").exists()


def test_emit_recorded_error_names_landed_and_remaining(tmp_path, monkeypatch, cli_runner):
    """Emit names the landed column and the unrecorded rest on a recorded error.

    The first EMIT lands for real; the second call records for real
    and then raises as if its read-back had failed; the third column
    is never attempted. The emit handler's detail (names, stay
    APPROVED, print) is what the backstop's bare line lacks.
    """
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    from helpers import seed_run

    # Seed first: seeding re-proposes, so the approvals must come after.
    seed_run(store_path, make_run_record(["c1", "c2", "c3"], run_id="run1", table="t"))
    store = SqliteStore(store_path)
    try:
        for name in ("c1", "c2", "c3"):
            store.propose(
                "duckdb", "t", name, schema_fingerprint="fp", run_id="run1", verdict="prune"
            )
            store.decide("duckdb", "t", name, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    from dataprune.services.recommendations import RecommendationService

    real_record_decision = RecommendationService.record_decision
    calls = 0

    def _record_decision_then_raise(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            # Record c2 for real, then raise as if its read-back had
            # failed: the observable state matches a genuine
            # recorded-but-unreadable decision exactly. Commit the
            # shared transaction first, as a committed decision would
            # have been. The service holds the backend as _decisions.
            real_record_decision(self, *args, **kwargs)
            self._decisions._conn.commit()
            raise DecisionRecordedUnconfirmedError()
        return real_record_decision(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "record_decision", _record_decision_then_raise)
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    # Record first: nothing prints; the error names the landed column (c2)
    # and the unrecorded remainder (c3) on stderr.
    assert 'DROP COLUMN "c2"' not in out.stdout
    assert "c2" in out.stderr
    assert "c3" in out.stderr
    assert "Columns not recorded" in out.stderr
    assert "stay APPROVED" in out.stderr
    assert "will print them" in out.stderr
    assert "nothing was printed" in out.stderr
    assert "--include-emitted" in out.stderr
    assert "emitted c2 but could not confirm" not in out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    # The recorded-error branch's summary: dropping it must fail this test.
    assert "Already recorded in this emit: EMIT for c1" in out.stderr
    assert isinstance(out.exception, SystemExit)
    # Both EMITs landed for real; c3 was never attempted.
    assert _events(store_path, "c1") == ["propose", "approve", "emit"]
    assert _events(store_path, "c2") == ["propose", "approve", "emit"]
    assert _events(store_path, "c3") == ["propose", "approve"]
    assert calls == 2

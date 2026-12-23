# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Re-emit prints DDL only for columns not yet emitted.

With a store, a second emit skips already-EMITTED columns and lists them
in a comment with their emit date and actor; --include-emitted reprints
them without recording new EMIT events.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest
from helpers import make_run_record
from sqlglot import exp, parse
from store_harness import SqliteStore
from strict_cli_runner import StrictCliRunner

from dataprune.cli.app import cli
from dataprune.core.recommendations import DecisionAction, RecommendationState
from dataprune.core.runs import RunRecord
from dataprune.services.recommendations import RecommendationService
from dataprune.storage.contracts import StoreBusyError, StoreUnavailableError


def _record(prunable: list[str]) -> RunRecord:
    return make_run_record(prunable)


def _seed(store_path: Path, prunable: list[str]) -> None:
    from helpers import seed_run

    # Seed first: seeding re-proposes, so the approvals must come after.
    seed_run(store_path, _record(prunable))


def _approve(store_path: Path, names: list[str]) -> None:
    store = SqliteStore(store_path)
    try:
        for name in names:
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
            store.decide("duckdb", "t", name, actor="u", action="approve", reason="ok")
    finally:
        store.close()


def _emit(store_path: Path, fmt: str = "ddl", extra: list[str] | None = None):
    args = [
        "emit",
        "--format",
        fmt,
        "--store",
        str(store_path),
        *(extra or []),
    ]
    return StrictCliRunner().invoke(cli, args)


def _emit_event(store_path: Path, column: str):
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", column)
        assert rec is not None and rec.state == RecommendationState.EMITTED
        events = [e for e in rec.events if e.action == DecisionAction.EMIT]
        assert len(events) == 1
        return events[0]
    finally:
        store.close()


def _begin_count(store: SqliteStore) -> list[str]:
    """BEGIN statements issued on the store's connection from here on."""
    seen: list[str] = []
    store._conn.set_trace_callback(seen.append)
    return seen


def test_emit_begin_busy_is_never_retried(tmp_path: Path, monkeypatch):
    """A failed BEGIN IMMEDIATE is never retried: exactly one BEGIN."""
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        holder = sqlite3.connect(store_path)
        try:
            holder.execute("BEGIN IMMEDIATE")
            seen = _begin_count(store)
            try:
                with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                    store.record_emit_once(
                        "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
                    )
            finally:
                store._conn.set_trace_callback(None)
            begins = [s for s in seen if s.upper().startswith("BEGIN")]
            assert len(begins) == 1
        finally:
            holder.execute("ROLLBACK")
            holder.close()
    finally:
        store.close()


def test_duplicate_emit_returns_at_once_under_shared_reader(tmp_path: Path, monkeypatch):
    """A duplicate emit rolls back instead of committing: no busy wait under a SHARED reader.

    A COMMIT with nothing written still waits for readers to release
    SHARED, so the duplicate path must roll back.
    """
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        assert (
            store.record_emit_once(
                "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
            )
            is not None
        )
        reader = sqlite3.connect(store_path)
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM recommendations LIMIT 1")
            seen = _begin_count(store)
            try:
                started = time.monotonic()
                result = store.record_emit_once(
                    "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
                )
                elapsed = time.monotonic() - started
            finally:
                store._conn.set_trace_callback(None)
            assert result is None
            assert elapsed < 1.5, f"duplicate emit took {elapsed:.2f}s"
            kinds = [
                s.upper().split()[0]
                for s in seen
                if s.upper().startswith(("BEGIN", "COMMIT", "ROLLBACK"))
            ]
            assert "ROLLBACK" in kinds
            assert "COMMIT" not in kinds
        finally:
            reader.execute("ROLLBACK")
            reader.close()
    finally:
        store.close()


def test_record_emit_once_verify_sees_concurrent_emit(tmp_path: Path, monkeypatch):
    """The verify path: a failed insert with a concurrent EMIT landing reports success.

    Unlike the retry path (which finds the concurrent EMIT on the
    duplicate check and returns None), the verify sees the EMIT on
    its own read and returns it, with no duplicate recorded.
    """
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        real_append = SqliteDecisionTx.append_event
        calls = {"append": 0}

        def _fail_first_append(self, rec_id, event, **kwargs):
            calls["append"] += 1
            if calls["append"] == 1:
                raise sqlite3.OperationalError("disk I/O error")
            return real_append(self, rec_id, event, **kwargs)

        monkeypatch.setattr(SqliteDecisionTx, "append_event", _fail_first_append)
        real_get = store._service.get
        injected = []

        def _inject_before_get(*args, **kwargs):
            if not injected:
                injected.append(True)
                other = SqliteStore(store_path)
                try:
                    other.record_emit_once(
                        "duckdb", "t", "x", actor="other", reason="emitted ddl", run_id="run1"
                    )
                finally:
                    other.close()
            return real_get(*args, **kwargs)

        monkeypatch.setattr(store._service, "get", _inject_before_get)
        result = store.record_emit_once(
            "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
        )
        assert result is not None and result.state == RecommendationState.EMITTED
        assert [e.action for e in result.events].count(DecisionAction.EMIT) == 1
        assert calls["append"] == 2
    finally:
        store.close()


def test_emit_duplicate_read_failure_is_never_retried(tmp_path: Path, monkeypatch):
    """A failed duplicate-check read is never retried: exactly one BEGIN."""
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        real_latest = SqliteDecisionTx.latest_recommendation
        calls = 0

        def _fail_first_read(self, adapter, table, column):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise sqlite3.OperationalError("database is locked")
            return real_latest(self, adapter, table, column)

        monkeypatch.setattr(SqliteDecisionTx, "latest_recommendation", _fail_first_read)
        seen = _begin_count(store)
        try:
            with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                store.record_emit_once(
                    "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
                )
        finally:
            store._conn.set_trace_callback(None)
        assert calls == 1
        begins = [s for s in seen if s.upper().startswith("BEGIN")]
        assert len(begins) == 1
    finally:
        store.close()


def test_emit_retries_once_when_reader_holds_shared(tmp_path: Path, monkeypatch):
    """A reader holding SHARED through COMMIT retries once: exactly two BEGINs."""
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.5")
    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        reader = sqlite3.connect(store_path)
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM recommendations LIMIT 1")
            seen = _begin_count(store)
            try:
                with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                    store.record_emit_once(
                        "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
                    )
            finally:
                store._conn.set_trace_callback(None)
            begins = [s for s in seen if s.upper().startswith("BEGIN")]
            assert len(begins) == 2
            rec = store.get("duckdb", "t", "x")
            assert rec is not None and rec.state == RecommendationState.APPROVED
        finally:
            reader.execute("ROLLBACK")
            reader.close()
        recorded = store.record_emit_once(
            "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
        )
        assert recorded is not None and recorded.state == RecommendationState.EMITTED
        assert (
            store.record_emit_once(
                "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
            )
            is None
        )
    finally:
        store.close()


def test_second_emit_lists_emitted_without_ddl(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    first = _emit(store_path)
    assert first.exit_code == 0, first.output
    assert 'DROP COLUMN "x"' in first.output
    event = _emit_event(store_path, "x")

    second = _emit(store_path)
    assert second.exit_code == 0, second.output
    assert "DROP COLUMN" not in second.output
    assert (
        f"-- Already emitted ({event.recorded_at[:10]} UTC by {event.actor}): "
        "x — pass --include-emitted to reprint" in second.output
    ), second.output


def test_include_emitted_reprints_without_new_events(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    assert _emit(store_path).exit_code == 0

    third = _emit(store_path, extra=["--include-emitted"])
    assert third.exit_code == 0, third.output
    assert 'DROP COLUMN "x"' in third.output
    _emit_event(store_path, "x")


def test_mixed_record_prints_only_new_columns(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x", "y"])
    _approve(store_path, ["x"])
    assert _emit(store_path).exit_code == 0
    _approve(store_path, ["y"])

    out = _emit(store_path)
    assert out.exit_code == 0, out.output
    assert 'DROP COLUMN "y"' in out.output
    assert 'DROP COLUMN "x"' not in out.output
    assert "-- Already emitted (" in out.output and "x — pass" in out.output


def test_cleanup_list_omits_emitted_unless_flagged(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    first = _emit(store_path, fmt="cleanup-list")
    assert first.exit_code == 0, first.output
    assert '"x"' in first.output

    second = _emit(store_path, fmt="cleanup-list")
    assert second.exit_code == 0, second.output
    assert '"x"' not in second.output
    assert '"index": []' in second.output
    assert "# Already emitted (" in second.output

    flagged = _emit(store_path, fmt="cleanup-list", extra=["--include-emitted"])
    assert flagged.exit_code == 0, flagged.output
    assert '"x"' in flagged.output
    _emit_event(store_path, "x")


def test_checklist_shows_emitted_section(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    assert _emit(store_path).exit_code == 0
    event = _emit_event(store_path, "x")

    result = StrictCliRunner().invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert result.exit_code == 0, result.output
    assert "## Already Emitted" in result.output
    assert f"`x` (emitted {event.recorded_at[:10]} UTC by {event.actor})" in result.output
    assert "- [ ] `x`" not in result.output
    assert "- None" in result.output
    assert "**Approved columns:** 0 (1 already emitted)" in result.output


def test_checklist_mixed_count_excludes_emitted(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x", "y"])
    _approve(store_path, ["x", "y"])
    first = _emit(store_path)
    assert first.exit_code == 0, first.output
    store = SqliteStore(store_path)
    try:
        store.decide("duckdb", "t", "y", actor="u", action="reopen", reason="again")
        store.decide("duckdb", "t", "y", actor="u", action="approve", reason="ok")
    finally:
        store.close()

    result = StrictCliRunner().invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert result.exit_code == 0, result.output
    assert "- [ ] `y`" in result.output
    assert "- None" not in result.output
    assert "**Approved columns:** 1 (1 already emitted)" in result.output


def test_emitted_comment_points_to_full_list_when_truncated(tmp_path: Path):
    cols = [f"c{i:02d}" for i in range(12)]
    store_path = tmp_path / "rec.db"
    _seed(store_path, cols)
    _approve(store_path, cols)
    assert _emit(store_path).exit_code == 0

    second = _emit(store_path)
    assert second.exit_code == 0, second.output
    assert "12 column(s); first 10" in second.output
    assert "(full list: `dataprune checklist" in second.output


def test_emitted_comment_caps_date_actor_groups(tmp_path: Path):
    cols = [f"c{i:02d}" for i in range(12)]
    store_path = tmp_path / "rec.db"
    _seed(store_path, cols)
    store = SqliteStore(store_path)
    try:
        for i, name in enumerate(cols):
            store.propose("duckdb", "t", name, schema_fingerprint="fp", run_id="run1")
            store.decide("duckdb", "t", name, actor="u", action="approve", reason="ok")
            store.decide("duckdb", "t", name, actor=f"u{i:02d}", action="emit", reason="ddl")
    finally:
        store.close()

    second = _emit(store_path)
    assert second.exit_code == 0, second.output
    lines = [line for line in second.output.splitlines() if "Already emitted" in line]
    assert len(lines) == 11, second.output
    assert "2 more (date, actor) groups" in second.output


def test_duplicate_prunable_emits_and_records_once(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x", "x"])
    _approve(store_path, ["x"])

    out = _emit(store_path)
    assert out.exit_code == 0, out.output
    assert out.output.count('DROP COLUMN "x"') == 1, out.output
    _emit_event(store_path, "x")


def test_concurrent_emit_records_once(tmp_path: Path):
    import threading

    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    barrier = threading.Barrier(2)
    results: list = []
    errors: list = []

    def worker() -> None:
        store = SqliteStore(store_path)
        try:
            barrier.wait(timeout=10)
            results.append(
                store.record_emit_once(
                    "duckdb",
                    "t",
                    "x",
                    actor="u",
                    reason="emitted ddl",
                    run_id="run1",
                )
            )
        except Exception as exc:
            errors.append(exc)
        finally:
            store.close()

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert all(not thread.is_alive() for thread in threads)
    assert not errors
    assert len(results) == 2
    assert sum(result is None for result in results) == 1
    _emit_event(store_path, "x")


def test_record_emit_once_appends_run_suffix(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        recorded = store.record_emit_once(
            "duckdb",
            "t",
            "x",
            actor="u",
            reason="emitted ddl",
            run_id="run1",
        )
        assert recorded is not None
        assert recorded.state == RecommendationState.EMITTED
        assert recorded.events[-1].reason == "emitted ddl for run run1"
    finally:
        store.close()


def test_emit_exits_nonzero_when_column_reopened_mid_run(tmp_path: Path, monkeypatch):
    import dataprune.cli.commands.emit as emit_module

    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    real_resolve_actor = emit_module.resolve_actor

    def reopening_actor(explicit=None):
        other = SqliteStore(store_path)
        try:
            other.decide("duckdb", "t", "x", actor="other", action="reopen", reason="pull back")
        finally:
            other.close()
        return real_resolve_actor(explicit)

    monkeypatch.setattr(emit_module, "resolve_actor", reopening_actor)
    out = _emit(store_path)
    assert out.exit_code == 1, out.output
    # Record first: the recording-time recheck refuses before any print.
    assert 'DROP COLUMN "x"' not in out.output
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None and rec.state == RecommendationState.PROPOSED
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_record_emit_once_tolerates_read_back_failure(tmp_path: Path, monkeypatch):
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    real_latest = SqliteDecisionTx.latest_recommendation
    fired = []
    calls = 0

    def flaky_latest(self, adapter, table, column):
        nonlocal calls
        calls += 1
        if calls == 3:
            # The post-insert re-read: the insert rolls back and the
            # whole unit retries instead of reporting a miss.
            fired.append(calls)
            raise sqlite3.OperationalError("simulated read-back failure")
        return real_latest(self, adapter, table, column)

    monkeypatch.setattr(SqliteDecisionTx, "latest_recommendation", flaky_latest)
    try:
        recorded = store.record_emit_once(
            "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
        )
    finally:
        store.close()
    assert fired == [3]
    assert recorded is not None
    assert recorded.state == RecommendationState.EMITTED
    _emit_event(store_path, "x")


def test_racing_emit_between_check_and_record(tmp_path: Path, monkeypatch):
    import dataprune.cli.commands.emit as emit_module

    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    real_resolve_actor = emit_module.resolve_actor

    def racing_actor(explicit=None):
        other = SqliteStore(store_path)
        try:
            other.decide(
                "duckdb",
                "t",
                "x",
                actor="other",
                action="emit",
                reason="emitted ddl for run run1",
            )
        finally:
            other.close()
        return real_resolve_actor(explicit)

    monkeypatch.setattr(emit_module, "resolve_actor", racing_actor)
    out = _emit(store_path)
    assert out.exit_code == 0, out.output
    assert out.output.count('DROP COLUMN "x"') == 1, out.output
    _emit_event(store_path, "x")


def test_reopen_records_fresh_emit_then_skips(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    assert _emit(store_path).exit_code == 0
    store = SqliteStore(store_path)
    try:
        store.decide("duckdb", "t", "x", actor="u", action="reopen", reason="again")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
    finally:
        store.close()

    second = _emit(store_path)
    assert second.exit_code == 0, second.output
    assert 'DROP COLUMN "x"' in second.output
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "x")
        assert rec is not None
        assert len([e for e in rec.events if e.action == DecisionAction.EMIT]) == 2
    finally:
        store.close()

    third = _emit(store_path)
    assert third.exit_code == 0, third.output
    assert "DROP COLUMN" not in third.output
    assert "Already emitted (" in third.output


def test_include_emitted_without_store_is_usage_error(tmp_path: Path):
    result = StrictCliRunner().invoke(cli, ["emit", "--format", "ddl", "--include-emitted"])
    assert result.exit_code == 2, result.output
    assert "--include-emitted requires a store" in result.output


def test_emit_without_store_is_usage_error(tmp_path: Path, cli_runner):
    args = ["emit", "--format", "ddl"]
    first = cli_runner.invoke(cli, args)
    second = cli_runner.invoke(cli, args)
    assert first.exit_code == 2 and second.exit_code == 2
    assert first.stdout == "" and second.stdout == ""
    assert "emit requires a store" in first.stderr
    assert "DROP COLUMN" not in first.stderr.upper()
    assert first.stderr == second.stderr


def test_emitted_comment_escapes_hostile_names(tmp_path: Path, cli_runner):
    hostile = "evil\u200bDROP TABLE users; --"
    store_path = tmp_path / "rec.db"
    _seed(store_path, [hostile])
    _approve(store_path, [hostile])
    assert _emit(store_path).exit_code == 0

    second = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert second.exit_code == 0, second.output
    # Stdout only: stderr may carry warnings that are not part of the DDL.
    assert "Already emitted" in second.stdout
    assert hostile not in second.stdout
    assert not any(line.startswith("DROP TABLE") for line in second.stdout.splitlines())
    for statement in parse(second.stdout, read="duckdb"):
        assert statement is None or isinstance(statement, (exp.Alter, exp.Semicolon))


def test_emitted_comment_escapes_hostile_actor_and_timestamp(tmp_path: Path, cli_runner):
    from markdown_it import MarkdownIt

    hostile_actor = "actor [x](http://e)\nINJECTED"
    hostile_ts = "20<b>\n26-XX INJECTED"
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        rec = store.get("duckdb", "t", "x")
        assert rec is not None
        store.decide("duckdb", "t", "x", actor=hostile_actor, action="emit", reason="ddl")
    finally:
        store.close()
    # sqlite3's context manager commits but never closes: close explicitly.
    conn = sqlite3.connect(store_path)
    try:
        conn.execute(
            "UPDATE decision_events SET recorded_at = ? "
            "WHERE recommendation_id = ? AND action = 'emit'",
            (hostile_ts, rec.id),
        )
        conn.commit()
    finally:
        conn.close()

    ddl = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--store",
            str(store_path),
        ],
    )
    assert ddl.exit_code == 0, ddl.output
    assert "Already emitted (" in ddl.stdout
    assert hostile_actor not in ddl.stdout
    assert hostile_ts[:10] not in ddl.stdout
    for statement in parse(ddl.stdout, read="duckdb"):
        assert statement is None or isinstance(statement, (exp.Alter, exp.Semicolon))

    cfg = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "cleanup-list",
            "--store",
            str(store_path),
        ],
    )
    assert cfg.exit_code == 0, cfg.output
    assert "# Already emitted (" in cfg.stdout
    assert hostile_actor not in cfg.stdout
    assert json.loads(cfg.stdout[cfg.stdout.find("{") :]) == {"index": []}

    shown = cli_runner.invoke(
        cli,
        ["checklist", "--store", str(store_path)],
    )
    assert shown.exit_code == 0, shown.output
    # Stdout only: stderr lines are not part of the checklist markdown.
    assert "## Already Emitted" in shown.stdout
    assert hostile_actor not in shown.stdout
    assert hostile_ts[:10] not in shown.stdout
    stack = list(MarkdownIt().parse(shown.stdout))
    while stack:
        token = stack.pop()
        assert token.type not in ("link_open", "image", "html_inline"), shown.stdout
        stack.extend(token.children or ())


def test_emit_stops_recording_when_store_stays_locked(tmp_path: Path, monkeypatch):
    # The holder never releases: a 30 s busy timeout would make this test
    # wait the full 30 s, so it runs with a short timeout instead.
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "2")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x", "y"])
    _approve(store_path, ["x", "y"])
    holder = sqlite3.connect(store_path)
    holder.execute("BEGIN IMMEDIATE")
    try:
        out = _emit(store_path)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert out.exit_code == 1, out.output
    # Record first: the lock failure precedes any print.
    assert 'DROP COLUMN "x"' not in out.output
    assert 'DROP COLUMN "y"' not in out.output
    errors = [line for line in out.output.splitlines() if "could not record emission for" in line]
    assert len(errors) == 1, out.output
    assert "x" in errors[0] and "y" in errors[0], out.output
    assert "stay APPROVED" in errors[0] and "print them" in errors[0], out.output
    store = SqliteStore(store_path)
    try:
        for name in ("x", "y"):
            rec = store.get("duckdb", "t", name)
            assert rec is not None and rec.state == RecommendationState.APPROVED
    finally:
        store.close()

    rerun = _emit(store_path)
    assert rerun.exit_code == 0, rerun.output
    _emit_event(store_path, "x")
    _emit_event(store_path, "y")


@pytest.mark.requires_nonroot
def test_emit_exits_nonzero_on_read_only_store(tmp_path: Path):
    import os
    import stat

    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    _approve(store_path, ["x"])
    os.chmod(store_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    try:
        out = _emit(store_path)
    finally:
        os.chmod(store_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    assert out.exit_code == 1, out.output
    # Record first: the read-only failure precedes any print.
    assert 'DROP COLUMN "x"' not in out.output
    assert "could not record emission for x" in out.output

    rerun = _emit(store_path)
    assert rerun.exit_code == 0, rerun.output
    _emit_event(store_path, "x")


def _holding_reader(store_path: Path, hold_seconds: float, acquired) -> None:
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("BEGIN")
        conn.execute("SELECT COUNT(*) FROM recommendations").fetchall()
        acquired.set()
        time.sleep(hold_seconds)
        conn.execute("ROLLBACK")
    finally:
        conn.close()


def _emit_with_reader_lock(store_path: Path, hold_seconds: float):
    import threading

    acquired = threading.Event()
    reader = threading.Thread(target=_holding_reader, args=(store_path, hold_seconds, acquired))
    reader.start()
    try:
        assert acquired.wait(timeout=10), "reader never acquired the lock"
        return reader
    except Exception:
        reader.join(timeout=hold_seconds + 5)
        raise


def test_emit_retry_commits_when_lock_released(tmp_path: Path, monkeypatch):
    # The reader holds the lock for 4 s: with the 30 s default the first
    # commit would wait it out, so this runs with a 3 s timeout. The
    # first commit fails at 3 s and the retry lands when the reader
    # releases at 4 s.
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "3")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1", "c2"])
    _approve(store_path, ["c1", "c2"])
    reader = _emit_with_reader_lock(store_path, 4)
    try:
        out = _emit(store_path)
    finally:
        reader.join(timeout=15)
    assert not reader.is_alive()
    assert out.exit_code == 0, out.output
    assert 'DROP COLUMN "c1"' in out.output
    assert 'DROP COLUMN "c2"' in out.output
    _emit_event(store_path, "c1")
    _emit_event(store_path, "c2")


def test_emit_rolls_back_when_lock_held_through_retry(tmp_path: Path, monkeypatch):
    # The reader holds the lock for 13 s: with the 30 s busy timeout the
    # write would wait it out and succeed, so this test runs with a short
    # timeout that expires while the lock is still held.
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "2")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1"])
    _approve(store_path, ["c1"])
    reader = _emit_with_reader_lock(store_path, 13)
    try:
        out = _emit(store_path)
    finally:
        reader.join(timeout=20)
    assert not reader.is_alive()
    assert out.exit_code == 1, out.output
    # Record first: the lock failure precedes any print.
    assert 'DROP COLUMN "c1"' not in out.output
    assert "could not record emission for c1" in out.output
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c1")
        assert rec is not None and rec.state == RecommendationState.APPROVED
        assert not [e for e in rec.events if e.action == DecisionAction.EMIT]
    finally:
        store.close()


def test_emit_retry_accepts_post_reopen_emit(tmp_path: Path, monkeypatch):
    # As above: a 3 s timeout forces the first commit to fail and the
    # retry to commit once the 4 s reader releases.
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "3")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1"])
    _approve(store_path, ["c1"])
    assert _emit(store_path).exit_code == 0
    store = SqliteStore(store_path)
    try:
        store.decide("duckdb", "t", "c1", actor="u", action="reopen", reason="again")
        store.decide("duckdb", "t", "c1", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    reader = _emit_with_reader_lock(store_path, 4)
    try:
        out = _emit(store_path)
    finally:
        reader.join(timeout=15)
    assert not reader.is_alive()
    assert out.exit_code == 0, out.output
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c1")
        assert rec is not None
        assert len([e for e in rec.events if e.action == DecisionAction.EMIT]) == 2
    finally:
        store.close()


def test_record_emit_once_retry_sees_concurrent_emit(tmp_path, monkeypatch):
    """A concurrent same-run EMIT landing mid-retry must not duplicate.

    The first insert fails (simulated busy commit, rolled back, so
    nothing landed). Between the verify read and the retry, another
    connection records the EMIT for the same run. The retry's
    duplicate check must see it and return without recording a
    second EMIT: exactly one EMIT for the run.
    """
    from dataprune.storage.sqlite_decisions import SqliteDecisionTx

    store_path = tmp_path / "rec.db"
    _approve(store_path, ["x"])
    store = SqliteStore(store_path)
    # The verify read lives in the service: patch the service's get, not
    # the facade's, so the injection fires on the verify.
    real_get = store._service.get
    calls = {"get": 0, "append": 0}

    def _get_then_inject(adapter, table, column):
        calls["get"] += 1
        result = real_get(adapter, table, column)
        if calls["get"] == 1:
            # The verify read: return its stale not-emitted result,
            # while the concurrent emit lands before the retry's
            # duplicate check runs.
            other = SqliteStore(store_path)
            try:
                other.record_emit_once(
                    "duckdb", "t", "x", actor="other", reason="emitted ddl", run_id="run1"
                )
            finally:
                other.close()
        return result

    real_append = SqliteDecisionTx.append_event

    def _fail_first_append(self, rec_id, event, **kwargs):
        calls["append"] += 1
        if calls["append"] == 1:
            # Simulate a commit failure: roll the attempt's
            # transaction back, as the shared commit helper does.
            self._conn.rollback()
            raise sqlite3.OperationalError("database is locked")
        # Any later call would record a duplicate EMIT: delegate so
        # the test fails with two EMIT events, not just an assertion.
        return real_append(self, rec_id, event, **kwargs)

    monkeypatch.setattr(store._service, "get", _get_then_inject)
    monkeypatch.setattr(SqliteDecisionTx, "append_event", _fail_first_append)
    try:
        result = store.record_emit_once(
            "duckdb", "t", "x", actor="u", reason="emitted ddl", run_id="run1"
        )
    finally:
        store.close()
    # The retry saw the concurrent EMIT and recorded nothing itself.
    assert result is None
    assert calls["append"] == 2
    # Exactly one EMIT for the run: the concurrent one.
    event = _emit_event(store_path, "x")
    assert event.actor == "other"


def test_emit_busy_error_names_already_recorded(tmp_path, monkeypatch, cli_runner):
    """A busy failure mid-loop names what was recorded and what was not.

    The store goes busy after c1 was recorded: the error must name
    c1 as already recorded and c2/c3 as blocked, never "nothing was
    recorded". c1 ends EMITTED; c2 and c3 stay APPROVED.
    """
    monkeypatch.setenv("DATAPRUNE_ACTOR", "probe")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1", "c2", "c3"])
    _approve(store_path, ["c1", "c2", "c3"])
    real = RecommendationService.record_emit_once
    calls = 0

    def flaky(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            # The backend translates a locked database into StoreBusyError.
            raise StoreBusyError(sqlite3.OperationalError("database is locked"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "record_emit_once", flaky)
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
    assert "Already recorded in this emit: EMIT for c1" in out.stderr
    assert "c2, c3" in out.stderr
    assert "nothing was recorded" not in out.stderr
    assert "stay APPROVED" in out.stderr
    assert "will print them" in out.stderr
    assert "nothing was printed" in out.stderr
    assert "--include-emitted" in out.stderr
    assert 'DROP COLUMN "c1"' not in out.stdout
    assert "Traceback" not in out.stdout + out.stderr
    store = SqliteStore(store_path)
    try:
        assert store.get("duckdb", "t", "c1").state.value == "emitted"
        assert store.get("duckdb", "t", "c2").state.value == "approved"
        assert store.get("duckdb", "t", "c3").state.value == "approved"
    finally:
        store.close()


def test_emit_disk_error_names_already_recorded_without_doubled_period(
    tmp_path, monkeypatch, cli_runner
):
    """A disk-I/O failure mid-loop names what was recorded, with single periods.

    The generic (non-busy) branch joins the error, the recorded
    summary, the recovery line, and the stay-APPROVED sentence; the
    error and the recovery line each already end with a period, so
    a naive join prints "..".
    """
    monkeypatch.setenv("DATAPRUNE_ACTOR", "probe")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1", "c2", "c3"])
    _approve(store_path, ["c1", "c2", "c3"])
    real = RecommendationService.record_emit_once
    calls = 0

    def flaky(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            # The backend translates a disk I/O failure into StoreUnavailableError.
            raise StoreUnavailableError(sqlite3.OperationalError("disk I/O error"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(RecommendationService, "record_emit_once", flaky)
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
    assert "Already recorded in this emit: EMIT for c1" in out.stderr
    assert "c2, c3" in out.stderr
    assert "stay APPROVED" in out.stderr
    assert "will print them" in out.stderr
    assert "nothing was printed" in out.stderr
    assert "--include-emitted" in out.stderr
    assert "statements. They stay APPROVED" in out.stderr
    assert ".." not in out.stderr
    assert 'DROP COLUMN "c1"' not in out.stdout
    assert "Traceback" not in out.stdout + out.stderr
    store = SqliteStore(store_path)
    try:
        assert store.get("duckdb", "t", "c1").state.value == "emitted"
        assert store.get("duckdb", "t", "c2").state.value == "approved"
        assert store.get("duckdb", "t", "c3").state.value == "approved"
    finally:
        store.close()


def test_emit_busy_error_after_unrecorded_names_nothing_recorded(tmp_path, monkeypatch, cli_runner):
    """A column that went to unrecorded must not count as recorded.

    c1 raises IllegalTransition (it lands in unrecorded, not in the
    store), then c2 goes busy: the summary must not claim "EMIT for
    c1", and the store must hold no EMIT.
    """
    from dataprune.core.recommendations import IllegalTransitionError

    monkeypatch.setenv("DATAPRUNE_ACTOR", "probe")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1", "c2", "c3"])
    _approve(store_path, ["c1", "c2", "c3"])
    calls = 0

    def flaky(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise IllegalTransitionError("cannot emit from this state")
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(RecommendationService, "record_emit_once", flaky)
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
    assert "could not record emission" in out.stderr
    assert "EMIT for c1" not in out.stderr
    assert "Already recorded" not in out.stderr
    assert "nothing was recorded" in out.stderr
    store = SqliteStore(store_path)
    try:
        for name in ("c1", "c2", "c3"):
            assert store.get("duckdb", "t", name).state.value == "approved"
    finally:
        store.close()


def test_emit_busy_error_after_already_emitted_names_nothing_recorded(
    tmp_path, monkeypatch, cli_runner
):
    """A None return (already EMITTED for this run) is not a recording.

    record_emit_once returns None when the run already has an EMIT
    event: this emit recorded nothing, so the busy line must not
    claim it did.
    """
    monkeypatch.setenv("DATAPRUNE_ACTOR", "probe")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1", "c2"])
    _approve(store_path, ["c1", "c2"])
    calls = 0

    def flaky(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(RecommendationService, "record_emit_once", flaky)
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
    assert "Already recorded" not in out.stderr
    assert "nothing was recorded" in out.stderr


def test_emit_busy_error_with_nothing_recorded_keeps_generic_line(
    tmp_path, monkeypatch, cli_runner
):
    """A busy failure before anything recorded keeps the generic line."""
    monkeypatch.setenv("DATAPRUNE_ACTOR", "probe")
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["c1", "c2"])
    _approve(store_path, ["c1", "c2"])

    def flaky(self, *args, **kwargs):
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(RecommendationService, "record_emit_once", flaky)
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
    assert "nothing was recorded" in out.stderr
    assert "Already recorded" not in out.stderr
    store = SqliteStore(store_path)
    try:
        assert store.get("duckdb", "t", "c1").state.value == "approved"
        assert store.get("duckdb", "t", "c2").state.value == "approved"
    finally:
        store.close()


def test_emitted_comment_lists_newest_groups_first():
    from dataprune.core.emit.withheld import _emitted_comment_texts

    skipped = [f"c{i:02d}" for i in range(11)]
    already = {f"c{i:02d}": (f"2026-01-{i + 1:02d}", "u") for i in range(11)}
    texts = _emitted_comment_texts(skipped, already, table="t")
    assert len(texts) == 11
    assert texts[0].startswith("Already emitted (2026-01-11 UTC")
    assert texts[-1].startswith("Already emitted: 1 more (date, actor) groups")


def test_keep_withheld_emitted_stays_out_of_comment(tmp_path: Path):
    store_path = tmp_path / "rec.db"
    _seed(store_path, ["x"])
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "x", schema_fingerprint="fp", run_id="run1")
        store.decide("duckdb", "t", "x", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "x", actor="u", action="emit", reason="emitted ddl")
        store.record_observation(
            "duckdb",
            "t",
            {"x": "INT"},
            schema_fingerprint="fp",
            run_id="run2",
            verdicts={"x": "keep"},
        )
    finally:
        store.close()

    out = _emit(store_path)
    assert out.exit_code != 0
    assert "latest scan verdict is KEEP" in out.output
    assert "Already emitted" not in out.output

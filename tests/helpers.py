# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared test helpers — fixtures/factories used by more than one test file.

Plain helpers live here (not in conftest) so test files can import exactly
what they need: ``from helpers import make_column``. Every helper preserves
the behavior of the per-file copy it replaces; call sites pin their
previous arguments explicitly (table, age, funnel, ...) rather than
relying on a shared default.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import FrameType
from typing import Any

import dataprune.cli.commands.scan as scan_mod

TESTS_DIR = Path(__file__).parent
FIXTURES_DIR = TESTS_DIR / "fixtures"


def rebuild_decision_events_without_constraints(store_path: Path) -> None:
    """Rebuild decision_events with plain columns: no CHECKs, FKs, or indexes.

    Corruption tests need rows the schema CHECKs forbid (an unknown
    action, a blank actor). Readers only SELECT, so the rebuilt
    table reads identically; the rows, the stamp, and every other
    table are untouched.
    """
    conn = sqlite3.connect(store_path)
    try:
        cols = conn.execute("PRAGMA table_info(decision_events)").fetchall()
        assert cols, "decision_events has no columns"
        coldefs = []
        for _cid, name, ctype, _notnull, _dflt, pk in cols:
            coldef = f'"{name}" {ctype or "TEXT"}'
            if pk:
                coldef += " PRIMARY KEY"
            coldefs.append(coldef)
        rows = conn.execute("SELECT * FROM decision_events").fetchall()
        conn.execute("DROP TABLE decision_events")
        conn.execute(f"CREATE TABLE decision_events ({', '.join(coldefs)})")
        placeholders = ", ".join("?" for _ in cols)
        conn.executemany(
            f"INSERT INTO decision_events VALUES ({placeholders})",
            [tuple(row) for row in rows],
        )
        conn.commit()
    finally:
        conn.close()


def insert_lapsed_keep_alive_hold(
    store,
    adapter: str,
    table: str,
    column: str,
    expires_at: str = "2020-01-01",
    actor: str = "tester",
    reason: str = "hold",
    owner: str | None = None,
) -> None:
    """Record a keep-alive hold that has since lapsed, bypassing decide().

    decide() refuses a hold whose expiry is already past, so a test
    needing a hold that expired naturally must insert the event the way
    it would have looked had it been recorded with a future expiry and
    then lapsed: a KEEP_ALIVE event moving the column to REJECTED with
    a past expiry. The event's previous state is the column's current
    state, so a hold inserted after a rejection reads as following it.
    Pass owner to store an explicit owner on the keep, else ownerless.
    Use only to set up lapsed-hold scenarios.
    """
    rec = store.get(adapter, table, column)
    assert rec is not None, f"no recommendation for {adapter}.{table}.{column}"
    # The helper bypasses decide(), so it must still honor decide()'s
    # legality: KEEP_ALIVE has to be a legal transition from the
    # column's current state, or the inserted event could not have
    # been recorded that way.
    from dataprune.core.recommendations import TRANSITIONS, DecisionAction

    assert DecisionAction.KEEP_ALIVE in TRANSITIONS[rec.state], (
        f"KEEP_ALIVE is not a legal transition from {rec.state}"
    )
    values = (
        rec.id,
        actor,
        "2020-01-01T00:00:00+00:00",
        "keep_alive",
        reason,
        rec.state.value,
        "rejected",
        expires_at,
        0,
        "human",
    )
    if owner is None:
        store._conn.execute(
            "INSERT INTO decision_events"
            " (recommendation_id, actor, recorded_at, action, reason, prev_state,"
            " new_state, expires_at, force, origin) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            values,
        )
    else:
        store._conn.execute(
            "INSERT INTO decision_events"
            " (recommendation_id, actor, recorded_at, action, reason, prev_state,"
            " new_state, expires_at, force, origin, owner)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (*values, owner),
        )
    # Like append_event, the inserted event bumps the row version:
    # version is the decision-event count on the row.
    store._conn.execute("UPDATE recommendations SET version = version + 1 WHERE id = ?", (rec.id,))
    store._conn.commit()


def insert_lapsed_rejection(
    store,
    adapter: str,
    table: str,
    column: str,
    expires_at: str = "2020-01-01",
    actor: str = "tester",
    reason: str = "reject",
) -> None:
    """Record a rejection that has since lapsed, bypassing decide().

    decide() refuses a rejection whose expiry is already past, so a test
    needing a rejection that expired naturally must insert the event the
    way it would have looked had it been recorded with a future expiry
    and then lapsed: a REJECT event moving the column to REJECTED with
    a past expiry. The event's previous state is the column's current
    state, so a rejection inserted after a hold reads as following it.
    Use only to set up lapsed-rejection scenarios.
    """
    rec = store.get(adapter, table, column)
    assert rec is not None, f"no recommendation for {adapter}.{table}.{column}"
    # The helper bypasses decide(), so it must still honor decide()'s
    # legality: REJECT has to be a legal transition from the
    # column's current state, or the inserted event could not have
    # been recorded that way.
    from dataprune.core.recommendations import TRANSITIONS, DecisionAction

    assert DecisionAction.REJECT in TRANSITIONS[rec.state], (
        f"REJECT is not a legal transition from {rec.state}"
    )
    store._conn.execute(
        "INSERT INTO decision_events"
        " (recommendation_id, actor, recorded_at, action, reason, prev_state,"
        " new_state, expires_at, force, origin) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            rec.id,
            actor,
            "2020-01-01T00:00:00+00:00",
            "reject",
            reason,
            rec.state.value,
            "rejected",
            expires_at,
            0,
            "human",
        ),
    )
    # Like append_event, the inserted event bumps the row version:
    # version is the decision-event count on the row.
    store._conn.execute("UPDATE recommendations SET version = version + 1 WHERE id = ?", (rec.id,))
    store._conn.commit()


def deny_notify(monkeypatch) -> None:
    """Refuse any notify call: scans in these tests run --no-notify, notify must not fire."""

    def _no_notify(*args: Any, **kwargs: Any):
        raise AssertionError("notify must not fire on --no-notify")

    monkeypatch.setattr(scan_mod, "notify_all", _no_notify)


HOSTILE_MARKUP = ["tags[a]\x1b", "a[/x]\x1b", "[bold]x[/bold]\x1b"]


def _shown(name: str) -> str:
    """Rendered form of a hostile value: ESC shown as backslash-u001b."""
    return name.replace("\x1b", "\\u001b")


def _sections(out: str, markers: list[str]) -> dict[str, str]:
    """Split console output at each section title, in order."""
    found = [(m, out.find(m)) for m in markers if out.find(m) >= 0]
    found.sort(key=lambda kv: kv[1])
    parts: dict[str, str] = {}
    for i, (marker, start) in enumerate(found):
        end = found[i + 1][1] if i + 1 < len(found) else len(out)
        parts[marker] = out[start:end]
    return parts


def _write_config(tmp_path: Path, extra: str = "") -> Path:
    """Minimal config with a circuit breaker that will not trip."""
    cfg = textwrap.dedent(
        """\
        adapter: {type: duckdb}
        table: test_table
        circuit_breaker:
          enabled: true
          max_prune_fraction: 0.99
        notification:
          type: stdout
        """,
    )
    path = tmp_path / "dataprune.yml"
    path.write_text(cfg + extra)
    return path


def _future_expiry(days: int = 365) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def future_iso(days: int = 30, suffix: str = "Z") -> str:
    """Datetime ``days`` in the future, rendered with a UTC suffix.

    Hard-coded future expiries turn into past expiries and start
    failing once the wall clock passes them; computing relative to now
    keeps the hold future on every run. ``suffix`` is the UTC
    designator the caller is exercising (``"Z"`` or ``"z"``).
    """
    instant = datetime.now(UTC).replace(microsecond=0) + timedelta(days=days)
    return instant.strftime("%Y-%m-%dT%H:%M:%S") + suffix


def _past_expiry(days: int = 30) -> str:
    return (date.today() - timedelta(days=days)).isoformat()


class _ExplodingStore:
    """Tracking store that fails every record (crash-path tests)."""

    def record(self, rec) -> None:
        raise OSError("disk on fire")


def fixture_path(name: str) -> Path:
    """Path to a tests/fixtures file."""
    return FIXTURES_DIR / name


def make_column(
    name: str,
    *,
    table: str = "t",
    query_count: int = 0,
    age_days: int | None = None,
    created_date: str | None = None,
):
    """ColumnMetadata factory.

    Pass ``age_days`` (created = today - age) or ``created_date`` explicitly;
    there is no shared default age, so a call site cannot silently inherit
    another file's age-sensitive threshold.
    """
    from dataprune.core.models import ColumnMetadata

    if age_days is not None:
        created = (date.today() - timedelta(days=age_days)).isoformat()
    elif created_date is not None:
        created = created_date
    else:
        raise ValueError("make_column requires age_days or created_date")
    return ColumnMetadata(name=name, table=table, query_count=query_count, created_date=created)


def make_run_record(
    prunable: list[str] | None = None,
    *,
    table: str = "t",
    adapter: str = "duckdb",
    run_id: str = "run1",
    recorded_at: str = "2026-09-10T00:00:00+00:00",
    funnel: dict[str, int] | None = None,
    discovered: int | None = None,
    **overrides: Any,
):
    """RunRecord factory; funnel defaults to discovered (len(prunable)) / final_prunable.

    The seed names no keep-alive provenance: v4 records carry
    none. Tests for the retired v3 shape must build it through
    ``seed_v3_run`` instead.
    """
    from dataprune.core.runs import RunRecord

    cols = list(prunable or [])
    fields: dict[str, Any] = {
        "run_id": run_id,
        "recorded_at": recorded_at,
        "table": table,
        "adapter": adapter,
        "funnel": funnel
        if funnel is not None
        else {
            "discovered": len(cols) if discovered is None else discovered,
            "final_prunable": len(cols),
        },
        "prunable": cols,
        "halted": False,
        "halt_reason": None,
        "warnings": {},
        "not_evaluated": [],
    }
    fields.update(overrides)
    return RunRecord(**fields)


def seed_v3_run(store_path: Path, record, *, recorded_file: str, existed: bool = True):
    """Seed a run, then rewrite its blob as a v3 record with retired keys.

    v3 rows carry the retired keep-alive keys; ``from_dict``
    validates them, then drops them. Returns the decoded v3 record.
    """
    from dataprune.core.runs import RunRecord

    seed_run(store_path, record)
    conn = sqlite3.connect(store_path)
    try:
        (seq, blob) = conn.execute(
            "SELECT seq, record_gzip FROM scan_runs ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        data = json.loads(gzip.decompress(bytes(blob)).decode("utf-8"))
        data["record_version"] = 3
        data["keep_alive_file"] = recorded_file
        data["keep_alive_file_existed"] = existed
        rewritten = gzip.compress(json.dumps(data, sort_keys=True).encode("utf-8"))
        conn.execute(
            "UPDATE scan_runs SET record_gzip = ?, record_version = 3 WHERE seq = ?",
            (rewritten, seq),
        )
        conn.commit()
    finally:
        conn.close()
    return RunRecord.from_dict(data)


def make_approved_store(
    tmp_path: Path,
    *,
    table: str,
    column: str,
    adapter: str = "duckdb",
    verdict: str | None = None,
    run_id: str = "run1",
) -> Path:
    """Store with one APPROVED column; returns the store path."""
    from store_harness import SqliteStore

    store_path = tmp_path / "rec.db"
    store = SqliteStore(store_path)
    try:
        store.propose(
            adapter, table, column, schema_fingerprint="fp", run_id=run_id, verdict=verdict
        )
        store.decide(adapter, table, column, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def _complete_record_for_seed(record, extra_kept=()):
    """Complete a partial fixture record so the per-step save can save it.

    File records never carried evidence cards; a store-backed run
    needs them (recommendations derive from cards, and the writer requires
    the cards to cover the record's column inventory). Cards are
    synthesized from the record's own disposition — prunable PRUNE,
    kept KEEP, needs_review REVIEW — with no guard checks, exactly
    the shape the store-backed fixture builders already use. Records
    that already carry cards pass through untouched; a record with
    no total yet takes the card count. Extra kept names fill the
    inventory up to the record's total (a name beyond the total is
    not a table column and is ignored); callers use this for columns
    the disposition lists never named, e.g. one held by a manual list.
    """
    from dataprune.core.models import ColumnMetadata, EvidenceCard, Verdict

    if record.evidence_cards:
        cards = list(record.evidence_cards)
    else:
        inventory: list[tuple[str, Verdict]] = []
        seen: set[str] = set()
        for name, verdict in (
            [(n, Verdict.PRUNE) for n in record.prunable]
            + [(n, Verdict.KEEP) for n in record.kept]
            + [(n, Verdict.REVIEW) for n in record.needs_review]
            + [(n, Verdict.KEEP) for n in extra_kept]
        ):
            if name not in seen:
                if record.total_columns and len(inventory) >= record.total_columns:
                    break
                seen.add(name)
                inventory.append((name, verdict))
        cards = [
            EvidenceCard(
                column=ColumnMetadata(
                    name=name, table=record.table, query_count=None, created_date=""
                ),
                verdict=verdict,
                checks=[],
            )
            for name, verdict in inventory
        ]
    total = record.total_columns if record.total_columns else len(cards)
    return record, cards, total


def seed_run(store_path: Path, record, kept=None):
    """Write a run through the per-step save API (all three save steps).

    Accepts a RunRecord or a raw record dict (converted via from_dict).
    Returns the StoredRun. Seeding the same attempt twice does not
    re-apply (the ledger already holds it); seeding the same key
    as a newer attempt applies and moves the ledger. Partial
    fixtures (no evidence cards) are
    completed from the record's own disposition; callers that need
    recommendations use the store's propose/decide on the same path
    afterwards. ``kept`` names columns the record lists never named
    (e.g. held by a manual list); they get KEEP cards up to the
    record's total.
    """
    from dataclasses import replace

    from store_harness import SqliteStore

    from dataprune.core.runs import RunRecord

    if isinstance(record, dict):
        record = RunRecord.from_dict(record)
    record, cards, total = _complete_record_for_seed(record, kept or ())
    record = replace(record, evidence_cards=cards, total_columns=total)
    store = SqliteStore(store_path)
    try:
        stored = store.record_run(record)
        store.save_evidence(stored)
        store.save_proposals(stored, record.evidence_cards)
        return stored
    finally:
        store.close()


_TraceFunction = Callable[[FrameType, str, Any], Any]


@contextmanager
def tracing(tracer: _TraceFunction | None, *, threads: bool = False) -> Iterator[None]:
    """Install a trace function for one block, then restore the previous one.

    The previous tracer may be coverage's, so it is restored exactly
    in ``finally``, never cleared in its place: a worker whose tracer
    is removed records no later test. The current thread always sees
    ``tracer``; existing other threads are unchanged either way.

    Args:
        tracer: Trace function for the block, or None for no tracing.
        threads: Also install it for threads started in the block.
    """
    previous = sys.gettrace()
    previous_for_threads = threading.gettrace()
    try:
        if threads:
            threading.settrace(tracer)
        sys.settrace(tracer)
        yield
    finally:
        sys.settrace(previous)
        if threads:
            threading.settrace(previous_for_threads)


@contextmanager
def profiling(profiler: _TraceFunction | None, *, threads: bool = False) -> Iterator[None]:
    """Install a profile function for one block, then restore the previous one.

    As :func:`tracing`: the saved function is restored exactly in
    ``finally``, the current thread always sees ``profiler``, and
    existing other threads are unchanged either way.

    Args:
        profiler: Profile function for the block, or None for no profiling.
        threads: Also install it for threads started in the block.
    """
    previous = sys.getprofile()
    previous_for_threads = threading.getprofile()
    try:
        if threads:
            threading.setprofile(profiler)
        sys.setprofile(profiler)
        yield
    finally:
        sys.setprofile(previous)
        if threads:
            threading.setprofile(previous_for_threads)


def register_test_notifier(monkeypatch: Any, name: str, entry: Any) -> None:
    """Register a test-only notifier type for the current test.

    Entry-point discovery runs once per process and drops every
    non-built-in registry entry when it runs (anything written into
    the private registry before it must not win a name). So discovery
    runs first here: otherwise the first type lookup in a fresh
    process (a test run alone, or first on its xdist worker) would
    drop this entry. monkeypatch restores the registry after the test.
    """
    from dataprune.notifiers.discovery import register_discovered_notifiers
    from dataprune.notifiers.protocol import _NOTIFIER_REGISTRY

    register_discovered_notifiers()
    monkeypatch.setitem(_NOTIFIER_REGISTRY, name, entry)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Differential harness for emit: golden outputs and a refusal corpus.

The goldens pin the bytes emit prints (DDL in all five dialects, the
cleanup list, and the checklist report) and the withheld/scheduled
comment lines, so a refactor that changes any byte must update a
golden deliberately. The refusal corpus pins, per refusal, the exit
code and the stdout/stderr split. Outputs are normalized for temp
paths, timestamps and run ids before comparison. Busy, lock and
timing refusals are not in the corpus: they are pinned by the
existing suites (for example ``test_emit_recheck_holds.py`` and
``test_store_busy_errors.py``). Old-spelling refusals need a
manifest-backed scan setup and stay pinned by
``test_keep_alive_old_spelling_refusal.py``.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

import pytest
from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.models import ColumnMetadata, DataSourceFailure, EvidenceCard, Verdict
from dataprune.core.recommendations import DecisionAction
from dataprune.core.runs import StoredRunError
from dataprune.storage.sqlite_backend import SqliteBackend

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "differential" / "emit"
_TABLE = "demo.events"
_RUN_ID = "run1"
_RECORDED_AT = "2026-09-10T00:00:00+00:00"
_HOSTILE_COLUMN = "evil\u202ecol"

# To capture goldens for a new case on a known-good tree, run with
# EMIT_DIFFERENTIAL_UPDATE_GOLDENS=1; that mode writes the goldens
# instead of comparing them. Every new case also carries a marker
# substring (below) proving the golden froze the intended gate's
# output, not an earlier refusal.
_UPDATE_GOLDENS = os.environ.get("EMIT_DIFFERENTIAL_UPDATE_GOLDENS") == "1"


def _normalize(text: str, tmp_path: Path) -> str:
    """Replace run-varying values so goldens compare byte for byte.

    The Click usage hint also varies by Click version (``-h`` on
    8.1, ``--help`` on 8.2+); the hint is Click's, not emit's, so it
    normalizes to the newer spelling.
    """
    text = re.sub(r"Try '([^']+) -h' for help\.", r"Try '\1 --help' for help.", text)
    text = text.replace(str(tmp_path), "<TMP>")
    text = re.sub(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})",
        "<TS>",
        text,
    )
    return re.sub(r"\b[0-9a-f]{32}\b", "<RUNID>", text)


def _seed_store(
    tmp_path: Path,
    *,
    table: str = _TABLE,
    adapter: str = "duckdb",
    columns: list[str] | None = None,
    approved: list[str] | None = None,
    store_hold_column: str | None = None,
    pending: bool = False,
    row_relation: str | None = None,
    row_digest: str | None = None,
    **record_overrides: object,
) -> Path:
    """Seed a store with one run and approvals for the named columns.

    ``row_relation`` and ``row_digest`` stamp the approval rows'
    place; the record's own place comes through ``record_overrides``
    (``relation_name``/``source_digest``). They agree unless a case
    says otherwise.
    """
    columns = list(columns if columns is not None else ["col_a"])
    approved = list(approved if approved is not None else columns)
    store_path = tmp_path / "store.db"
    record = make_run_record(
        columns,
        table=table,
        adapter=adapter,
        run_id=_RUN_ID,
        recorded_at=_RECORDED_AT,
        **record_overrides,
    )
    if pending:
        store = SqliteStore(store_path)
        try:
            store.record_run(record)
        finally:
            store.close()
        return store_path
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        for column in columns:
            store.propose(
                adapter,
                table,
                column,
                schema_fingerprint="fp",
                run_id=_RUN_ID,
                relation_name=row_relation,
                source_digest=row_digest,
            )
        if store_hold_column is not None:
            store.decide(
                adapter,
                table,
                store_hold_column,
                actor="u",
                action=DecisionAction.KEEP_ALIVE,
                reason="held",
            )
        for column in approved:
            store.decide(
                adapter,
                table,
                column,
                actor="u",
                action="approve",
                reason="ok",
                force=column == store_hold_column,
            )
    finally:
        store.close()
    return store_path


def _golden(name: str) -> str:
    return (_FIXTURES / name).read_text(encoding="utf-8")


def _invoke(cli_runner, tmp_path: Path, argv: list[str]):
    result = cli_runner.invoke(cli, argv)
    # Refusals exit through SystemExit; anything else is a traceback
    # escaping as a failure instead of a clean refusal.
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert "Traceback" not in result.stderr
    return (
        result.exit_code,
        _normalize(result.stdout, tmp_path),
        _normalize(result.stderr, tmp_path),
    )


@pytest.mark.parametrize("dialect", ["duckdb", "presto", "mysql", "bigquery", "snowflake"])
def test_ddl_golden_per_dialect(tmp_path, monkeypatch, cli_runner, dialect: str) -> None:
    """Golden DDL for every dialect, from the CLI, with nothing on stderr."""
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    exit_code, stdout, stderr = _invoke(
        cli_runner,
        tmp_path,
        ["emit", "--format", "ddl", "--dialect", dialect, "--store", str(store)],
    )
    assert exit_code == 0
    assert stderr == ""
    assert stdout == _golden(f"ddl-{dialect}.txt")


def test_cleanup_list_golden(tmp_path, monkeypatch, cli_runner) -> None:
    """Golden cleanup list, from the CLI, with nothing on stderr."""
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    exit_code, stdout, stderr = _invoke(
        cli_runner, tmp_path, ["emit", "--format", "cleanup-list", "--store", str(store)]
    )
    assert exit_code == 0
    assert stderr == ""
    assert stdout == _golden("cleanup-list.txt")


def test_checklist_golden(tmp_path, monkeypatch, cli_runner) -> None:
    """Golden checklist report, from the CLI, with nothing on stderr."""
    monkeypatch.chdir(tmp_path)
    store = _seed_store(tmp_path)
    exit_code, stdout, stderr = _invoke(cli_runner, tmp_path, ["checklist", "--store", str(store)])
    assert exit_code == 0
    assert stderr == ""
    assert stdout == _golden("checklist.txt")


@pytest.mark.parametrize("output_format", ["ddl", "cleanup-list"])
def test_withheld_and_scheduled_lines(
    tmp_path, monkeypatch, cli_runner, output_format: str
) -> None:
    """Withheld, kept-on-request and scheduled comment lines, byte-pinned."""
    monkeypatch.chdir(tmp_path)
    store = _seed_store(
        tmp_path,
        columns=["col_a", "col_b", "col_hold"],
        approved=["col_a"],
        store_hold_column="col_hold",
        already_scheduled=["col_sched"],
        already_scheduled_sources={"col_sched": "lists/cleanup"},
    )
    exit_code, stdout, stderr = _invoke(
        cli_runner, tmp_path, ["emit", "--format", output_format, "--store", str(store)]
    )
    assert exit_code == 0
    assert stderr == ""
    assert stdout == _golden(f"withheld-scheduled-{output_format}.txt")


def _refusal_golden(name: str) -> tuple[int, str, str]:
    """Parse a refusal golden: exit code, stdout, stderr."""
    lines = _golden(f"refusal-{name}.txt").splitlines(keepends=True)
    assert lines[0].startswith("exit: ") and lines[1] == "--- stdout ---\n"
    marker = lines.index("--- stderr ---\n")
    stdout = "".join(lines[2:marker])
    stderr = "".join(lines[marker + 1 :])
    return int(lines[0].removeprefix("exit: ").strip()), stdout, stderr


def _case_halted(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, halted=True, halt_reason="circuit breaker tripped", table="t")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _case_unevaluated(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, not_evaluated=["lineage"], table="t")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _case_approval_blocked(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, approved=[], table="t")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _case_withheld_only(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, table="t", store_hold_column="col_a")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _case_unknown_adapter(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, adapter="ghost-plugin", table="t")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _case_refused_only(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, columns=[_HOSTILE_COLUMN], table="t")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _case_refused_beside_drop(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, columns=["ok_col", _HOSTILE_COLUMN], table="t")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _case_missing_store(tmp_path: Path, monkeypatch) -> list[str]:
    return ["emit", "--format", "ddl", "--store", str(tmp_path / "missing.db")]


def _case_bad_dialect(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, table="t")
    return ["emit", "--format", "ddl", "--dialect", "bogus-dialect", "--store", str(store)]


def _case_ack_flag(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, table="t")
    return [
        "emit",
        "--format",
        "ddl",
        "--acknowledge-unevaluated",
        "lineage",
        "--store",
        str(store),
    ]


def _case_include_emitted_no_store(tmp_path: Path, monkeypatch) -> list[str]:
    return ["emit", "--format", "ddl", "--include-emitted"]


def _case_unfinished(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, pending=True, table="t")
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_stale_record(tmp_path: Path, monkeypatch) -> list[str]:
    _seed_store(tmp_path, table="events_wide", columns=["col_a"])
    store_path = tmp_path / "store.db"
    record = make_run_record(
        ["col_a"],
        table="events_wide",
        adapter="duckdb",
        run_id="run_newer",
        recorded_at=_RECORDED_AT,
    )
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "events_wide", "col_a", schema_fingerprint="fp", run_id="run_newer")
        store.decide("duckdb", "events_wide", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return ["emit", "--format", "ddl", "--run-id", _RUN_ID, "--store", str(store_path)]


def _case_several_tables(tmp_path: Path, monkeypatch) -> list[str]:
    _seed_store(tmp_path, table="table_a", columns=["col_a1"])
    store_path = tmp_path / "store.db"
    record = make_run_record(
        ["col_b1"],
        table="table_b",
        adapter="duckdb",
        run_id=_RUN_ID,
        recorded_at=_RECORDED_AT,
    )
    seed_run(store_path, record)
    return ["emit", "--format", "ddl", "--store", str(store_path)]


def _case_deep_table(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, table="a.b.c.d")
    return ["emit", "--format", "ddl", "--store", str(store)]


def _mark_proposals_status(store_path: Path, status: str) -> None:
    """Restamp a seeded run's recommendations step, newest row wins.

    A genuinely failed or skipped save leaves the same stored
    state; restamping pins the gate's rendering of it without
    replaying the failure.
    """
    conn = sqlite3.connect(store_path)
    try:
        seq = conn.execute("SELECT seq FROM scan_runs ORDER BY seq DESC LIMIT 1").fetchone()[0]
        conn.execute(
            "INSERT INTO run_steps (run_seq, step, status, recorded_at)"
            " VALUES (?, 'recommendations', ?, '2026-09-10T00:00:00+00:00')",
            (seq, status),
        )
        conn.commit()
    finally:
        conn.close()


def _fail_gate_read(monkeypatch, *, fail_on: int) -> None:
    """Fail one ``run_by_id`` re-read with a stored-run error.

    Selection reads the row fine; the gate's re-read is what
    fails, as when the row changes between the two reads. Other
    reads pass through untouched.
    """
    real = SqliteBackend.run_by_id
    calls = 0

    def _flaky(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == fail_on:
            raise StoredRunError("record blob failed checksum")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SqliteBackend, "run_by_id", _flaky)


def _case_unfinished_failed(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, table="t")
    _mark_proposals_status(store, "failed")
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_unfinished_skipped_usage(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(
        tmp_path,
        table="t",
        data_source_failures=[DataSourceFailure(check="usage", table="t", columns=["col_a"])],
    )
    _mark_proposals_status(store, "skipped")
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_unfinished_skipped_crash(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, table="t", error="simulated worker crash")
    _mark_proposals_status(store, "skipped")
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_unfinished_skipped_other(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(tmp_path, table="t")
    _mark_proposals_status(store, "skipped")
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_unfinished_superseded(tmp_path: Path, monkeypatch) -> list[str]:
    # A latest run is never naturally superseded (a newer run must
    # stand), so the status is restamped: the gate's superseded
    # refusal has no other fixture.
    store = _seed_store(tmp_path, table="t")
    _mark_proposals_status(store, "superseded")
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_unreadable_run(tmp_path: Path, monkeypatch) -> list[str]:
    # Selection reads the row; only the gate's re-read fails, as
    # when the row changes between the two reads. A statically
    # corrupt row fails selection instead, never the gate.
    store = _seed_store(tmp_path, table="t")
    _fail_gate_read(monkeypatch, fail_on=1)
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _seed_unseen_run(tmp_path: Path, monkeypatch=None) -> Path:
    """A record the store never saw: approvals stamped by another run.

    The seed first saves the record's own rows, then drops them: a
    scan run without the store leaves the record with none of its
    rows behind, which is the state the gate's second text covers.
    """
    store_path = tmp_path / "store.db"
    record = make_run_record(["col_a"], table="t", run_id=_RUN_ID, recorded_at=_RECORDED_AT)
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "col_a", schema_fingerprint="fp", run_id="run2")
        store.decide("duckdb", "t", "col_a", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    conn = sqlite3.connect(store_path)
    try:
        conn.execute("DELETE FROM recommendations WHERE run_id = ?", (_RUN_ID,))
        conn.commit()
    finally:
        conn.close()
    return store_path


def _case_stale_havent_seen(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_unseen_run(tmp_path, monkeypatch)
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_place_relation(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(
        tmp_path,
        table="t",
        relation_name="dev",
        source_digest="d1",
        row_relation="prod",
        row_digest="d1",
    )
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


def _case_place_source(tmp_path: Path, monkeypatch) -> list[str]:
    store = _seed_store(
        tmp_path,
        table="t",
        relation_name="dev",
        source_digest="d1",
        row_relation="dev",
        row_digest="d2",
    )
    return ["emit", "--format", "ddl", "--table", "t", "--store", str(store)]


_REFUSAL_CASES = {
    "halted": _case_halted,
    "unevaluated": _case_unevaluated,
    "approval-blocked": _case_approval_blocked,
    "withheld-only": _case_withheld_only,
    "unknown-adapter": _case_unknown_adapter,
    "refused-only": _case_refused_only,
    "refused-beside-drop": _case_refused_beside_drop,
    "missing-store": _case_missing_store,
    "bad-dialect": _case_bad_dialect,
    "ack-flag": _case_ack_flag,
    "include-emitted-no-store": _case_include_emitted_no_store,
    "unfinished": _case_unfinished,
    "unfinished-failed": _case_unfinished_failed,
    "unfinished-skipped-usage": _case_unfinished_skipped_usage,
    "unfinished-skipped-crash": _case_unfinished_skipped_crash,
    "unfinished-skipped-other": _case_unfinished_skipped_other,
    "unfinished-superseded": _case_unfinished_superseded,
    "unreadable-run": _case_unreadable_run,
    "stale-record": _case_stale_record,
    "stale-havent-seen": _case_stale_havent_seen,
    "place-relation": _case_place_relation,
    "place-source": _case_place_source,
    "several-tables": _case_several_tables,
    "deep-table": _case_deep_table,
}


@pytest.mark.parametrize("name", sorted(_REFUSAL_CASES))
def test_refusal_corpus(tmp_path, monkeypatch, cli_runner, name: str) -> None:
    """Exit code and stdout/stderr split for each refusal in the corpus."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    argv = _REFUSAL_CASES[name](tmp_path, monkeypatch)
    exit_code, stdout, stderr = _invoke(cli_runner, tmp_path, argv)
    _check_marker(_EMIT_MARKERS.get(name), stdout, stderr)
    if _UPDATE_GOLDENS:
        _write_refusal_golden(f"refusal-{name}.txt", exit_code, stdout, stderr)
        return
    want_exit, want_stdout, want_stderr = _refusal_golden(name)
    assert exit_code == want_exit
    assert stdout == want_stdout
    assert stderr == want_stderr


def _write_refusal_golden(name: str, exit_code: int, stdout: str, stderr: str) -> None:
    (_FIXTURES / name).write_text(
        f"exit: {exit_code}\n--- stdout ---\n{stdout}--- stderr ---\n{stderr}",
        encoding="utf-8",
    )


def _check_marker(marker: str | None, stdout: str, stderr: str) -> None:
    """The golden froze the intended gate's output, not an earlier refusal."""
    if marker is not None:
        assert marker in stdout + stderr, f"gate marker {marker!r} missing from the output"


_EMIT_MARKERS = {
    "unfinished-failed": "has recommendations failed — saving failed; scan again.",
    "unfinished-skipped-usage": "usage source failed, recommendations were not refreshed",
    "unfinished-skipped-crash": "the scan crashed",
    "unfinished-skipped-other": "recommendations were skipped",
    "unfinished-superseded": "a newer run's recommendations stand; use the latest run.",
    "unreadable-run": "Store could not be read: record blob failed checksum",
    "stale-havent-seen": "the store hasn't seen run",
    "place-relation": "a different physical relation than this run's record",
    "place-source": "a different warehouse source than this run's record",
}


def _checklist_case(seed, argv_tail: list[str]):
    """A checklist refusal case sharing an emit case's seeding."""

    def _case(tmp_path: Path, monkeypatch):
        store = seed(tmp_path, monkeypatch)
        return ["checklist", *argv_tail, "--store", str(store)]

    return _case


def _seed_pending(tmp_path: Path, monkeypatch) -> Path:
    return _seed_store(tmp_path, pending=True, table="t")


def _seed_failed(tmp_path: Path, monkeypatch) -> Path:
    store = _seed_store(tmp_path, table="t")
    _mark_proposals_status(store, "failed")
    return store


def _seed_skipped_usage(tmp_path: Path, monkeypatch) -> Path:
    store = _seed_store(
        tmp_path,
        table="t",
        data_source_failures=[DataSourceFailure(check="usage", table="t", columns=["col_a"])],
    )
    _mark_proposals_status(store, "skipped")
    return store


def _seed_skipped_crash(tmp_path: Path, monkeypatch) -> Path:
    store = _seed_store(tmp_path, table="t", error="simulated worker crash")
    _mark_proposals_status(store, "skipped")
    return store


def _seed_skipped_other(tmp_path: Path, monkeypatch) -> Path:
    store = _seed_store(tmp_path, table="t")
    _mark_proposals_status(store, "skipped")
    return store


def _seed_superseded_status(tmp_path: Path, monkeypatch) -> Path:
    store = _seed_store(tmp_path, table="t")
    _mark_proposals_status(store, "superseded")
    return store


def _seed_unreadable(tmp_path: Path, monkeypatch) -> Path:
    store = _seed_store(tmp_path, table="t")
    _fail_gate_read(monkeypatch, fail_on=1)
    return store


def _seed_stale_newer(tmp_path: Path, monkeypatch) -> Path:
    # Checklist without --run-id selects the latest run, so a newer
    # record would be selected, not refused. Instead a later
    # observation (no record of its own) stamps last_seen past the
    # latest record: the gate reads it as newer observations.
    _seed_store(tmp_path, table="t", columns=["col_a"])
    store_path = tmp_path / "store.db"
    store = SqliteStore(store_path)
    try:
        store.record_observation(
            "duckdb", "t", {"col_a": "INT"}, schema_fingerprint="fp", run_id="runX"
        )
    finally:
        store.close()
    return store_path


def _seed_place_relation(tmp_path: Path, monkeypatch) -> Path:
    return _seed_store(
        tmp_path,
        table="t",
        relation_name="dev",
        source_digest="d1",
        row_relation="prod",
        row_digest="d1",
    )


def _seed_place_source(tmp_path: Path, monkeypatch) -> Path:
    return _seed_store(
        tmp_path,
        table="t",
        relation_name="dev",
        source_digest="d1",
        row_relation="dev",
        row_digest="d2",
    )


_CHECKLIST_REFUSAL_CASES = {
    "unfinished": _checklist_case(_seed_pending, ["--table", "t"]),
    "unfinished-failed": _checklist_case(_seed_failed, ["--table", "t"]),
    "unfinished-skipped-usage": _checklist_case(_seed_skipped_usage, ["--table", "t"]),
    "unfinished-skipped-crash": _checklist_case(_seed_skipped_crash, ["--table", "t"]),
    "unfinished-skipped-other": _checklist_case(_seed_skipped_other, ["--table", "t"]),
    "unfinished-superseded": _checklist_case(_seed_superseded_status, ["--table", "t"]),
    "unreadable-run": _checklist_case(_seed_unreadable, ["--table", "t"]),
    "stale-record": _checklist_case(_seed_stale_newer, ["--table", "t"]),
    "stale-havent-seen": _checklist_case(_seed_unseen_run, ["--table", "t"]),
    "place-relation": _checklist_case(_seed_place_relation, ["--table", "t"]),
    "place-source": _checklist_case(_seed_place_source, ["--table", "t"]),
}

_CHECKLIST_MARKERS = {
    "unfinished": "has recommendations pending — saving did not finish; scan again.",
    "unfinished-failed": "has recommendations failed — saving failed; scan again.",
    "unfinished-skipped-usage": "usage source failed, recommendations were not refreshed",
    "unfinished-skipped-crash": "the scan crashed",
    "unfinished-skipped-other": "recommendations were skipped",
    "unfinished-superseded": "a newer run's recommendations stand; use the latest run.",
    "unreadable-run": "Store could not be read: record blob failed checksum",
    "stale-record": "the store has newer observations",
    "stale-havent-seen": "the store hasn't seen run",
    "place-relation": "a different physical relation than this run's record",
    "place-source": "a different warehouse source than this run's record",
}


def _checklist_refusal_golden(name: str) -> tuple[int, str, str]:
    """Parse a checklist refusal golden: exit code, stdout, stderr."""
    lines = _golden(f"refusal-checklist-{name}.txt").splitlines(keepends=True)
    assert lines[0].startswith("exit: ") and lines[1] == "--- stdout ---\n"
    marker = lines.index("--- stderr ---\n")
    stdout = "".join(lines[2:marker])
    stderr = "".join(lines[marker + 1 :])
    return int(lines[0].removeprefix("exit: ").strip()), stdout, stderr


@pytest.mark.parametrize("name", sorted(_CHECKLIST_REFUSAL_CASES))
def test_checklist_refusal_corpus(tmp_path, monkeypatch, cli_runner, name: str) -> None:
    """Exit code and stdout/stderr split for each checklist gate refusal."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    argv = _CHECKLIST_REFUSAL_CASES[name](tmp_path, monkeypatch)
    exit_code, stdout, stderr = _invoke(cli_runner, tmp_path, argv)
    _check_marker(_CHECKLIST_MARKERS.get(name), stdout, stderr)
    if _UPDATE_GOLDENS:
        _write_refusal_golden(f"refusal-checklist-{name}.txt", exit_code, stdout, stderr)
        return
    want_exit, want_stdout, want_stderr = _checklist_refusal_golden(name)
    assert exit_code == want_exit
    assert stdout == want_stdout
    assert stderr == want_stderr


def _seed_card(name: str, table: str = "t"):
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table=table, query_count=0, created_date="2020-01-01", data_type="VARCHAR"
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )


def _seed_superseded_pair(tmp_path: Path) -> Path:
    """Two runs: the older run's recommendations recorded superseded."""
    store_path = tmp_path / "store.db"
    store = SqliteStore(store_path)
    try:
        older = make_run_record(
            ["col_a"],
            table="t",
            run_id="runA",
            recorded_at=_RECORDED_AT,
            evidence_cards=[_seed_card("col_a")],
            total_columns=1,
        )
        newer = make_run_record(
            ["col_a"],
            table="t",
            run_id="runB",
            recorded_at=_RECORDED_AT,
            evidence_cards=[_seed_card("col_a")],
            total_columns=1,
        )
        stored_older = store.record_run(older)
        stored_newer = store.record_run(newer)
        assert store.save_evidence(stored_newer) == "saved"
        assert store.save_proposals(stored_newer, newer.evidence_cards) is not None
        assert store.save_evidence(stored_older) == "superseded"
        assert store.save_proposals(stored_older, older.evidence_cards) is None
    finally:
        store.close()
    return store_path


def test_checklist_superseded_render_golden(tmp_path, monkeypatch, cli_runner) -> None:
    """Checklist --run-id renders a superseded run with its banner, exit 0."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATAPRUNE_STORE", raising=False)
    store = _seed_superseded_pair(tmp_path)
    exit_code, stdout, stderr = _invoke(
        cli_runner,
        tmp_path,
        ["checklist", "--table", "t", "--run-id", "runA", "--store", str(store)],
    )
    assert "> This run is superseded: runA is not the latest run for table t" in stdout
    if _UPDATE_GOLDENS:
        (_FIXTURES / "checklist-superseded.txt").write_text(stdout, encoding="utf-8")
        return
    assert exit_code == 0
    assert stderr == ""
    assert stdout == _golden("checklist-superseded.txt")

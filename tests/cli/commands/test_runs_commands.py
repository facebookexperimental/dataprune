# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`runs list` and `runs export`: read-only views over stored runs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import pytest
from outcomes import assert_ok, assert_refused, assert_usage_error
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.models import (
    ColumnMetadata,
    EvidenceCard,
    FunnelStage,
    Verdict,
)
from dataprune.core.runs import RunRecord
from dataprune.storage.contracts import StoreBusyError
from dataprune.storage.sqlite_backend import SqliteBackend

_TS = "2025-01-01T00:00:00+00:00"


def _card(name: str) -> EvidenceCard:
    return EvidenceCard(
        column=ColumnMetadata(
            name=name, table="t", query_count=0, created_date="2020-01-01", data_type="VARCHAR"
        ),
        verdict=Verdict.PRUNE,
        checks=[],
    )


def _rec(
    run_id: str,
    table: str = "t",
    *,
    columns: list[str] | None = None,
    recorded_at: str = _TS,
    **overrides: object,
) -> RunRecord:
    columns = columns if columns is not None else ["a", "b"]
    rec = RunRecord(
        run_id=run_id,
        recorded_at=recorded_at,
        table=table,
        adapter="duckdb",
        evidence_cards=[_card(c) for c in columns],
        funnel_stages=[FunnelStage(name="discovered", count=len(columns), columns=[])],
        funnel={"discovered": len(columns)},
        prunable=list(columns),
        total_columns=len(columns),
    )
    for key, value in overrides.items():
        setattr(rec, key, value)
    return rec


def _seed(path: Path) -> None:
    store = SqliteStore(path)
    try:
        store.record(_rec("run1", table="t", recorded_at="2025-01-01T00:00:00+00:00"))
        store.record(_rec("run2", table="t", recorded_at="2025-01-02T00:00:00+00:00"))
        store.record(_rec("run3", table="other", recorded_at="2025-01-03T00:00:00+00:00"))
        store.record(
            RunRecord.from_failure(
                table="t",
                adapter="duckdb",
                run_id="run4",
                error="RuntimeError: boom",
            )
        )
    finally:
        store.close()


def _flat(text: str) -> str:
    """Console output with wrapping newlines removed (Rich wraps long lines)."""
    return " ".join(text.split())


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_runs_list_shows_step_status_newest_first(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    flat = _flat(out.stdout)
    assert "run4" in flat and "crashed" in flat
    assert "run=saved evidence=skipped recommendations=skipped" in flat
    assert "run=saved evidence=saved recommendations=saved" in flat
    # Newest first: run4 (latest) before run1 (earliest).
    assert flat.index("run4") < flat.index("run3") < flat.index("run2") < flat.index("run1")
    assert "prunable=2 needs_review=0 total=2" in flat


def test_runs_list_table_and_limit_filters(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    out = cli_runner.invoke(cli, ["runs", "list", "--table", "other", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "run3" in out.stdout and "run1" not in out.stdout and "run4" not in out.stdout
    out = cli_runner.invoke(cli, ["runs", "list", "--limit", "2", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "run4" in out.stdout and "run3" in out.stdout
    assert "run2" not in out.stdout and "run1" not in out.stdout
    out = cli_runner.invoke(cli, ["runs", "list", "--table", "missing", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "No runs recorded for table missing" in out.stdout
    out = cli_runner.invoke(cli, ["runs", "list", "--limit", "-1", "--store", str(path)])
    assert out.exit_code == 2
    assert "--limit must be >= 0" in out.stdout + out.stderr


def test_runs_list_empty_store(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "No runs recorded" in out.stdout


def test_runs_list_missing_store(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(tmp_path / "nope.db")])
    assert out.exit_code == 2
    assert "not found" in out.stderr


def _export_lines(out) -> list[dict]:
    """Stdout of an export parses as JSONL, oldest first."""
    assert out.exit_code == 0, out.stdout + out.stderr
    return [json.loads(line) for line in out.stdout.splitlines()]


def test_runs_export_equals_stored_dicts(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.list_runs()
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    rows = _export_lines(out)
    assert len(rows) == len(stored)
    # Oldest first: the last line is the latest run.
    for row, stored_run in zip(rows, reversed(stored), strict=True):
        expected = stored_run.record.to_dict()
        expected["notify_error"] = stored_run.notify_error
        expected["notify_undelivered"] = list(stored_run.notify_owed)
        assert row == expected


def test_runs_export_lines_parse_as_stored_records(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    store = SqliteStore(path, read_only=True)
    try:
        stored = store.list_runs()
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    rows = _export_lines(out)
    assert len(rows) == len(stored)
    # Oldest first: each line parses back to its stored record.
    for row, stored_run in zip(rows, reversed(stored), strict=True):
        assert RunRecord.from_dict(row) == stored_run.record

    out = cli_runner.invoke(cli, ["runs", "export", "--table", "other", "--store", str(path)])
    rows = _export_lines(out)
    assert len(rows) == 1
    assert rows[0]["run_id"] == "run3"

    out = cli_runner.invoke(cli, ["runs", "export", "--run-id", "run1", "--store", str(path)])
    rows = _export_lines(out)
    assert len(rows) == 1
    assert rows[0]["run_id"] == "run1"

    out = cli_runner.invoke(cli, ["runs", "export", "--latest", "--store", str(path)])
    rows = _export_lines(out)
    assert len(rows) == 1
    # Latest overall is the crash run (newest seq).
    assert rows[0]["run_id"] == "run4"

    out = cli_runner.invoke(
        cli, ["runs", "export", "--latest", "--table", "other", "--store", str(path)]
    )
    rows = _export_lines(out)
    assert rows[0]["run_id"] == "run3"


def test_runs_export_errors(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    out = cli_runner.invoke(cli, ["runs", "export", "--run-id", "missing", "--store", str(path)])
    assert out.exit_code == 1
    assert "No run missing" in out.stderr
    out = cli_runner.invoke(
        cli, ["runs", "export", "--run-id", "run1", "--latest", "--store", str(path)]
    )
    assert out.exit_code == 2
    assert "exactly one of --run-id and --latest" in out.stdout + out.stderr
    out = cli_runner.invoke(
        cli, ["runs", "export", "--run-id", "run1", "--table", "other", "--store", str(path)]
    )
    assert out.exit_code == 1
    assert "No run run1 for table other" in out.stderr

    empty = tmp_path / "empty.db"
    SqliteStore(empty).close()
    out = cli_runner.invoke(cli, ["runs", "export", "--latest", "--store", str(empty)])
    assert out.exit_code == 1
    assert "No runs recorded" in out.stderr
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(empty)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert out.stdout == ""


def test_runs_export_refused_store_errors_on_stderr(tmp_path: Path, monkeypatch, cli_runner):
    """A refused store's error goes to stderr; stdout stays empty (pure JSONL)."""
    from helpers import fixture_path

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "prerelease.db"
    path.write_bytes(fixture_path("prerelease-store.db").read_bytes())
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    assert out.exit_code != 0
    assert out.stdout == ""
    # One refusal line (besides the pre-existing Store announce on stderr).
    assert out.stderr.count("older DataPrune version") == 1
    assert "Traceback" not in out.stderr

    # Busy at open: the busy line goes to stderr, never into the JSONL stream.
    busy_path = tmp_path / "busy.db"
    _seed(busy_path)

    def _busy_open(self, *args, **kwargs):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy store at open.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(SqliteBackend, "__init__", _busy_open)
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(busy_path)])
    assert out.exit_code != 0
    assert out.stdout == ""
    assert "could not be opened" in out.stderr
    assert "store is busy" in out.stderr
    assert "Traceback" not in out.stderr


def test_runs_export_to_file_is_atomic(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    before = _hash(path)
    target = tmp_path / "export.jsonl"
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(target)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert out.stdout == ""
    assert "Exported 4 run(s)" in out.stderr
    assert _hash(path) == before
    assert not list(tmp_path.glob(".*.tmp"))
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert json.loads(lines[0])["run_id"] == "run1"
    assert json.loads(lines[-1])["run_id"] == "run4"
    # Round trip: the file parses back to the stored records.
    for line in lines:
        assert RunRecord.from_dict(json.loads(line)).run_id


def test_runs_export_never_follows_planted_temp_symlink(tmp_path: Path, monkeypatch, cli_runner):
    """A symlink planted at a guessable temp path is never written through.

    Another local user plants `.<name>.<pid>.tmp` as a link to a
    file the exporter owns: the export must land in its target
    and the linked file must keep its bytes.
    """
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    planted = tmp_path / f".export.jsonl.{os.getpid()}.tmp"
    planted.symlink_to(victim)
    target = tmp_path / "export.jsonl"
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(target)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert len(target.read_text(encoding="utf-8").splitlines()) == 4
    assert [p for p in tmp_path.glob(".*.tmp") if p != planted] == []


def test_runs_export_to_directory_leaves_no_temp_file(tmp_path: Path, monkeypatch, cli_runner):
    """A failed export removes its temp file instead of leaving a hidden copy."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    target = tmp_path / "adir"
    target.mkdir()
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(target)])
    assert out.exit_code != 0
    assert "Could not write export" in out.stderr
    assert not list(tmp_path.glob(".*.tmp"))


def test_runs_export_to_symlink_to_directory_refuses(tmp_path: Path, monkeypatch, cli_runner):
    """An --output link naming a directory refuses as a directory."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    directory = tmp_path / "outdir"
    directory.mkdir()
    target = tmp_path / "export.jsonl"
    target.symlink_to(directory, target_is_directory=True)
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(target)])
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Could not write export" in out.stderr
    assert "Is a directory" in out.stderr
    assert target.is_symlink()
    assert list(directory.iterdir()) == []
    assert not list(tmp_path.glob(".*.tmp"))


def test_runs_export_matches_stored_run_emit_reads(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.record(_rec("run1"))
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "b", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    exported = tmp_path / "latest.jsonl"
    out = cli_runner.invoke(
        cli,
        ["runs", "export", "--latest", "--store", str(path), "--output", str(exported)],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    # Emit reads the stored run (the export above already verified it).
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "t",
            "--store",
            str(path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "a" in out.stdout and "b" in out.stdout


def test_list_and_export_leave_store_byte_identical(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    before = _hash(path)
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert _hash(path) == before
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert _hash(path) == before
    out = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(path), "--output", str(tmp_path / "e.jsonl")]
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert _hash(path) == before


def test_runs_list_busy_reports_read_only_busy(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_STORE_BUSY_TIMEOUT", "0.1")
    path = tmp_path / "rec.db"
    _seed(path)
    acquired = threading.Event()

    def _hold() -> None:
        conn = sqlite3.connect(path)
        try:
            conn.execute("BEGIN EXCLUSIVE")
            acquired.set()
            time.sleep(2)
            conn.execute("ROLLBACK")
        finally:
            conn.close()

    holder = threading.Thread(target=_hold)
    holder.start()
    try:
        assert acquired.wait(timeout=10), "holder never acquired the lock"
        out = cli_runner.invoke(cli, ["runs", "list", "--store", str(path)])
        assert out.exit_code == 1
        assert "could not read the store" in out.stderr
    finally:
        holder.join(timeout=10)


def test_runs_group_help(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["runs", "--help"])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "list" in out.stdout and "export" in out.stdout


def test_runs_export_full_file_lists_all_runs(tmp_path: Path, monkeypatch, cli_runner):
    """A full export (no --latest) lists every run; emit reads the latest stored run."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.record(_rec("run1", table="t", recorded_at="2025-01-01T00:00:00+00:00"))
        store.record(_rec("run2", table="t", recorded_at="2025-01-02T00:00:00+00:00"))
        store.decide("duckdb", "t", "a", actor="u", action="approve", reason="ok")
        store.decide("duckdb", "t", "b", actor="u", action="approve", reason="ok")
    finally:
        store.close()
    exported = tmp_path / "all.jsonl"
    out = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(path), "--output", str(exported)]
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    rows = [json.loads(line) for line in exported.read_text(encoding="utf-8").splitlines()]
    assert [row["run_id"] for row in rows] == ["run1", "run2"]
    out = cli_runner.invoke(
        cli,
        [
            "emit",
            "--format",
            "ddl",
            "--table",
            "t",
            "--store",
            str(path),
        ],
    )
    assert out.exit_code == 0, out.stdout + out.stderr
    assert 'DROP COLUMN "a"' in out.stdout


def test_runs_export_run_id_exports_all_tables(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.record(_rec("shared", table="t1"))
        store.record(_rec("shared", table="t2"))
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["runs", "export", "--run-id", "shared", "--store", str(path)])
    rows = _export_lines(out)
    assert {row["table"] for row in rows} == {"t1", "t2"}
    out = cli_runner.invoke(
        cli, ["runs", "export", "--run-id", "shared", "--table", "t1", "--store", str(path)]
    )
    rows = _export_lines(out)
    assert len(rows) == 1 and rows[0]["table"] == "t1"


def test_runs_export_refuses_unfinished_by_default(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.record_run(_rec("run1"))
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    assert out.exit_code == 1
    assert "run1" in out.stderr
    assert "evidence pending" in out.stderr
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--include-unfinished"])
    rows = _export_lines(out)
    assert len(rows) == 1 and rows[0]["run_id"] == "run1"
    assert "unfinished run run1" in out.stderr
    assert "evidence pending" in out.stderr


def test_runs_export_refuses_proposals_pending(tmp_path: Path, monkeypatch, cli_runner):
    """Only recommendations unfinished: the refusal names proposals, not evidence."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        stored = store.record_run(_rec("run1"))
        assert store.save_evidence(stored) == "saved"
    finally:
        store.close()
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    assert out.exit_code == 1
    assert "recommendations pending" in out.stderr


def test_runs_export_output_guard(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    before = _hash(path)
    for target in (path, tmp_path / "rec.db-journal", tmp_path / "rec.db-wal"):
        out = cli_runner.invoke(
            cli, ["runs", "export", "--store", str(path), "--output", str(target)]
        )
        assert out.exit_code == 1
        assert out.stdout == ""
        assert "would overwrite the store" in out.stderr
    assert _hash(path) == before
    assert not (tmp_path / "rec.db-wal").exists()


def test_runs_export_output_guard_samefile(tmp_path: Path, monkeypatch, cli_runner):
    """A hard link to the store is refused: resolved paths differ, samefile agrees."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    before = _hash(path)
    link = tmp_path / "other-name.db"
    os.link(path, link)
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(link)])
    assert out.exit_code == 1
    assert out.stdout == ""
    assert "would overwrite the store" in out.stderr
    assert _hash(path) == before


def test_runs_list_limit_zero_shows_nothing(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    out = cli_runner.invoke(cli, ["runs", "list", "--limit", "0", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    assert "run1" not in out.stdout
    assert "No runs recorded" not in out.stdout


def test_runs_list_corrupt_payload_is_one_line(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE scan_runs SET record_gzip = ? WHERE run_id = 'run1'", (b"not gzip",))
    conn.commit()
    conn.close()
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(path)])
    assert out.exit_code == 1
    assert "Traceback" not in out.stdout + out.stderr
    assert "could not be read" in out.stdout + out.stderr


def test_runs_export_corrupt_run_with_markup_path_prints_literally(
    tmp_path: Path, monkeypatch, cli_runner
):
    """A corrupt run in a markup-looking store path prints the path literally.

    The read-failure line escapes the path at construction, so a
    `[bold]` path never renders as Rich markup.
    """
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "store-[bold]" / "rec.db"
    path.parent.mkdir()
    _seed(path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE scan_runs SET record_gzip = ? WHERE run_id = 'run1'", (b"not gzip",))
    conn.commit()
    conn.close()
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    assert out.exit_code == 1
    text = out.stdout + out.stderr
    assert "could not be read" in text
    assert "store-[bold]/rec.db" in text
    assert "\x1b" not in text


def test_runs_list_busy_after_open_uses_read_wording(tmp_path: Path, monkeypatch, cli_runner):
    """The list body's busy handler prints the read message, not the write one."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)

    def _busy(self, *args, **kwargs):
        # The backend translates a locked database into StoreBusyError;
        # raising the translated error simulates a busy read after open.
        raise StoreBusyError(sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(SqliteBackend, "list_runs", _busy)
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(path)])
    assert out.exit_code == 1
    assert "could not read the store" in out.stdout + out.stderr
    assert "nothing was recorded" not in out.stdout + out.stderr


def test_runs_list_missing_store_hint(tmp_path: Path, monkeypatch, cli_runner):
    monkeypatch.chdir(tmp_path)
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(tmp_path / "nope.db")])
    assert out.exit_code == 2
    assert "Store not found" not in out.stdout
    assert "no runs have been recorded to it" in out.stderr


@pytest.mark.parametrize("suffix", ["-journal", "-wal", "-shm"])
def test_runs_export_output_guard_symlinked_store(
    tmp_path: Path, monkeypatch, cli_runner, suffix: str
):
    """Through a symlink, the real store's SQLite siblings refuse the export.

    SQLite journals beside the real file, so `--output` at the
    real sibling would land on the live journal.
    """
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    real = data / "store.db"
    _seed(real)
    before = _hash(real)
    link = home / "dataprune.db"
    link.symlink_to(real)
    target = data / f"store.db{suffix}"
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(link), "--output", str(target)])
    assert_refused(out, message="would overwrite the store")
    assert not target.exists()
    assert _hash(real) == before


def test_runs_export_of_v3_record_has_no_keep_alive_keys(tmp_path: Path, monkeypatch, cli_runner):
    """Exporting a v3 row carries none of the retired keep-alive keys."""
    import json as _json

    from helpers import make_run_record, seed_v3_run

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    seed_v3_run(path, make_run_record(["a"]), recorded_file="old.json")
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    assert out.exit_code == 0, out.stdout + out.stderr
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    assert lines, out.stdout + out.stderr
    for line in lines:
        payload = _json.loads(line)
        assert not [
            key for key in payload if "keep_alive" in key or key == "matcher_context_digest"
        ]


def test_runs_export_store_refusal_text_byte_identical(tmp_path: Path, monkeypatch, cli_runner):
    """The store refusal line keeps its exact text through the shared list."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    target = tmp_path / "rec.db-journal"
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(target)])
    assert_refused(out, message="would overwrite the store")
    expected = (
        f"--output {target} would overwrite the store {path} — choose a different output file"
    )
    assert expected in out.stderr.splitlines()


def test_runs_export_output_loads_malformed_config_fail_closed(
    tmp_path: Path, monkeypatch, cli_runner
):
    """`--output` with a malformed cwd config fails closed, even with `--store`.

    Export loads the config, so a config that cannot be parsed is
    a usage error and nothing is written — the same fail-closed
    shape scan already has.
    """
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    (tmp_path / "dataprune.yml").write_text("bogus_section:\n  path: [unclosed\n", encoding="utf-8")
    target = tmp_path / "out.jsonl"
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(target)])
    assert_usage_error(out, message="dataprune.yml")
    assert not target.exists()


def test_runs_export_stdout_ignores_malformed_config(tmp_path: Path, monkeypatch, cli_runner):
    """Without `--output`, the same malformed config changes nothing."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    (tmp_path / "dataprune.yml").write_text("bogus_section:\n  path: [unclosed\n", encoding="utf-8")
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path)])
    assert_ok(out)
    first = json.loads(out.stdout.strip().splitlines()[0])
    assert first["run_id"] == "run1"


def test_runs_export_succeeds_without_recorded_tag_file(tmp_path: Path, monkeypatch, cli_runner):
    """A run still exports to a plain file."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        store.record(_rec("run1", table="t"))
    finally:
        store.close()
    target = tmp_path / "out.jsonl"
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(target)])
    assert_ok(out)
    assert target.exists()
    assert '"run_id": "run1"' in target.read_text(encoding="utf-8")


def test_runs_export_refuses_sqlite_copy_by_content(tmp_path: Path, monkeypatch, cli_runner):
    """`--output` on a SQLite copy no list names refuses by content."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    copy = tmp_path / "copy.db"
    copy.write_bytes(path.read_bytes())
    before = copy.read_bytes()
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(copy)])
    assert_refused(out, message="would overwrite")
    assert "a SQLite database" in out.stderr
    assert copy.read_bytes() == before


def test_runs_export_replaces_report_text_and_previous_export(
    tmp_path: Path, monkeypatch, cli_runner
):
    """Markdown, text and a previous JSONL export stay replaceable."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    report = tmp_path / "report.md"
    report.write_bytes(b"# DataPrune report\n")
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(report)])
    assert_ok(out)
    assert '"run_id"' in report.read_text(encoding="utf-8")
    text = tmp_path / "notes.txt"
    text.write_bytes(b"plain text\n")
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(text)])
    assert_ok(out)
    assert '"run_id"' in text.read_text(encoding="utf-8")
    previous = tmp_path / "previous.jsonl"
    previous.write_bytes(b'{"run_id": "old"}\n')
    out = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(path), "--output", str(previous)]
    )
    assert_ok(out)
    assert '"run_id": "run1"' in previous.read_text(encoding="utf-8")


def test_runs_export_replaces_previous_export_twice(tmp_path: Path, monkeypatch, cli_runner):
    """A re-export over a previous export lands again."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    target = tmp_path / "out.jsonl"
    first = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(path), "--output", str(target)]
    )
    assert_ok(first)
    before = target.read_bytes()
    assert b'"run_id"' in before
    second = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(path), "--output", str(target)]
    )
    assert_ok(second)
    assert target.read_bytes() == before


@pytest.mark.requires_nonroot
def test_runs_export_unreadable_unlisted_file_writes_cleanly(
    tmp_path: Path, monkeypatch, cli_runner
):
    """An unreadable, unlisted `--output` is not a content refusal."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    target = tmp_path / "plain.txt"
    target.write_bytes(b"plain text\n")
    target.chmod(0o000)
    try:
        out = cli_runner.invoke(
            cli, ["runs", "export", "--store", str(path), "--output", str(target)]
        )
    finally:
        target.chmod(0o644)
    assert "would overwrite" not in (out.stdout + out.stderr)
    assert_ok(out)


def test_runs_export_refuses_journal_and_wal(tmp_path: Path, monkeypatch, cli_runner):
    """`--output` on a rollback journal or WAL refuses, bytes unchanged."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    journal = tmp_path / "copy.db-journal"
    journal.write_bytes(bytes.fromhex("d9d505f920a163d7") + b"\x00" * 100)
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(journal)])
    assert_refused(out, message="would overwrite")
    assert "a SQLite rollback journal" in out.stderr
    assert journal.read_bytes() == bytes.fromhex("d9d505f920a163d7") + b"\x00" * 100
    for magic in ("377f0682", "377f0683"):
        wal = tmp_path / f"copy-{magic}.db-wal"
        wal.write_bytes(bytes.fromhex(magic) + b"\x00" * 100)
        out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(wal)])
        assert_refused(out, message="would overwrite")
        assert "a SQLite write-ahead log" in out.stderr
        assert wal.read_bytes() == bytes.fromhex(magic) + b"\x00" * 100


def test_runs_export_replaces_large_previous_export(tmp_path: Path, monkeypatch, cli_runner):
    """A re-export over a JSONL export past one megabyte lands."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    line = (
        json.dumps(
            {"adapter": "duckdb", "table": "t", "run_id": "old-" + "o" * 80},
            sort_keys=True,
        )
        + "\n"
    )
    previous = tmp_path / "previous.jsonl"
    raw = (line * 9000).encode("utf-8")
    assert len(raw) > 1024 * 1024
    previous.write_bytes(raw)
    out = cli_runner.invoke(
        cli, ["runs", "export", "--store", str(path), "--output", str(previous)]
    )
    assert_ok(out)
    text = previous.read_text(encoding="utf-8")
    assert '"run_id": "run1"' in text
    assert "old-" not in text


def test_runs_export_replaces_single_object_and_empty(tmp_path: Path, monkeypatch, cli_runner):
    """A single-object export and an empty file stay replaceable."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "rec.db"
    _seed(path)
    single = tmp_path / "single.json"
    single.write_bytes(
        json.dumps(
            {"adapter": "duckdb", "table": "t", "run_id": "old", "total_columns": 5},
            sort_keys=True,
        ).encode("utf-8")
    )
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(single)])
    assert_ok(out)
    assert '"run_id": "run1"' in single.read_text(encoding="utf-8")
    empty = tmp_path / "empty.json"
    empty.write_bytes(b"")
    out = cli_runner.invoke(cli, ["runs", "export", "--store", str(path), "--output", str(empty)])
    assert_ok(out)
    assert '"run_id": "run1"' in empty.read_text(encoding="utf-8")

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unwritable stores fail with one clean line, never a traceback.

A read-only store file or directory must name the path and the fix
("make <path> and its directory writable"), exit 1, and — for a scan —
fail before scanning, with no run record appended.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import cli


def _seed(store_path: Path) -> None:
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1", verdict="prune")
    finally:
        store.close()


def _make_read_only(path: Path) -> None:
    path.chmod(0o444)


def _restore(path: Path) -> None:
    path.chmod(0o644)


@pytest.mark.requires_nonroot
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
def test_decision_on_read_only_store_file_is_one_clean_line(
    tmp_path, monkeypatch, cli_runner, args
):
    """Every decision command on a read-only store file names the fix."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    if args[0] == "reopen":
        # Reopen is only legal from a decided state (approve first).
        first = SqliteStore(store_path)
        try:
            first.decide("duckdb", "t", "c", actor="u", action="approve", reason="ok")
        finally:
            first.close()
    _make_read_only(store_path)
    try:
        out = cli_runner.invoke(cli, [*args, "--store", str(store_path)])
    finally:
        _restore(store_path)
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    assert "readonly" not in out.stdout.lower().replace("read-only", "")
    assert "read-only" in out.stderr
    assert str(store_path) in out.stdout
    assert f"make {store_path} and its directory writable" in out.stderr
    # Nothing was recorded: the decision did not land.
    store = SqliteStore(store_path)
    try:
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        expected = ["propose", "approve"] if args[0] == "reopen" else ["propose"]
        assert [e.action.value for e in rec.events] == expected
    finally:
        store.close()


@pytest.mark.requires_nonroot
def test_decision_on_read_only_store_directory_is_one_clean_line(tmp_path, monkeypatch, cli_runner):
    """A writable file in a read-only directory fails the same clean way."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_dir = tmp_path / "store_dir"
    store_dir.mkdir()
    store_path = store_dir / "rec.db"
    _seed(store_path)
    store_dir.chmod(0o555)
    try:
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
        store_dir.chmod(0o755)
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    assert str(store_path) in out.stdout
    assert f"make {store_path} and its directory writable" in out.stderr


@pytest.mark.requires_nonroot
def test_new_store_in_read_only_directory_names_the_fix(tmp_path, monkeypatch, cli_runner):
    """Creating a store in a read-only directory names the fix, not SQLite."""
    monkeypatch.chdir(tmp_path)
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro_dir.chmod(0o555)
    try:
        out = cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "duckdb",
                "--no-notify",
                "--store",
                str(ro_dir / "rec.db"),
            ],
        )
    finally:
        ro_dir.chmod(0o755)
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    assert "unable to open database file" not in out.stdout + out.stderr
    assert "make " in out.stderr and "and its directory writable" in out.stderr


@pytest.mark.requires_nonroot
def test_scan_into_unwritable_store_fails_before_scanning(tmp_path, monkeypatch, cli_runner):
    """Scanning into an unwritable store fails up front, with no run record."""
    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    _make_read_only(store_path)
    track_path = tmp_path / "runs.jsonl"
    try:
        out = cli_runner.invoke(
            cli,
            [
                "scan",
                "--adapter",
                "duckdb",
                "--no-notify",
                "--max-prune-fraction",
                "1",
                "--store",
                str(track_path),
                "--store",
                str(store_path),
            ],
        )
    finally:
        _restore(store_path)
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "Traceback" not in out.stdout + out.stderr
    assert f"make {store_path} and its directory writable" in out.stderr
    assert not track_path.exists()


def test_check_writable_probe_leaves_store_unchanged(tmp_path):
    """The writability probe writes nothing and leaves the store usable."""
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    store = SqliteStore(store_path)
    try:
        store.check_writable()
        rec = store.get("duckdb", "t", "c")
        assert rec is not None
        assert [e.action.value for e in rec.events] == ["propose"]
    finally:
        store.close()


@pytest.mark.requires_nonroot
def test_check_writable_on_read_only_store_raises(tmp_path):
    """The writability probe fails on a read-only store file."""
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    _make_read_only(store_path)
    try:
        store = SqliteStore(store_path)
    finally:
        pass
    try:
        with pytest.raises(sqlite3.OperationalError):
            store.check_writable()
    finally:
        store.close()
        _restore(store_path)
        os.chmod(store_path, 0o644)


def test_directory_as_store_path_keeps_raw_unable_to_open(tmp_path, monkeypatch, cli_runner):
    """A non-read-only 'unable to open database file' keeps its raw error.

    The store path is an existing directory, which SQLite reports the
    same way as a read-only directory — but the path is writable, so
    the writability check must not relabel it read-only. Removing the
    path check fails this test.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    store_path.mkdir()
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
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "unable to open database file" in out.stderr
    assert "read-only" not in out.stdout
    assert "Traceback" not in out.stdout + out.stderr


def test_store_open_failure_prints_own_error(tmp_path, monkeypatch, cli_runner):
    """A store-open failure prints its own error, nothing else."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAPRUNE_ACTOR", "tester")
    store_path = tmp_path / "rec.db"
    store_path.mkdir()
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
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "could not be opened" in out.stderr


def test_backstop_does_not_map_unable_to_open_to_read_only(tmp_path, monkeypatch, cli_runner):
    """An 'unable to open' escaping every handler is not called read-only.

    The group backstop knows no store path, so it cannot apply the
    writability check: only errors that say read-only on their face
    get the read-only message. A non-read-only unable-to-open keeps
    its raw error instead of being mislabelled. The raise comes from
    the checklist currency check, which no per-command handler wraps,
    so it reaches the backstop.
    """

    from helpers import make_run_record

    import dataprune.cli.commands._emit_context as emit_context_mod

    monkeypatch.chdir(tmp_path)
    store_path = tmp_path / "rec.db"
    _seed(store_path)
    from helpers import seed_run

    seed_run(store_path, make_run_record(["c"], run_id="run1", table="t"))

    def _unable_to_open(*args, **kwargs):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(emit_context_mod, "newer_store_run_ids", _unable_to_open)
    # The raw unable-to-open error propagates; the backstop must not
    # relabel it read-only.
    out = cli_runner.invoke(
        cli,
        ["checklist", "--store", str(store_path)],
        expect_exception=sqlite3.OperationalError,
    )
    assert out.exit_code == 1, out.stdout + out.stderr
    assert "read-only" not in out.stdout + out.stderr
    assert isinstance(out.exception, sqlite3.OperationalError)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unsupported stores are refused, never migrated or modified.

A store with no application_id stamp is refused;
opening it must fail closed with one message and leave the file
byte-identical. Fresh stores are stamped with the release
application_id and user_version 6. Stores stamped with an older
version are refused the same way.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest
from helpers import fixture_path, make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.storage.sqlite_backend import (
    APPLICATION_ID,
    CURRENT_SCHEMA_VERSION,
    NotAStoreError,
)

UNSUPPORTED_STORE_PHRASE = "store created by an older DataPrune version; this version can't read it"


def _prerelease_copy(tmp_path: Path) -> Path:
    # Built once with main 72afe2b code (SqliteStore.record of one run
    # plus one approval): application_id 0, user_version 2.
    dest = tmp_path / "prerelease.db"
    dest.write_bytes(fixture_path("prerelease-store.db").read_bytes())
    return dest


def test_prerelease_store_refused_without_modification(tmp_path: Path):
    path = _prerelease_copy(tmp_path)
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune version"):
        SqliteStore(path)
    assert path.read_bytes() == before


def test_prerelease_store_refused_read_only_without_modification(tmp_path: Path):
    path = _prerelease_copy(tmp_path)
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune version"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before


def test_cli_evidence_with_prerelease_store_refuses_without_fallback_note(
    tmp_path: Path, cli_runner
):
    """evidence with a refused store refuses first, no "running a fresh scan" note."""
    path = _prerelease_copy(tmp_path)
    out = cli_runner.invoke(cli, ["evidence", "--table", "t", "--store", str(path)])
    assert out.exit_code != 0, out.stdout
    assert "older DataPrune version" in out.stderr
    assert "running a fresh scan" not in out.stdout


def test_cli_scan_with_prerelease_store_refuses(tmp_path: Path, cli_runner):
    path = _prerelease_copy(tmp_path)
    before = path.read_bytes()
    out = cli_runner.invoke(
        cli,
        ["scan", "--adapter", "duckdb", "--no-notify", "--store", str(path)],
    )
    assert out.exit_code != 0, out.stdout
    assert "older DataPrune version" in out.stderr
    assert path.read_bytes() == before


def test_fresh_store_is_stamped(tmp_path: Path):
    path = tmp_path / "rec.db"
    store = SqliteStore(path)
    try:
        pass
    finally:
        store.close()
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA application_id").fetchone()[0] == APPLICATION_ID
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6
        assert CURRENT_SCHEMA_VERSION == 6
    finally:
        conn.close()


def _v1_copy(tmp_path: Path) -> Path:
    # Built once with pre-schema-v2 code (one run plus one approval):
    # stamped application_id, user_version 1.
    dest = tmp_path / "v1.db"
    dest.write_bytes(fixture_path("v1-store.db").read_bytes())
    return dest


def _v2_copy(tmp_path: Path) -> Path:
    # Built once with schema-v2 code (one run plus one approval):
    # stamped application_id, user_version 2.
    dest = tmp_path / "v2.db"
    dest.write_bytes(fixture_path("v2-store.db").read_bytes())
    return dest


@pytest.mark.parametrize("copy", [_v1_copy, _v2_copy])
def test_old_store_refused_without_modification(tmp_path: Path, copy):
    path = copy(tmp_path)
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune version"):
        SqliteStore(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("copy", [_v1_copy, _v2_copy])
def test_old_store_refused_read_only_without_modification(tmp_path: Path, copy):
    path = copy(tmp_path)
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune version"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("copy", [_v1_copy, _v2_copy])
@pytest.mark.parametrize(
    "args",
    [
        ["scan", "--adapter", "duckdb", "--no-notify"],
        ["evidence", "--table", "t"],
        ["approve", "--table", "t", "--column", "c", "--reason", "ok"],
        ["runs", "list"],
    ],
)
def test_cli_commands_refuse_old_store(tmp_path: Path, cli_runner, copy, args: list[str]):
    path = copy(tmp_path)
    before = path.read_bytes()
    out = cli_runner.invoke(cli, [*args, "--store", str(path)])
    assert out.exit_code != 0, out.stdout
    assert "older DataPrune version" in out.stderr
    assert path.read_bytes() == before


def test_other_stamped_store_refused(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA application_id = 12345")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune version"):
        SqliteStore(path)


def test_table_less_file_with_foreign_application_id_stays_foreign(tmp_path: Path):
    """A file another app created (its own id, no tables) is foreign, not initialized."""
    path = tmp_path / "foreign.db"
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA application_id = 12345")
        conn.commit()
    finally:
        conn.close()
    before = path.read_bytes()
    with pytest.raises(NotAStoreError, match="not a DataPrune store"):
        SqliteStore(path)
    assert path.read_bytes() == before
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA application_id").fetchone()[0] == 12345
    finally:
        conn.close()


def test_foreign_application_id_still_foreign(tmp_path: Path):
    path = tmp_path / "foreign.db"
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE other (x TEXT)")
        conn.execute("PRAGMA application_id = 12345")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(NotAStoreError):
        SqliteStore(path)


def test_version_1_store_refused_with_prerelease_message(tmp_path: Path):
    """A store stamped with the previous schema version is refused, never read."""
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune version"):
        SqliteStore(path)
    with pytest.raises(sqlite3.DatabaseError, match="older DataPrune version"):
        SqliteStore(path, read_only=True)
    assert path.read_bytes() == before


def test_newer_store_still_refused(tmp_path: Path):
    path = tmp_path / "rec.db"
    SqliteStore(path).close()
    conn = sqlite3.connect(path)
    try:
        conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(sqlite3.DatabaseError, match=f"schema v{CURRENT_SCHEMA_VERSION + 1}"):
        SqliteStore(path)


def _schema_3_store(tmp_path: Path) -> Path:
    path = tmp_path / "schema3.db"
    seed_run(path, make_run_record(["cold"], table="t", adapter="duckdb"))
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA user_version = 3")
        conn.commit()
    finally:
        conn.close()
    return path


@pytest.mark.parametrize(
    "args",
    [
        ["runs", "list"],
        ["runs", "export", "--latest"],
        ["emit", "--format", "ddl", "--table", "t"],
    ],
)
def test_schema_3_store_refused_by_readers(tmp_path: Path, cli_runner, args: list[str]):
    """A schema-3 store is refused at open, never read or migrated."""
    path = _schema_3_store(tmp_path)
    before = path.read_bytes()
    out = cli_runner.invoke(cli, [*args, "--store", str(path)])
    assert out.exit_code == 1, out.stdout + out.stderr
    assert UNSUPPORTED_STORE_PHRASE in " ".join(out.stderr.split())
    assert path.read_bytes() == before


def test_older_store_refusal_says_what_is_lost(tmp_path: Path, cli_runner):
    """The refusal names the lost decisions and how to list and re-add holds."""
    path = _schema_3_store(tmp_path)
    out = cli_runner.invoke(cli, ["runs", "list", "--store", str(path)])
    assert out.exit_code == 1, out.stdout + out.stderr
    text = " ".join(out.stderr.split())
    assert "this version can't read it" in text
    assert "decisions recorded in it (holds, approvals and rejections) don't carry over" in text
    assert "dataprune history --table <table> --store <path>" in text
    assert "dataprune removal-report --json --store <path>" in text
    assert (
        "dataprune hold add --table <table> --column <column> --adapter <adapter> "
        "--reason '<reason>' [--expires-at <expiry>] --store <path>"
    ) in text
    assert (
        "dataprune reject --table <table> --column <column> --adapter <adapter> "
        "--reason '<reason>' [--expires-at <expiry>] --store <path>"
    ) in text
    assert "each keep_alive and reject event's reason and expiry" in text
    assert "hold import" not in text


def test_older_store_remedy_options_exist_in_cli_help(cli_runner):
    """Every option in the hold-add/reject remedy templates exists in --help."""
    from dataprune.storage.sqlite_schema import unsupported_store_error

    text = str(unsupported_store_error())
    hold_template = re.search(r"`dataprune hold add (.*?)`", text)
    reject_template = re.search(r"`dataprune reject (.*?)`", text)
    assert hold_template is not None, text
    assert reject_template is not None, text
    hold_help = cli_runner.invoke(cli, ["hold", "add", "--help"])
    assert hold_help.exit_code == 0, hold_help.stdout + hold_help.stderr
    reject_help = cli_runner.invoke(cli, ["reject", "--help"])
    assert reject_help.exit_code == 0, reject_help.stdout + reject_help.stderr
    for option in re.findall(r"--[a-z][a-z-]+", hold_template.group(1)):
        assert option in hold_help.stdout, option
    for option in re.findall(r"--[a-z][a-z-]+", reject_template.group(1)):
        assert option in reject_help.stdout, option

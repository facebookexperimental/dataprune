# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A v5 store upgrades on its first write, never on a read or a refusal."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from helpers import deny_notify
from outcomes import assert_ok, assert_refused
from store_harness import SqliteStore

from dataprune.cli.app import cli
from dataprune.core.tag_keys import TAG_FORMAT_MARKER, encode_tag_key

FIXTURE = Path(__file__).resolve().parent.parent.parent / "fixtures" / "stores" / "v5_store.sql"


def _v5_file(tmp_path: Path, name: str = "v5.db") -> Path:
    path = tmp_path / name
    conn = sqlite3.connect(path)
    try:
        conn.executescript(FIXTURE.read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
    return path


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def test_import_dry_run_leaves_v5_byte_identical(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """hold import --dry-run on v5 reads only: version 5, identical bytes."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(
        json.dumps(
            {
                TAG_FORMAT_MARKER: 2,
                encode_tag_key("t", "c"): [
                    {"tag": "keep", "reason": "tentative", "adapter": "duckdb"}
                ],
            }
        ),
        encoding="utf-8",
    )
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli,
        ["hold", "import", str(hold_file), "--actor", "op", "--store", str(store), "--dry-run"],
    )
    assert_ok(result)
    assert "nothing was written" in result.stdout
    assert store.read_bytes() == before
    assert _user_version(store) == 5


def test_refused_keep_leaves_v5_byte_identical(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A keep refused for a blank reason leaves v5 byte-identical at version 5."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "add",
            "--table",
            "t",
            "--column",
            "a",
            "--reason",
            "  ",
            "--actor",
            "op",
            "--store",
            str(store),
        ],
    )
    assert_refused(result, message="reason")
    assert store.read_bytes() == before
    assert _user_version(store) == 5


def test_refused_import_leaves_v5_byte_identical(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A refused hold import leaves v5 byte-identical at version 5."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(
        json.dumps(
            {
                TAG_FORMAT_MARKER: 2,
                encode_tag_key("t", "a"): [{"tag": "keep", "adapter": "duckdb"}],
            }
        ),
        encoding="utf-8",
    )
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "op", "--store", str(store)]
    )
    assert_refused(result, message="has no reason")
    assert store.read_bytes() == before
    assert _user_version(store) == 5


def test_replay_only_import_leaves_v5_byte_identical(
    tmp_path: Path, monkeypatch, cli_runner
) -> None:
    """An import where everything replays writes nothing: v5 stays byte-identical."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    hold_file = tmp_path / "holds.json"
    hold_file.write_text(
        json.dumps(
            {
                TAG_FORMAT_MARKER: 2,
                encode_tag_key("t", "a"): [
                    {"tag": "keep", "reason": "needed", "adapter": "duckdb", "actor": "alice"}
                ],
            }
        ),
        encoding="utf-8",
    )
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli, ["hold", "import", str(hold_file), "--actor", "alice", "--store", str(store)]
    )
    assert_ok(result)
    assert "Recorded 0, 1 replayed, 0 skipped." in result.stdout
    assert store.read_bytes() == before
    assert _user_version(store) == 5


def test_rekey_dry_run_leaves_v5_byte_identical(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """hold rekey --dry-run reads the plan read-only: v5 stays byte-identical."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    before = store.read_bytes()
    result = cli_runner.invoke(
        cli,
        [
            "hold",
            "rekey",
            "--dry-run",
            "--adapter",
            "duckdb",
            "--store",
            str(store),
        ],
    )
    assert_ok(result)
    assert store.read_bytes() == before
    assert _user_version(store) == 5


def test_scan_on_v5_migrates_in_first_write(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A scan on v5 migrates as part of its first write transaction."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--store",
            str(store),
        ],
    )
    assert_ok(result)
    assert _user_version(store) == 6
    with SqliteStore(store, read_only=True) as db:
        rec = db.get("duckdb", "synthetic_wide_table", "user_id")
        assert rec is not None


def test_scan_on_v5_without_store_meta_succeeds(tmp_path: Path, monkeypatch, cli_runner) -> None:
    """A scan on a v5 store missing store_meta probes, migrates, and runs."""
    monkeypatch.chdir(tmp_path)
    deny_notify(monkeypatch)
    store = _v5_file(tmp_path)
    conn = sqlite3.connect(store)
    try:
        conn.execute("DROP TABLE store_meta")
        conn.commit()
    finally:
        conn.close()
    result = cli_runner.invoke(
        cli,
        [
            "scan",
            "--adapter",
            "duckdb",
            "--no-notify",
            "--max-prune-fraction",
            "1.0",
            "--store",
            str(store),
        ],
    )
    assert_ok(result)
    assert _user_version(store) == 6

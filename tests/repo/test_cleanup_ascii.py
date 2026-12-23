# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The cleanup-list JSON stays ASCII: every non-ASCII name is escaped."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import make_run_record, seed_run
from store_harness import SqliteStore

from dataprune.cli.app import cli

COLUMNS = [
    "evil\u202ecol",
    "x\u200by",
    "na\u00efve_\u5217",
    "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
]


def _seed_approved_store(tmp_path: Path) -> Path:
    record = make_run_record(
        prunable=COLUMNS,
        table="t",
        run_id="r1",
        funnel={"discovered": len(COLUMNS), "final_prunable": len(COLUMNS)},
    )
    store_path = tmp_path / "rec.db"
    seed_run(store_path, record)
    store = SqliteStore(store_path)
    try:
        for col in COLUMNS:
            store.propose("duckdb", "t", col, schema_fingerprint="fp", run_id="r1", verdict="prune")
            store.decide("duckdb", "t", col, actor="u", action="approve", reason="ok")
    finally:
        store.close()
    return store_path


def test_cleanup_list_json_is_ascii(tmp_path: Path, cli_runner) -> None:
    store = _seed_approved_store(tmp_path)
    result = cli_runner.invoke(cli, ["emit", "--format", "cleanup-list", "--store", str(store)])
    assert result.exit_code == 0, result.stdout + result.stderr
    payload = result.stdout[result.stdout.find("{") :]
    assert all(ord(ch) < 128 for ch in payload), "cleanup-list JSON must stay ASCII"
    data = json.loads(payload)
    assert sorted(data["index"]) == sorted(COLUMNS)

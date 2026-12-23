# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An untyped block never feeds another adapter's keys to the store's adapter.

A config block without ``type:`` may hold another
adapter's keys: a shared or leftover block. Decisions
without ``--adapter`` resolve the adapter from the store,
and such a block belongs to no definite adapter, so its
keys feed none: approve, keep and reject record instead
of failing on foreign options. A block holding only the
store adapter's own keys still applies.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import cli

COLUMNS = ("cold", "warm", "hot")


def _setup(tmp_path: Path, adapter: str, table: str, block: str) -> tuple[Path, Path, Path]:
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(block, encoding="utf-8")
    store = tmp_path / "store.db"
    with SqliteStore(store) as db:
        for column in COLUMNS:
            db.propose(
                adapter,
                table,
                column,
                schema_fingerprint="fp",
                run_id="r1",
                verdict="prune",
            )
    return cfg, store


@pytest.mark.parametrize(
    ("adapter", "table", "block"),
    [
        ("dbt", "model.demo.orders", "adapter:\n  account: acme-xy12345\n  warehouse: WH\n"),
        ("snowflake", "DB.ANALYTICS.ORDERS", "adapter:\n  manifest: target/manifest.json\n"),
    ],
)
def test_foreign_untyped_block_decisions_record(
    tmp_path: Path, cli_runner, adapter: str, table: str, block: str
) -> None:
    """Approve, keep and reject record despite the foreign block."""
    cfg, store = _setup(tmp_path, adapter, table, block)
    common = ["--config", str(cfg), "--store", str(store)]
    for command, column in ((["approve"], "cold"), (["hold", "add"], "warm"), (["reject"], "hot")):
        args = [*command, "--table", table, "--column", column, "--reason", "needed", *common]
        result = cli_runner.invoke(cli, args)
        assert result.exit_code == 0, (command, result.stdout + result.stderr)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""history names a mistyped column and suggests the closest real one."""

from __future__ import annotations

from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import open_sqlite_services
from dataprune.cli.commands.history import show_history


def test_history_mistyped_column_suggests_closest(tmp_path: Path, capsys: pytest.CaptureFixture):
    """A mistyped column exits 1 with a suggestion, not an empty listing."""
    store_path = tmp_path / "store.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "user_id", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()
    with pytest.raises(SystemExit) as exc:
        show_history(
            table="t",
            column="user_di",
            adapter=None,
            store_path=str(store_path),
            config_path=None,
            open_services=open_sqlite_services,
        )
    assert exc.value.code == 1
    assert "user_id" in capsys.readouterr().err

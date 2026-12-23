# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Read-only opens percent-encode the path's raw bytes, not UTF-8 text."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from store_harness import SqliteStore

from dataprune.cli.app import open_sqlite_services


def _seeded(path: Path) -> None:
    store = SqliteStore(path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="run1")
    finally:
        store.close()


def _listed_columns(path: Path) -> list[str]:
    services = open_sqlite_services(str(path), read_only=True)
    try:
        return [row.column for row in services.recommendations.list(adapter="duckdb")]
    finally:
        services.close()


def test_read_only_open_non_utf8_path(tmp_path: Path) -> None:
    """A store whose name holds non-UTF-8 bytes opens read-only."""
    probe = tmp_path / os.fsdecode(b"st\xffore.db")
    try:
        probe.write_bytes(b"")
        probe.unlink()
    except (OSError, UnicodeError):
        pytest.skip("platform does not allow non-UTF-8 file names")
    _seeded(probe)
    assert _listed_columns(probe) == ["c"]


def test_read_only_open_special_characters(tmp_path: Path) -> None:
    """A store named with a space, #, ? and % opens read-only."""
    path = tmp_path / "my store #1?100%.db"
    _seeded(path)
    assert _listed_columns(path) == ["c"]

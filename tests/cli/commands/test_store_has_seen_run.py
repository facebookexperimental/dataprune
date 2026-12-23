# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""_has_store_seen_run sees the record's own run even when a newer run is present."""

from __future__ import annotations

from pathlib import Path

from helpers import make_run_record
from store_harness import SqliteStore

from dataprune.cli.commands._emit_context import _has_store_seen_run


def test_store_has_seen_run_ignores_newer_run(tmp_path: Path):
    """A newer run in the store does not mask the record's own run."""
    rec = make_run_record(run_id="current")
    store_path = tmp_path / "store.db"
    store = SqliteStore(store_path)
    try:
        store.propose("duckdb", "t", "c", schema_fingerprint="fp", run_id="current")
        store.propose("duckdb", "t", "d", schema_fingerprint="fp", run_id="newer")
        assert _has_store_seen_run(store, rec) is True
    finally:
        store.close()
    newer_only = tmp_path / "newer.db"
    store = SqliteStore(newer_only)
    try:
        store.propose("duckdb", "t", "d", schema_fingerprint="fp", run_id="newer")
        assert _has_store_seen_run(store, rec) is False
    finally:
        store.close()
    assert _has_store_seen_run(None, rec) is False


class _FailingStore:
    """Store whose listing always fails, as a corrupt store would."""

    def __init__(self, error: BaseException) -> None:
        self._error = error

    def list(self, *, adapter=None, table=None):
        raise self._error


def test_store_has_seen_run_listing_failure_reads_as_unseen() -> None:
    """A listing failure reads as 'never saw this scan', never a claim."""
    from dataprune.storage.contracts import StorageError

    rec = make_run_record(run_id="current")
    for error in (StorageError("boom"), ValueError("boom")):
        assert _has_store_seen_run(_FailingStore(error), rec) is False

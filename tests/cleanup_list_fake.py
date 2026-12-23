# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""An adapter fake whose cleanup-list snippet hook prints the flat index.

Records that name a cleanup list need the adapter's snippet, so tests
of the snippet header and encoding register this adapter instead of
naming a list on a built-in that supplies none.
"""

from __future__ import annotations

from dataprune.adapters import ADAPTER_REGISTRY

FLAT_CLEANUP_ADAPTER = "flatcleanup"


class FlatCleanupListAdapter:
    """Snippet hook only; emit hook lookup must not instantiate it."""

    emit_dialect = "duckdb"

    def __init__(self, *args, **kwargs):
        raise AssertionError("emit hook lookup must not instantiate the adapter")

    def get_all_columns(self, table):
        return []

    def get_column_usage(self, table, window_days):
        return []

    @classmethod
    def cleanup_snippet_data(cls, record, columns):
        return {"index": sorted(columns)}


def register_flat_cleanup_list_adapter(monkeypatch) -> str:
    """Register the fake for one test and return its adapter name."""
    monkeypatch.setitem(ADAPTER_REGISTRY, FLAT_CLEANUP_ADAPTER, FlatCleanupListAdapter)
    return FLAT_CLEANUP_ADAPTER

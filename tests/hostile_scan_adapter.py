# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fixture plugin adapter returning hostile names, driven by environment.

The harness registers it through ``ADAPTER_REGISTRY`` for CliRunner runs
and through a temporary ``dist-info`` entry point for subprocess runs.
Environment variables select the names and the failure mode:

``HOSTILE_TABLE`` / ``HOSTILE_COLUMN`` / ``HOSTILE_RELATION``: names to
return (defaults: a plain table and column). ``HOSTILE_MODE``: ``normal``
(default), ``raise`` (``get_all_columns`` raises), ``warn`` (a warning
carrying the hostile names, then normal data), or ``log`` (a logger
warning carrying the hostile names, then normal data).
"""

from __future__ import annotations

import logging
import os
import warnings
from datetime import date

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn

_LOGGER = logging.getLogger("hostile_scan_adapter")


def _table() -> str:
    return os.environ.get("HOSTILE_TABLE", "t")


def _column() -> str:
    return os.environ.get("HOSTILE_COLUMN", "cold")


def _relation() -> str:
    return os.environ.get("HOSTILE_RELATION", "")


class HostileAdapter:
    adapter_api_version = 1

    def __init__(self, table_name: str = ""):
        self.table_name = table_name

    def get_all_columns(self, table: str):
        mode = os.environ.get("HOSTILE_MODE", "normal")
        if mode == "raise":
            raise RuntimeError(f"hostile adapter failed for {_table()} / {_column()}\nsecond line")
        if mode == "warn":
            warnings.warn(
                f"hostile warning for {_table()} / {_column()}",
                UserWarning,
                stacklevel=2,
            )
        if mode == "log":
            _LOGGER.warning("hostile log for %s / %s", _table(), _column())
        return [SchemaColumn(_column(), Known("native"), Known("VARCHAR"))]

    def get_column_usage(self, table: str, window_days: int):
        return [
            ColumnReport(
                _column(),
                _table(),
                Known(0),
                Known(date(2020, 1, 1)),
                Known("VARCHAR"),
            )
        ]

    def get_downstream_consumers(self, table: str, column: str):
        relation = _relation()
        return Known([relation] if relation else [])

    def is_on_cleanup_list(self, table: str, column: str):
        return Known(False)

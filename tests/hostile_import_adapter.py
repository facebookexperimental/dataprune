# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fixture plugin adapter that prints and warns at import time.

Loaded through a temporary ``dist-info`` entry point in a
subprocess, so the import itself runs under the output guard
installed by the entry point, before ``dataprune.cli.app`` is
imported.
"""

from __future__ import annotations

import warnings
from datetime import date

from dataprune.adapters.protocols import ColumnReport, Known, SchemaColumn

print("import-time hostile evil\u202ecol")
warnings.warn("import-time warning x\x1b[2Kevil", UserWarning, stacklevel=2)


class HostileImportAdapter:
    adapter_api_version = 1

    def __init__(self, table_name: str = ""):
        self.table_name = table_name

    def get_all_columns(self, table: str):
        return [SchemaColumn("cold", Known("native"))]

    def get_column_usage(self, table: str, window_days: int):
        return [ColumnReport("cold", table, Known(0), Known(date(2020, 1, 1)), Known("VARCHAR"))]

    def get_downstream_consumers(self, table: str, column: str):
        return Known([])

    def is_on_cleanup_list(self, table: str, column: str):
        return Known(False)

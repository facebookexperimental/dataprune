# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One protected-outputs list for every ``--output`` writer.

Scan and runs export both refuse an ``--output`` that would
overwrite a file the command reads or writes. The list lives
here, once: any future ``--output`` writer must build its list
with :func:`protected_output_files`, never inline its own.
Each command keeps its own refusal shape and exit code.
"""

from __future__ import annotations

import os

from dataprune.cli.store import DEFAULT_STORE, resolve_store
from dataprune.core.config import DataPruneConfig
from dataprune.core.file_output import store_file_entries
from dataprune.core.text import expand_path


def protected_output_files(
    *,
    store_path: str | None,
    cfg: DataPruneConfig,
    config_path: str | None,
    config_source: str | None,
    options: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """(label, path) pairs no command output may overwrite.

    The store this command resolves (with its SQLite siblings,
    at the given and real paths), the default store's siblings,
    the loaded config file, and, when ``options`` is given
    (scan), every resolved adapter option value naming an
    existing file. Paths are expanded, as the comparison helper
    requires.

    Args:
        store_path: The ``--store`` flag, or the store path the
            caller already resolved.
        cfg: The command's loaded config.
        config_path: The ``--config`` flag.
        config_source: The file the config loaded from, or None.
        options: Resolved adapter options, for scan only.
    """
    pairs: list[tuple[str, str]] = []
    resolved_store, _ = resolve_store(
        store_path, config=cfg, config_source=config_source, default=None
    )
    if resolved_store is not None:
        pairs.extend(store_file_entries(f"the store {resolved_store}", resolved_store))
    pairs.extend(store_file_entries(f"the default store {DEFAULT_STORE}", DEFAULT_STORE))
    loaded_config = config_path or config_source
    if loaded_config:
        pairs.append((f"the config file {loaded_config}", loaded_config))
    if options:
        for key, value in options.items():
            if value and os.path.isfile(expand_path(value)):
                expanded = expand_path(value)
                pairs.append((f"the file adapter option '{key}' names ({expanded})", expanded))
    return pairs

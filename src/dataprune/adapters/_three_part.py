# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared plumbing for the warehouse adapters.

Databricks and Snowflake both name tables in three parts
(catalog/database, schema, table) and resolve partial spellings
against database/schema defaults from options or the environment.
The identifier rules differ per warehouse and stay in each
adapter; this module holds the one piece of plumbing both
share: reading a database/schema default from options or
the environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


def offline_option(options: Mapping[str, str | None] | None, key: str, env: str) -> str | None:
    """Offline option ``key``: a non-empty value wins as given.

    A present key with a non-empty value wins; an explicitly empty
    value (``database=``) falls back to the environment, as does a
    missing key; a present ``None`` value means "no value, no fallback".
    ``options=None`` behaves like ``{}``.

    Args:
        options: Resolved options, or None.
        key: Option key to read.
        env: Environment variable to fall back to.

    Returns:
        The stripped value, or None when unset.
    """
    opts = options or {}
    if key in opts:
        value = opts.get(key)
        if value is None:
            return None
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, str):
            pass
        else:
            return None
    return os.environ.get(env, "").strip() or None

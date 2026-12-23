# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Filesystem probes."""

from __future__ import annotations

import os
from pathlib import Path


def probe_path(path: str | Path) -> tuple[bool, OSError | None]:
    """Settle whether a path exists without Path.exists().

    Path.exists() raises on unsearchable directories (3.10/3.12) and
    misreads them as absent (3.14+). Only FileNotFoundError means
    absent; any other OSError is returned so the caller can warn
    instead of crashing or misreading.
    """
    try:
        os.stat(path)
    except FileNotFoundError:
        # A dangling symlink is not absence: the path was meant to
        # resolve, so report it as an error, not a missing file.
        if os.path.islink(path):
            return False, OSError(f"broken symlink: {path}")
        return False, None
    except OSError as exc:
        return False, exc
    return True, None

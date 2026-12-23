# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DataPrune — Automated column lifecycle management."""

import functools
import hashlib
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _distribution_version
from pathlib import Path


def _package_version() -> str:
    """Return the installed distribution version, or unknown when not installed."""
    try:
        return _distribution_version("dataprune")
    except _PackageNotFoundError:
        return "unknown"


__version__ = _package_version()


@functools.cache
def build_id(root: str | Path | None = None) -> str | None:
    """Identify this code build: SHA-256 over the package's files.

    Hashes the sorted (relative path, bytes) pairs under the
    installed ``dataprune`` package directory, skipping
    ``__pycache__`` and ``*.pyc``, with length-prefixed framing so
    adjacent pairs cannot blur. A path hashes as its UTF-8 bytes;
    a file name that is not valid UTF-8 hashes as the bytes the
    file system holds. Any source change gives a new id,
    so evidence reuse and resume never cross builds. Computed
    lazily, once per process: importing this package hashes nothing.

    Args:
        root: Package directory to hash, or None for this package.
            Tests point it at scratch trees.

    Returns:
        The 64-hex build id, or None when it cannot be computed:
        no ``__file__``, a root that is not a directory (as for a
        zip import), unreadable files, or a name no bytes can spell.
    """
    resolved = Path(root) if root is not None else _package_root()
    if resolved is None or not resolved.is_dir():
        return None
    try:
        pairs = sorted(
            (path.relative_to(resolved).as_posix(), path.read_bytes())
            for path in resolved.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        )
    except OSError:
        return None
    digest = hashlib.sha256()
    for rel, data in pairs:
        try:
            rel_bytes = rel.encode("utf-8", "surrogateescape")
        except UnicodeError:
            return None
        digest.update(len(rel_bytes).to_bytes(8, "big"))
        digest.update(rel_bytes)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _package_root() -> Path | None:
    """This package's directory, or None when it cannot be known."""
    this_file = globals().get("__file__")
    if this_file is None:
        return None
    return Path(this_file).parent

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One tree walk and one error boundary for the tooling scripts.

The callers skip different things, and each names its own set, so
neither can drift into the other. ``tree_files`` lists the tracked
files of a git checkout and walks any other tree without its virtual
environments, for a check of the source the tree carries.
``walk_files`` always walks the working tree and skips only what the
caller names, so a leak scan sees build output and environments too.
``run_main`` reports bad input the same way in every script.
"""

from __future__ import annotations

import os
import subprocess
import tarfile
import zipfile
import zlib
from collections.abc import Callable, Collection
from pathlib import Path

# What the source scan skips: version-control metadata and the two
# bytecode and test caches. Nothing else. A tracked file under build
# output, a distribution, installed packages, package metadata, an
# environment, or a test-runner folder ships like any other file, so
# the leak scan must read it.
SOURCE_SCAN_SKIP_NAMES = frozenset({".git", "__pycache__", ".pytest_cache"})

# What the source-tree walk skips, beside any directory holding
# ``pyvenv.cfg``: the scan's set plus the documented Quick Start and
# development environment names, so a half-created environment holding
# no such file is still skipped. Build output and other generated
# folders are walked.
SOURCE_TREE_SKIP_NAMES = SOURCE_SCAN_SKIP_NAMES | {".venv", ".venv-dev"}

BAD_INPUT_ERRORS = (
    ValueError,
    OSError,
    zipfile.BadZipFile,
    tarfile.TarError,
    zlib.error,
    EOFError,
)


def _is_skipped(directory: Path, skip_names: Collection[str], skip_environments: bool) -> bool:
    """Check whether a directory is skipped by name or as an environment.

    Any directory holding ``pyvenv.cfg`` is a virtual environment,
    whatever its name.
    """
    return directory.name in skip_names or (
        skip_environments and (directory / "pyvenv.cfg").is_file()
    )


def _raise(error: OSError) -> None:
    """Raise a walk error, so an unreadable directory is never a smaller tree."""
    raise error


def walk_files(
    root: Path,
    *,
    skip_names: Collection[str] = frozenset(),
    skip_environments: bool = False,
) -> list[Path]:
    """List the files under a directory, in sorted order.

    The bare walk skips nothing. A named entry is skipped as a file as
    well as a directory: a linked checkout names its version-control
    directory in a ``.git`` file. Only entries inside the tree are
    skipped, never the root the caller named. A missing root, or one
    that is not a directory, holds no files; the caller names that
    error. A symbolic link to a directory is not followed.

    Args:
        root: Directory to walk.
        skip_names: Entry names the caller skips, at any depth.
        skip_environments: Also skip any directory holding
            ``pyvenv.cfg``, whatever its name.

    Returns:
        Sorted file paths under the root.

    Raises:
        OSError: A directory in the tree cannot be read.
    """
    if not root.is_dir():
        return []
    files: list[Path] = []
    for current, directories, names in os.walk(root, onerror=_raise):
        directory = Path(current)
        directories[:] = [
            name
            for name in directories
            if not _is_skipped(directory / name, skip_names, skip_environments)
        ]
        for name in names:
            if name in skip_names:
                continue
            path = directory / name
            if path.is_file():
                files.append(path)
    return sorted(files)


def _git_output(args: list[str], root: Path) -> bytes | None:
    """Stdout of a git command, or None when git is unavailable or fails.

    A missing git binary raises FileNotFoundError; a git failure exits
    non-zero. Both fall back to the file walk.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def tree_files(root: Path) -> list[Path]:
    """List the files of a tree: tracked files in a git checkout, walked else.

    A tree with no ``.git`` directory is walked instead. The git
    listing is used only when the root is the checkout's toplevel
    and it lists at least one file. A tree nested inside any git
    work tree must not pass vacuously on git's empty listing for it.
    The walk skips virtual environments, the documented environment
    names, version-control metadata, and the bytecode and test caches;
    build output and every other folder are walked. A check of the
    working tree itself uses ``walk_files``: the tracked listing holds
    no untracked file.

    Args:
        root: Tree to list.

    Returns:
        Tracked file paths in git's order, or the sorted walk.

    Raises:
        OSError: A directory in a walked tree cannot be read.
    """
    toplevel = _git_output(["rev-parse", "--show-toplevel"], root)
    top = toplevel.decode().strip() if toplevel is not None else ""
    if top and Path(top).resolve() == root.resolve():
        listed = _git_output(["ls-files", "-z"], root)
        if listed is not None:
            names = [name for name in listed.decode().split("\0") if name]
            if names:
                return [root / name for name in names]
    return walk_files(root, skip_names=SOURCE_TREE_SKIP_NAMES, skip_environments=True)


def run_main(fn: Callable[[], int]) -> int:
    """Run a script, reporting bad input as one ERROR line with exit 2.

    A malformed file, an unreadable tree, and a corrupt archive are
    operator errors to name, never a traceback that reads like a
    check failure. Any other exception propagates, so a real bug
    stays visible.

    Args:
        fn: Script body, returning its exit code.

    Returns:
        The script's exit code, or 2 for bad input.
    """
    try:
        return fn()
    except BAD_INPUT_ERRORS as error:
        print(f"ERROR: {' '.join(str(error).splitlines())}")
        return 2

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Check Meta MIT license headers on the source files.

The header text and file selection live here. The header writer
imports them from here, so the two cannot drift.

The check reads an optional ``.license-header-exclude`` file at the
repo root when present; without it, nothing is skipped. Each
exclusion line gives a path or glob and the reason it is excluded,
as ``<glob> # <reason>``; a line without a reason is an error.
Blank lines and lines starting with ``#`` are ignored.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

# The scripts run as files and as modules, so shared code keeps a top-level name.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _tree import run_main, tree_files

DEFAULT_EXCLUDE_NAME = ".license-header-exclude"

HEADER_TEXT = (
    "Copyright (c) Meta Platforms, Inc. and affiliates.",
    "",
    "This source code is licensed under the MIT license found in the",
    "LICENSE file in the root directory of this source tree.",
)

ENCODING_RE = re.compile(rb"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)")
YAML_SUFFIXES = (".yml", ".yaml", ".yml.example", ".yaml.example")
FIXTURE_PARTS = {"fixtures"}


def header_lines(comment: str = "#") -> list[bytes]:
    """Header lines with the given comment prefix."""
    return [(f"{comment} {text}" if text else comment).encode() for text in HEADER_TEXT]


def header_for_kind(kind: str) -> list[bytes]:
    """Header lines for a file kind: ``--`` for SQL, ``#`` otherwise."""
    return header_lines("--" if kind == "sql" else "#")


def load_exclusions(exclude_file: Path) -> list[tuple[str, str]]:
    """Load exclusion globs and their reasons from an exclude file."""
    exclusions: list[tuple[str, str]] = []
    for line in exclude_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        glob, _, reason = stripped.partition("#")
        if not glob.strip() or not reason.strip():
            raise ValueError(f"exclusion line lacks a glob or a reason: {line!r}")
        exclusions.append((glob.strip(), reason.strip()))
    return exclusions


def is_excluded(path: PurePosixPath, patterns: Sequence[str]) -> bool:
    """Check whether a relative path matches any exclusion glob."""
    text = path.as_posix()
    for pattern in patterns:
        if fnmatch.fnmatchcase(text, pattern):
            return True
        if any(fnmatch.fnmatchcase(parent.as_posix(), pattern) for parent in path.parents):
            return True
    return False


def file_kind(path: Path, first_line: bytes) -> str | None:
    """Comment kind for a file, or None when the file gets no header.

    ``hash`` covers Python, shell, YAML, and TOML files, which all use
    ``#`` comments; ``sql`` covers SQL files, which use ``--`` comments.
    SQL fixtures get a header too: SQLite and Snowflake both accept
    ``--`` comments. Other fixtures, JSON, Markdown, and unmapped
    suffixes get no header. The path is root-relative: only a fixtures
    directory inside the tree is exempt, never a directory above the
    root.
    """
    name = path.name
    if name.endswith(".sql"):
        return "sql"
    if FIXTURE_PARTS & set(path.parts):
        return None
    if name.endswith(YAML_SUFFIXES) or name.endswith((".py", ".sh", ".bash", ".toml")):
        return "hash"
    if not path.suffix and first_line.startswith(b"#!") and b"sh" in first_line:
        return "hash"
    return None


def split_prefix(lines: list[bytes], is_python: bool) -> tuple[list[bytes], list[bytes]]:
    """Split leading shebang/encoding lines from the rest.

    A shebang must stay first. A PEP 263 encoding cookie lives on the
    first or second line of a Python file and must stay above the header.
    """
    prefix: list[bytes] = []
    rest = lines
    if rest and rest[0].startswith(b"#!"):
        prefix.append(rest[0])
        rest = rest[1:]
    if is_python and rest and ENCODING_RE.match(rest[0]):
        prefix.append(rest[0])
        rest = rest[1:]
    return prefix, rest


def has_header(body: list[bytes], header: list[bytes]) -> bool:
    """Check whether a body starts with the header lines."""
    if len(body) < len(header):
        return False
    return all(line.rstrip(b"\r\n") == wanted for line, wanted in zip(body[: len(header)], header))


def read_bytes(path: Path) -> bytes:
    """Read a file, failing closed on a read error."""
    try:
        return path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def collect_files(root: Path, patterns: Sequence[str]) -> list[Path]:
    """Tree files minus exclusions."""
    return [
        path
        for path in tree_files(root)
        if not is_excluded(PurePosixPath(path.relative_to(root).as_posix()), patterns)
    ]


def needs_header(path: Path, content: bytes) -> bool:
    """Check whether content lacks a header, by its root-relative path."""
    lines = content.splitlines(keepends=True) if content else []
    first_line = lines[0] if lines else b""
    kind = file_kind(path, first_line)
    if kind is None:
        return False
    if path.name == "__init__.py" and not content.strip():
        return False
    header = header_for_kind(kind)
    _, body = split_prefix(lines, path.suffix == ".py")
    return not has_header(body, header)


def missing_headers(root: Path, patterns: Sequence[str]) -> list[Path]:
    """Tracked files carrying no header.

    Raises:
        ValueError: No files were collected, or every collected file
            is a fixture, so a pass would be vacuous.
    """
    files = collect_files(root, patterns)
    if not files:
        raise ValueError("no files to check")
    relative = [(path, path.relative_to(root)) for path in files]
    if all(FIXTURE_PARTS & set(rel.parts) for _, rel in relative):
        raise ValueError("every collected file is a fixture; no source files to check")
    return [path for path, rel in relative if needs_header(rel, read_bytes(path))]


def count_skipped(root: Path, patterns: Sequence[str]) -> int:
    """Checkable files the exclusions skipped.

    A file counts when an exclusion pattern covers it and it carries
    a checkable kind (the same condition that would have it checked).
    """
    count = 0
    for path in tree_files(root):
        relative_path = path.relative_to(root)
        if not is_excluded(PurePosixPath(relative_path.as_posix()), patterns):
            continue
        try:
            with path.open("rb") as handle:
                first_line = handle.readline()
        except OSError:
            continue
        if file_kind(relative_path, first_line) is not None:
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    """Check every source file for a license header."""
    return run_main(lambda: _main(argv))


def _main(argv: list[str] | None) -> int:
    """Run the header check, raising on bad input."""
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root, help="Checkout to check.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report files missing a header (the only mode).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    default_exclude = root / DEFAULT_EXCLUDE_NAME
    patterns = (
        [glob for glob, _ in load_exclusions(default_exclude)] if default_exclude.is_file() else []
    )
    print(f"Skipped {count_skipped(root, patterns)} file(s) (excluded).")
    missing = missing_headers(root, patterns)
    if missing:
        print(f"ERROR: {len(missing)} file(s) missing a license header:")
        for path in missing:
            print(f"  {path.relative_to(root)}")
        return 1
    print("OK: every source file carries a license header")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

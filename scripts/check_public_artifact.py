# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reject public artifacts containing forbidden paths or denylisted content."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tarfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

# The scripts run as files and as modules, so shared code keeps a top-level name.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _tree import SOURCE_SCAN_SKIP_NAMES, run_main, walk_files

FORBIDDEN_PATH_PARTS = {"test", "tests", "__pycache__", ".pytest_cache"}


def load_forbidden_packages(path: Path) -> list[tuple[str, ...]]:
    """Forbidden package paths from a config file.

    The config lists one dotted path per line; blanks and comments
    are ignored. Fail closed: a missing or empty config raises
    instead of silently checking nothing. Callers supply the file
    explicitly; there is no default.
    """
    if not path.is_file():
        raise ValueError(f"forbidden-packages config is missing: {path}")
    packages: list[tuple[str, ...]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            packages.append(tuple(line.split(".")))
    if not packages:
        raise ValueError(f"forbidden-packages config is empty: {path}")
    return packages


# Built-in content rules: generic leaks any public tree must not carry,
# independent of the internal denylist. Machine-specific paths are a
# generic leak.
BUILTIN_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    (
        "machine-specific absolute path",
        re.compile(
            rb"(?:file://)?/(?:Users|data/users|home)/[a-z0-9._-]+/"
            rb"|\b[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\",
            re.IGNORECASE,
        ),
    ),
)

# Small public denylist: tripwires that ship inside the script and work
# where no denylist file is passed. Each entry is calibrated to the
# shipped tree (no false positives there). Callers may supply a
# fuller denylist file.
# Boundaries are deliberate:
# - Ticket ids are uppercase forms (T/D + 6 digits, INC/SEV + 3).
#   The broad shape would flag ruff codes (E402) and public IDs (BCR-2178).
#   Underscore counts as a boundary (an underscore-suffixed ticket flags);
#   UUID shapes are excluded.
# - Incident needs a word boundary and either # plus digits or 3+ digits
#   without # (so "coincident 3D" and "incident 2 years ago" do not flag).
# - Unixname flags only the labelled form (unixname: <value>, quoted keys,
#   the flag form is covered); the bare word is not a leak.
PUBLIC_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    (
        "internal ticket id",
        re.compile(
            rb"(?<![A-Za-z0-9])(?:[TD]-?[0-9]{6,}|(?:INC|SEV)-?[0-9]{3,})"
            rb"(?![A-Za-z0-9])(?!(?:-[0-9A-Fa-f]{4}){2,}-)"
        ),
    ),
    (
        "internal incident reference",
        re.compile(rb"\bincident\s*#\s*[0-9]+|\bincident\s+[0-9]{3,}", re.IGNORECASE),
    ),
    (
        "labelled unixname",
        re.compile(
            rb"\bunixname[\"']?\s*[:=]\s*[\"']?[a-z0-9_.-]+|--unixname[\s=]\S+",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class Finding:
    """One forbidden path or denylisted content hit.

    Attributes:
        member: Archive member or relative file path carrying the hit.
        reason: Why the member is rejected.
    """

    member: str
    reason: str


def load_denylist(path: Path) -> list[tuple[str, re.Pattern[bytes]]]:
    """Load denylisted content patterns from a JSON file.

    Args:
        path: JSON list of ``{"label", "pattern", "flags", "note"}`` entries.
            ``flags`` is ``"IGNORECASE"`` or empty.

    Returns:
        Label/compiled-pattern pairs, in file order.

    Raises:
        ValueError: The file is unreadable, not a JSON list, or has a
            malformed entry or pattern.
    """
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read denylist {path}: {error}") from error
    if not isinstance(entries, list):
        raise ValueError(f"denylist {path} is not a JSON list")
    patterns: list[tuple[str, re.Pattern[bytes]]] = []
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("label"), str)
            or not isinstance(entry.get("pattern"), str)
        ):
            raise ValueError(f"denylist {path} has a malformed entry: {entry!r}")
        flags = 0
        if entry.get("flags") == "IGNORECASE":
            flags = re.IGNORECASE
        elif entry.get("flags") not in ("", None):
            raise ValueError(f"denylist {path} has unknown flags: {entry.get('flags')!r}")
        try:
            compiled = re.compile(entry["pattern"].encode(), flags)
        except re.error as error:
            raise ValueError(f"denylist {path} has a bad pattern: {error}") from error
        patterns.append((entry["label"], compiled))
    return patterns


def _archive_files(artifact: Path) -> list[tuple[str, bytes]]:
    """Read every file from a wheel or sdist, naming a bad archive as bad input.

    The zip reader raises RuntimeError for an encrypted member or a
    compression method it does not support. That is a property of the
    archive, so it reads as a value error here and the shared error
    boundary stays narrow enough to let a real bug raise.
    """
    try:
        return _read_archive(artifact)
    except RuntimeError as error:
        raise ValueError(f"cannot read artifact {artifact}: {error}") from error


def _read_archive(artifact: Path) -> list[tuple[str, bytes]]:
    """Read every file from a wheel or sdist archive."""
    if artifact.suffix == ".whl" or zipfile.is_zipfile(artifact):
        with zipfile.ZipFile(artifact) as archive:
            return [
                (info.filename, archive.read(info))
                for info in archive.infolist()
                if not info.is_dir()
            ]
    if artifact.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(artifact, "r:gz") as archive:
            files: list[tuple[str, bytes]] = []
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                extracted = archive.extractfile(member)
                if extracted is not None:
                    files.append((member.name, extracted.read()))
            return files
    raise ValueError(f"unsupported distribution artifact: {artifact}")


def _record_paths(content: bytes) -> bytes:
    """Path column of a wheel RECORD file, for scanning.

    RECORD rows are ``path,hash,size``. Only the path column is scanned:
    the hash column is base64 from the build and never carries a leak,
    and the size column is a number. Parsed as CSV so a path containing
    a comma is not misread.
    """
    text = content.decode("utf-8", errors="replace")
    paths = [row[0] for row in csv.reader(io.StringIO(text)) if row]
    return "\n".join(paths).encode("utf-8")


def _contains_path_sequence(member: str, sequence: tuple[str, ...]) -> bool:
    parts = PurePosixPath(member).parts
    width = len(sequence)
    return any(parts[index : index + width] == sequence for index in range(len(parts)))


def artifact_findings(
    artifact: Path,
    patterns: Sequence[tuple[str, re.Pattern[bytes]]] = (),
    forbidden_packages: Sequence[tuple[str, ...]] = (),
) -> list[Finding]:
    """Find forbidden paths and denylisted content in a distribution.

    Args:
        artifact: Built wheel or sdist to check.
        patterns: Label/pattern pairs to apply to member names and contents,
            in addition to the built-in rules.
        forbidden_packages: Path tuples that reject an artifact outright.
            Empty by default; callers supply the list explicitly.

    Returns:
        Findings sorted by member and reason.

    Raises:
        ValueError: The artifact holds no files to scan.
    """
    findings: set[Finding] = set()
    is_wheel = artifact.suffix == ".whl"
    files = _archive_files(artifact)
    if not files:
        raise ValueError(f"artifact contains no files to scan: {artifact}")
    for member, content in files:
        parts = {part.lower() for part in PurePosixPath(member).parts}
        forbidden_parts = sorted(parts & FORBIDDEN_PATH_PARTS)
        for part in forbidden_parts:
            findings.add(Finding(member, f"forbidden archive path component: {part}"))
        if any(_contains_path_sequence(member, package) for package in forbidden_packages):
            findings.add(Finding(member, "forbidden package path"))
        # RECORD is a hash manifest: its base64 hashes trip content
        # patterns (e.g. a codename-shaped hash fragment). Blank only
        # the hash column of a top-level wheel RECORD: the path column
        # is still scanned, and nested RECORDs are scanned in full.
        member_parts = PurePosixPath(member).parts
        is_top_record = (
            is_wheel
            and len(member_parts) == 2
            and member_parts[0].endswith(".dist-info")
            and member_parts[1] == "RECORD"
        )
        scan_content = _record_paths(content) if is_top_record else content
        for label, pattern in (*BUILTIN_CONTENT_PATTERNS, *PUBLIC_CONTENT_PATTERNS, *patterns):
            if pattern.search(member.encode()) or pattern.search(scan_content):
                findings.add(Finding(member, label))
    return sorted(findings, key=lambda finding: (finding.member, finding.reason))


def source_findings(
    source_root: Path,
    patterns: Sequence[tuple[str, re.Pattern[bytes]]] = (),
    exclude: Sequence[Path] = (),
    forbidden_packages: Sequence[tuple[str, ...]] = (),
) -> list[Finding]:
    """Scan a source tree for denylisted content.

    Skips the forbidden packages, version-control metadata, and the
    bytecode and test caches, and nothing else: build output, a
    distribution, installed packages, package metadata, an
    environment, and a test-runner folder can all hold a tracked file
    in a shipped tree, so each one scans. The scan covers the working
    tree, not history, so it always walks: a tracked listing holds no
    untracked file, and a tests directory in a source tree still
    scans, because the forbidden archive parts are an archive rule. An
    unreadable file is a finding, not a skip.

    Args:
        source_root: Tree to scan.
        patterns: Label/pattern pairs to apply to file contents and file
            names, in addition to the built-in rules.
        exclude: Files to skip, for example the denylist file itself.
        forbidden_packages: Path tuples to skip. Empty by default;
            callers supply the list explicitly.

    Returns:
        Findings sorted by member and reason.

    Raises:
        ValueError: Nothing was scanned: every file was skipped
            or excluded, so the tree would pass unscanned.
    """
    findings: set[Finding] = set()
    # Normalize to absolute for stable messages, but keep relative for display
    source_root = source_root.resolve()
    excluded = {path.resolve() for path in exclude}
    scanned = 0
    skipped = 0
    excluded_count = 0
    for file_path in walk_files(source_root, skip_names=SOURCE_SCAN_SKIP_NAMES):
        if file_path.resolve() in excluded:
            excluded_count += 1
            continue
        # Match against the path under the root, never the absolute
        # path: a checkout under a directory named like a forbidden
        # package skips nothing, and cache names above the root hide
        # nothing. Prefix the root name so a package starting at the
        # root itself (src/dataprune) matches like a wheel member.
        relative = file_path.relative_to(source_root)
        match_path = PurePosixPath(source_root.name, *relative.parts)
        # Skip the forbidden packages entirely — they are outside
        # the guard's remit for core.
        if any(_contains_path_sequence(str(match_path), package) for package in forbidden_packages):
            skipped += 1
            continue
        scanned += 1
        display = str(relative)

        try:
            content = file_path.read_bytes()
        except OSError as error:
            findings.add(Finding(display, f"unreadable file: {error}"))
            content = b""

        # Scan the relative path too: a leak in a file name must flag,
        # and the name is known even when the content is unreadable.
        for label, pattern in (*BUILTIN_CONTENT_PATTERNS, *PUBLIC_CONTENT_PATTERNS, *patterns):
            if pattern.search(display.encode()) or pattern.search(content):
                findings.add(Finding(display, label))

    if scanned == 0:
        raise ValueError(
            f"source root {source_root} contains no files to scan: "
            f"scanned no files (0 scanned, {skipped} skipped as forbidden "
            f"packages, {excluded_count} excluded)"
        )
    return sorted(findings, key=lambda finding: (finding.member, finding.reason))


def main() -> int:
    """Check artifacts and source trees for forbidden content."""
    return run_main(_main)


def _main() -> int:
    """Run the checks, raising on bad input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="*", type=Path, help="Built wheel/sdist to check")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Check a source tree for denylisted content. Excludes the forbidden packages.",
    )
    parser.add_argument(
        "--denylist",
        type=Path,
        default=None,
        help="Denylist JSON file. When omitted, only the built-in rules and the public denylist are applied.",
    )
    parser.add_argument(
        "--forbidden-packages",
        type=Path,
        default=None,
        help="File listing forbidden package paths, one dotted path per line. "
        "When omitted, no package paths are forbidden.",
    )
    args = parser.parse_args()

    patterns: list[tuple[str, re.Pattern[bytes]]] = []
    exclude: list[Path] = []
    if args.denylist is not None:
        patterns = load_denylist(args.denylist)
        exclude.append(args.denylist)
    forbidden_packages: list[tuple[str, ...]] = []
    if args.forbidden_packages is not None:
        forbidden_packages = load_forbidden_packages(args.forbidden_packages)

    rejected = False

    # Source check first — fast, PR-time feedback
    if args.source_root is not None:
        if not args.source_root.exists():
            raise ValueError(f"--source-root {args.source_root} does not exist")
        if not args.source_root.is_dir():
            raise ValueError(f"--source-root {args.source_root} is not a directory")
        # An empty root, and a root holding only skipped files, both fail
        # in the scan itself: zero files scanned is never a pass.
        findings = source_findings(args.source_root, patterns, exclude, forbidden_packages)
        if findings:
            rejected = True
            print(f"ERROR: {args.source_root} contains sensitive identifiers that must not ship:")
            for finding in findings:
                print(f"  {finding.member}: {finding.reason}")
        else:
            print(f"OK: {args.source_root} contains no sensitive identifiers")

    for artifact in args.artifacts:
        findings = artifact_findings(artifact, patterns, forbidden_packages)
        if findings:
            rejected = True
            print(f"ERROR: {artifact} is not safe for public distribution:")
            for finding in findings:
                print(f"  {finding.member}: {finding.reason}")
        else:
            print(f"OK: {artifact} contains no forbidden paths or sensitive identifiers")

    if not args.artifacts and args.source_root is None:
        parser.print_help()
        return 2

    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())

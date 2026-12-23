# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The tooling scripts share one tree walk and one error boundary."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
import zlib
from pathlib import Path

import pytest

import scripts._tree as tree
import scripts.check_license_headers as license_check
import scripts.check_public_artifact as guard


def _write(path: Path, content: str = "x = 1\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_license_check_non_git_tree_skips_only_environments(tmp_path: Path, capsys) -> None:
    """A virtual environment is not source; build output still is checked.

    An environment is recognised by the ``pyvenv.cfg`` it holds, whatever
    its name and wherever it sits, so a ``venv/`` and a ``.tox/py311/``
    environment are skipped. A header-less file under ``build/lib/`` is
    flagged, like any other source file.
    """
    root = tmp_path / "tree"
    _write(root / "venv" / "pyvenv.cfg", "home = elsewhere\n")
    _write(root / "venv" / "lib" / "module.py")
    _write(root / ".tox" / "py311" / "pyvenv.cfg", "home = elsewhere\n")
    _write(root / ".tox" / "py311" / "lib" / "module.py")
    _write(root / "build" / "lib" / "x.py")
    _write(root / "real.py")
    assert license_check.main(["--check", "--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "2 file(s) missing a license header" in out
    assert "  build/lib/x.py" in out
    assert "  real.py" in out
    assert "venv" not in out
    assert ".tox" not in out


def test_source_scan_flags_a_leak_in_every_generated_directory(tmp_path: Path) -> None:
    """The leak scan prunes no generated or installed directory.

    Build output, a distribution, installed packages, package metadata,
    an environment, and a test-runner folder can all hold a tracked file
    in a shipped tree, so a denylisted token in any of them flags. Only
    version-control metadata and the two caches stay skipped.
    """
    root = tmp_path / "tree"
    _write(root / "real.py", "# clean\n")
    planted = ("build", "dist", "node_modules", "package.egg-info", "somewhere", ".tox")
    for name in planted:
        _write(root / name / "x.py", "LEAKME\n")
    _write(root / "somewhere" / "pyvenv.cfg", "home = elsewhere\n")
    for name in (".git", "__pycache__", ".pytest_cache"):
        _write(root / name / "x.py", "LEAKME\n")
    findings = guard.source_findings(root, [("sample leak", re.compile(rb"LEAKME"))])
    assert [finding.member for finding in findings] == [
        ".tox/x.py",
        "build/x.py",
        "dist/x.py",
        "node_modules/x.py",
        "package.egg-info/x.py",
        "somewhere/x.py",
    ]


def test_tree_files_skips_environments_and_caches_only(tmp_path: Path) -> None:
    """The source walk skips environments, version control, and two caches.

    Every other directory class is walked, at any depth: build and
    distribution output, installed packages, package metadata, other
    caches, and test-runner folders holding no environment.
    """
    root = tmp_path / "tree"
    _write(root / "a.py")
    for name in ("__pycache__", ".pytest_cache", ".venv", ".venv-dev"):
        _write(root / name / "x.py")
        _write(root / "sub" / name / "x.py")
    _write(root / "sub" / "somewhere" / "pyvenv.cfg", "home = elsewhere\n")
    _write(root / "sub" / "somewhere" / "x.py")
    walked = (
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "build",
        "dist",
        "node_modules",
        "package.egg-info",
    )
    for name in walked:
        _write(root / name / "x.py")
    relative = [str(path.relative_to(root)) for path in license_check.tree_files(root)]
    assert relative == sorted(["a.py", *(f"{name}/x.py" for name in walked)])


def test_walk_files_skips_only_what_the_caller_names(tmp_path: Path) -> None:
    """Skipping is per caller: the bare walk sees every file."""
    root = tmp_path / "tree"
    _write(root / "a.py")
    _write(root / ".git" / "config", "[core]\n")
    _write(root / "__pycache__" / "x.pyc", "cached\n")
    _write(root / "build" / "x.py")
    _write(root / "somewhere" / "pyvenv.cfg", "home = elsewhere\n")
    _write(root / "somewhere" / "x.py")
    scan = [
        str(path.relative_to(root))
        for path in tree.walk_files(root, skip_names=tree.SOURCE_SCAN_SKIP_NAMES)
    ]
    assert scan == ["a.py", "build/x.py", "somewhere/pyvenv.cfg", "somewhere/x.py"]
    every = [str(path.relative_to(root)) for path in tree.walk_files(root)]
    assert every == [
        ".git/config",
        "__pycache__/x.pyc",
        "a.py",
        "build/x.py",
        "somewhere/pyvenv.cfg",
        "somewhere/x.py",
    ]


def test_tree_files_keeps_the_root_itself(tmp_path: Path) -> None:
    """Only directories inside the tree are skipped, never the root.

    The root is the directory the caller named: a root called ``.venv``
    or holding ``pyvenv.cfg`` is still walked.
    """
    root = tmp_path / ".venv"
    _write(root / "pyvenv.cfg", "home = elsewhere\n")
    _write(root / "a.py")
    relative = [str(path.relative_to(root)) for path in license_check.tree_files(root)]
    assert relative == ["a.py", "pyvenv.cfg"]


def test_source_scan_ignores_a_git_pointer_file(tmp_path: Path) -> None:
    """A ``.git`` file is version-control metadata, like a ``.git`` directory.

    A linked checkout holds a ``.git`` file naming a machine-specific
    path, so scanning it would flag every such checkout.
    """
    root = tmp_path / "tree"
    _write(root / "a.py", "# clean\n")
    _write(root / ".git", "gitdir: elsewhere/LEAKME\n")
    assert guard.source_findings(root, [("sample leak", re.compile(rb"LEAKME"))]) == []


@pytest.mark.skipif(shutil.which("git") is None, reason="git binary not available")
def test_source_scan_in_a_git_toplevel_still_flags_untracked_files(tmp_path: Path) -> None:
    """The source scan covers the working tree, not the tracked listing.

    An untracked file is exactly what a leak scan must catch before it
    is committed, so a git toplevel never narrows the scan.
    """
    root = tmp_path / "tree"
    _write(root / "a.py", "# clean\n")
    env = {"GIT_CONFIG_NOSYSTEM": "1", "PATH": os.environ["PATH"]}
    subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
    identity = ["-c", "user.name=test", "-c", "user.email=test@test"]
    subprocess.run(["git", "-C", str(root), *identity, "add", "."], check=True, env=env)
    subprocess.run(
        ["git", "-C", str(root), *identity, "commit", "-q", "-m", "init"],
        check=True,
        env=env,
    )
    _write(root / "untracked.py", "LEAKME\n")
    findings = guard.source_findings(root, [("sample leak", re.compile(rb"LEAKME"))])
    assert [finding.member for finding in findings] == ["untracked.py"]


@pytest.mark.requires_nonroot
def test_tree_files_raises_on_an_unreadable_directory(tmp_path: Path) -> None:
    """An unreadable directory is an error, never a silently smaller tree."""
    root = tmp_path / "tree"
    _write(root / "a.py")
    _write(root / "closed" / "b.py")
    (root / "closed").chmod(0o000)
    try:
        with pytest.raises(OSError):
            license_check.tree_files(root)
    finally:
        (root / "closed").chmod(0o755)


@pytest.mark.parametrize(
    "error",
    [
        ValueError("bad input"),
        OSError("bad input"),
        zipfile.BadZipFile("bad input"),
        tarfile.TarError("bad input"),
        zlib.error("bad input"),
        EOFError("bad input"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_run_main_maps_bad_input_to_one_error_line(error: Exception, capsys) -> None:
    """Each bad-input exception gives one ERROR line and exit 2."""

    def fail() -> int:
        raise error

    assert tree.run_main(fail) == 2
    captured = capsys.readouterr()
    assert captured.out == "ERROR: bad input\n"
    assert captured.err == ""


def test_run_main_keeps_a_multiline_message_on_one_line(capsys) -> None:
    """A message carrying line breaks still reports as one ERROR line."""

    def fail() -> int:
        raise ValueError("first\nsecond")

    assert tree.run_main(fail) == 2
    assert capsys.readouterr().out == "ERROR: first second\n"


def test_run_main_passes_a_result_through_and_lets_a_bug_raise(capsys) -> None:
    """A result passes through; an unmapped exception stays visible."""
    assert tree.run_main(lambda: 1) == 1
    assert capsys.readouterr().out == ""

    def fail() -> int:
        raise RuntimeError("a real bug")

    with pytest.raises(RuntimeError, match="a real bug"):
        tree.run_main(fail)


def test_artifact_check_unsupported_compression_exits_2(tmp_path: Path, capsys, monkeypatch):
    """An archive the reader cannot decode is bad input, not a traceback.

    The archive reader raises NotImplementedError for a compression
    method it does not support, which is outside the shared error
    boundary, so reading the archive names it as a value error.
    """
    wheel = tmp_path / "demo-0.1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("demo/__init__.py", "x = 1\n")
    raw = bytearray(wheel.read_bytes())
    for signature, offset in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):
        struct.pack_into("<H", raw, raw.find(signature) + offset, 99)
    wheel.write_bytes(bytes(raw))
    monkeypatch.setattr(sys, "argv", ["check_public_artifact", str(wheel)])
    assert guard.main() == 2
    out = capsys.readouterr().out
    assert "ERROR:" in out
    assert "compression method" in out
    assert "Traceback" not in out
